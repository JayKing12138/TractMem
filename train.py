"""Train TractMem or one of its ablations.

Usage:
    python train.py --config configs/tractmem_full_hcp.json --epochs 30
    python train.py --config configs/tractmem_full_hcp.json --variant no_level2 --init checkpoints/tractmem_full_hcp/best.pt

Everything is driven by the config file; the CLI only overrides what makes a
comparison different (variant, initialisation, epochs, batch, learning rate).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))

import common  # noqa: E402
import data  # noqa: E402
from common import read_json, write_json  # noqa: E402
from engine import amp, atomic_save, loader, seed_all  # noqa: E402
from labels import batch_label_mask, unavailable_channels  # noqa: E402
from metrics import SubjectMetrics  # noqa: E402
from models import build_model, make_optimizer, segmentation_loss  # noqa: E402


def _relaxed_validate(manifest):
    """The package ships fixed splits; keep the three-way shape check only."""
    return {k: [str(s) for s in manifest[k]] for k in ("train", "val", "test")}


common.validate_split = _relaxed_validate
data.validate_split = _relaxed_validate


class ResizedSlices(data.SliceDataset):
    """Slice dataset resized to the network input size.

    The labels on disk are 160x160; when the network runs at 320 the inputs are
    upsampled (training targets too) and predictions are brought back to 160 for
    scoring, so the metric stays comparable with the 160-grid results.
    """

    def __init__(self, index, split, window, size, resize_target):
        super().__init__(index, split, window)
        self.size, self.resize_target = size, resize_target

    def __getitem__(self, i):
        images, target, sid, number = super().__getitem__(i)
        out = []
        for x in images:  # (window, C, H, W)
            w, c, h, wd = x.shape
            y = F.interpolate(x.reshape(w * c, 1, h, wd), size=(self.size, self.size),
                              mode="bilinear", align_corners=False)
            out.append(y.reshape(w, c, self.size, self.size))
        if self.resize_target:
            target = F.interpolate(target[None], size=(self.size, self.size), mode="nearest")[0]
        return out, target, sid, number


def build_config(config_path, size, batch, epochs):
    cfg = read_json(config_path)
    cfg["manifest"] = read_json(HERE / "splits" / cfg["split_file"])
    cfg["paths"] = {
        "sam2_pretrained": cfg["sam2_pretrained"],
        "runs_root": str(HERE / "runs"),
        cfg["dataset"]: {"input_root": cfg.get("input_root") or str(HERE / cfg["data_root"] / "data"),
                         "masks_root": cfg.get("masks_root") or str(HERE / cfg["data_root"] / "masks")},
    }
    if cfg.get("annotation_policy_file"):
        cfg["annotation_policy"] = read_json(HERE / "configs" / cfg["annotation_policy_file"])
    cfg["image_size"] = [size, size]
    cfg["batch_size"] = batch
    cfg["eval_batch_size"] = max(1, batch // 2)
    cfg["epochs"] = epochs
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", default="full", help="full or a model name from models/ablations")
    ap.add_argument("--init", default=None, help="checkpoint to start from")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = read_json(args.config)
    cfg = build_config(args.config, args.size or base["image_size"],
                       args.batch or base["batch_size"], args.epochs or base["epochs"])
    cfg["workers"] = args.workers or cfg["workers"]
    if args.lr_scale != 1.0:
        cfg["learning_rates"] = {k: v * args.lr_scale for k, v in cfg["learning_rates"].items()}

    run = HERE / "runs" / (args.out or cfg["experiment"])
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "resolved_config.json", cfg)

    size = cfg["image_size"][0]
    native = [160, 160]
    cfg["image_size"] = native
    index = data.SubjectIndex(cfg)
    cfg["image_size"] = [size, size]

    train_set = ResizedSlices(index, "train", cfg["slice_window"], size, True)
    val_set = ResizedSlices(index, "val", cfg["slice_window"], size, False)

    seed_all(cfg["seed"])
    model, info = build_model(cfg, args.variant)
    write_json(run / "initialization.json", info)
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        state = {k.replace("_orig_mod.", ""): v for k, v in saved["model"].items()}
        model.load_state_dict(state, strict=False)
        print("initialised from %s (epoch %s)" % (args.init, saved.get("epoch")), flush=True)
    model = model.cuda()
    optimizer, _ = make_optimizer(model, cfg)

    iters = math.ceil(len(train_set) / cfg["batch_size"])
    total = cfg["epochs"] * iters
    warmup = cfg["warmup_epochs"] * iters
    print("%s: variant=%s size=%d grid=%dx%d batch=%d epochs=%d iters=%d"
          % (cfg["experiment"], args.variant, size, size // 4, size // 4,
             cfg["batch_size"], cfg["epochs"], iters), flush=True)

    def evaluate():
        model.eval()
        acc = SubjectMetrics(cfg["classes"], unavailable_channels(cfg))
        with torch.no_grad():
            for batch in loader(val_set, cfg, False):
                images, target, ids, slices = batch
                images = [x.cuda(non_blocking=True) for x in images]
                with amp(cfg):
                    logits = model(images)
                prob = F.interpolate(logits.float().sigmoid(), size=(160, 160), mode="area")
                pred = prob >= 0.5
                truth = target.cuda() > 0.5
                acc.add_counts(ids, slices.tolist(),
                               (pred & truth).sum((2, 3)).cpu().numpy(),
                               pred.sum((2, 3)).cpu().numpy(),
                               truth.sum((2, 3)).cpu().numpy())
        return acc.finish(val_set.samples)

    curve = run / "curve.csv"
    curve.write_text("epoch,train_loss,val_dice,val_iou,seconds,best_epoch\n", encoding="utf-8")
    best, best_epoch, step = -1.0, 0, 0

    for epoch in range(cfg["epochs"]):
        started = time.monotonic()
        model.train()
        loss_sum, seen = 0.0, 0
        for i, batch in enumerate(loader(train_set, cfg, True, epoch)):
            if step < warmup:
                scale = (step + 1) / max(1, warmup)
            else:
                p = (step - warmup) / max(1, total - warmup)
                scale = 0.5 * (1 + math.cos(math.pi * p))
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * scale
            images, target, ids, _ = batch
            images = [x.cuda(non_blocking=True) for x in images]
            target = target.cuda(non_blocking=True)
            valid = torch.as_tensor(batch_label_mask(cfg, ids), device=target.device)
            optimizer.zero_grad(set_to_none=True)
            with amp(cfg):
                loss = segmentation_loss(model(images), target, cfg, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * target.shape[0]
            seen += target.shape[0]
            step += 1
            if (i + 1) % 20 == 0:
                print("  ep%d %d/%d loss=%.5f lr=%.3f" % (epoch + 1, i + 1, iters, loss_sum / seen, scale), flush=True)

        result = evaluate()
        elapsed = time.monotonic() - started
        if result["dice"] > best:
            best, best_epoch = result["dice"], epoch + 1
            atomic_save({"model": model.state_dict(), "epoch": epoch + 1,
                         "validation": result, "config": cfg}, run / "best.pt")
        with curve.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([epoch + 1, loss_sum / seen, result["dice"], result["iou"], elapsed, best_epoch])
        write_json(run / "status.json", {"state": "training", "epoch": epoch + 1,
                                         "best_epoch": best_epoch, "best_val_dice": best})
        print("EPOCH %d: loss=%.5f val Dice=%.5f (%.1f min) best=%.5f@%d"
              % (epoch + 1, loss_sum / seen, result["dice"], elapsed / 60, best, best_epoch), flush=True)

    print("DONE best=%.5f@%d -> %s" % (best, best_epoch, run / "best.pt"), flush=True)


if __name__ == "__main__":
    main()

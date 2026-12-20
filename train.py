"""Train TractMem or one of its ablations.

Usage:
    python train.py --config configs/tractmem_full_hcp.json
    python train.py --config configs/tractmem_no_level2_hcp.json --variant no_level2
    python train.py --config configs/tractmem_full_hcp.json --init checkpoints/tractmem_full_hcp/best.pt --lr-scale 0.15 --epochs 30

Training optimises on the train split and selects checkpoints on the val
split only. Run inference.py and evaluate.py separately for test results.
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
from common import resolve_config, write_json  # noqa: E402
from engine import amp, atomic_save, loader, seed_all  # noqa: E402
from labels import batch_label_mask, unavailable_channels  # noqa: E402
from metrics import SubjectMetrics  # noqa: E402
from models import build_model, make_optimizer, segmentation_loss  # noqa: E402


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

    cfg = resolve_config(args.config, size=args.size, batch=args.batch,
                         epochs=args.epochs, workers=args.workers)
    if args.lr_scale != 1.0:
        cfg["learning_rates"] = {k: v * args.lr_scale for k, v in cfg["learning_rates"].items()}

    run = Path(cfg["paths"]["runs_root"]) / (args.out or cfg["experiment"])
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "resolved_config.json", cfg)

    raw_size = cfg["image_size"]
    size = int(raw_size[0]) if isinstance(raw_size, (list, tuple)) else int(raw_size)
    native = [160, 160]
    cfg["image_size"] = native
    index = data.SubjectIndex(cfg)
    cfg["image_size"] = [size, size]

    train_set = data.ResizedSlices(index, "train", cfg["slice_window"], size, True)
    val_set = data.ResizedSlices(index, "val", cfg["slice_window"], size, False)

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

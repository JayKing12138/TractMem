"""Evaluate a TractMem checkpoint: threshold sweep and final metrics.

Usage:
    python evaluate.py --config configs/tractmem_full_hcp.json \
        --checkpoint checkpoints/tractmem_full_hcp/best.pt --split val

The same aggregation as training: voxel counts per subject and tract, mean over
tracts inside a subject, then mean over subjects. Empty pairs (prediction and
ground truth both empty) are excluded instead of being counted as 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))

import common  # noqa: E402
import data  # noqa: E402
from common import read_json, write_json  # noqa: E402
from engine import amp, loader  # noqa: E402
from labels import unavailable_channels  # noqa: E402
from metrics import SubjectMetrics  # noqa: E402
from models import build_model  # noqa: E402


def _relaxed_validate(manifest):
    return {k: [str(s) for s in manifest[k]] for k in ("train", "val", "test")}


common.validate_split = _relaxed_validate
data.validate_split = _relaxed_validate


class ResizedSlices(data.SliceDataset):
    def __init__(self, index, split, window, size):
        super().__init__(index, split, window)
        self.size = size

    def __getitem__(self, i):
        images, target, sid, number = super().__getitem__(i)
        out = []
        for x in images:
            w, c, h, wd = x.shape
            y = F.interpolate(x.reshape(w * c, 1, h, wd), size=(self.size, self.size),
                              mode="bilinear", align_corners=False)
            out.append(y.reshape(w, c, self.size, self.size))
        return out, target, sid, number


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--thresholds", default="0.50")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = read_json(args.config)
    cfg["manifest"] = read_json(HERE / "splits" / cfg["split_file"])
    cfg["paths"] = {"sam2_pretrained": cfg["sam2_pretrained"],
                    "runs_root": str(HERE / "runs"),
                    cfg["dataset"]: {"input_root": cfg.get("input_root") or str(HERE / cfg["data_root"] / "data"),
                                     "masks_root": cfg.get("masks_root") or str(HERE / cfg["data_root"] / "masks")}}
    if cfg.get("annotation_policy_file"):
        cfg["annotation_policy"] = read_json(HERE / "configs" / cfg["annotation_policy_file"])
    size = cfg["image_size"]
    cfg["image_size"] = [160, 160]
    index = data.SubjectIndex(cfg)
    cfg["image_size"] = size
    cfg["eval_batch_size"] = args.batch

    dataset = ResizedSlices(index, args.split, cfg["slice_window"], size[0])
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, _ = build_model(cfg, args.variant)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in saved["model"].items()}, strict=False)
    model.cuda().eval()
    print("checkpoint: epoch %s, stored val dice %.4f" % (saved.get("epoch"), saved.get("validation", {}).get("dice", float("nan"))), flush=True)

    thresholds = [float(x) for x in args.thresholds.split(",")]
    acc = {t: SubjectMetrics(cfg["classes"], unavailable_channels(cfg)) for t in thresholds}
    with torch.no_grad():
        for batch in loader(dataset, cfg, False):
            images, target, ids, slices = batch
            images = [x.cuda(non_blocking=True) for x in images]
            target = target.cuda() > 0.5
            with amp(cfg):
                logits = model(images)
            prob = F.interpolate(logits.float().sigmoid(), size=(160, 160), mode="area")
            truth = target.sum((2, 3)).cpu().numpy()
            for t in thresholds:
                pred = prob >= t
                acc[t].add_counts(ids, slices.tolist(),
                                  (pred & target).sum((2, 3)).cpu().numpy(),
                                  pred.sum((2, 3)).cpu().numpy(), truth)

    rows = []
    for t in thresholds:
        result = acc[t].finish(dataset.samples)
        rows.append({"threshold": t, "dice": result["dice"], "iou": result["iou"],
                     "dice_sd_between_subjects": result.get("dice_sd_between_subjects")})
        print("t=%.2f  Dice=%.4f  IoU=%.4f  subjects=%d" % (t, result["dice"], result["iou"], len(result["subjects"])), flush=True)
    best = max(rows, key=lambda r: r["dice"])
    print("BEST %s" % json.dumps(best), flush=True)
    if args.out:
        write_json(Path(args.out), {"checkpoint": str(args.checkpoint), "split": args.split, "rows": rows, "best": best})


if __name__ == "__main__":
    main()

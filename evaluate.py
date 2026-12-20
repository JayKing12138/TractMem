"""Evaluate saved TractMem probability maps against ground-truth masks.

Usage:
    python evaluate.py --config configs/tractmem_full_hcp.json \
        --predictions predictions/hcp_eval --split test \
        --thresholds 0.50,0.60,0.70 --out metrics_hcp_eval.json

Metrics use subject-volume voxel counts per tract: mean over tracts inside a
subject, then mean over subjects. Both-empty pairs are excluded rather than
counted as 1, and fixed uncertain-annotation exclusions are honoured.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))

import data  # noqa: E402
from common import resolve_config, write_json  # noqa: E402
from labels import unavailable_channels  # noqa: E402
from metrics import SubjectMetrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--thresholds", default="0.50")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = resolve_config(args.config)
    cfg["image_size"] = [160, 160]
    index = data.SubjectIndex(cfg, require_masks=True)
    dataset = data.SliceDataset(index, args.split, cfg["slice_window"])
    pred_root = Path(args.predictions)
    if not pred_root.is_dir():
        raise FileNotFoundError("Prediction directory not found: %s" % pred_root)

    thresholds = [float(x) for x in args.thresholds.split(",")]
    acc = {t: SubjectMetrics(cfg["classes"], unavailable_channels(cfg)) for t in thresholds}

    for sid, number in dataset.samples:
        pred_path = pred_root / str(sid) / ("%04d.npz" % int(number))
        if not pred_path.is_file():
            raise FileNotFoundError("Missing prediction: %s" % pred_path)
        with np.load(pred_path, allow_pickle=False) as archive:
            if "probability" not in archive.files:
                raise ValueError("Prediction lacks key 'probability': %s" % pred_path)
            prob = np.asarray(archive["probability"], dtype=np.float32)
        mask = data.hwc(data.load_array(index.tables["mask"][(sid, number)])).transpose(2, 0, 1) > 0.5
        if prob.ndim != 3 or prob.shape != mask.shape:
            raise ValueError("Shape mismatch for %s/%s: prediction %s vs mask %s"
                             % (sid, number, prob.shape, mask.shape))
        truth = mask.sum(axis=(1, 2))
        for t in thresholds:
            pred = prob >= t
            inter = (pred & mask).sum(axis=(1, 2))
            acc[t].add_counts([sid], [int(number)], [inter], [pred.sum(axis=(1, 2))], [truth])

    rows = []
    for t in thresholds:
        result = acc[t].finish(dataset.samples)
        rows.append({"threshold": t, "dice": result["dice"], "iou": result["iou"],
                     "dice_sd_between_subjects": result.get("dice_sd_between_subjects")})
        print("t=%.2f  Dice=%.4f  IoU=%.4f  subjects=%d"
              % (t, result["dice"], result["iou"], len(result["subjects"])), flush=True)
    best = max(rows, key=lambda r: r["dice"])
    print("BEST %s" % json.dumps(best), flush=True)
    if args.out:
        write_json(Path(args.out), {"predictions": str(pred_root), "split": args.split,
                                    "rows": rows, "best": best})


if __name__ == "__main__":
    main()

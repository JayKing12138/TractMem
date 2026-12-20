"""Run TractMem inference and export float32 per-slice probability maps.

Usage:
    python inference.py --config configs/tractmem_full_hcp.json \
        --checkpoint checkpoints/tractmem_full_hcp/best.pt --split test \
        --out predictions/hcp_eval

Only image volumes are needed; ground-truth masks are optional. Each output
file is <out>/<subject>/<slice:04d>.npz with key "probability" (float32,
shape classes x 160 x 160).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))

import data  # noqa: E402
from common import resolve_config, write_json  # noqa: E402
from engine import amp, loader  # noqa: E402
from models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = resolve_config(args.config, batch=args.batch, workers=args.workers)
    if args.batch is not None:
        cfg["eval_batch_size"] = args.batch
    raw_size = cfg["image_size"]
    size = int(raw_size[0]) if isinstance(raw_size, (list, tuple)) else int(raw_size)
    cfg["image_size"] = [160, 160]
    index = data.SubjectIndex(cfg, require_masks=False)
    cfg["image_size"] = [size, size]
    dataset = data.ResizedSlices(index, args.split, cfg["slice_window"], size, False)

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, _ = build_model(cfg, args.variant)
    state = {k.replace("_orig_mod.", ""): v for k, v in saved["model"].items()}
    model.load_state_dict(state, strict=False)
    model.cuda().eval()

    if args.out:
        out_dir = Path(args.out)
    else:
        out_dir = Path(cfg["paths"]["runs_root"]) / cfg["experiment"] / ("predictions_" + args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch in loader(dataset, cfg, False):
            images, _, ids, numbers = batch
            images = [x.cuda(non_blocking=True) for x in images]
            with amp(cfg):
                logits = model(images)
            prob = F.interpolate(logits.float().sigmoid(), size=(160, 160), mode="area")
            prob = prob.cpu().numpy().astype(np.float32)
            numbers = numbers.tolist() if hasattr(numbers, "tolist") else numbers
            for i, (sid, number) in enumerate(zip(ids, numbers)):
                folder = out_dir / str(sid)
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder / ("%04d.npz" % int(number)), probability=prob[i])

    write_json(out_dir / "inference.json", {
        "config": str(args.config), "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": saved.get("epoch"), "variant": args.variant,
        "split": args.split, "classes": cfg["classes"],
        "subjects": len(index.groups[args.split]), "slices": len(dataset),
    })
    print("wrote %d slices to %s" % (len(dataset), out_dir), flush=True)


if __name__ == "__main__":
    main()

"""Configuration, split validation and JSON helpers (no GPU dependencies)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_split(manifest):
    """Require disjoint train/val/test groups matching the declared subject counts."""
    groups = {k: [str(s) for s in manifest[k]] for k in ("train", "val", "test")}
    for name, ids in groups.items():
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Empty or duplicate subject IDs in {name}")
        if len(ids) != manifest["expected_counts"][name]:
            raise ValueError(f"Wrong subject count in {name}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(set(groups[a]) & set(groups[b]))
        if overlap:
            raise ValueError(f"DATA LEAKAGE: {a}/{b} overlap: {overlap}")
    return groups


def _resolve_path(value):
    path = Path(value)
    return str(path if path.is_absolute() else ROOT / path)


def resolve_config(config_path, size=None, batch=None, epochs=None, workers=None):
    """Load a JSON config, attach its split manifest, and resolve local paths.

    Relative paths (data_root, SAM2 checkpoint) are resolved against the
    repository root so the package can be cloned anywhere.
    """
    cfg = read_json(config_path)
    cfg["manifest"] = read_json(ROOT / "splits" / cfg["split_file"])
    validate_split(cfg["manifest"])
    if cfg["dataset"] != cfg["manifest"].get("dataset"):
        raise ValueError("Dataset and split manifest disagree")
    if cfg.get("annotation_policy_file"):
        cfg["annotation_policy"] = read_json(ROOT / "configs" / cfg["annotation_policy_file"])
        from labels import validate_annotation_policy
        validate_annotation_policy(cfg)
    base = _resolve_path(cfg.get("data_root", "."))
    input_root = _resolve_path(cfg["input_root"]) if cfg.get("input_root") else str(Path(base) / "data")
    masks_root = _resolve_path(cfg["masks_root"]) if cfg.get("masks_root") else str(Path(base) / "masks")
    cfg["paths"] = {
        "sam2_pretrained": _resolve_path(cfg.get("sam2_pretrained", "checkpoints/sam2_hiera_tiny.pt")),
        "runs_root": str(ROOT / "runs"),
        cfg["dataset"]: {"input_root": input_root, "masks_root": masks_root},
    }
    if size is not None:
        cfg["image_size"] = [int(size), int(size)]
    if batch is not None:
        cfg["batch_size"] = int(batch)
        cfg["eval_batch_size"] = max(1, int(batch) // 2)
    if epochs is not None:
        cfg["epochs"] = int(epochs)
    if workers is not None:
        cfg["workers"] = int(workers)
    return cfg

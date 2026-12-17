"""Protocol and evidence utilities; no GPU dependencies."""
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


def load_config(name):
    cfg = read_json(ROOT / "configs" / f"{name}.json")
    paths = read_json(ROOT / "paths.json")
    cfg["experiment"] = name
    cfg["paths"] = paths
    cfg["manifest"] = read_json(ROOT / "splits" / cfg["split_file"])
    validate_split(cfg["manifest"])
    if cfg["dataset"] != cfg["manifest"]["dataset"]:
        raise ValueError("Dataset and split manifest disagree")
    if cfg.get("annotation_policy_file"):
        cfg["annotation_policy"] = read_json(ROOT / "configs" / cfg["annotation_policy_file"])
    from labels import validate_annotation_policy
    validate_annotation_policy(cfg)
    return cfg


def source_fingerprint():
    records = {}
    for folder in (ROOT, ROOT / "vendor"):
        iterator = folder.glob("*.py") if folder == ROOT else folder.rglob("*")
        for p in iterator:
            if p.is_file() and p.suffix in (".py", ".yaml"):
                records[p.relative_to(ROOT).as_posix()] = file_hash(p)
    return digest(records)


def audit_signature(cfg):
    return digest({"dataset": cfg["dataset"], "manifest": cfg["manifest"],
                   "paths": cfg["paths"][cfg["dataset"]],
                   "shape": cfg["image_size"], "classes": cfg["classes"],
                   "slices": cfg["slices_per_subject"],
                   "annotation_policy": cfg.get("annotation_policy"),
                   "label_code": file_hash(ROOT / "labels.py"),
                   "data_code": file_hash(ROOT / "data.py")})

"""Strict subject manifests and synchronized slice windows. No legacy split flags."""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
from common import validate_split, digest
from labels import review_foreground, validate_annotation_policy


def load_array(path):
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != 1:
            raise ValueError(f"Ambiguous NPZ: expected one array, got {data.files}: {path}")
        return np.asarray(data[data.files[0]], dtype=np.float32)


def hwc(array):
    return array[..., None] if array.ndim == 2 else array


class SubjectIndex:
    def __init__(self, cfg, require_masks=True):
        self.cfg = cfg
        self.groups = validate_split(cfg["manifest"])
        validate_annotation_policy(cfg)
        self.roots = cfg["paths"][cfg["dataset"]]
        self.subjects = sorted(sum(self.groups.values(), []))
        self.tables = {}
        modalities = ("T1", "colorFA", "b0", "direction_1", "direction_2", "direction_3", "mask") if cfg["dataset"] == "hcp" else ("t1", "colorfa", "b0", "peaks", "mask")
        if not require_masks:
            modalities = tuple(m for m in modalities if m != "mask")
        pattern = re.compile(r"^(\d+|sub_\d+)_(\d+)(?:_(T1|colorFA|b0|direction_[123]))?\.npz$")
        for modal in modalities:
            folder = Path(self.roots["masks_root"]) if modal == "mask" else Path(self.roots["input_root"]) / modal
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing data directory: {folder}")
            table = {}
            for path in folder.glob("*.npz"):
                match = pattern.fullmatch(path.name)
                if not match:
                    raise ValueError(f"Unexpected NPZ filename: {path}")
                sid, number, suffix = match.groups()
                if suffix is not None and suffix != modal:
                    raise ValueError(f"Wrong modality suffix: {path}")
                key = (sid, int(number))
                if key in table:
                    raise ValueError(f"Duplicate subject/slice in {folder}: {key}")
                table[key] = path
            self.tables[modal] = table
        anchor = self.tables[modalities[0]]
        found = {sid for sid, _ in anchor}
        if found != set(self.subjects):
            raise ValueError(f"Subject inventory differs from locked split. Missing={sorted(set(self.subjects)-found)}; extra={sorted(found-set(self.subjects))}")
        expected_keys = set(anchor)
        for modal, table in self.tables.items():
            if set(table) != expected_keys:
                missing = sorted(expected_keys - set(table))[:10]
                extra = sorted(set(table) - expected_keys)[:10]
                raise ValueError(f"Unsynchronized modality {modal}; missing={missing}; extra={extra}")
        self.slices = {sid: sorted(n for s, n in anchor if s == sid) for sid in self.subjects}
        for sid, slices in self.slices.items():
            if len(slices) != cfg["slices_per_subject"]:
                raise ValueError(f"{sid}: {len(slices)} slices, expected {cfg['slices_per_subject']}")
            if slices != list(range(slices[0], slices[-1] + 1)):
                raise ValueError(f"Missing interior slice(s): {sid}")

    def inventory(self):
        return [(modal, sid, number, str(path), path.stat().st_size, path.stat().st_mtime_ns)
                for modal, table in sorted(self.tables.items()) for (sid, number), path in sorted(table.items())]

    def deep_check(self):
        """Read every slice once; no fitting, inference, or inspection of test scores."""
        ranges, foreground = {}, {sid: np.zeros(self.cfg["classes"], dtype=np.int64) for sid in self.subjects}
        checked = 0
        for modal, table in self.tables.items():
            channels = {"T1": (1, 3), "t1": (1, 3), "colorFA": (3,), "colorfa": (3,),
                        "b0": (1, 3), "peaks": (9,), "direction_1": (3,), "direction_2": (3,),
                        "direction_3": (3,), "mask": (self.cfg["classes"],)}[modal]
            lo, hi = float("inf"), float("-inf")
            for (sid, number), path in sorted(table.items()):
                array = hwc(load_array(path))
                if array.ndim != 3 or list(array.shape[:2]) != self.cfg["image_size"] or array.shape[-1] not in channels:
                    raise ValueError(f"Wrong shape: {path}: {array.shape}; expected HWC {self.cfg['image_size']} x {channels}")
                if not np.isfinite(array).all():
                    raise ValueError(f"NaN/Inf input: {path}")
                if modal == "mask":
                    if not np.isin(array, [0, 1]).all():
                        raise ValueError(f"Non-binary multilabel target: {path}; do not silently threshold")
                    foreground[sid] += array.sum(axis=(0, 1), dtype=np.int64)
                lo, hi = min(lo, float(array.min())), max(hi, float(array.max()))
                checked += 1
                if checked % 5000 == 0:
                    print(f"Checked {checked} NPZ files", flush=True)
            ranges[modal] = [lo, hi]
        annotation_review = review_foreground(self.cfg, foreground)
        return {"files_checked": checked, "ranges": ranges, **annotation_review,
                "counts": {k: len(v) for k, v in self.groups.items()},
                "inventory_hash": digest(self.inventory()),
                "note": "Inventory/shape/value checks do not establish affine, tract-name or normalization provenance."}


class SliceDataset:
    def __init__(self, index, split, window=3):
        self.index, self.split, self.window = index, split, window
        if window <= 0 or window % 2 != 1:
            raise ValueError("Slice window must be positive and odd")
        self.samples = [(sid, n) for sid in index.groups[split] for n in index.slices[sid]]

    def __len__(self):
        return len(self.samples)

    def neighbors(self, sid, number):
        values = self.index.slices[sid]
        radius = self.window // 2
        return [max(values[0], min(values[-1], number + offset))
                for offset in range(-radius, radius + 1)]

    def __getitem__(self, item):
        import torch
        sid, number = self.samples[item]
        tables = self.index.tables
        result = []
        names = ("T1", "colorFA", "b0", "peaks") if self.index.cfg["dataset"] == "hcp" else ("t1", "colorfa", "b0", "peaks")
        for modal in names:
            stack = []
            for n in self.neighbors(sid, number):
                if modal == "peaks" and self.index.cfg["dataset"] == "hcp":
                    array = np.concatenate([load_array(tables[f"direction_{j}"][(sid, n)]) for j in (1, 2, 3)], axis=-1)
                else:
                    array = hwc(load_array(tables[modal][(sid, n)]))
                tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
                if modal != "peaks":
                    if tensor.shape[0] == 1:
                        tensor = tensor.repeat(3, 1, 1)
                    tensor = (tensor - tensor.mean((-2, -1), keepdim=True)) / tensor.std((-2, -1), keepdim=True).clamp_min(1e-6)
                stack.append(tensor)
            result.append(torch.stack(stack))
        if "mask" in tables:
            target = load_array(tables["mask"][(sid, number)]).transpose(2, 0, 1).copy()
            target = torch.from_numpy(target)
        else:
            height, width = result[0].shape[-2:]
            target = torch.zeros((self.index.cfg["classes"], height, width), dtype=torch.float32)
        return result, target, sid, number


class ResizedSlices(SliceDataset):
    """Slice dataset resized to the network input size.

    The labels on disk are 160x160; when the network runs at 320 the inputs are
    upsampled (training targets too) and predictions are brought back to 160 for
    scoring, so the metric stays comparable with the 160-grid results.
    """

    def __init__(self, index, split, window, size, resize_target=False):
        super().__init__(index, split, window)
        self.size, self.resize_target = int(size), resize_target

    def __getitem__(self, i):
        import torch.nn.functional as F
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

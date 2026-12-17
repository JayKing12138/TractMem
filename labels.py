"""Fixed annotation availability, decided from data QC before model evaluation."""
import numpy as np


def validate_annotation_policy(cfg):
    policy = cfg.get("annotation_policy")
    if policy is None:
        return
    if (policy.get("dataset") != cfg["dataset"] or policy.get("classes") != cfg["classes"]
            or policy.get("indexing") != "zero_based"
            or policy.get("rule") != "exclude_uncertain_subject_channels"):
        raise ValueError("Annotation policy does not match the dataset/protocol")
    for sid, entry in policy["entries"].items():
        split = entry["split"]
        if split not in ("train", "val", "test") or sid not in cfg["manifest"][split]:
            raise ValueError(f"Annotation policy has a wrong subject/split: {sid}")
        counts = np.asarray(entry["reference_foreground_counts"])
        if (counts.shape != (cfg["classes"],) or counts.dtype.kind not in "iu"
                or (counts < 0).any() or not (counts > 0).any()):
            raise ValueError(f"Invalid reference annotation counts: {sid}")
        if (entry["status"] != "uncertain_source_empty"
                or not entry["channels_zero_based"]
                or entry["channels_zero_based"] != np.flatnonzero(counts == 0).tolist()):
            raise ValueError(f"Annotation exceptions disagree with source QC: {sid}")


def unavailable_channels(cfg):
    return {sid: entry["channels_zero_based"]
            for sid, entry in cfg.get("annotation_policy", {}).get("entries", {}).items()}


def batch_label_mask(cfg, ids):
    """B x C; false means untrusted annotation, never an all-background target."""
    mask = np.ones((len(ids), cfg["classes"]), dtype=bool)
    excluded = unavailable_channels(cfg)
    for i, sid in enumerate(ids):
        mask[i, excluded.get(str(sid), [])] = False
    return mask


def review_foreground(cfg, foreground):
    validate_annotation_policy(cfg)
    empty = {sid: np.flatnonzero(counts == 0).tolist()
             for sid, counts in foreground.items() if (counts == 0).any()}
    expected = unavailable_channels(cfg)
    if empty != expected:
        raise ValueError(f"Whole-subject empty tract channels differ from reviewed policy: "
                         f"observed={empty}; reviewed={expected}. Review new or repaired labels before training.")
    for sid, entry in cfg.get("annotation_policy", {}).get("entries", {}).items():
        if not np.array_equal(foreground[sid], entry["reference_foreground_counts"]):
            raise ValueError(f"Reviewed subject {sid} no longer matches the recorded source/NPZ counts")
    coverage = {}
    for split in ("train", "val", "test"):
        total = len(cfg["manifest"][split]) * cfg["classes"]
        excluded = sum(len(expected.get(sid, [])) for sid in cfg["manifest"][split])
        coverage[split] = {"total_subject_tract_pairs": total,
                           "excluded_uncertain_pairs": excluded, "available_pairs": total-excluded}
    return {"empty_subject_tracts": empty, "annotation_coverage": coverage,
            "annotation_policy": cfg.get("annotation_policy"),
            "annotation_note": "Only listed uncertain subject/channels are excluded from supervision and metrics; "
                               "empty source annotation is not proof of anatomical absence."}

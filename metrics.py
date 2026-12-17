"""Subject-volume metrics: sum voxel counts before calculating each tract's score."""
import numpy as np


class SubjectMetrics:
    def __init__(self, classes, unavailable=None):
        self.classes = classes
        self.unavailable = unavailable or {}
        self.counts = {}
        self.seen = set()

    def add_counts(self, ids, slices, intersections, predictions, targets):
        for sid, number, i, p, t in zip(ids, slices, intersections, predictions, targets):
            key = (sid, int(number))
            if key in self.seen:
                raise ValueError(f"Repeated evaluation slice: {key}")
            self.seen.add(key)
            self.counts.setdefault(sid, np.zeros((3, self.classes), dtype=np.int64))
            self.counts[sid] += np.asarray([i, p, t], dtype=np.int64)

    def finish(self, expected_samples):
        if self.seen != set(expected_samples):
            raise ValueError("Missing or additional evaluation slices; volume metric is incomplete")
        rows, per_subject = [], []
        for sid in sorted(self.counts):
            intersection, pred, truth = self.counts[sid].astype(float)
            denom, union = pred + truth, pred + truth - intersection
            # Both empty: missing value. One empty: zero. Never score both-empty as 1.
            dice = np.divide(2 * intersection, denom, out=np.full(self.classes, np.nan), where=denom > 0)
            iou = np.divide(intersection, union, out=np.full(self.classes, np.nan), where=union > 0)
            excluded = self.unavailable.get(sid, [])
            if np.any(truth[excluded] != 0):
                raise ValueError(f"Excluded annotation is no longer empty: {sid}; repeat data QC")
            # Exclusion is fixed by source-label QC, independent of predictions.
            dice[excluded], iou[excluded] = np.nan, np.nan
            for k in range(self.classes):
                rows.append({"subject": sid, "tract_index": k,
                             "dice": None if np.isnan(dice[k]) else float(dice[k]),
                             "iou": None if np.isnan(iou[k]) else float(iou[k]),
                             "gt_voxels": int(truth[k]), "pred_voxels": int(pred[k]),
                             "annotation_status": "excluded_uncertain_source_empty" if k in excluded else "available",
                             "empty_case": "both" if denom[k] == 0 else "gt" if truth[k] == 0 else "pred" if pred[k] == 0 else "none"})
            if not np.isfinite(dice).any():
                raise ValueError(f"Subject has no evaluable tract annotations: {sid}")
            per_subject.append({"subject": sid, "dice": float(np.nanmean(dice)), "iou": float(np.nanmean(iou)),
                                "available_tracts": self.classes-len(excluded),
                                "scored_tracts": int(np.isfinite(dice).sum()), "excluded_tracts": list(excluded)})
        return {"dice": float(np.mean([s["dice"] for s in per_subject])),
                "iou": float(np.mean([s["iou"] for s in per_subject])),
                "dice_sd_between_subjects": float(np.std([s["dice"] for s in per_subject], ddof=1)) if len(per_subject)>1 else None,
                "subjects": per_subject, "tracts": rows,
                "annotation_exclusions": {sid: self.unavailable[sid] for sid in sorted(self.counts) if sid in self.unavailable},
                "coverage_by_tract": [{"tract_index": k,
                                       "available_subjects": sum(k not in self.unavailable.get(sid, []) for sid in self.counts)}
                                      for k in range(self.classes)],
                "aggregation": "voxel counts -> available subject/tract -> subject mean -> cohort mean; threshold 0.5; "
                               "fixed uncertain-annotation exclusions and both-empty pairs have no score"}


def hd95_mm(prediction, target, spacing):
    """3D symmetric pooled surface-distance percentile; no fabricated voxel spacing."""
    from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
    pred, gt = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError("HD95 requires aligned complete 3D volumes")
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Supply verified spacing in array-axis order (mm)")
    if not pred.any() or not gt.any():
        return {"hd95_mm": None, "status": "both_empty" if not pred.any() and not gt.any() else "one_empty_failure"}
    structure = generate_binary_structure(3, 1)
    a = pred ^ binary_erosion(pred, structure=structure, border_value=0)
    b = gt ^ binary_erosion(gt, structure=structure, border_value=0)
    distances = np.concatenate([distance_transform_edt(~a, sampling=spacing)[b], distance_transform_edt(~b, sampling=spacing)[a]])
    return {"hd95_mm": float(np.percentile(distances, 95)), "status": "ok"}

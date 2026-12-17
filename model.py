"""Full supplied two-level memory model, with explicit clean SAM2 initialization."""
from __future__ import annotations
import sys
from pathlib import Path
from common import ROOT, file_hash


def build_model(cfg):
    import torch
    sys.path.insert(0, str(ROOT / "vendor"))
    sys.path.insert(0, str(ROOT / "vendor" / "semseg" / "models" / "sam2"))
    from semseg.models.sam2.sam2.build_sam import build_sam2
    from experiments.ablation.models.ablation_pipeline import ConfigurableAblationModel
    from experiments.ablation.models.ablation_config import AblationExperimentConfig

    checkpoint = Path(cfg["paths"]["sam2_pretrained"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Official SAM2 pretrained checkpoint missing: {checkpoint}")
    # A task-trained TractMem checkpoint is explicitly disallowed here.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "model" not in saved:
        raise ValueError("Expected official SAM2 {'model': state_dict}; task checkpoints cannot initialize this revision")
    state = saved["model"]
    token_key = "sam_mask_decoder.mask_tokens.weight"
    if token_key not in state or tuple(state[token_key].shape) != (4, 256):
        raise ValueError("Not the expected unmodified SAM2 initialization (4 original mask tokens)")
    sam = build_sam2("sam2_hiera_t.yaml", ckpt_path=None, device="cpu", mode="train",
                     apply_postprocessing=False,
                     hydra_overrides_extra=["++model.image_size=160", f"++model.task_num_classes={cfg['classes']}"])
    target = sam.state_dict()
    excluded = ("sam_mask_decoder.mask_tokens.", "sam_mask_decoder.output_hypernetworks_mlps.", "sam_mask_decoder.iou_prediction_head.")
    loaded = {k: v for k, v in state.items() if k in target and v.shape == target[k].shape and not k.startswith(excluded)}
    missing_encoder = [k for k in target if k.startswith("image_encoder.") and k not in loaded]
    if missing_encoder:
        raise ValueError(f"Incomplete Hiera tiny pretrained encoder: {missing_encoder[:12]}")
    missing_nonhead = [k for k in target if k not in loaded and not k.startswith(excluded)]
    if missing_nonhead:
        raise ValueError(f"Unexplained pretrained incompatibilities: {missing_nonhead[:12]}")
    sam.load_state_dict(loaded, strict=False)
    config = AblationExperimentConfig(use_semantic_prototype=cfg["spm"],
                                     slice_window=cfg["slice_window"],
                                     level2_modal_order=tuple(cfg["modal_order"]))
    model = ConfigurableAblationModel(config, cfg["experiment"], "TMI revision: clean split",
                                     sam_model=sam, adapter_rank=cfg["adapter_rank"], num_tracts=cfg["classes"])
    for p in model.sam.sam_prompt_encoder.parameters():
        p.requires_grad = False
    info = {"pretrained_file": str(checkpoint), "pretrained_sha256": file_hash(checkpoint),
            "pretrained_keys_loaded": len(loaded), "random_task_keys": [k for k in target if k not in loaded],
            "source": "supplied configurable two-level memory model; frozen Hiera + MSDS + PeaksCNN + optional SPM",
            "parameter_total": sum(p.numel() for p in model.parameters()),
            "parameter_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "adapter_layers_zero_based": model.adapter_layers,
            "memory_num_maskmem": model.sam.num_maskmem,
            "max_conditioning_frames": model.sam.max_cond_frames_in_attn}
    return model, info


def make_optimizer(model, cfg):
    import torch
    groups = {}
    names = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        kind = "adapter" if name.startswith("ms_ds_adapters.") else "new_head" if name.startswith(("peaks_cnn.", "spm.")) else "sam"
        no_decay = parameter.ndim == 1 or name.endswith(".bias")
        key = (kind, no_decay)
        groups.setdefault(key, []).append(parameter)
        names.setdefault(kind, []).append(name)
    configured = [{"params": values, "lr": cfg["learning_rates"][kind],
                   "initial_lr": cfg["learning_rates"][kind],
                   "weight_decay": 0.0 if no_decay else cfg["weight_decay"],
                   "kind": kind} for (kind, no_decay), values in groups.items()]
    return torch.optim.AdamW(configured, betas=(0.9, 0.999), eps=1e-8), names


def segmentation_loss(logits, target, cfg, valid_channels=None):
    import torch
    import torch.nn.functional as F
    if logits.shape != target.shape:
        raise ValueError(f"Output/target shape mismatch: {logits.shape} vs {target.shape}; no silent resize")
    logits, target = logits.float(), target.float()
    if valid_channels is None:
        valid_channels = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
    if valid_channels.shape != logits.shape[:2] or valid_channels.dtype != torch.bool:
        raise ValueError("Annotation availability must be a boolean B x C tensor")
    if not valid_channels.any():
        raise ValueError("Batch has no supervised annotations")
    mask = valid_channels.to(device=logits.device, dtype=torch.float32)[..., None, None]
    # Excluded entries do not affect positive weighting, reduction, or Dice.
    positive = (target * mask).sum()
    valid_voxels = mask.sum() * target.shape[-2] * target.shape[-1]
    pos_weight = ((valid_voxels - positive) / positive.clamp_min(1)).clamp(1, 15).detach()
    bce = (F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight,
                                            reduction="none") * mask).sum() / valid_voxels
    probs = logits.sigmoid()
    axes = (0, 2, 3)
    per_class = (2 * (probs * target * mask).sum(axes) + 1e-6) / ((probs * mask).sum(axes) + (target * mask).sum(axes) + 1e-6)
    dice_loss = 1 - per_class[mask.sum(axes) > 0].mean()
    return bce + cfg["dice_weight"] * dice_loss

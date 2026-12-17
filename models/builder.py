"""Model builder: full TractMem network plus ablation variants.

Ablation variants are declared in models/ablations/*.py as VARIANTS dicts.
Each key maps to a field of AblationExperimentConfig, so a variant is a single
structural switch and nothing else.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))

from common import file_hash, read_json  # noqa: E402
from semseg.models.sam2.sam2.build_sam import build_sam2  # noqa: E402
from experiments.ablation.models.ablation_config import AblationExperimentConfig  # noqa: E402
from experiments.ablation.models.ablation_pipeline import ConfigurableAblationModel  # noqa: E402

ABLATION_DIR = Path(__file__).resolve().parent / "ablations"


def list_variants():
    return sorted(p.stem for p in ABLATION_DIR.glob("*.py") if not p.name.startswith("_"))


def load_variant(name):
    if not name or name == "full":
        return {}, "full"
    path = ABLATION_DIR / (name + ".py")
    if not path.exists():
        raise SystemExit("Unknown ablation '%s'. Available: %s" % (name, ", ".join(list_variants())))
    module = importlib.import_module("models.ablations." + name)
    return dict(module.VARIANTS), name


def build_model(cfg, variant="full"):
    """Instantiate TractMem (or one ablation) from a resolved config dict."""
    switches, _ = load_variant(variant)
    checkpoint = Path(cfg["paths"]["sam2_pretrained"])
    if not checkpoint.is_file():
        raise FileNotFoundError("SAM2 checkpoint missing: %s" % checkpoint)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    sam = build_sam2("sam2_hiera_t.yaml", ckpt_path=None, device="cpu", mode="train",
                     apply_postprocessing=False)
    target = sam.state_dict()
    excluded = ("sam_mask_decoder.mask_tokens.", "sam_mask_decoder.output_hypernetworks_mlps.",
                "sam_mask_decoder.iou_prediction_head.")
    loaded = {k: v for k, v in state.items()
              if k in target and v.shape == target[k].shape and not k.startswith(excluded)}
    missing = [k for k in target if k.startswith("image_encoder.") and k not in loaded]
    if missing:
        raise ValueError("Pretrained encoder incomplete: %s" % missing[:8])
    sam.load_state_dict(loaded, strict=False)

    config = AblationExperimentConfig(
        use_semantic_prototype=switches.get("semantic_prototype", True),
        use_level1_memory=switches.get("level1_memory", True),
        use_level2_memory=switches.get("level2_memory", True),
        active_modalities=tuple(switches.get("modalities", ("peaks", "t1", "colorfa", "b0"))),
        sam_peft_strategy=switches.get("peft", "ms_ds"),
        slice_window=cfg["slice_window"],
        level2_modal_order=tuple(cfg["modal_order"]),
    )
    model = ConfigurableAblationModel(config, cfg["experiment"], "TractMem revision",
                                      sam_model=sam, adapter_rank=cfg["adapter_rank"],
                                      num_tracts=cfg["classes"])
    for p in model.sam.sam_prompt_encoder.parameters():
        p.requires_grad = False
    info = {"variant": variant, "switches": switches,
            "pretrained_file": str(checkpoint), "pretrained_sha256": file_hash(checkpoint),
            "parameter_total": sum(p.numel() for p in model.parameters()),
            "parameter_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    return model, info


def make_optimizer(model, cfg):
    """AdamW with three parameter groups (SAM trunk, adapters, new heads)."""
    groups, names = {}, {}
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
    """BCE (positive-weighted) + Dice, with excluded channels masked out."""
    import torch.nn.functional as F
    if logits.shape != target.shape:
        raise ValueError("Output/target shape mismatch: %s vs %s" % (logits.shape, target.shape))
    logits, target = logits.float(), target.float()
    if valid_channels is None:
        valid_channels = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
    if not valid_channels.any():
        raise ValueError("Batch has no supervised annotations")
    mask = valid_channels.to(device=logits.device, dtype=torch.float32)[..., None, None]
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

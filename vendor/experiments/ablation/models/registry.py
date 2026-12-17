"""
HM-SAM ablation registry.

All paper ablation variants are registered here and built without touching semseg/.
Legacy ver_a-ver_g remain available for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .ablation_config import AblationExperimentConfig


@dataclass(frozen=True)
class AblationSpec:
    key: str
    group: str
    paper_ver: str
    name: str
    description: str
    config: AblationExperimentConfig
    reported_dice: float | None = None
    reported_hd95: float | None = None
    reported_miou: float | None = None

    # Legacy summary flags (for ver_a-ver_g display)
    peaks: bool = True
    t1_colorfa_b0: bool = True
    dual_encoder: bool = True
    adapter: bool = True
    level1_memory: bool = False
    level2_memory: bool = False
    semantic_prototype_memory: bool = False


def _cfg(**kwargs) -> AblationExperimentConfig:
    return AblationExperimentConfig(**kwargs)


FULL_MODALITIES: Tuple[str, ...] = ("peaks", "t1", "colorfa", "b0")
DEFAULT_ORDER: Tuple[str, ...] = ("peaks", "t1", "colorfa", "b0", "peaks")


# ------------------------------------------------------------------ Table A: no-memory ablation
_NO_MEM_SPECS = {
    "no_mem_a": AblationSpec(
        key="no_mem_a",
        group="no_mem",
        paper_ver="A",
        name="Peaks only",
        description="PeaksCNN + center slice; no hierarchical memory.",
        config=_cfg(
            active_modalities=("peaks",),
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="center",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=False,
        dual_encoder=True,
        adapter=True,
    ),
    "no_mem_b": AblationSpec(
        key="no_mem_b",
        group="no_mem",
        paper_ver="B",
        name="Peaks + T1",
        description="Progressive modality ablation: add T1 to peaks; feature averaging fusion.",
        config=_cfg(
            active_modalities=("peaks", "t1"),
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="center",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
    ),
    "no_mem_c": AblationSpec(
        key="no_mem_c",
        group="no_mem",
        paper_ver="C",
        name="Peaks + T1 + colorFA",
        description="Progressive modality ablation: add colorFA.",
        config=_cfg(
            active_modalities=("peaks", "t1", "colorfa"),
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="center",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
    ),
    "no_mem_d": AblationSpec(
        key="no_mem_d",
        group="no_mem",
        paper_ver="D",
        name="Full modalities, center slice",
        description="All four modalities with center-slice encoding and feature averaging fusion.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="center",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
    ),
    "no_mem_e": AblationSpec(
        key="no_mem_e",
        group="no_mem",
        paper_ver="E",
        name="Full modalities + neighbor-slice avg",
        description="Non-memory 2.5D baseline: average encoded neighbor-slice features without memory attention.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="neighbor_avg",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
    ),
    "no_mem_f": AblationSpec(
        key="no_mem_f",
        group="no_mem",
        paper_ver="F",
        name="Peaks into SAM2",
        description="Full modalities but route peaks through SAM2 via 9->3 projection instead of PeaksCNN.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=False,
            use_level1_memory=False,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="center",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
    ),
}


# ------------------------------------------------------------------ Table B: memory ablation
_MEM_SPECS = {
    "mem_a": AblationSpec(
        key="mem_a",
        group="mem",
        paper_ver="A",
        name="No memory",
        description="Full modalities + MS-DSAdapter; feature averaging fusion without L1/L2/SPM.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="center",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
    ),
    "mem_b": AblationSpec(
        key="mem_b",
        group="mem",
        paper_ver="B",
        name="L2 only",
        description="Cross-modal memory only; each modality uses center-slice encoding.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=True,
            use_semantic_prototype=False,
            level1_mode="center",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level2_memory=True,
    ),
    "mem_c": AblationSpec(
        key="mem_c",
        group="mem",
        paper_ver="C",
        name="L1 only",
        description="Intra-modal slice memory only; multimodal fusion via feature averaging.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=False,
            use_semantic_prototype=False,
            level1_mode="memory",
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level1_memory=True,
    ),
    "mem_d": AblationSpec(
        key="mem_d",
        group="mem",
        paper_ver="D",
        name="L1 + L2",
        description="Hierarchical memory without Semantic Prototype Memory.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=False,
            level1_mode="memory",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level1_memory=True,
        level2_memory=True,
    ),
    "mem_e": AblationSpec(
        key="mem_e",
        group="mem",
        paper_ver="E",
        name="Full HM-SAM",
        description="L1 + L2 + SPM; complete hierarchical memory model.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
}


# ------------------------------------------------------------------ Table C: adapter / PEFT ablation
_ADAPTER_BASE = dict(
    active_modalities=FULL_MODALITIES,
    use_peaks_cnn=True,
    use_level1_memory=False,
    use_level2_memory=True,
    use_semantic_prototype=False,
    level1_mode="center",
    level2_modal_order=DEFAULT_ORDER,
)

_ADAPTER_SPECS = {
    "adapter_frozen": AblationSpec(
        key="adapter_frozen",
        group="adapter",
        paper_ver="Frozen",
        name="Frozen SAM2",
        description="Frozen Hiera encoder; L2 memory only.",
        config=_cfg(**_ADAPTER_BASE, sam_peft_strategy="none"),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=False,
        level2_memory=True,
    ),
    "adapter_lora": AblationSpec(
        key="adapter_lora",
        group="adapter",
        paper_ver="LoRA",
        name="LoRA",
        description="Low-rank q/v updates on Hiera attention; L2 memory only.",
        config=_cfg(**_ADAPTER_BASE, sam_peft_strategy="lora"),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level2_memory=True,
    ),
    "adapter_vanilla": AblationSpec(
        key="adapter_vanilla",
        group="adapter",
        paper_ver="Vanilla",
        name="Vanilla Adapter",
        description="Bottleneck MLP block adapters; L2 memory only.",
        config=_cfg(**_ADAPTER_BASE, sam_peft_strategy="vanilla"),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level2_memory=True,
    ),
    "adapter_conv": AblationSpec(
        key="adapter_conv",
        group="adapter",
        paper_ver="Conv",
        name="Conv Adapter",
        description="Bottleneck adapter with depthwise 3x3 branch; L2 memory only.",
        config=_cfg(**_ADAPTER_BASE, sam_peft_strategy="conv"),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level2_memory=True,
    ),
    "adapter_msds": AblationSpec(
        key="adapter_msds",
        group="adapter",
        paper_ver="MS-DS",
        name="MS-DSAdapter",
        description="Proposed multi-scale depthwise-separable adapter; L2 memory only.",
        config=_cfg(**_ADAPTER_BASE, sam_peft_strategy="ms_ds"),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level2_memory=True,
    ),
}


# ------------------------------------------------------------------ Supplementary ablations
_SUPP_SPECS = {
    "peak_sam_full": AblationSpec(
        key="peak_sam_full",
        group="supp",
        paper_ver="PeaksSAM",
        name="Peaks into SAM2 (full memory)",
        description="Full HM-SAM but peaks are projected into SAM2 instead of PeaksCNN.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=False,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
    "order_default": AblationSpec(
        key="order_default",
        group="supp",
        paper_ver="Ord-1",
        name="Default modality order",
        description="peaks -> T1 -> colorFA -> b0 -> peaks",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
        ),
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
    "order_t1_first": AblationSpec(
        key="order_t1_first",
        group="supp",
        paper_ver="Ord-2",
        name="T1-first modality order",
        description="T1 -> colorFA -> b0 -> peaks",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=("t1", "colorfa", "b0", "peaks"),
            sam_peft_strategy="ms_ds",
        ),
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
    "order_peaks_cfa_t1_b0": AblationSpec(
        key="order_peaks_cfa_t1_b0",
        group="supp",
        paper_ver="Ord-3",
        name="Peaks-colorFA-T1 order",
        description="peaks -> colorFA -> T1 -> b0 -> peaks",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=("peaks", "colorfa", "t1", "b0", "peaks"),
            sam_peft_strategy="ms_ds",
        ),
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
    "order_b0_first": AblationSpec(
        key="order_b0_first",
        group="supp",
        paper_ver="Ord-4",
        name="b0-first modality order",
        description="b0 -> T1 -> colorFA -> peaks",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=("b0", "t1", "colorfa", "peaks"),
            sam_peft_strategy="ms_ds",
        ),
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
    "window_1": AblationSpec(
        key="window_1",
        group="supp",
        paper_ver="Win-1",
        name="Single-slice window",
        description="slice_window=1; L1 memory disabled; full L2+SPM.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=False,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="center",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
            slice_window=1,
        ),
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
    "window_3": AblationSpec(
        key="window_3",
        group="supp",
        paper_ver="Win-3",
        name="Three-slice window",
        description="slice_window=3 (±1 neighbors); default full HM-SAM setting.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
            slice_window=3,
        ),
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
    "window_5": AblationSpec(
        key="window_5",
        group="supp",
        paper_ver="Win-5",
        name="Five-slice window",
        description="slice_window=5 (±2 neighbors); full L1+L2+SPM.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
            level2_modal_order=DEFAULT_ORDER,
            sam_peft_strategy="ms_ds",
            slice_window=5,
        ),
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
    ),
}


# ------------------------------------------------------------------ Legacy paper Table 2 (ver_a-ver_g)
_LEGACY_SPECS = {
    "ver_a": AblationSpec(
        key="ver_a",
        group="legacy",
        paper_ver="A",
        name="Peaks only (legacy)",
        description="Legacy homogeneous SAM2 center-slice peaks baseline from old Table 2.",
        config=_cfg(active_modalities=("peaks",), use_peaks_cnn=False, level1_mode="center"),
        peaks=True,
        t1_colorfa_b0=False,
        dual_encoder=False,
        adapter=False,
        reported_dice=82.16,
        reported_hd95=8.96,
        reported_miou=70.18,
    ),
    "ver_b": AblationSpec(
        key="ver_b",
        group="legacy",
        paper_ver="B",
        name="Naive multimodal fusion (legacy)",
        description="Legacy 18-channel center-slice concat baseline.",
        config=_cfg(active_modalities=FULL_MODALITIES, use_peaks_cnn=False, level1_mode="center"),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=False,
        adapter=False,
        reported_dice=83.04,
        reported_hd95=8.48,
        reported_miou=71.42,
    ),
    "ver_c": AblationSpec(
        key="ver_c",
        group="legacy",
        paper_ver="C",
        name="Dual encoder (legacy)",
        description="Dual encoder without adapter or memory.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            sam_peft_strategy="none",
            level1_mode="center",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=False,
        reported_dice=83.72,
        reported_hd95=8.13,
        reported_miou=72.38,
    ),
    "ver_d": AblationSpec(
        key="ver_d",
        group="legacy",
        paper_ver="D",
        name="Dual encoder + adapter (legacy)",
        description="Dual encoder + MS-DSAdapter, no memory.",
        config=_cfg(active_modalities=FULL_MODALITIES, use_peaks_cnn=True, level1_mode="center"),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        reported_dice=84.46,
        reported_hd95=7.76,
        reported_miou=73.51,
    ),
    "ver_e": AblationSpec(
        key="ver_e",
        group="legacy",
        paper_ver="E",
        name="+ L1 memory (legacy)",
        description="Ver. D + intra-modal slice memory.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            level1_mode="memory",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level1_memory=True,
        reported_dice=85.21,
        reported_hd95=7.38,
        reported_miou=74.66,
    ),
    "ver_f": AblationSpec(
        key="ver_f",
        group="legacy",
        paper_ver="F",
        name="+ L2 memory (legacy)",
        description="Ver. E + cross-modal memory.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            level1_mode="memory",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level1_memory=True,
        level2_memory=True,
        reported_dice=85.94,
        reported_hd95=7.06,
        reported_miou=75.71,
    ),
    "ver_g": AblationSpec(
        key="ver_g",
        group="legacy",
        paper_ver="G",
        name="Full HM-SAM (legacy)",
        description="Full model with SPM; equivalent to mem_e.",
        config=_cfg(
            active_modalities=FULL_MODALITIES,
            use_peaks_cnn=True,
            use_level1_memory=True,
            use_level2_memory=True,
            use_semantic_prototype=True,
            level1_mode="memory",
        ),
        peaks=True,
        t1_colorfa_b0=True,
        dual_encoder=True,
        adapter=True,
        level1_memory=True,
        level2_memory=True,
        semantic_prototype_memory=True,
        reported_dice=86.41,
        reported_hd95=6.91,
        reported_miou=76.52,
    ),
}


ABLATION_SPECS: Dict[str, AblationSpec] = {
    **_LEGACY_SPECS,
    **_NO_MEM_SPECS,
    **_MEM_SPECS,
    **_ADAPTER_SPECS,
    **_SUPP_SPECS,
}

ABLATION_GROUPS: Dict[str, Tuple[str, ...]] = {
    "legacy": tuple(_LEGACY_SPECS),
    "no_mem": tuple(_NO_MEM_SPECS),
    "mem": tuple(_MEM_SPECS),
    "adapter": tuple(_ADAPTER_SPECS),
    "supp": tuple(_SUPP_SPECS),
}

ABLATION_VARIANTS: Dict[str, str] = {
    key: f"[{spec.group}] {spec.paper_ver}: {spec.name} — {spec.description}"
    for key, spec in ABLATION_SPECS.items()
}


def _legacy_variant_classes():
    from .paper_variants import (
        MemorySAMVerA,
        MemorySAMVerB,
        MemorySAMVerC,
        MemorySAMVerD,
        MemorySAMVerE,
        MemorySAMVerF,
        MemorySAMVerG,
    )

    return {
        "ver_a": MemorySAMVerA,
        "ver_b": MemorySAMVerB,
        "ver_c": MemorySAMVerC,
        "ver_d": MemorySAMVerD,
        "ver_e": MemorySAMVerE,
        "ver_f": MemorySAMVerF,
        "ver_g": MemorySAMVerG,
    }


def build_ablation_model(
    variant: str,
    adapter_rank: int = 32,
    sam2_ckpt: str | None = None,
    sam2_cfg: str | None = None,
    sam_model=None,
    num_tracts: int = 72,
):
    variant = variant.lower()
    if variant not in ABLATION_SPECS:
        known = ", ".join(sorted(ABLATION_SPECS))
        raise ValueError(f"Unknown variant '{variant}'. Choose from: {known}")

    if variant in _legacy_variant_classes():
        cls = _legacy_variant_classes()[variant]
        kwargs = {"adapter_rank": adapter_rank, "num_tracts": num_tracts}
        if sam_model is not None:
            kwargs["sam_model"] = sam_model
        if sam2_ckpt:
            kwargs["sam2_ckpt"] = sam2_ckpt
        if sam2_cfg:
            kwargs["sam2_cfg"] = sam2_cfg
        return cls(**kwargs)

    from .ablation_pipeline import ConfigurableAblationModel

    spec = ABLATION_SPECS[variant]
    return ConfigurableAblationModel(
        config=spec.config,
        variant_name=variant,
        paper_section=f"{spec.group}/{spec.paper_ver}: {spec.name}",
        sam_model=sam_model,
        adapter_rank=adapter_rank,
        num_tracts=num_tracts,
        sam2_ckpt=sam2_ckpt,
        sam2_cfg=sam2_cfg,
    )


def get_training_overrides(variant: str) -> dict:
    spec = ABLATION_SPECS[variant.lower()]
    return spec.config.training_overrides()

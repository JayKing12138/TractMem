"""Dataclass configs for HM-SAM ablation experiments (experiments/ only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class AblationExperimentConfig:
    """
    Full ablation switch set used by ConfigurableAblationModel.

    level1_mode:
      - center: only encode/decode the center slice of each modality window
      - neighbor_avg: encode all slices, average top-level features, decode once
      - memory: SAM2 intra-modal slice memory (requires use_level1_memory=True)
    """

    active_modalities: Tuple[str, ...] = ("peaks", "t1", "colorfa", "b0")
    use_peaks_cnn: bool = True
    use_level1_memory: bool = True
    use_level2_memory: bool = True
    use_semantic_prototype: bool = True
    level1_mode: str = "memory"
    level2_modal_order: Tuple[str, ...] = ("peaks", "t1", "colorfa", "b0", "peaks")
    sam_peft_strategy: str = "ms_ds"
    slice_window: int = 3

    def __post_init__(self) -> None:
        valid_modalities = {"peaks", "t1", "colorfa", "b0"}
        for modal in self.active_modalities:
            if modal not in valid_modalities:
                raise ValueError(f"Unknown modality '{modal}' in {self.active_modalities}")
        if self.level1_mode not in {"center", "neighbor_avg", "memory"}:
            raise ValueError(f"Invalid level1_mode: {self.level1_mode}")
        if self.sam_peft_strategy not in {"none", "ms_ds", "lora", "vanilla", "conv"}:
            raise ValueError(f"Invalid sam_peft_strategy: {self.sam_peft_strategy}")
        if self.slice_window < 1 or self.slice_window % 2 == 0:
            raise ValueError(f"slice_window must be a positive odd integer, got {self.slice_window}")
        if self.use_level1_memory and self.level1_mode != "memory":
            object.__setattr__(self, "level1_mode", "memory")
        if not self.use_level1_memory and self.level1_mode == "memory":
            object.__setattr__(self, "level1_mode", "center")

    @property
    def use_ms_ds_adapter(self) -> bool:
        return self.sam_peft_strategy == "ms_ds"

    def training_overrides(self) -> dict:
        """Optional dataset/training overrides consumed by train_ablation.py."""
        overrides: dict = {}
        if self.slice_window != 3:
            overrides["SLICE_WINDOW"] = self.slice_window
        return overrides


# Canonical modality processing order for forward loops.
MODALITY_ORDER: Tuple[str, ...] = ("peaks", "t1", "colorfa", "b0")

"""
消融 A5：w/o PeaksCNN (Shared SAM2 Encoder for Peaks)

论文表述：peaks 不再使用独立 PeaksCNN，而将 9 通道 direction 场经 1×1 卷积映射为 3 通道后，
与 T1/colorFA/b0 一样走 SAM2 Hiera + MS-DSAdapter。

改动点：
  - `use_peaks_cnn=False`
  - `peaks_to_rgb`: Conv2d(9, 3, 1×1)
  - `_prepare_peaks_frame_features` → `_prepare_sam_frame_features(peaks_to_rgb(x))`
"""

from __future__ import annotations

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone
from experiments.shared.memorysam_pipeline import MemorySAMAblationConfig, MemorySAMPipeline


class MemorySAMNoPeaksCNN(MemorySAMPipeline):
    variant_name = "no_peaks_cnn"
    paper_section = "Ablation: w/o PeaksCNN (peaks via SAM2)"

    def __init__(self, adapter_rank: int = 32, sam2_ckpt: str = DEFAULT_SAM2_CKPT, sam2_cfg: str = DEFAULT_SAM2_CFG):
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=True,
            use_peaks_cnn=False,  # ← 核心消融
            use_semantic_prototype=True,
            use_level1_memory=True,
            use_level2_memory=True,
        )
        super().__init__(build_sam2_backbone(sam2_ckpt, sam2_cfg), config=config, adapter_rank=adapter_rank)

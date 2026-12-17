"""
消融 A0 / 论文主方法：完整 MemorySAM (Ours-Full)

包含：
  - MS-DSAdapter（Hiera block 6-11）
  - PeaksCNN 异构编码
  - Level-1 模态内切片记忆
  - Level-2 跨模态记忆 [peaks→T1→colorFA→b0→peaks]
  - 语义原型记忆 SPM + Spatial Memory + Object Pointer
  - Prompt-free 72 通道 Mask Decoder
"""

from __future__ import annotations

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone
from experiments.shared.memorysam_pipeline import MemorySAMAblationConfig, MemorySAMPipeline


class MemorySAMFull(MemorySAMPipeline):
    """
    论文完整版 MemorySAM，与主干 `LoRA_Sam` 行为一致。
    """

    variant_name = "full"
    paper_section = "Method: Full MemorySAM"

    def __init__(
        self,
        adapter_rank: int = 32,
        sam2_ckpt: str = DEFAULT_SAM2_CKPT,
        sam2_cfg: str = DEFAULT_SAM2_CFG,
    ):
        sam2 = build_sam2_backbone(sam2_ckpt, sam2_cfg)
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=True,
            use_peaks_cnn=True,
            use_semantic_prototype=True,
            use_level1_memory=True,
            use_level2_memory=True,
            level2_modal_order=("peaks", "t1", "colorfa", "b0", "peaks"),
        )
        super().__init__(sam2, config=config, adapter_rank=adapter_rank)

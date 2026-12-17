"""
消融 A2：w/o Level-1 Intra-Modal Slice Memory (w/o L1)

论文表述：取消模态内相邻切片 [i-1, i, i+1] 的记忆交互，每个模态仅使用中心切片特征。

改动点：
  - `use_level1_memory=False`
  - 每个模态 `_run_memory_sequence` 仅含 1 帧（中心切片），无邻域切片写入/读取
  - Level-2 跨模态记忆仍保留
"""

from __future__ import annotations

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone
from experiments.shared.memorysam_pipeline import MemorySAMAblationConfig, MemorySAMPipeline


class MemorySAMNoLevel1(MemorySAMPipeline):
    variant_name = "no_level1"
    paper_section = "Ablation: w/o Level-1 Slice Memory"

    def __init__(self, adapter_rank: int = 32, sam2_ckpt: str = DEFAULT_SAM2_CKPT, sam2_cfg: str = DEFAULT_SAM2_CFG):
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=True,
            use_peaks_cnn=True,
            use_semantic_prototype=True,
            use_level1_memory=False,  # ← 核心消融
            use_level2_memory=True,
        )
        super().__init__(build_sam2_backbone(sam2_ckpt, sam2_cfg), config=config, adapter_rank=adapter_rank)

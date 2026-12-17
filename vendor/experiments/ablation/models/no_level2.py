"""
消融 A3：w/o Level-2 Cross-Modal Memory (w/o L2)

论文表述：取消跨模态记忆序列，四模态 Level-1 summary 在特征层平均融合后单次解码。

改动点：
  - `use_level2_memory=False`
  - 不再执行 [peaks→T1→colorFA→b0→peaks] 五帧记忆序列
  - `_fuse_modal_summaries_avg` 对四模态顶层 s2 特征取平均，再 `_run_memory_sequence` 单帧解码
"""

from __future__ import annotations

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone
from experiments.shared.memorysam_pipeline import MemorySAMAblationConfig, MemorySAMPipeline


class MemorySAMNoLevel2(MemorySAMPipeline):
    variant_name = "no_level2"
    paper_section = "Ablation: w/o Level-2 Cross-Modal Memory"

    def __init__(self, adapter_rank: int = 32, sam2_ckpt: str = DEFAULT_SAM2_CKPT, sam2_cfg: str = DEFAULT_SAM2_CFG):
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=True,
            use_peaks_cnn=True,
            use_semantic_prototype=True,
            use_level1_memory=True,
            use_level2_memory=False,  # ← 核心消融
        )
        super().__init__(build_sam2_backbone(sam2_ckpt, sam2_cfg), config=config, adapter_rank=adapter_rank)

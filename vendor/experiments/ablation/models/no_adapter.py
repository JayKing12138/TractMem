"""
消融 A4：w/o MS-DSAdapter (w/o Adapter)

论文表述：冻结 SAM2 Hiera 主干，不注入多尺度深度可分离 Adapter（block 6-11 无 PEFT）。

改动点：
  - `use_ms_ds_adapter=False`，不调用 `register_ms_ds_adapters`
  - T1/colorFA/b0 仅使用预训练 Hiera 特征，无域适配
  - 其余两级 Memory + SPM 保持不变
"""

from __future__ import annotations

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone
from experiments.shared.memorysam_pipeline import MemorySAMAblationConfig, MemorySAMPipeline


class MemorySAMNoAdapter(MemorySAMPipeline):
    variant_name = "no_adapter"
    paper_section = "Ablation: w/o MS-DSAdapter"

    def __init__(self, adapter_rank: int = 32, sam2_ckpt: str = DEFAULT_SAM2_CKPT, sam2_cfg: str = DEFAULT_SAM2_CFG):
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=False,  # ← 核心消融
            use_peaks_cnn=True,
            use_semantic_prototype=True,
            use_level1_memory=True,
            use_level2_memory=True,
        )
        super().__init__(build_sam2_backbone(sam2_ckpt, sam2_cfg), config=config, adapter_rank=adapter_rank)

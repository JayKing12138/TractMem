"""
消融 A1：w/o Semantic Prototype Memory (w/o SPM)

论文表述：移除语义原型记忆，仅保留 SAM2 原生 Spatial Mask Memory 与 Object Pointer。

改动点：
  - `_store_frame_memory` 中不写入 `class_proto_tokens` / `class_proto_pos`
  - Memory Attention 无法读取 72 类 non-spatial 原型 token
"""

from __future__ import annotations

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone
from experiments.shared.memorysam_pipeline import MemorySAMAblationConfig, MemorySAMPipeline


class MemorySAMNoSPM(MemorySAMPipeline):
    variant_name = "no_spm"
    paper_section = "Ablation: w/o Semantic Prototype Memory"

    def __init__(self, adapter_rank: int = 32, sam2_ckpt: str = DEFAULT_SAM2_CKPT, sam2_cfg: str = DEFAULT_SAM2_CFG):
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=True,
            use_peaks_cnn=True,
            use_semantic_prototype=False,  # ← 核心消融
            use_level1_memory=True,
            use_level2_memory=True,
        )
        super().__init__(build_sam2_backbone(sam2_ckpt, sam2_cfg), config=config, adapter_rank=adapter_rank)

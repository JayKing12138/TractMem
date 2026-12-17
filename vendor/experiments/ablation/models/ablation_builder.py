"""Build SAM2 + task heads for ablation variants without touching semseg/."""

from __future__ import annotations

import torch.nn as nn

from experiments.shared.builder import build_sam2_backbone, configure_sam_for_multilabel_masks
from experiments.shared.sam_peft import register_sam_peft
from semseg.models.sam2.sam2.sam_lora_image_encoder_seg import PeaksCNN


def init_ablation_modules(
    sam_model,
    *,
    num_tracts: int = 72,
    adapter_rank: int = 32,
    sam_peft_strategy: str = "ms_ds",
) -> dict:
    """
    Initialize shared ablation modules with a selectable SAM2 PEFT strategy.

    Returns the same key layout as experiments.shared.builder.init_memorysam_modules
    for compatibility with AblationMemoryPipeline.
    """
    configure_sam_for_multilabel_masks(sam_model, num_tracts)

    peft_modules, adapter_layers, strategy = register_sam_peft(
        sam_model,
        sam_peft_strategy,
        rank=adapter_rank,
    )

    peaks_cnn = PeaksCNN(in_channels=9, out_channels=256)
    transformer_dim = sam_model.sam_mask_decoder.transformer_dim

    class_proto_proj = nn.Sequential(
        nn.LayerNorm(transformer_dim),
        nn.Linear(transformer_dim, sam_model.mem_dim),
    )
    class_proto_class_pos = nn.Embedding(num_tracts, sam_model.mem_dim)
    class_proto_frame_pos = nn.Embedding(5, sam_model.mem_dim)
    nn.init.trunc_normal_(class_proto_class_pos.weight, std=0.02)
    nn.init.trunc_normal_(class_proto_frame_pos.weight, std=0.02)

    return {
        "sam": sam_model,
        "peaks_cnn": peaks_cnn,
        "ms_ds_adapters": peft_modules,
        "adapter_layers": list(adapter_layers),
        "class_proto_proj": class_proto_proj,
        "class_proto_class_pos": class_proto_class_pos,
        "class_proto_frame_pos": class_proto_frame_pos,
        "num_tracts": num_tracts,
        "sam_peft_strategy": strategy,
    }


def build_ablation_backbone(
    sam2_ckpt: str,
    sam2_cfg: str,
):
    return build_sam2_backbone(sam2_ckpt, sam2_cfg)

"""
SAM2 + MemorySAM 公共构建函数（消融/对比实验共用，不修改主干 semseg）。
"""

from __future__ import annotations

import torch.nn as nn

from semseg.models.sam2.sam2.build_sam import build_sam2
from semseg.models.sam2.sam2.ms_ds_adapter import default_adapter_layers, register_ms_ds_adapters
from semseg.models.sam2.sam2.sam_lora_image_encoder_seg import PeaksCNN

SAM_IMAGE_SIZE = 160
DEFAULT_SAM2_CKPT = "/data/userdisk1/crq/MemorySAM/checkpoints/sam2_hiera_tiny.pt"
DEFAULT_SAM2_CFG = "sam2_hiera_t.yaml"
NUM_TRACTS = 72


def configure_sam_for_multilabel_masks(sam_model, num_tracts: int = NUM_TRACTS) -> None:
    """Make SAM2 track_step emit dense class-mask tokens without object gating."""
    sam_model.multimask_output_in_sam = True
    sam_model.multimask_output_for_tracking = True
    sam_model.multimask_min_pt_num = 0
    sam_model.multimask_max_pt_num = max(int(num_tracts), 1)

    # HM-SAM trains dense multi-label masks, not interactive object presence.
    # A hard object-presence gate can replace all logits with a constant and
    # cut gradients to the mask decoder when no point prompts are provided.
    sam_model.pred_obj_scores = False
    if hasattr(sam_model, "sam_mask_decoder"):
        sam_model.sam_mask_decoder.pred_obj_scores = False


def build_sam2_backbone(
    sam2_ckpt: str = DEFAULT_SAM2_CKPT,
    sam2_cfg: str = DEFAULT_SAM2_CFG,
):
    return build_sam2(
        sam2_cfg,
        sam2_ckpt,
        hydra_overrides_extra=[f"++model.image_size={SAM_IMAGE_SIZE}"],
    )


def init_memorysam_modules(
    sam_model,
    *,
    num_tracts: int = NUM_TRACTS,
    adapter_rank: int = 32,
    use_adapter: bool = True,
    adapter_layers=None,
) -> dict:
    """
    初始化 MemorySAM 共有子模块，返回 dict 供各变体组装。

    Returns:
        dict with keys: sam, peaks_cnn, ms_ds_adapters, adapter_layers,
        class_proto_proj, class_proto_class_pos, class_proto_frame_pos, num_tracts
    """
    configure_sam_for_multilabel_masks(sam_model, num_tracts)

    trunk = sam_model.image_encoder.trunk
    num_blocks = len(trunk.blocks)
    layers = adapter_layers if adapter_layers is not None else default_adapter_layers(num_blocks)

    for param in sam_model.image_encoder.parameters():
        param.requires_grad = False

    ms_ds_adapters = nn.ModuleList()
    if use_adapter:
        register_ms_ds_adapters(trunk, ms_ds_adapters, list(layers), rank=adapter_rank)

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
        "ms_ds_adapters": ms_ds_adapters,
        "adapter_layers": list(layers),
        "class_proto_proj": class_proto_proj,
        "class_proto_class_pos": class_proto_class_pos,
        "class_proto_frame_pos": class_proto_frame_pos,
        "num_tracts": num_tracts,
    }

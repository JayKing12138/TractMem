import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parameter import Parameter
from safetensors import safe_open
from safetensors.torch import save_file

from icecream import ic
from .modeling.sam2_base import SAM2Base
from .ms_ds_adapter import default_adapter_layers, register_ms_ds_adapters
import torch.nn.init as init
import random
class MLP_my(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        activation: nn.Module = nn.ReLU,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output
        self.act = activation()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x
    
class _LoRA_qkv(nn.Module):
    """In Sam it is implemented as
    self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    """

    def __init__(
            self,
            qkv: nn.Module,
            linear_a_q: nn.Module,
            linear_b_q: nn.Module,
            linear_a_v: nn.Module,
            linear_b_v: nn.Module,
    ):
        super().__init__()
        self.qkv = qkv
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.dim = qkv.in_features
        self.w_identity = torch.eye(qkv.in_features)

    def forward(self, x):
        qkv = self.qkv(x)  # B,N,N,3*org_C
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))
        qkv[:, :, :, : self.dim] += new_q
        qkv[:, :, :, -self.dim:] += new_v
        return qkv
        
def random_element_swap(tensor_list):
    if len(tensor_list) != 2:
        raise ValueError("列表必须包含两个张量")

    tensor1, tensor2 = tensor_list

    if tensor1.size() != tensor2.size():
        raise ValueError("两个张量的大小必须相同")

        # 生成与张量大小相同的随机布尔掩码
    swap_mask = torch.rand(tensor1.size()) > 0.5
        # 使用掩码进行元素交换
    temp = tensor1.clone()
    tensor1[swap_mask] = tensor2[swap_mask]
    tensor2[swap_mask] = temp[swap_mask]

    return [tensor1, tensor2]

class PeaksCNN(nn.Module):
    """
    CNN模块处理peaks的9通道输入，并生成与SAM2兼容的三层多尺度特征:
    - stride 4  -> 供 SAM2 高分辨率分支使用，160输入时为40x40
    - stride 8  -> 供 SAM2 高分辨率分支使用，160输入时为20x20
    - stride 16 -> 作为 SAM2 当前帧主特征，160输入时为10x10
    """
    def __init__(self, in_channels=9, out_channels=256, mid_channels=512, deep_channels=1024):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(out_channels, mid_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.down4 = nn.Sequential(
            nn.Conv2d(mid_channels, deep_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(deep_channels),
            nn.ReLU(inplace=True),
        )
        self.proj_s0 = nn.Identity()
        self.proj_s1 = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.proj_s2 = nn.Sequential(
            nn.Conv2d(deep_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
    def forward(self, x):
        x = self.stem(x)
        x = self.down1(x)
        feat_s0_raw = self.down2(x)  # [B, 256, H/4, W/4]
        feat_s1_raw = self.down3(feat_s0_raw)  # [B, 512, H/8, W/8]
        feat_s2_raw = self.down4(feat_s1_raw)  # [B, 1024, H/16, W/16]
        feat_s0 = self.proj_s0(feat_s0_raw)  # [B, 256, H/4, W/4]
        feat_s1 = self.proj_s1(feat_s1_raw)  # [B, 256, H/8, W/8]
        feat_s2 = self.proj_s2(feat_s2_raw)  # [B, 256, H/16, W/16]
        return feat_s0, feat_s1, feat_s2

class LoRA_Sam(nn.Module):
    """SAM2 tract segmentation with MS-DSAdapter on the frozen Hiera image encoder."""

    def __init__(
        self,
        sam_model: SAM2Base,
        r: int = 16,
        num_tracts: int = 72,
        adapter_layers=None,
        lora_layer=None,
    ):
        super(LoRA_Sam, self).__init__()

        assert r > 0
        trunk = sam_model.image_encoder.trunk
        num_blocks = len(trunk.blocks)
        if adapter_layers is not None:
            self.adapter_layers = list(adapter_layers)
        elif lora_layer is not None:
            self.adapter_layers = list(lora_layer)
        else:
            self.adapter_layers = default_adapter_layers(num_blocks)

        for param in sam_model.image_encoder.parameters():
            param.requires_grad = False

        self.ms_ds_adapters = nn.ModuleList()
        register_ms_ds_adapters(trunk, self.ms_ds_adapters, self.adapter_layers, rank=r)
        self.sam = sam_model

        # Peaks branch: produce SAM2-compatible multi-scale features and use them
        # as the first frame in the memory pipeline.
        self.peaks_cnn = PeaksCNN(in_channels=9, out_channels=256)

        transformer_dim = self.sam.sam_mask_decoder.transformer_dim

        # 关键修改：添加输出卷积层，将1通道扩展到72通道
        # self.output_conv = nn.Conv2d(
        #     in_channels=25,  # SAM默认输出1个通道
        #     out_channels=num_tracts,  # 72个纤维束
        #     kernel_size=1,
        #     stride=1,
        #     padding=0
        # )
        # # 初始化输出卷积层
        # nn.init.normal_(self.output_conv.weight, std=0.01)
        # nn.init.constant_(self.output_conv.bias, 0)

        self.num_tracts = num_tracts
        self.class_proto_proj = nn.Sequential(
            nn.LayerNorm(transformer_dim),
            nn.Linear(transformer_dim, self.sam.mem_dim),
        )
        self.class_proto_class_pos = nn.Embedding(num_tracts, self.sam.mem_dim)
        self.class_proto_frame_pos = nn.Embedding(5, self.sam.mem_dim)
        nn.init.trunc_normal_(self.class_proto_class_pos.weight, std=0.02)
        nn.init.trunc_normal_(self.class_proto_frame_pos.weight, std=0.02)
        # if hasattr(self.sam_mask_decoder, 'output_hypernetworks_mlps'):
            
        #     print("1111111111111111111111111111111111111111111111111111111111")
        # else:
        #     print("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

    def save_adapter_parameters(self, filename: str) -> None:
        assert filename.endswith(".pt") or filename.endswith(".pth")
        adapter_tensors = {
            f"ms_ds_adapter_{i:03d}": adapter.state_dict()
            for i, adapter in enumerate(self.ms_ds_adapters)
        }
        torch.save(adapter_tensors, filename)

    def load_adapter_parameters(self, filename: str) -> None:
        assert filename.endswith(".pt") or filename.endswith(".pth")
        state_dict = torch.load(filename, map_location="cpu")
        for i, adapter in enumerate(self.ms_ds_adapters):
            key = f"ms_ds_adapter_{i:03d}"
            if key in state_dict:
                adapter.load_state_dict(state_dict[key])

    def reset_parameters(self) -> None:
        for adapter in self.ms_ds_adapters:
            adapter.reset_parameters()

    def _build_class_proto_tokens(self, pix_feat, high_res_multimasks, frame_idx):
        b, c, h, w = pix_feat.shape
        class_probs = torch.sigmoid(high_res_multimasks.float()).to(pix_feat.dtype)
        class_probs = F.interpolate(
            class_probs,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        if class_probs.shape[1] != self.num_tracts:
            raise ValueError(
                f"Expected {self.num_tracts} semantic mask channels, "
                f"got {class_probs.shape[1]}."
            )

        feat_flat = pix_feat.flatten(2)
        prob_flat = class_probs.flatten(2)
        denom = prob_flat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        proto_tokens = torch.einsum("bkn,bcn->bkc", prob_flat, feat_flat) / denom
        proto_tokens = self.class_proto_proj(proto_tokens)

        class_ids = torch.arange(self.num_tracts, device=pix_feat.device)
        class_pos = self.class_proto_class_pos(class_ids).unsqueeze(0).expand(b, -1, -1)
        frame_id = min(frame_idx, self.class_proto_frame_pos.num_embeddings - 1)
        frame_pos = self.class_proto_frame_pos.weight[frame_id].view(1, 1, -1)
        proto_pos = (class_pos + frame_pos).to(proto_tokens.dtype)
        return proto_tokens, proto_pos

    @staticmethod
    def _ensure_modal_window(tensor: Tensor, modal: str, channels: int) -> Tensor:
        if tensor.ndim == 4:
            tensor = tensor.unsqueeze(1)
        if tensor.ndim != 5:
            raise ValueError(
                f"Expected {modal} as [B, T, C, H, W] or [B, C, H, W], got {tensor.shape}."
            )
        if tensor.shape[2] != channels:
            raise ValueError(
                f"Expected {modal} channel count {channels}, got {tensor.shape[2]} in {tensor.shape}."
            )
        if tensor.shape[1] < 1 or tensor.shape[1] % 2 == 0:
            raise ValueError(
                f"Expected {modal} slice window T to be a positive odd number, got {tensor.shape[1]}."
            )
        return tensor

    def _prepare_peaks_frame_features(self, peaks_input: Tensor):
        peaks_feat_s0, peaks_feat_s1, peaks_feat_s2 = self.peaks_cnn(peaks_input)
        peaks_pos_s0 = self.sam.image_encoder.neck.position_encoding(peaks_feat_s0).to(peaks_feat_s0.dtype)
        peaks_pos_s1 = self.sam.image_encoder.neck.position_encoding(peaks_feat_s1).to(peaks_feat_s1.dtype)
        peaks_pos_s2 = self.sam.image_encoder.neck.position_encoding(peaks_feat_s2).to(peaks_feat_s2.dtype)
        peaks_feature_maps = [
            self.sam.sam_mask_decoder.conv_s0(peaks_feat_s0),
            self.sam.sam_mask_decoder.conv_s1(peaks_feat_s1),
            peaks_feat_s2,
        ]
        peaks_frame_feats = [x.flatten(2).permute(2, 0, 1) for x in peaks_feature_maps]
        peaks_frame_pos = [
            x.flatten(2).permute(2, 0, 1)
            for x in [peaks_pos_s0, peaks_pos_s1, peaks_pos_s2]
        ]
        peaks_feat_sizes = [
            (x.shape[-2], x.shape[-1])
            for x in [peaks_pos_s0, peaks_pos_s1, peaks_pos_s2]
        ]
        return {
            "vision_feats": peaks_frame_feats,
            "vision_pos_embeds": peaks_frame_pos,
            "feat_sizes": peaks_feat_sizes,
        }

    def _prepare_sam_frame_features(self, image_input: Tensor):
        image_embedding = self.sam.forward_image(image_input)
        _, vision_feats, vision_pos_embeds, feat_sizes = self.sam._prepare_backbone_features(image_embedding)
        return {
            "vision_feats": vision_feats,
            "vision_pos_embeds": vision_pos_embeds,
            "feat_sizes": feat_sizes,
        }

    @staticmethod
    def _split_window_frame_features(frame_features, batch_size: int, window_size: int):
        split_frames = []
        for slice_idx in range(window_size):
            start = slice_idx * batch_size
            end = start + batch_size
            split_frames.append({
                "vision_feats": [
                    feat[:, start:end]
                    for feat in frame_features["vision_feats"]
                ],
                "vision_pos_embeds": [
                    pos[:, start:end]
                    for pos in frame_features["vision_pos_embeds"]
                ],
                "feat_sizes": frame_features["feat_sizes"],
            })
        return split_frames

    def _prepare_sam_window_features(self, modal_window: Tensor):
        batch_size, window_size, channels, height, width = modal_window.shape
        flat_input = modal_window.transpose(0, 1).reshape(
            batch_size * window_size,
            channels,
            height,
            width,
        )
        frame_features = self._prepare_sam_frame_features(flat_input)
        return self._split_window_frame_features(frame_features, batch_size, window_size)

    def _prepare_peaks_window_features(self, peaks_window: Tensor):
        batch_size, window_size, channels, height, width = peaks_window.shape
        flat_input = peaks_window.transpose(0, 1).reshape(
            batch_size * window_size,
            channels,
            height,
            width,
        )
        frame_features = self._prepare_peaks_frame_features(flat_input)
        return self._split_window_frame_features(frame_features, batch_size, window_size)

    def _store_frame_memory(
        self,
        current_out,
        vision_feats,
        feat_sizes,
        high_res_multimasks,
        object_score_logits,
        pix_feat,
        frame_idx,
    ):
        memory_mask_logits = self._compress_multilabel_logits_for_memory(high_res_multimasks)
        maskmem_features, maskmem_pos_enc = self.sam._encode_new_memory(
            current_vision_feats=vision_feats,
            feat_sizes=feat_sizes,
            pred_masks_high_res=memory_mask_logits,
            object_score_logits=object_score_logits,
            is_mask_from_pts=False,
        )
        class_proto_tokens, class_proto_pos = self._build_class_proto_tokens(
            pix_feat,
            high_res_multimasks,
            frame_idx,
        )
        current_out["maskmem_features"] = maskmem_features
        current_out["maskmem_pos_enc"] = maskmem_pos_enc
        current_out["class_proto_tokens"] = class_proto_tokens
        current_out["class_proto_pos"] = class_proto_pos

    @staticmethod
    def _compress_multilabel_logits_for_memory(high_res_multimasks: Tensor) -> Tensor:
        if high_res_multimasks.shape[1] == 1:
            return high_res_multimasks
        return high_res_multimasks.amax(dim=1, keepdim=True)

    def _run_memory_sequence(
        self,
        prepared_frames,
        write_last_memory=False,
        collect_frame_logits=False,
    ):
        output_dict = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        final_logits = None
        final_pix_feat = None
        frame_logits = []
        num_frames = len(prepared_frames)

        for frame_idx, frame in enumerate(prepared_frames):
            current_out, sam_outputs, _, pix_feat = self.sam._track_step(
                frame_idx,
                frame_idx == 0,
                frame["vision_feats"],
                frame["vision_pos_embeds"],
                frame["feat_sizes"],
                point_inputs=None,
                mask_inputs=None,
                output_dict=output_dict,
                num_frames=num_frames,
                track_in_reverse=False,
                prev_sam_mask_logits=None,
            )

            (
                _low_res_multimasks,
                high_res_multimasks,
                _ious,
                low_res_masks,
                high_res_masks,
                obj_ptr,
                object_score_logits,
            ) = sam_outputs

            current_out["obj_ptr"] = obj_ptr
            if collect_frame_logits:
                current_out["pred_masks"] = low_res_masks
                current_out["pred_masks_high_res"] = high_res_masks
                current_out["high_res_multimasks"] = high_res_multimasks

            should_write_memory = write_last_memory or frame_idx < num_frames - 1
            if should_write_memory:
                self._store_frame_memory(
                    current_out,
                    frame["vision_feats"],
                    frame["feat_sizes"],
                    high_res_multimasks,
                    object_score_logits,
                    pix_feat,
                    frame_idx,
                )

            output_dict["cond_frame_outputs"][frame_idx] = current_out
            if collect_frame_logits:
                frame_logits.append(high_res_multimasks)
            final_logits = high_res_multimasks
            final_pix_feat = pix_feat

        if final_logits is None or final_pix_feat is None:
            raise ValueError("No SAM2 outputs generated in memory sequence.")
        return final_logits, final_pix_feat, frame_logits

    @staticmethod
    def _replace_top_level_feature(frame, pix_feat: Tensor):
        summary_frame = {
            "vision_feats": list(frame["vision_feats"]),
            "vision_pos_embeds": frame["vision_pos_embeds"],
            "feat_sizes": frame["feat_sizes"],
        }
        summary_frame["vision_feats"][-1] = pix_feat.flatten(2).permute(2, 0, 1)
        return summary_frame

    def _encode_prepared_modal_window(self, prepared_frames, collect_aux=False):
        # Treat neighboring slices inside one modality as a short SAM2 sequence.
        # The center slice is queried last, so it can read memories written from
        # its adjacent slices while still producing logits aligned to mask_i.
        center_idx = len(prepared_frames) // 2
        center_frame = prepared_frames[center_idx]
        ordered_frames = [
            *prepared_frames[:center_idx],
            *prepared_frames[center_idx + 1:],
            center_frame,
        ]

        modal_logits, modal_pix_feat, frame_logits = self._run_memory_sequence(
            ordered_frames,
            write_last_memory=False,
            collect_frame_logits=collect_aux,
        )
        summary_frame = self._replace_top_level_feature(center_frame, modal_pix_feat)
        return summary_frame, modal_logits, frame_logits


    def forward(self, batched_input, multimask_output, return_aux=False):
        # Two-level memory design:
        # 1) each modality first summarizes its adjacent slice window;
        # 2) the four modality summaries then interact through cross-modal memory.
        if not isinstance(batched_input, (list, tuple)) or len(batched_input) < 4:
            raise ValueError(
                "Expected 4 modalities [T1, colorFA, b0, peaks], got invalid input."
            )

        t1_window = self._ensure_modal_window(batched_input[0], "T1", 3)
        colorfa_window = self._ensure_modal_window(batched_input[1], "colorFA", 3)
        b0_window = self._ensure_modal_window(batched_input[2], "b0", 3)
        peaks_window = self._ensure_modal_window(batched_input[3], "peaks", 9)

        window_lengths = {
            t1_window.shape[1],
            colorfa_window.shape[1],
            b0_window.shape[1],
            peaks_window.shape[1],
        }
        if len(window_lengths) != 1:
            raise ValueError(
                "All modality windows must have the same slice count, got "
                f"T1={t1_window.shape[1]} colorFA={colorfa_window.shape[1]} "
                f"b0={b0_window.shape[1]} peaks={peaks_window.shape[1]}."
            )

        t1_frames = self._prepare_sam_window_features(t1_window)
        colorfa_frames = self._prepare_sam_window_features(colorfa_window)
        b0_frames = self._prepare_sam_window_features(b0_window)
        peaks_frames = self._prepare_peaks_window_features(peaks_window)

        peaks_summary, _, peaks_slice_logits = self._encode_prepared_modal_window(
            peaks_frames,
            collect_aux=return_aux,
        )
        t1_summary, _, t1_slice_logits = self._encode_prepared_modal_window(
            t1_frames,
            collect_aux=return_aux,
        )
        colorfa_summary, _, colorfa_slice_logits = self._encode_prepared_modal_window(
            colorfa_frames,
            collect_aux=return_aux,
        )
        b0_summary, _, b0_slice_logits = self._encode_prepared_modal_window(
            b0_frames,
            collect_aux=return_aux,
        )

        modality_frames = [
            peaks_summary,
            t1_summary,
            colorfa_summary,
            b0_summary,
            peaks_summary,
        ]
        final_logits, _, modality_frame_logits = self._run_memory_sequence(
            modality_frames,
            write_last_memory=False,
            collect_frame_logits=return_aux,
        )

        if return_aux:
            frame_logits = [
                *peaks_slice_logits,
                *t1_slice_logits,
                *colorfa_slice_logits,
                *b0_slice_logits,
                *modality_frame_logits,
            ]
            return final_logits, frame_logits
        return final_logits

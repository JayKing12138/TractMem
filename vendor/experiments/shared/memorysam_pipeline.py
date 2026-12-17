"""
MemorySAM 完整前向流水线（与论文一致），供消融实验继承/组合。

论文完整版流程：
  Level-1（×4 模态）: [i-1, i+1, i] 切片记忆 → 中心切片 summary
  Level-2: [peaks, T1, colorFA, b0, peaks] 跨模态记忆 → 最终 72 类 logits
  每帧写入: Spatial Mask Memory + Object Pointer + SPM
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .builder import init_memorysam_modules
from .semantic_prototype import SemanticPrototypeMemory


@dataclass
class MemorySAMAblationConfig:
    """消融开关；完整版全部为 True。"""

    use_ms_ds_adapter: bool = True
    use_peaks_cnn: bool = True
    use_semantic_prototype: bool = True
    use_level1_memory: bool = True
    use_level2_memory: bool = True
    level2_modal_order: Tuple[str, ...] = ("peaks", "t1", "colorfa", "b0", "peaks")


class MemorySAMPipeline(nn.Module):
    """
    可配置的 MemorySAM 完整实现。
    子类或 build 函数通过 MemorySAMAblationConfig 切换消融项。
    """

    variant_name: str = "full"
    paper_section: str = "完整 MemorySAM"

    def __init__(
        self,
        sam_model,
        config: Optional[MemorySAMAblationConfig] = None,
        adapter_rank: int = 32,
        num_tracts: int = 72,
    ):
        super().__init__()
        self.cfg = config or MemorySAMAblationConfig()
        mods = init_memorysam_modules(
            sam_model,
            num_tracts=num_tracts,
            adapter_rank=adapter_rank,
            use_adapter=self.cfg.use_ms_ds_adapter,
        )
        self.sam = mods["sam"]
        self.peaks_cnn = mods["peaks_cnn"]
        self.ms_ds_adapters = mods["ms_ds_adapters"]
        self.adapter_layers = mods["adapter_layers"]
        self.num_tracts = mods["num_tracts"]

        if self.cfg.use_semantic_prototype:
            td = self.sam.sam_mask_decoder.transformer_dim
            self.spm = SemanticPrototypeMemory(num_tracts, td, self.sam.mem_dim)
        else:
            self.spm = None

        # peaks 走 SAM2 时：9ch -> 3ch 投影
        if not self.cfg.use_peaks_cnn:
            self.peaks_to_rgb = nn.Conv2d(9, 3, kernel_size=1, bias=False)
            nn.init.kaiming_normal_(self.peaks_to_rgb.weight, mode="fan_out", nonlinearity="relu")

    # ------------------------------------------------------------------ IO
    @staticmethod
    def _ensure_modal_window(tensor: Tensor, modal: str, channels: int) -> Tensor:
        if tensor.ndim == 4:
            tensor = tensor.unsqueeze(1)
        if tensor.ndim != 5:
            raise ValueError(f"Expected {modal} as [B,T,C,H,W], got {tensor.shape}")
        if tensor.shape[2] != channels:
            raise ValueError(f"{modal} channels {tensor.shape[2]} != {channels}")
        if tensor.shape[1] < 1 or tensor.shape[1] % 2 == 0:
            raise ValueError(f"{modal} window T must be odd, got {tensor.shape[1]}")
        return tensor

    # ------------------------------------------------------------------ 编码
    def _prepare_peaks_frame_features(self, peaks_input: Tensor) -> dict:
        if self.cfg.use_peaks_cnn:
            s0, s1, s2 = self.peaks_cnn(peaks_input)
            pos_s0 = self.sam.image_encoder.neck.position_encoding(s0).to(s0.dtype)
            pos_s1 = self.sam.image_encoder.neck.position_encoding(s1).to(s1.dtype)
            pos_s2 = self.sam.image_encoder.neck.position_encoding(s2).to(s2.dtype)
            maps = [
                self.sam.sam_mask_decoder.conv_s0(s0),
                self.sam.sam_mask_decoder.conv_s1(s1),
                s2,
            ]
            return {
                "vision_feats": [m.flatten(2).permute(2, 0, 1) for m in maps],
                "vision_pos_embeds": [p.flatten(2).permute(2, 0, 1) for p in [pos_s0, pos_s1, pos_s2]],
                "feat_sizes": [
                    (pos_s0.shape[-2], pos_s0.shape[-1]),
                    (pos_s1.shape[-2], pos_s1.shape[-1]),
                    (pos_s2.shape[-2], pos_s2.shape[-1]),
                ],
            }
        # 消融：peaks 经 1x1 卷积映射为 3 通道后走 SAM2 Hiera（与 T1 同路径）
        rgb = self.peaks_to_rgb(peaks_input)
        return self._prepare_sam_frame_features(rgb)

    def _prepare_sam_frame_features(self, image_input: Tensor) -> dict:
        image_embedding = self.sam.forward_image(image_input)
        _, vision_feats, vision_pos_embeds, feat_sizes = self.sam._prepare_backbone_features(image_embedding)
        return {
            "vision_feats": vision_feats,
            "vision_pos_embeds": vision_pos_embeds,
            "feat_sizes": feat_sizes,
        }

    @staticmethod
    def _split_window_frame_features(frame_features, batch_size: int, window_size: int) -> List[dict]:
        out = []
        for t in range(window_size):
            s, e = t * batch_size, (t + 1) * batch_size
            out.append({
                "vision_feats": [f[:, s:e] for f in frame_features["vision_feats"]],
                "vision_pos_embeds": [p[:, s:e] for p in frame_features["vision_pos_embeds"]],
                "feat_sizes": frame_features["feat_sizes"],
            })
        return out

    def _prepare_sam_window_features(self, modal_window: Tensor) -> List[dict]:
        b, t, c, h, w = modal_window.shape
        flat = modal_window.transpose(0, 1).reshape(b * t, c, h, w)
        return self._split_window_frame_features(
            self._prepare_sam_frame_features(flat), b, t
        )

    def _prepare_peaks_window_features(self, peaks_window: Tensor) -> List[dict]:
        b, t, c, h, w = peaks_window.shape
        flat = peaks_window.transpose(0, 1).reshape(b * t, c, h, w)
        return self._split_window_frame_features(
            self._prepare_peaks_frame_features(flat), b, t
        )

    # ------------------------------------------------------------------ 记忆
    @staticmethod
    def _compress_multilabel_logits_for_memory(logits: Tensor) -> Tensor:
        if logits.shape[1] == 1:
            return logits
        return logits.amax(dim=1, keepdim=True)

    def _store_frame_memory(
        self,
        current_out: dict,
        vision_feats,
        feat_sizes,
        high_res_multimasks: Tensor,
        object_score_logits,
        pix_feat: Tensor,
        frame_idx: int,
    ) -> None:
        mem_logits = self._compress_multilabel_logits_for_memory(high_res_multimasks)
        maskmem_features, maskmem_pos_enc = self.sam._encode_new_memory(
            current_vision_feats=vision_feats,
            feat_sizes=feat_sizes,
            pred_masks_high_res=mem_logits,
            object_score_logits=object_score_logits,
            is_mask_from_pts=False,
        )
        current_out["maskmem_features"] = maskmem_features
        current_out["maskmem_pos_enc"] = maskmem_pos_enc

        if self.cfg.use_semantic_prototype and self.spm is not None:
            tokens, pos = self.spm(pix_feat, high_res_multimasks, frame_idx)
            current_out["class_proto_tokens"] = tokens
            current_out["class_proto_pos"] = pos

    def _run_memory_sequence(
        self,
        prepared_frames: List[dict],
        write_last_memory: bool = False,
        collect_frame_logits: bool = False,
    ) -> Tuple[Tensor, Tensor, List[Tensor]]:
        output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        final_logits = final_pix = None
        frame_logits: List[Tensor] = []
        n = len(prepared_frames)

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
                num_frames=n,
                track_in_reverse=False,
                prev_sam_mask_logits=None,
            )
            _, high_res_multimasks, _, _, _, obj_ptr, object_score_logits = sam_outputs
            current_out["obj_ptr"] = obj_ptr

            if collect_frame_logits:
                current_out["high_res_multimasks"] = high_res_multimasks

            if write_last_memory or frame_idx < n - 1:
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
            final_pix = pix_feat

        if final_logits is None:
            raise RuntimeError("Empty memory sequence.")
        return final_logits, final_pix, frame_logits

    @staticmethod
    def _replace_top_level_feature(frame: dict, pix_feat: Tensor) -> dict:
        out = {
            "vision_feats": list(frame["vision_feats"]),
            "vision_pos_embeds": frame["vision_pos_embeds"],
            "feat_sizes": frame["feat_sizes"],
        }
        out["vision_feats"][-1] = pix_feat.flatten(2).permute(2, 0, 1)
        return out

    def _encode_modal_window_level1(self, prepared_frames: List[dict], collect_aux: bool = False):
        """Level-1: 邻域切片记忆，中心切片最后读。"""
        if not self.cfg.use_level1_memory:
            center = prepared_frames[len(prepared_frames) // 2]
            logits, pix, fl = self._run_memory_sequence([center], False, collect_aux)
            return self._replace_top_level_feature(center, pix), logits, fl

        center_idx = len(prepared_frames) // 2
        center_frame = prepared_frames[center_idx]
        ordered = [*prepared_frames[:center_idx], *prepared_frames[center_idx + 1 :], center_frame]
        logits, pix, fl = self._run_memory_sequence(ordered, False, collect_aux)
        return self._replace_top_level_feature(center_frame, pix), logits, fl

    def _fuse_modal_summaries_avg(self, summaries: List[dict]) -> dict:
        """无 Level-2 时：四模态顶层特征平均。"""
        feats = [s["vision_feats"][-1] for s in summaries]
        fused = torch.stack(feats, dim=0).mean(dim=0)
        out = {
            "vision_feats": list(summaries[-1]["vision_feats"]),
            "vision_pos_embeds": summaries[-1]["vision_pos_embeds"],
            "feat_sizes": summaries[-1]["feat_sizes"],
        }
        out["vision_feats"][-1] = fused
        return out

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        batched_input,
        multimask_output: bool = True,
        return_aux: bool = False,
    ):
        t1 = self._ensure_modal_window(batched_input[0], "T1", 3)
        cfa = self._ensure_modal_window(batched_input[1], "colorFA", 3)
        b0 = self._ensure_modal_window(batched_input[2], "b0", 3)
        pk = self._ensure_modal_window(batched_input[3], "peaks", 9)

        modal_data = {
            "peaks": self._prepare_peaks_window_features(pk),
            "t1": self._prepare_sam_window_features(t1),
            "colorfa": self._prepare_sam_window_features(cfa),
            "b0": self._prepare_sam_window_features(b0),
        }

        summaries = {}
        slice_logits = {}
        for name in ("peaks", "t1", "colorfa", "b0"):
            summary, logits, fl = self._encode_modal_window_level1(modal_data[name], collect_aux=return_aux)
            summaries[name] = summary
            slice_logits[name] = fl

        if not self.cfg.use_level2_memory:
            fused = self._fuse_modal_summaries_avg(
                [summaries["peaks"], summaries["t1"], summaries["colorfa"], summaries["b0"]]
            )
            final_logits, _, mod_fl = self._run_memory_sequence([fused], False, return_aux)
        else:
            order = self.cfg.level2_modal_order
            frames = []
            for key in order:
                frames.append(summaries[key])
            final_logits, _, mod_fl = self._run_memory_sequence(frames, False, return_aux)

        if return_aux:
            all_fl = []
            for k in ("peaks", "t1", "colorfa", "b0"):
                all_fl.extend(slice_logits[k])
            all_fl.extend(mod_fl)
            return final_logits, all_fl
        return final_logits

"""
Configurable HM-SAM ablation pipeline.

Extends the shared MemorySAMPipeline ideas without modifying semseg/ or the
base experiments/shared/memorysam_pipeline.py public API.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from experiments.shared.semantic_prototype import SemanticPrototypeMemory

from .ablation_builder import init_ablation_modules
from .ablation_config import MODALITY_ORDER, AblationExperimentConfig


class AblationMemoryPipeline(nn.Module):
    """Paper ablation pipeline with modality subset and level-1 fusion modes."""

    variant_name: str = "ablation"
    paper_section: str = "Ablation"

    def __init__(
        self,
        sam_model,
        config: Optional[AblationExperimentConfig] = None,
        adapter_rank: int = 32,
        num_tracts: int = 72,
    ):
        super().__init__()
        self.cfg = config or AblationExperimentConfig()
        mods = init_ablation_modules(
            sam_model,
            num_tracts=num_tracts,
            adapter_rank=adapter_rank,
            sam_peft_strategy=self.cfg.sam_peft_strategy,
        )
        self.sam = mods["sam"]
        self.peaks_cnn = mods["peaks_cnn"]
        self.ms_ds_adapters = mods["ms_ds_adapters"]
        self.adapter_layers = mods["adapter_layers"]
        self.num_tracts = mods["num_tracts"]
        self.sam_peft_strategy = mods["sam_peft_strategy"]

        if self.cfg.use_semantic_prototype:
            td = self.sam.sam_mask_decoder.transformer_dim
            self.spm = SemanticPrototypeMemory(num_tracts, td, self.sam.mem_dim)
        else:
            self.spm = None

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

    def _crop_modal_window(self, tensor: Tensor) -> Tensor:
        target_t = self.cfg.slice_window
        if tensor.shape[1] == target_t:
            return tensor
        if tensor.shape[1] < target_t:
            raise ValueError(
                f"Input window T={tensor.shape[1]} is smaller than configured slice_window={target_t}"
            )
        center = tensor.shape[1] // 2
        half = target_t // 2
        start = center - half
        end = start + target_t
        return tensor[:, start:end]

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
        rgb = self.peaks_to_rgb(peaks_input)
        return self._prepare_sam_frame_features(rgb)

    def _prepare_sam_frame_features(self, image_input: Tensor) -> dict:
        image_embedding = self.sam.forward_image(image_input)
        _, vision_feats, vision_pos_embeds, feat_sizes = self.sam._prepare_backbone_features(
            image_embedding
        )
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
            out.append(
                {
                    "vision_feats": [f[:, s:e] for f in frame_features["vision_feats"]],
                    "vision_pos_embeds": [p[:, s:e] for p in frame_features["vision_pos_embeds"]],
                    "feat_sizes": frame_features["feat_sizes"],
                }
            )
        return out

    def _prepare_sam_window_features(self, modal_window: Tensor) -> List[dict]:
        b, t, c, h, w = modal_window.shape
        flat = modal_window.transpose(0, 1).reshape(b * t, c, h, w)
        return self._split_window_frame_features(self._prepare_sam_frame_features(flat), b, t)

    def _prepare_peaks_window_features(self, peaks_window: Tensor) -> List[dict]:
        b, t, c, h, w = peaks_window.shape
        flat = peaks_window.transpose(0, 1).reshape(b * t, c, h, w)
        return self._split_window_frame_features(self._prepare_peaks_frame_features(flat), b, t)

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

    def _encode_modal_neighbor_avg(self, prepared_frames: List[dict], collect_aux: bool = False):
        """Non-memory 2.5D baseline: average encoded top-level features across slices."""
        center_idx = len(prepared_frames) // 2
        center_frame = prepared_frames[center_idx]
        top_feats = [frame["vision_feats"][-1] for frame in prepared_frames]
        avg_top = torch.stack(top_feats, dim=0).mean(dim=0)
        merged_frame = {
            "vision_feats": list(center_frame["vision_feats"]),
            "vision_pos_embeds": center_frame["vision_pos_embeds"],
            "feat_sizes": center_frame["feat_sizes"],
        }
        merged_frame["vision_feats"][-1] = avg_top
        logits, pix, fl = self._run_memory_sequence([merged_frame], False, collect_aux)
        return self._replace_top_level_feature(center_frame, pix), logits, fl

    def _encode_modal_window_level1(self, prepared_frames: List[dict], collect_aux: bool = False):
        if self.cfg.level1_mode == "neighbor_avg":
            return self._encode_modal_neighbor_avg(prepared_frames, collect_aux)

        if self.cfg.level1_mode == "memory":
            center_idx = len(prepared_frames) // 2
            center_frame = prepared_frames[center_idx]
            ordered = [*prepared_frames[:center_idx], *prepared_frames[center_idx + 1 :], center_frame]
            logits, pix, fl = self._run_memory_sequence(ordered, False, collect_aux)
            return self._replace_top_level_feature(center_frame, pix), logits, fl

        center = prepared_frames[len(prepared_frames) // 2]
        logits, pix, fl = self._run_memory_sequence([center], False, collect_aux)
        return self._replace_top_level_feature(center, pix), logits, fl

    def _fuse_modal_summaries_avg(self, summaries: List[dict]) -> dict:
        feats = [s["vision_feats"][-1] for s in summaries]
        fused = torch.stack(feats, dim=0).mean(dim=0)
        out = {
            "vision_feats": list(summaries[-1]["vision_feats"]),
            "vision_pos_embeds": summaries[-1]["vision_pos_embeds"],
            "feat_sizes": summaries[-1]["feat_sizes"],
        }
        out["vision_feats"][-1] = fused
        return out

    def _prepare_modal_windows(self, batched_input) -> dict:
        t1 = self._crop_modal_window(self._ensure_modal_window(batched_input[0], "T1", 3))
        cfa = self._crop_modal_window(self._ensure_modal_window(batched_input[1], "colorFA", 3))
        b0 = self._crop_modal_window(self._ensure_modal_window(batched_input[2], "b0", 3))
        pk = self._crop_modal_window(self._ensure_modal_window(batched_input[3], "peaks", 9))
        return {
            "t1": t1,
            "colorfa": cfa,
            "b0": b0,
            "peaks": pk,
        }

    def _encode_active_modalities(self, modal_windows: dict, return_aux: bool = False):
        encoder_map = {
            "peaks": self._prepare_peaks_window_features,
            "t1": self._prepare_sam_window_features,
            "colorfa": self._prepare_sam_window_features,
            "b0": self._prepare_sam_window_features,
        }
        summaries = {}
        slice_logits = {}
        for name in MODALITY_ORDER:
            if name not in self.cfg.active_modalities:
                continue
            prepared = encoder_map[name](modal_windows[name])
            summary, logits, fl = self._encode_modal_window_level1(prepared, collect_aux=return_aux)
            summaries[name] = summary
            slice_logits[name] = fl
        return summaries, slice_logits

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        batched_input,
        multimask_output: bool = True,
        return_aux: bool = False,
    ):
        modal_windows = self._prepare_modal_windows(batched_input)
        summaries, slice_logits = self._encode_active_modalities(modal_windows, return_aux=return_aux)

        if not summaries:
            raise ValueError("No active modalities configured for ablation forward.")

        if not self.cfg.use_level2_memory:
            fused = self._fuse_modal_summaries_avg(list(summaries.values()))
            final_logits, _, mod_fl = self._run_memory_sequence([fused], False, return_aux)
        else:
            frames = [summaries[key] for key in self.cfg.level2_modal_order if key in summaries]
            if not frames:
                raise ValueError(
                    f"level2_modal_order {self.cfg.level2_modal_order} has no overlap with active modalities."
                )
            final_logits, _, mod_fl = self._run_memory_sequence(frames, False, return_aux)

        if return_aux:
            all_fl = []
            for name in MODALITY_ORDER:
                if name in slice_logits:
                    all_fl.extend(slice_logits[name])
            all_fl.extend(mod_fl)
            return final_logits, all_fl
        return final_logits


class ConfigurableAblationModel(AblationMemoryPipeline):
    """Thin wrapper that binds a registry spec to the ablation pipeline."""

    def __init__(
        self,
        config: AblationExperimentConfig,
        variant_name: str,
        paper_section: str,
        sam_model=None,
        adapter_rank: int = 32,
        num_tracts: int = 72,
        sam2_ckpt: str | None = None,
        sam2_cfg: str | None = None,
    ):
        from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT

        if sam_model is None:
            from .ablation_builder import build_ablation_backbone

            sam_model = build_ablation_backbone(
                sam2_ckpt or DEFAULT_SAM2_CKPT,
                sam2_cfg or DEFAULT_SAM2_CFG,
            )
        self.variant_name = variant_name
        self.paper_section = paper_section
        super().__init__(
            sam_model,
            config=config,
            adapter_rank=adapter_rank,
            num_tracts=num_tracts,
        )

"""
消融 A6：w/o Two-Level Memory (Feature Average Baseline)

论文表述：移除全部 SAM2 Memory 机制（无 Level-1 / Level-2 / SPM），
四模态中心切片编码后做特征平均，再用轻量卷积头输出 72 类 logits。

网络结构（完整）：
  1. T1/colorFA/b0 → SAM2 Hiera (+Adapter) → s2 特征 [B,256,10,10]
  2. peaks → PeaksCNN → s2 特征 [B,256,10,10]
  3. mean fusion → Conv1x1(256→72) → upsample 160×160
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone, init_memorysam_modules


class MemorySAMFeatureAvg(nn.Module):
    """无 Memory 的特征平均基线（消融下界）。"""

    variant_name = "feature_avg"
    paper_section = "Ablation: w/o Memory (Feature Average)"

    def __init__(
        self,
        adapter_rank: int = 32,
        num_tracts: int = 72,
        sam2_ckpt: str = DEFAULT_SAM2_CKPT,
        sam2_cfg: str = DEFAULT_SAM2_CFG,
    ):
        super().__init__()
        sam2 = build_sam2_backbone(sam2_ckpt, sam2_cfg)
        mods = init_memorysam_modules(sam2, num_tracts=num_tracts, adapter_rank=adapter_rank, use_adapter=True)
        self.sam = mods["sam"]
        self.peaks_cnn = mods["peaks_cnn"]
        self.ms_ds_adapters = mods["ms_ds_adapters"]
        self.num_tracts = num_tracts
        self.seg_head = nn.Conv2d(256, num_tracts, kernel_size=1)
        nn.init.normal_(self.seg_head.weight, std=0.01)
        nn.init.zeros_(self.seg_head.bias)

    @staticmethod
    def _center_slice(modal: Tensor) -> Tensor:
        if modal.ndim == 5:
            return modal[:, modal.shape[1] // 2]
        return modal

    def _encode_sam_modal(self, modal: Tensor) -> Tensor:
        x = self._center_slice(modal)
        emb = self.sam.forward_image(x)
        _, vision_feats, _, feat_sizes = self.sam._prepare_backbone_features(emb)
        feat = vision_feats[-1].permute(1, 2, 0)  # [HW,B,C] -> [B,C,HW]
        h, w = feat_sizes[-1]
        return feat.reshape(x.shape[0], feat.shape[1], h, w)

    def _encode_peaks(self, peaks: Tensor) -> Tensor:
        x = self._center_slice(peaks)
        _, _, s2 = self.peaks_cnn(x)
        return s2

    def forward(self, batched_input, multimask_output: bool = True, return_aux: bool = False):
        feats = torch.stack(
            [
                self._encode_sam_modal(batched_input[0]),
                self._encode_sam_modal(batched_input[1]),
                self._encode_sam_modal(batched_input[2]),
                self._encode_peaks(batched_input[3]),
            ],
            dim=0,
        ).mean(dim=0)
        logits = self.seg_head(feats)
        logits = F.interpolate(logits, size=(160, 160), mode="bilinear", align_corners=False)
        if return_aux:
            return logits, []
        return logits

"""
语义原型记忆 (Semantic Prototype Memory, SPM) — 论文创新点独立模块。

对每一记忆帧：
  1. sigmoid(72 类 logits) 下采样至 pix_feat 分辨率
  2. 按类加权池化得到 72 个 prototype 向量
  3. LayerNorm + Linear 投影到 mem_dim
  4. 叠加类嵌入 + 帧嵌入
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SemanticPrototypeMemory(nn.Module):
    """72 类纤维束语义原型记忆写入模块。"""

    def __init__(
        self,
        num_tracts: int,
        feat_dim: int,
        mem_dim: int,
        max_frames: int = 5,
    ):
        super().__init__()
        self.num_tracts = num_tracts
        self.proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, mem_dim),
        )
        self.class_pos = nn.Embedding(num_tracts, mem_dim)
        self.frame_pos = nn.Embedding(max_frames, mem_dim)
        nn.init.trunc_normal_(self.class_pos.weight, std=0.02)
        nn.init.trunc_normal_(self.frame_pos.weight, std=0.02)

    def forward(
        self,
        pix_feat: Tensor,
        high_res_multimasks: Tensor,
        frame_idx: int,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            pix_feat: [B, C, H, W] 记忆增强后的主特征 (C=256)
            high_res_multimasks: [B, 72, 160, 160] 当前帧 logits
            frame_idx: 记忆序列中的帧索引

        Returns:
            proto_tokens: [B, 72, mem_dim]
            proto_pos: [B, 72, mem_dim]
        """
        b, c, h, w = pix_feat.shape
        class_probs = torch.sigmoid(high_res_multimasks.float()).to(pix_feat.dtype)
        class_probs = F.interpolate(class_probs, size=(h, w), mode="bilinear", align_corners=False)

        feat_flat = pix_feat.flatten(2)  # [B, C, N]
        prob_flat = class_probs.flatten(2)  # [B, 72, N]
        denom = prob_flat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        raw_proto = torch.einsum("bkn,bcn->bkc", prob_flat, feat_flat) / denom
        proto_tokens = self.proj(raw_proto)

        class_ids = torch.arange(self.num_tracts, device=pix_feat.device)
        class_pos = self.class_pos(class_ids).unsqueeze(0).expand(b, -1, -1)
        fid = min(frame_idx, self.frame_pos.num_embeddings - 1)
        frame_pos = self.frame_pos.weight[fid].view(1, 1, -1)
        proto_pos = (class_pos + frame_pos).to(proto_tokens.dtype)
        return proto_tokens, proto_pos

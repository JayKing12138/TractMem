"""
SAM2 Hiera parameter-efficient fine-tuning strategies for ablation experiments.

Lives under experiments/ only — does not modify semseg/ backbone code.
"""

from __future__ import annotations

from typing import List, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from semseg.models.sam2.sam2.ms_ds_adapter import (
    MSDSAdapter,
    default_adapter_layers,
    register_ms_ds_adapters,
)

PEFTStrategy = Literal["none", "ms_ds", "lora", "vanilla", "conv"]


class HieraLoRAQKV(nn.Module):
    """Low-rank updates on q and v branches of Hiera MultiScaleAttention.qkv."""

    def __init__(self, qkv: nn.Linear, in_dim: int, rank: int):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.qkv = qkv
        out_total = qkv.out_features
        if out_total % 3 != 0:
            raise ValueError(f"qkv.out_features must be divisible by 3, got {out_total}")
        self.dim_out = out_total // 3

        self.lora_a_q = nn.Linear(in_dim, rank, bias=False)
        self.lora_b_q = nn.Linear(rank, self.dim_out, bias=False)
        self.lora_a_v = nn.Linear(in_dim, rank, bias=False)
        self.lora_b_v = nn.Linear(rank, self.dim_out, bias=False)
        nn.init.kaiming_uniform_(self.lora_a_q.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.lora_a_v.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b_q.weight)
        nn.init.zeros_(self.lora_b_v.weight)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, H, W, C]
        b, h, w, _ = x.shape
        qkv = self.qkv(x)
        flat_x = x.reshape(b, h * w, -1)
        delta_q = self.lora_b_q(self.lora_a_q(flat_x))
        delta_v = self.lora_b_v(self.lora_a_v(flat_x))
        qkv_flat = qkv.reshape(b, h * w, -1)
        qkv_flat[:, :, : self.dim_out] = qkv_flat[:, :, : self.dim_out] + delta_q
        qkv_flat[:, :, 2 * self.dim_out :] = qkv_flat[:, :, 2 * self.dim_out :] + delta_v
        return qkv_flat.reshape(b, h, w, -1)


class VanillaBlockAdapter(nn.Module):
    """Bottleneck MLP adapter with residual injection (Medical SAM Adapter style)."""

    def __init__(self, dim: int, rank: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank)
        self.up = nn.Linear(rank, dim)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.up(F.gelu(self.down(self.norm(x))))


class ConvBlockAdapter(nn.Module):
    """Bottleneck adapter with a local depthwise 3x3 branch (Conv-LoRA style)."""

    def __init__(self, dim: int, rank: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank)
        self.dw = nn.Conv2d(rank, rank, kernel_size=3, padding=1, groups=rank, bias=False)
        self.up = nn.Linear(rank, dim)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.kaiming_normal_(self.dw.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm(x)
        f = self.down(x).permute(0, 3, 1, 2).contiguous()
        f = F.gelu(self.dw(f))
        delta = self.up(f.permute(0, 2, 3, 1).contiguous())
        return residual + delta


def _freeze_image_encoder(sam_model) -> int:
    for param in sam_model.image_encoder.parameters():
        param.requires_grad = False
    return len(sam_model.image_encoder.trunk.blocks)


def _register_block_residual_adapters(
    trunk: nn.Module,
    adapters: nn.ModuleList,
    adapter_layers: List[int],
    rank: int,
    adapter_cls,
) -> None:
    blocks = trunk.blocks
    for layer_idx in adapter_layers:
        if layer_idx < 0 or layer_idx >= len(blocks):
            raise ValueError(
                f"adapter layer index {layer_idx} out of range for {len(blocks)} blocks"
            )
        block = blocks[layer_idx]
        adapter = adapter_cls(dim=block.dim_out, rank=rank)
        adapters.append(adapter)

        def _hook(_module, _inputs, output, _adapter=adapter):
            return _adapter(output)

        block.register_forward_hook(_hook)


def _register_lora_qkv(
    trunk: nn.Module,
    adapter_layers: List[int],
    rank: int,
) -> None:
    """
    Replace selected attention qkv layers with LoRA wrappers.

    Wrapped modules are owned by trunk.blocks[*].attn.qkv (not ModuleList),
    so optimizers must match `.attn.qkv.lora_` parameter names.
    """
    blocks = trunk.blocks
    for layer_idx in adapter_layers:
        if layer_idx < 0 or layer_idx >= len(blocks):
            raise ValueError(
                f"LoRA layer index {layer_idx} out of range for {len(blocks)} blocks"
            )
        block = blocks[layer_idx]
        attn = block.attn
        in_dim = attn.dim
        wrapped = HieraLoRAQKV(attn.qkv, in_dim=in_dim, rank=rank)
        attn.qkv = wrapped


def register_sam_peft(
    sam_model,
    strategy: PEFTStrategy,
    *,
    rank: int = 32,
    adapter_layers: Optional[List[int]] = None,
) -> tuple[nn.ModuleList, List[int], PEFTStrategy]:
    """
    Attach a PEFT strategy to the frozen SAM2 Hiera trunk.

    Returns:
        (peft_modules, adapter_layers, strategy)
    """
    trunk = sam_model.image_encoder.trunk
    num_blocks = _freeze_image_encoder(sam_model)
    layers = (
        list(adapter_layers)
        if adapter_layers is not None
        else default_adapter_layers(num_blocks)
    )
    peft_modules = nn.ModuleList()

    if strategy == "none":
        return peft_modules, layers, strategy
    if strategy == "ms_ds":
        register_ms_ds_adapters(trunk, peft_modules, layers, rank=rank)
        return peft_modules, layers, strategy
    if strategy == "lora":
        _register_lora_qkv(trunk, layers, rank=rank)
        return peft_modules, layers, strategy
    if strategy == "vanilla":
        _register_block_residual_adapters(
            trunk, peft_modules, layers, rank, VanillaBlockAdapter
        )
        return peft_modules, layers, strategy
    if strategy == "conv":
        _register_block_residual_adapters(trunk, peft_modules, layers, rank, ConvBlockAdapter)
        return peft_modules, layers, strategy

    raise ValueError(f"Unknown PEFT strategy: {strategy}")

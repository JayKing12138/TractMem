"""Multi-Scale Depthwise-Separable Adapter (MS-DSAdapter) for SAM2 Hiera blocks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MSDSAdapter(nn.Module):
    """
    Multi-scale local PEFT branch:
      - s1: DW 3x3 (RF ~3)
      - s2: DW 3x3, dilation=2 (RF ~5)
      - s3: separable 1x7 + 7x1 (RF ~7, anisotropic)
    Fuse: concat + PW 1x1, residual on rank features, then project back to dim.
    """

    def __init__(self, dim: int, rank: int = 16):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.dim = dim
        self.rank = rank

        self.norm = nn.LayerNorm(dim)
        self.down_proj = nn.Linear(dim, rank, bias=False)
        self.up_proj = nn.Linear(rank, dim, bias=False)

        self.dw3 = nn.Conv2d(rank, rank, kernel_size=3, padding=1, groups=rank, bias=False)
        self.bn1 = nn.BatchNorm2d(rank)
        self.pw1 = nn.Conv2d(rank, rank, kernel_size=1, bias=False)

        self.dw5 = nn.Conv2d(
            rank, rank, kernel_size=3, padding=2, dilation=2, groups=rank, bias=False
        )
        self.bn2 = nn.BatchNorm2d(rank)
        self.pw2 = nn.Conv2d(rank, rank, kernel_size=1, bias=False)

        self.dw7h = nn.Conv2d(
            rank, rank, kernel_size=(1, 7), padding=(0, 3), groups=rank, bias=False
        )
        self.dw7v = nn.Conv2d(
            rank, rank, kernel_size=(7, 1), padding=(3, 0), groups=rank, bias=False
        )
        self.bn3 = nn.BatchNorm2d(rank)
        self.pw3 = nn.Conv2d(rank, rank, kernel_size=1, bias=False)

        self.fuse = nn.Conv2d(rank * 3, rank, kernel_size=1, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.down_proj.weight, a=5**0.5)
        # Small random init (LoRA-style): adapter has non-zero effect from step 0.
        nn.init.trunc_normal_(self.up_proj.weight, std=0.02)
        for module in (
            self.dw3,
            self.dw5,
            self.dw7h,
            self.dw7v,
            self.pw1,
            self.pw2,
            self.pw3,
            self.fuse,
        ):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def _branch(self, f: Tensor, dw: nn.Module, bn: nn.BatchNorm2d, pw: nn.Conv2d) -> Tensor:
        x = dw(f)
        x = F.gelu(bn(x))
        return pw(x)

    def _branch_aniso(self, f: Tensor) -> Tensor:
        x = self.dw7h(f)
        x = self.dw7v(x)
        x = F.gelu(self.bn3(x))
        return self.pw3(x)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, H, W, C]
        residual = x
        x = self.norm(x)
        f = self.down_proj(x).permute(0, 3, 1, 2).contiguous()

        o1 = self._branch(f, self.dw3, self.bn1, self.pw1)
        o2 = self._branch(f, self.dw5, self.bn2, self.pw2)
        o3 = self._branch_aniso(f)

        fused = self.fuse(torch.cat([o1, o2, o3], dim=1))
        f_hat = F.gelu(f + fused)
        delta = self.up_proj(f_hat.permute(0, 2, 3, 1).contiguous())
        return residual + delta


def default_adapter_layers(num_blocks: int) -> list[int]:
    """Use the last half of Hiera blocks (e.g. 6-11 when num_blocks=12)."""
    start = num_blocks // 2
    return list(range(start, num_blocks))


def register_ms_ds_adapters(
    trunk: nn.Module,
    adapters: nn.ModuleList,
    adapter_layers: list[int],
    rank: int,
) -> None:
    """Register forward hooks on selected Hiera blocks."""
    blocks = trunk.blocks
    for layer_idx in adapter_layers:
        if layer_idx < 0 or layer_idx >= len(blocks):
            raise ValueError(
                f"adapter layer index {layer_idx} out of range for {len(blocks)} blocks"
            )
        block = blocks[layer_idx]
        adapter = MSDSAdapter(dim=block.dim_out, rank=rank)
        adapters.append(adapter)

        def _hook(_module, _inputs, output, _adapter=adapter):
            return _adapter(output)

        block.register_forward_hook(_hook)

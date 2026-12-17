"""
Paper-faithful HM-SAM ablation variants.

Table 2 in MIA26_SAM2 defines a progressive ablation rather than a
one-component-at-a-time removal study:

  Ver. A: peaks only, center slice only
  Ver. B: peaks + T1/colorFA/b0 with naive channel-wise fusion
  Ver. C: heterogeneous dual encoder, no adapter, no memory
  Ver. D: Ver. C + MS-DSAdapter
  Ver. E: Ver. D + Level-1 intra-modal slice memory
  Ver. F: Ver. E + Level-2 cross-modal memory
  Ver. G: Ver. F + Semantic Prototype Memory, full HM-SAM
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from experiments.shared.builder import DEFAULT_SAM2_CFG, DEFAULT_SAM2_CKPT, build_sam2_backbone
from experiments.shared.memorysam_pipeline import MemorySAMAblationConfig, MemorySAMPipeline


def _maybe_build_sam(sam_model=None, sam2_ckpt: str = DEFAULT_SAM2_CKPT, sam2_cfg: str = DEFAULT_SAM2_CFG):
    if sam_model is not None:
        return sam_model
    return build_sam2_backbone(sam2_ckpt, sam2_cfg)


def _center_slice(modal: Tensor) -> Tensor:
    if modal.ndim == 5:
        return modal[:, modal.shape[1] // 2]
    if modal.ndim == 4:
        return modal
    raise ValueError(f"Expected modality as [B,T,C,H,W] or [B,C,H,W], got {tuple(modal.shape)}.")


class _NaiveSAMCenterSliceBaseline(MemorySAMPipeline):
    """Homogeneous SAM2 center-slice baseline for Ver. A/B."""

    input_channels: int = 3

    def __init__(
        self,
        sam_model=None,
        adapter_rank: int = 32,
        num_tracts: int = 72,
        sam2_ckpt: str = DEFAULT_SAM2_CKPT,
        sam2_cfg: str = DEFAULT_SAM2_CFG,
    ):
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=False,
            use_peaks_cnn=False,
            use_semantic_prototype=False,
            use_level1_memory=False,
            use_level2_memory=False,
        )
        super().__init__(
            _maybe_build_sam(sam_model, sam2_ckpt, sam2_cfg),
            config=config,
            adapter_rank=adapter_rank,
            num_tracts=num_tracts,
        )

        # The homogeneous baselines intentionally do not use PeaksCNN.
        for param in self.peaks_cnn.parameters():
            param.requires_grad = False
        if hasattr(self, "peaks_to_rgb"):
            for param in self.peaks_to_rgb.parameters():
                param.requires_grad = False

        self.input_proj = nn.Conv2d(self.input_channels, 3, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.input_proj.weight, mode="fan_out", nonlinearity="relu")

    def _collect_center_input(self, batched_input) -> Tensor:
        raise NotImplementedError

    def forward(self, batched_input, multimask_output: bool = True, return_aux: bool = False):
        x = self._collect_center_input(batched_input)
        frame = self._prepare_sam_frame_features(self.input_proj(x))
        logits, _, frame_logits = self._run_memory_sequence(
            [frame],
            write_last_memory=False,
            collect_frame_logits=return_aux,
        )
        if return_aux:
            return logits, frame_logits or [logits]
        return logits


class MemorySAMVerA(_NaiveSAMCenterSliceBaseline):
    """Ver. A: peaks-only single-center-slice baseline."""

    variant_name = "ver_a"
    paper_section = "Table 2 Ver. A: Peaks only"
    input_channels = 9

    def _collect_center_input(self, batched_input) -> Tensor:
        if not isinstance(batched_input, (list, tuple)) or len(batched_input) < 4:
            raise ValueError("Ver. A expects [T1, colorFA, b0, peaks], but uses only peaks.")
        peaks = _center_slice(batched_input[3])
        if peaks.shape[1] != 9:
            raise ValueError(f"Ver. A expects peaks with 9 channels, got {tuple(peaks.shape)}.")
        return peaks


class MemorySAMVerB(_NaiveSAMCenterSliceBaseline):
    """Ver. B: multimodal inputs with naive channel-wise fusion."""

    variant_name = "ver_b"
    paper_section = "Table 2 Ver. B: Naive multimodal fusion"
    input_channels = 18

    def _collect_center_input(self, batched_input) -> Tensor:
        if not isinstance(batched_input, (list, tuple)) or len(batched_input) < 4:
            raise ValueError("Ver. B expects [T1, colorFA, b0, peaks].")
        t1 = _center_slice(batched_input[0])
        cfa = _center_slice(batched_input[1])
        b0 = _center_slice(batched_input[2])
        peaks = _center_slice(batched_input[3])
        expected = (3, 3, 3, 9)
        actual = (t1.shape[1], cfa.shape[1], b0.shape[1], peaks.shape[1])
        if actual != expected:
            raise ValueError(f"Ver. B expects channel counts {expected}, got {actual}.")
        return torch.cat([t1, cfa, b0, peaks], dim=1)


class _DualEncoderVariant(MemorySAMPipeline):
    variant_name = "dual_encoder_variant"
    paper_section = "Table 2 dual-encoder variant"

    use_ms_ds_adapter = False
    use_level1_memory = False
    use_level2_memory = False
    use_semantic_prototype = False

    def __init__(
        self,
        sam_model=None,
        adapter_rank: int = 32,
        num_tracts: int = 72,
        sam2_ckpt: str = DEFAULT_SAM2_CKPT,
        sam2_cfg: str = DEFAULT_SAM2_CFG,
    ):
        config = MemorySAMAblationConfig(
            use_ms_ds_adapter=self.use_ms_ds_adapter,
            use_peaks_cnn=True,
            use_semantic_prototype=self.use_semantic_prototype,
            use_level1_memory=self.use_level1_memory,
            use_level2_memory=self.use_level2_memory,
            level2_modal_order=("peaks", "t1", "colorfa", "b0", "peaks"),
        )
        super().__init__(
            _maybe_build_sam(sam_model, sam2_ckpt, sam2_cfg),
            config=config,
            adapter_rank=adapter_rank,
            num_tracts=num_tracts,
        )


class MemorySAMVerC(_DualEncoderVariant):
    """Ver. C: heterogeneous dual encoder without MS-DSAdapter or memory."""

    variant_name = "ver_c"
    paper_section = "Table 2 Ver. C: Dual Enc."
    use_ms_ds_adapter = False
    use_level1_memory = False
    use_level2_memory = False
    use_semantic_prototype = False


class MemorySAMVerD(_DualEncoderVariant):
    """Ver. D: Ver. C plus MS-DSAdapter."""

    variant_name = "ver_d"
    paper_section = "Table 2 Ver. D: Dual Enc. + Adapter"
    use_ms_ds_adapter = True
    use_level1_memory = False
    use_level2_memory = False
    use_semantic_prototype = False


class MemorySAMVerE(_DualEncoderVariant):
    """Ver. E: Ver. D plus Level-1 intra-modal slice memory."""

    variant_name = "ver_e"
    paper_section = "Table 2 Ver. E: + L1 Mem."
    use_ms_ds_adapter = True
    use_level1_memory = True
    use_level2_memory = False
    use_semantic_prototype = False


class MemorySAMVerF(_DualEncoderVariant):
    """Ver. F: Ver. E plus Level-2 cross-modal memory."""

    variant_name = "ver_f"
    paper_section = "Table 2 Ver. F: + L2 Mem."
    use_ms_ds_adapter = True
    use_level1_memory = True
    use_level2_memory = True
    use_semantic_prototype = False


class MemorySAMVerG(_DualEncoderVariant):
    """Ver. G: full HM-SAM with Semantic Prototype Memory."""

    variant_name = "ver_g"
    paper_section = "Table 2 Ver. G: Full HM-SAM + SPM"
    use_ms_ds_adapter = True
    use_level1_memory = True
    use_level2_memory = True
    use_semantic_prototype = True


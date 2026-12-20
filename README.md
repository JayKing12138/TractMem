# TractMem

Reference implementation of TractMem: a SAM2-based multi-modal network for
white-matter tract segmentation with two-level memory (intra-modal slice memory
and cross-modal memory), a peak encoder for the 9-channel direction field, and a
semantic prototype memory.

The repository separates training, inference and evaluation into three entry
points (`train.py`, `inference.py`, `evaluate.py`) and validates that the
train/val/test subject splits are disjoint before any data is loaded.

## Layout

```
TractMem/
├── train.py                  training (train split fit, val split checkpoint selection)
├── inference.py              model inference; exports float32 probability maps
├── evaluate.py               scoring of saved probability maps (Dice / IoU)
├── data.py                   strict subject manifests, slice windows, resizing
├── engine.py                 seeding, dataloader, AMP, checkpoint IO
├── labels.py                 annotation availability and uncertain-annotation masking
├── metrics.py                subject-volume Dice / IoU and HD95 helper
├── common.py                 config resolution, strict split validation, JSON helpers
├── models/
│   ├── builder.py            builds the full network or a named ablation
│   └── ablations/            one module per ablation (single structural switch)
├── configs/                  one JSON config per network (HCP and TI)
├── splits/                   fixed disjoint subject splits
├── vendor/                   SAM2 backbone and ablation building blocks
└── requirements.txt
```

## Install

Both training and inference require a CUDA GPU (bfloat16). Evaluation only
needs CPU with numpy/scipy.

```bash
conda create -n tractmem python=3.8 -y
conda activate tractmem
pip install -r requirements.txt
```

Download the official SAM2 Hiera-tiny checkpoint (not redistributed here) and
place it at `checkpoints/sam2_hiera_tiny.pt`, or set `sam2_pretrained` in the
config to its path.

## Data layout

Each config specifies `data_root`. Input slices are 160x160 `.npz` arrays named
`<subject>_<slice>.npz` (HCP subjects are numeric IDs; TI subjects are
`sub_<id>`).

HCP (`dataset: "hcp"`, 72 tracts, 145 slices per subject):

```
data_hcp/
├── data/
│   ├── T1/  colorFA/  b0/
│   └── direction_1/  direction_2/  direction_3/
└── masks/
```

TractoInferno / TI (`dataset: "ti"`, 13 tracts, 120 slices per subject):

```
data_ti/
├── data/
│   ├── t1/  colorfa/  b0/  peaks/
└── masks/
```

Every modality must contain exactly the same subject/slice files, and all
slices of a subject must be contiguous. Masks are binary multi-channel label
arrays. For inference, `inference.py` only reads the image directories, so
ground-truth masks are optional.

## Splits

| file | dataset | train / val / test |
|---|---|---|
| `splits/hcp_63_21_21.json` | HCP | 63 / 21 / 21 |
| `splits/ti_65_22_22.json` | TI | 65 / 22 / 22 |

`common.validate_split` rejects any overlapping subject IDs or count mismatch,
so train/val/test leakage fails immediately.

## Train

```bash
# full network on HCP (config: 320 input grid, 200 epochs)
python train.py --config configs/tractmem_full_hcp.json

# full network on TI
python train.py --config configs/tractmem_full_ti.json

# continue from a checkpoint with a smaller learning rate
python train.py --config configs/tractmem_full_hcp.json \
    --init checkpoints/tractmem_full_hcp/best.pt --lr-scale 0.15 --epochs 30

# one ablation
python train.py --config configs/tractmem_no_level2_hcp.json --variant no_level2
```

Useful overrides: `--batch`, `--size`, `--workers`, `--epochs`, `--out`.
The run directory `runs/<experiment>/` receives `resolved_config.json`,
`initialization.json`, `curve.csv`, `status.json` and `best.pt`. Training only
selects checkpoints on the val split; the test split is never used.

## Inference

```bash
python inference.py --config configs/tractmem_full_hcp.json \
    --checkpoint checkpoints/tractmem_full_hcp/best.pt \
    --split test --out predictions/hcp_eval
```

Output: `predictions/hcp_eval/<subject>/<slice:04d>.npz`, each containing
`probability` (float32, shape `classes x 160 x 160`). `--variant` must match
the trained model (default `full`). `--batch` and `--workers` may be overridden.

## Evaluate

```bash
python evaluate.py --config configs/tractmem_full_hcp.json \
    --predictions predictions/hcp_eval --split test \
    --thresholds 0.50,0.60,0.70,0.80 --out metrics_hcp_eval.json
```

Evaluation computes volume Dice/IoU per subject and tract, averaging tracts
inside each subject and then subjects. Both-empty prediction/ground-truth pairs
are excluded, and uncertain-annotation channels listed in the HCP annotation
policy are excluded from supervision and metrics. `metrics.hd95_mm` provides a
3D HD95 helper when verified voxel spacing is supplied.

## Ablations

| variant | file | switch |
|---|---|---|
| `no_level1` | models/ablations/no_level1.py | slice-level memory off |
| `no_level2` | models/ablations/no_level2.py | cross-modal memory off |
| `no_spm` | models/ablations/no_spm.py | semantic prototype off |
| `no_adapter` | models/ablations/no_adapter.py | SAM2 PEFT strategy `none` |
| `no_peaks` | models/ablations/no_peaks.py | direction field removed |
| `no_t1` | models/ablations/no_t1.py | T1w removed |
| `no_colorfa` | models/ablations/no_colorfa.py | colorFA removed |
| `no_b0` | models/ablations/no_b0.py | b0 removed |

A variant only overrides fields of `AblationExperimentConfig`; the builder,
loss, optimiser and schedule stay identical. Ablation configs use the same
formal HCP split as the full model.

## Checkpoints

This repository does not redistribute SAM2 or TractMem weight files. Place
downloaded checkpoints under `checkpoints/` and pass their paths explicitly.
Checkpoints store `model`, `epoch`, `validation` and the resolved `config`.

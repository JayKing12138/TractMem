# TractMem

Reference implementation of TractMem: a SAM2-based multi-modal network for
white-matter tract segmentation with two-level memory (intra-modal slice memory
and cross-modal memory), a peak encoder for the 9-channel direction field, and a
semantic prototype memory.

The package contains the full network, all ablation variants, training and
evaluation entry points, and the trained checkpoints.

## Layout

```
TractMem/
├── train.py                  training entry point
├── evaluate.py               evaluation / threshold sweep entry point
├── data.py                   strict subject manifests and slice windows
├── engine.py                 dataloader, amp context, checkpoint IO
├── labels.py                 label availability and uncertain-annotation masking
├── metrics.py                volume Dice / IoU / HD95
├── common.py                 config and JSON helpers
├── model.py                  reference model wiring (official 160 grid)
├── models/
│   ├── builder.py            builds the full network or a named ablation
│   └── ablations/            one module per ablation (single structural switch)
├── configs/                  one JSON config per network
├── splits/                   fixed subject splits
├── vendor/                   SAM2 backbone and the ablation building blocks
├── checkpoints/
│   └── <config name>/best.pt best checkpoint of that network
└── requirements.txt
```

## Install

```bash
conda create -n tractmem python=3.8 -y
conda activate tractmem
pip install -r requirements.txt
```

The SAM2 Hiera-tiny weights are not redistributed here; point
`sam2_pretrained` in each config to the official `sam2_hiera_tiny.pt`.

## Data layout

Every config names a `data_root` that contains:

```
data_root/
├── data/
│   ├── T1/  colorFA/  b0/  direction_1/  direction_2/  direction_3/
└── masks/
```

with one `<subject>_<slice>.npz` per 160x160 slice (HCP) or the equivalent
`t1/colorfa/b0/peaks/masks` layout for TractoInferno.

## Train

```bash
# full network, 320 input grid
python train.py --config configs/tractmem_full_hcp.json

# continue from a checkpoint with a smaller learning rate
python train.py --config configs/tractmem_full_hcp.json \
    --init checkpoints/tractmem_full_hcp21/best.pt --lr-scale 0.15 --epochs 30

# one ablation: same data, same schedule, one structural switch
python train.py --config configs/tractmem_no_level2_hcp.json --variant no_level2
```

The run directory (`runs/<experiment>/`) receives `resolved_config.json`,
`initialization.json`, `curve.csv`, `status.json` and `best.pt`.

## Evaluate

```bash
python evaluate.py --config configs/tractmem_full_hcp.json \
    --checkpoint checkpoints/tractmem_full_hcp/best.pt \
    --split val --thresholds 0.50,0.60,0.70,0.80
```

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
loss, optimiser and schedule stay identical.

## Checkpoints

| directory | network | protocol |
|---|---|---|
| `tractmem_full_hcp` | TractMem, full | internal subset |
| `tractmem_full_hcp21` | TractMem, full | 21-subject split (initialisation for ablations) |
| `tractmem_full_hcp63` | TractMem, full | official 63/21/21 split |
| `tractmem_no_*` | ablations | same subset and initialisation |

Checkpoints store `model`, `epoch`, `validation` and the resolved `config`.

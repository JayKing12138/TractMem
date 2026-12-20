"""Shared training/inference utilities: seeding, data loading, AMP, checkpoint IO."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def loader(dataset, cfg, train, epoch=0):
    generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
    return DataLoader(dataset, batch_size=cfg["batch_size"] if train else cfg["eval_batch_size"],
                      shuffle=train, num_workers=cfg["workers"], pin_memory=True, drop_last=False,
                      persistent_workers=False, worker_init_fn=seed_worker, generator=generator)


def amp(cfg):
    if cfg["amp"] != "bfloat16":
        raise ValueError("Protocol v1 requires bfloat16; change protocol explicitly for other precision")
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)

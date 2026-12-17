"""Single-GPU training, validation-only selection, and separately invoked test export."""
from __future__ import annotations
import contextlib
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from common import ROOT, digest, file_hash, read_json, write_json, source_fingerprint
from data import SliceDataset
from metrics import SubjectMetrics
from model import build_model, make_optimizer, segmentation_loss
from labels import batch_label_mask, unavailable_channels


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


def move(batch):
    images, target, ids, slices = batch
    return [x.cuda(non_blocking=True) for x in images], target.cuda(non_blocking=True), ids, slices


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


@contextlib.contextmanager
def process_lock(path):
    # Linux advisory lock is released even if a training process dies.
    import fcntl
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another revision process owns {path}")
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def gpu_check(cfg, index, report_path):
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available; select the remote CUDA interpreter")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured bfloat16 is unsupported on this GPU")
    seed_all(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    from test_masked_loss import run_loss_checks
    loss_checks = run_loss_checks(device="cuda")
    model, info = build_model(cfg)
    model = model.cuda().train()
    optimizer, groups = make_optimizer(model, cfg)
    batch = next(iter(loader(SliceDataset(index, "train", cfg["slice_window"]), cfg, True)))
    images, target, ids, _ = move(batch)
    valid = torch.as_tensor(batch_label_mask(cfg, ids), device=target.device)
    with amp(cfg):
        logits = model(images)
        loss = segmentation_loss(logits, target, cfg, valid)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss in GPU preflight")
    loss.backward()
    observed = {"sam": 0, "adapter": 0, "peaks": 0, "spm": 0}
    for name, param in model.named_parameters():
        if name.startswith("sam.image_encoder.") and param.grad is not None:
            raise RuntimeError(f"Frozen backbone received gradient: {name}")
        if param.grad is not None:
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Non-finite gradients: {name}")
            key = "adapter" if name.startswith("ms_ds_adapters.") else "peaks" if name.startswith("peaks_cnn.") else "spm" if name.startswith("spm.") else "sam"
            observed[key] += int(torch.count_nonzero(param.grad).item())
    for key in ("sam", "adapter", "peaks") + (("spm",) if cfg["spm"] else ()):
        if observed[key] == 0:
            raise RuntimeError(f"No effective gradient through {key}; training is blocked")
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    model.eval()
    with torch.no_grad(), amp(cfg):
        output = model([x[:cfg["eval_batch_size"]] for x in images])
    if output.shape[1:] != (cfg["classes"], *cfg["image_size"]) or not torch.isfinite(output).all():
        raise RuntimeError("Invalid evaluation output shape/values")
    torch.cuda.synchronize()
    report = {"status": "passed", "experimental_result": False, "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "cuda": torch.version.cuda, "batch_size": cfg["batch_size"],
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
              "seconds": time.monotonic()-begin, "gradient_nonzero": observed,
              "annotation_loss_checks": loss_checks,
              "initialization": info, "optimizer_parameter_groups": groups,
              "config_hash": digest(cfg), "code_hash": source_fingerprint()}
    write_json(report_path, report)
    print(f"GPU preflight PASSED: {report['gpu']}, batch={cfg['batch_size']}, peak={report['peak_allocated_gib']:.2f} GiB", flush=True)
    del model, optimizer, batch, images, target, logits, loss, output
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    # Training rebuilds from the clean pretrained checkpoint; no smoke update is retained.
    return report


@torch.no_grad()
def evaluate(model, dataset, cfg, export_dir=None):
    model.eval()
    accumulator = SubjectMetrics(cfg["classes"], unavailable_channels(cfg))
    if export_dir is not None:
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
    for batch in loader(dataset, cfg, False):
        images, target, ids, slices = move(batch)
        with amp(cfg):
            logits = model(images)
        if logits.shape != target.shape or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid validation/test outputs")
        probability = logits.float().sigmoid()
        pred, truth = probability >= 0.5, target > 0.5
        intersection = (pred & truth).sum((2, 3)).cpu().numpy()
        predictions = pred.sum((2, 3)).cpu().numpy()
        targets = truth.sum((2, 3)).cpu().numpy()
        accumulator.add_counts(ids, slices.tolist(), intersection, predictions, targets)
        if export_dir is not None:
            for i, (sid, number) in enumerate(zip(ids, slices.tolist())):
                folder = export_dir / sid
                folder.mkdir(exist_ok=True)
                # float32 prevents threshold changes on float16 serialization.
                np.savez_compressed(folder / f"{number:04d}.npz", probability=probability[i].cpu().numpy())
    return accumulator.finish(dataset.samples)


def write_curve(path):
    # Dependency-free SVG, visible locally and in PyCharm/browser; source CSV remains authoritative.
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8")))
    if not rows:
        return
    n = max(int(r["epoch"]) for r in rows)
    max_loss = max(float(r["train_loss"]) for r in rows) or 1
    def points(key, factor):
        return " ".join(f"{60+int(r['epoch'])/n*720:.1f},{350-float(r[key])/factor*300:.1f}" for r in rows)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="850" height="430" viewBox="0 0 850 430">
<rect width="850" height="430" fill="white"/><path d="M60 40V350H800" fill="none" stroke="#555"/>
<text x="60" y="25" font-family="sans-serif">Validation subject Dice (blue); training loss / {max_loss:.4g} (orange)</text>
<polyline points="{points('val_dice', 1)}" fill="none" stroke="#1767b6" stroke-width="2"/>
<polyline points="{points('train_loss', max_loss)}" fill="none" stroke="#cb6514" stroke-width="2"/>
<text x="300" y="390" font-family="sans-serif">Epoch 1 to {n}; Dice scale 0 to 1. No test data used.</text></svg>'''
    Path(path).with_suffix(".svg").write_text(svg, encoding="utf-8")


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def train(cfg, index, audit_report, resume=False):
    if not cfg["training_enabled"]:
        raise RuntimeError(cfg.get("blocked_reason", "Training is disabled for this draft"))
    root = Path(cfg["paths"]["runs_root"])
    run = root / cfg["experiment"]
    run.mkdir(parents=True, exist_ok=True)
    code_hash, config_hash = source_fingerprint(), digest(cfg)
    checkpoint_path = run / "latest.pt"
    if resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError("--resume requires this experiment's own latest.pt")
    elif (run / "resolved_config.json").exists():
        raise FileExistsError(f"Run already exists: {run}; use --resume for an interruption, never overwrite")
    gpu_report = gpu_check(cfg, index, root / "checks" / f"{cfg['experiment']}_gpu.json")
    seed_all(cfg["seed"])
    model, info = build_model(cfg)
    model = model.cuda()
    optimizer, group_info = make_optimizer(model, cfg)
    trainset = SliceDataset(index, "train", cfg["slice_window"])
    valset = SliceDataset(index, "val", cfg["slice_window"])
    iters = math.ceil(len(trainset) / cfg["batch_size"])
    total_steps, warmup = cfg["epochs"] * iters, cfg["warmup_epochs"] * iters
    start, best, best_epoch, step = 0, -1.0, 0, 0
    if resume:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved["config_hash"] != config_hash or saved["code_hash"] != code_hash or saved["inventory_hash"] != audit_report["inventory_hash"]:
            raise RuntimeError("Resume rejected: protocol, source, or dataset inventory changed")
        if saved["pretrained_sha256"] != info["pretrained_sha256"]:
            raise RuntimeError("Resume rejected: initialization checkpoint changed")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start, best, best_epoch, step = saved["epoch"], saved["best"], saved["best_epoch"], saved["step"]
        restore_rng(saved["rng"])
        best_path = run / "best.pt"
        stored_best_epoch = torch.load(best_path, map_location="cpu", weights_only=False)["epoch"] if best_path.exists() else -1
        if stored_best_epoch != best_epoch:
            if best_epoch != start:
                raise RuntimeError("Best checkpoint is missing or inconsistent; preserve the run for inspection")
            atomic_save({k: v for k, v in saved.items() if k not in ("optimizer", "rng")}, best_path)
            write_json(run / "best_validation.json", saved["validation"])
        # Discard CSV rows from a partially committed epoch after a crash.
        curve_path = run / "curve.csv"
        if curve_path.exists():
            old = list(csv.DictReader(curve_path.open(encoding="utf-8")))
            with curve_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(old[0]) if old else ["epoch", "train_loss", "val_dice", "val_iou", "seconds", "best_epoch"])
                writer.writeheader()
                writer.writerows([row for row in old if int(row["epoch"]) <= start])
                if not any(int(row["epoch"]) == start for row in old):
                    writer.writerow(saved["last_curve_row"])
    else:
        write_json(run / "resolved_config.json", cfg)
        write_json(run / "split_manifest.json", cfg["manifest"])
        write_json(run / "data_audit.json", audit_report)
        write_json(run / "initialization.json", info)
        write_json(run / "gpu_preflight.json", gpu_report)
        write_json(run / "fingerprints.json", {"config": config_hash, "code": code_hash})
        snapshot = run / "source_snapshot"
        snapshot.mkdir()
        for file in ROOT.glob("*.py"):
            shutil.copy2(file, snapshot / file.name)
        shutil.copytree(ROOT / "vendor", snapshot / "vendor", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "configs", snapshot / "configs")
        shutil.copytree(ROOT / "splits", snapshot / "splits")
        shutil.copy2(ROOT / "paths.json", snapshot / "paths.json")
        (run / "curve.csv").write_text("epoch,train_loss,val_dice,val_iou,seconds,best_epoch\n", encoding="utf-8")
    write_json(run / "status.json", {"state": "training", "epoch": start, "best_epoch": best_epoch, "test_evaluated": False})
    print(f"START {cfg['experiment']}: {len(index.groups['train'])} train / {len(index.groups['val'])} val / {len(index.groups['test'])} untouched test; epochs={cfg['epochs']}; from epoch {start+1}", flush=True)
    for epoch in range(start, cfg["epochs"]):
        begin = time.monotonic()
        model.train()
        loss_sum, samples_seen = 0.0, 0
        for batch_number, batch in enumerate(loader(trainset, cfg, True, epoch)):
            scale = cfg["warmup_ratio"] + (1-cfg["warmup_ratio"])*step/max(1, warmup) if step < warmup else max(0.0, 1-(step-warmup)/max(1,total_steps-warmup)) ** cfg["poly_power"]
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * scale
            images, target, ids, _ = move(batch)
            valid = torch.as_tensor(batch_label_mask(cfg, ids), device=target.device)
            optimizer.zero_grad(set_to_none=True)
            with amp(cfg):
                logits = model(images)
                loss = segmentation_loss(logits, target, cfg, valid)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch+1}, step {step}; stopped")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            n = target.shape[0]
            loss_sum += loss.item() * n
            samples_seen += n
            step += 1
            if (batch_number+1) % 50 == 0:
                print(f"epoch {epoch+1}/{cfg['epochs']} batch {batch_number+1}/{iters}, loss={loss_sum/samples_seen:.5f}", flush=True)
        if samples_seen != len(trainset):
            raise RuntimeError("An epoch did not cover the entire locked training split")
        result = evaluate(model, valset, cfg)
        is_best = result["dice"] > best
        if is_best:
            best, best_epoch = result["dice"], epoch+1
        elapsed = time.monotonic()-begin
        curve_row = {"epoch": epoch+1, "train_loss": loss_sum/samples_seen, "val_dice": result["dice"],
                     "val_iou": result["iou"], "seconds": elapsed, "best_epoch": best_epoch}
        state = {"format": "tractmem_revision_v1", "epoch": epoch+1, "step": step,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "best": best, "best_epoch": best_epoch, "rng": capture_rng(),
                 "code_hash": code_hash, "config_hash": config_hash,
                 "inventory_hash": audit_report["inventory_hash"], "pretrained_sha256": info["pretrained_sha256"],
                 "validation": result, "last_curve_row": curve_row}
        # Persist latest first; best can be recovered from latest if a process dies between the writes.
        atomic_save(state, checkpoint_path)
        if is_best:
            atomic_save({k: v for k, v in state.items() if k not in ("optimizer", "rng")}, run / "best.pt")
            write_json(run / "best_validation.json", result)
        with (run / "curve.csv").open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch+1, loss_sum/samples_seen, result["dice"], result["iou"], elapsed, best_epoch])
        write_curve(run / "curve.csv")
        status = {"state": "complete" if epoch+1 == cfg["epochs"] else "training", "epoch": epoch+1,
                  "best_epoch": best_epoch, "best_val_dice": best, "last_epoch_hours": elapsed/3600,
                  "remaining_hours_at_last_epoch_speed": (cfg["epochs"]-epoch-1)*elapsed/3600,
                  "updated_utc": datetime.now(timezone.utc).isoformat(), "test_evaluated": False}
        write_json(run / "status.json", status)
        print(f"EPOCH {epoch+1}: loss={loss_sum/samples_seen:.5f}, val subject Dice={result['dice']:.5f}, {elapsed/60:.1f} min; best epoch {best_epoch}", flush=True)
    final_status = read_json(run / "status.json")
    final_status.update({"state": "complete", "epoch": cfg["epochs"], "best_epoch": best_epoch, "best_val_dice": best})
    write_json(run / "status.json", final_status)
    print(f"Training COMPLETE: {run}; test inference requires a separate explicit command.", flush=True)


def test_export(cfg, index, audit_report):
    run = Path(cfg["paths"]["runs_root"]) / cfg["experiment"]
    status = read_json(run / "status.json")
    if status["state"] != "complete":
        raise RuntimeError("Test is locked until the predefined training schedule finishes")
    saved = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    if saved["code_hash"] != source_fingerprint() or saved["config_hash"] != digest(cfg) or saved["inventory_hash"] != audit_report["inventory_hash"]:
        raise RuntimeError("Testing protocol/code/data differs from the completed run")
    seed_all(cfg["seed"])
    model, info = build_model(cfg)
    if info["pretrained_sha256"] != saved["pretrained_sha256"]:
        raise RuntimeError("Initialization file changed since training")
    model.load_state_dict(saved["model"], strict=True)
    model.cuda()
    export = run / "test_predictions"
    if (run / "test_metrics.json").exists():
        raise FileExistsError("Test already completed; use saved predictions, do not repeatedly tune on test")
    result = evaluate(model, SliceDataset(index, "test", cfg["slice_window"]), cfg, export)
    write_json(run / "test_metrics.json", {**result, "checkpoint_epoch": saved["epoch"],
               "checkpoint_sha256": file_hash(run / "best.pt"), "hd95_status": "pending verified 3D geometry"})
    print(f"Test subject-volume Dice/IoU and float32 probabilities saved: {run}", flush=True)

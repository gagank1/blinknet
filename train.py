#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from data import create_dataloaders
from model import BlinkNetIR

log = logging.getLogger("blinknet")
PRECISION_DTYPES = {
    "32-true": torch.float32,
    "16-mixed": torch.float16,
    "bf16-mixed": torch.bfloat16,
}


def binary_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    logits = logits.detach().float().cpu().view(-1)
    targets = targets.detach().float().cpu().view(-1)
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    tp = ((preds == 1) & (targets == 1)).sum().float()
    tn = ((preds == 0) & (targets == 0)).sum().float()
    fp = ((preds == 1) & (targets == 0)).sum().float()
    fn = ((preds == 0) & (targets == 1)).sum().float()

    precision = tp / (tp + fp).clamp_min(1)
    recall = tp / (tp + fn).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
    acc = (tp + tn) / (tp + tn + fp + fn).clamp_min(1)

    order = torch.argsort(probs, descending=True)
    sorted_targets = targets[order]
    total_pos = sorted_targets.sum().clamp_min(1)
    precision_at_k = torch.cumsum(sorted_targets, dim=0) / torch.arange(
        1,
        len(sorted_targets) + 1,
        dtype=torch.float32,
    )
    ap = (precision_at_k * sorted_targets).sum() / total_pos

    return {
        "acc": acc.item(),
        "precision_closed": precision.item(),
        "recall_closed": recall.item(),
        "f1_closed": f1.item(),
        "ap_closed": ap.item(),
    }


def best_f1_threshold(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    best_f1 = 0.0
    best_th = 0.5
    for th in torch.linspace(0.05, 0.95, 19):
        f1 = binary_metrics_from_logits(logits, targets, float(th))["f1_closed"]
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_f1, best_th


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    precision_dtype: torch.dtype,
    pos_weight: torch.Tensor,
    threshold: float,
    gradient_clip_val: float,
    epoch: int,
    epochs: int,
    global_step: int,
    total_train_steps: int,
    use_progress: bool,
    heavy_metrics_freq: int,
    wandb_run: Any | None,
) -> tuple[float, dict[str, float], int]:
    model.train()
    total_loss = 0.0
    total_examples = 0
    total_step_time = 0.0
    all_logits = []
    all_targets = []

    progress = (
        tqdm(
            loader,
            total=len(loader),
            desc=f"epoch {epoch:03d}/{epochs:03d}",
            unit="batch",
            leave=True,
        )
        if use_progress
        else loader
    )
    for x, y in progress:
        do_heavy_metrics = (
            wandb_run is not None
            and heavy_metrics_freq > 0
            and (global_step + 1) % heavy_metrics_freq == 0
        )
        if do_heavy_metrics and device.type == "cuda":
            torch.cuda.synchronize(device)
        elif do_heavy_metrics and device.type == "mps":
            torch.mps.synchronize()

        step_start = time.perf_counter()
        x = x.to(device, non_blocking=device.type == "cuda")
        if device.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=device.type == "cuda").float().view(-1)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=precision_dtype,
            enabled=precision_dtype != torch.float32,
        ):
            logits = model(x).view(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if gradient_clip_val > 0:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if gradient_clip_val > 0:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)
            optimizer.step()

        loop_step_time = time.perf_counter() - step_start
        heavy_step_time = None
        if do_heavy_metrics:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()
            heavy_step_time = time.perf_counter() - step_start

        batch_size = x.size(0)
        step_loss = loss.detach().float().item()
        total_loss += step_loss * batch_size
        total_examples += batch_size
        total_step_time += loop_step_time
        all_logits.append(logits.detach().float().cpu())
        all_targets.append(y.detach().float().cpu())

        global_step += 1
        lr = optimizer.param_groups[0]["lr"]
        running_loss = total_loss / total_examples
        samples_per_sec = batch_size / max(loop_step_time, 1e-12)
        running_samples_per_sec = total_examples / max(total_step_time, 1e-12)

        if use_progress:
            progress.set_postfix(
                {
                    "loss": f"{step_loss:.4f}",
                    "avg": f"{running_loss:.4f}",
                    "lr": f"{lr:.2e}",
                    "sps": f"{samples_per_sec:.1f}",
                    "step": f"{global_step}/{total_train_steps}",
                }
            )

        if wandb_run is not None:
            metrics = {
                "train/step_loss": step_loss,
                "train/running_loss": running_loss,
                "train/lr": lr,
                "train/epoch": epoch,
                "perf/loop_step_time_sec": loop_step_time,
                "perf/loop_samples_per_sec": samples_per_sec,
                "perf/loop_running_samples_per_sec": running_samples_per_sec,
                "global_step": global_step,
            }
            if heavy_step_time is not None:
                metrics["perf/heavy_step_time_sec"] = heavy_step_time
                metrics["perf/heavy_samples_per_sec"] = batch_size / max(
                    heavy_step_time,
                    1e-12,
                )
            wandb_run.log(metrics, step=global_step)

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    return (
        total_loss / max(1, total_examples),
        binary_metrics_from_logits(logits, targets, threshold),
        global_step,
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    precision_dtype: torch.dtype,
    pos_weight: torch.Tensor,
    threshold: float,
) -> tuple[float, dict[str, float], float, float]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_logits = []
    all_targets = []

    for x, y in loader:
        x = x.to(device, non_blocking=device.type == "cuda")
        if device.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=device.type == "cuda").float().view(-1)

        with torch.autocast(
            device_type=device.type,
            dtype=precision_dtype,
            enabled=precision_dtype != torch.float32,
        ):
            logits = model(x).view(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)

        batch_size = x.size(0)
        total_loss += loss.detach().float().item() * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().float().cpu())
        all_targets.append(y.detach().float().cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    metrics = binary_metrics_from_logits(logits, targets, threshold)
    best_f1, best_th = best_f1_threshold(logits, targets)
    return total_loss / max(1, total_examples), metrics, best_f1, best_th


def export_onnx(model: nn.Module, out_path: Path, img_size: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    model.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    dummy = torch.randn(2, 1, img_size, img_size, dtype=torch.float32)
    program = torch.onnx.export(
        model,
        dummy,
        input_names=["input"],
        output_names=["logit"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch")},),
    )
    # PyTorch records absolute paths to the checkout and virtualenv in each trace.
    for node in program.model.graph:
        node.metadata_props.pop("pkg.torch.onnx.stack_trace", None)
    program.save(out_path, external_data=False)
    log.info("[export] FP32 ONNX written to: %s", out_path)


def export_fp16_onnx(fp32_path: Path, out_path: Path) -> None:
    import onnx
    from onnxscript import ir
    from onnxruntime.transformers.float16 import convert_float_to_float16

    fp16 = convert_float_to_float16(onnx.load(fp32_path), keep_io_types=True)
    # The converter appends the input cast after the nodes that depend on it.
    converted = ir.serde.deserialize_model(fp16)
    converted.graph.sort()
    fp16 = ir.serde.serialize_model(converted)
    onnx.checker.check_model(fp16, full_check=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fp16, out_path)
    log.info("[export] FP16 ONNX with float32 input and output written to: %s", out_path)


class CalibrationReader:
    def __init__(self, dataset: Dataset, max_samples: int):
        self.input_name = "input"
        self.max_samples = max_samples
        self.count = 0
        self.loader = iter(DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0))

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.count >= self.max_samples:
            return None
        try:
            x, _ = next(self.loader)
        except StopIteration:
            return None
        self.count += 1
        return {self.input_name: x.numpy().astype(np.float32)}


def quantize_onnx_static(
    fp32_path: Path,
    int8_path: Path,
    calibration_dataset: Dataset,
    calibration_samples: int,
    activation_dtype: str = "int8",
    weight_dtype: str = "int8",
) -> None:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )

    int8_path.parent.mkdir(parents=True, exist_ok=True)
    preprocessed = fp32_path.with_suffix(".preprocessed.onnx")
    try:
        quant_pre_process(
            input_model_path=str(fp32_path),
            output_model_path=str(preprocessed),
            skip_optimization=False,
        )
        model_for_quant = preprocessed
        log.info("[quant] preprocessed ONNX written to: %s", preprocessed)
    except Exception as exc:
        log.warning("[quant] quant_pre_process failed; quantizing raw model. Error: %s", exc)
        model_for_quant = fp32_path

    quantize_static(
        model_input=str(model_for_quant),
        model_output=str(int8_path),
        calibration_data_reader=CalibrationReader(calibration_dataset, calibration_samples),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8 if activation_dtype == "uint8" else QuantType.QInt8,
        weight_type=QuantType.QUInt8 if weight_dtype == "uint8" else QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
    )
    log.info("[quant] QDQ ONNX (%s activations, %s weights) written to: %s", activation_dtype, weight_dtype, int8_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="datasets/mlodawski_closed-open-eyes")
    parser.add_argument("--dataset_format", choices=["auto", "imagefolder", "mlodawski"], default="auto")
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--val_fraction", type=float, default=0.05)
    parser.add_argument("--test_fraction", type=float, default=0.05)
    parser.add_argument("--attention", choices=["none", "se", "spatial"], default="none")
    parser.add_argument("--expand", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--pos_weight", type=float, default=1.0)
    parser.add_argument("--open_class", default="open")
    parser.add_argument("--closed_class", default="closed")
    parser.add_argument("--mlodawski_open_label", default="open_eyes")
    parser.add_argument("--mlodawski_closed_label", default="closed_eyes")
    parser.add_argument("--mlodawski_crop_scale", type=float, default=2.4)
    parser.add_argument("--no_balanced_sampler", action="store_true")
    parser.add_argument("--accelerator", default="auto", choices=["auto", "cpu", "mps", "gpu"])
    parser.add_argument("--precision", choices=sorted(PRECISION_DTYPES), default="32-true")
    parser.add_argument("--gradient_clip_val", type=float, default=1.0)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--export_onnx", default=None)
    parser.add_argument("--export_fp16", default=None, help="FP16 ONNX path with float32 input and output")
    parser.add_argument("--quantize_int8", action="store_true")
    parser.add_argument("--int8_activation", choices=["int8", "uint8"], default="int8")
    parser.add_argument("--int8_weight", choices=["int8", "uint8"], default="int8")
    parser.add_argument("--int8_out", default="artifacts/blink_int8_qdq.onnx")
    parser.add_argument("--calibration_samples", type=int, default=1024)
    parser.add_argument("--log_level", default="INFO")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--heavy_metrics_freq", type=int, default=20)
    parser.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--wandb_project", default="blinknet")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--no_wandb", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def checkpoint_state_dict(path: str | Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    if any(key.startswith("model.") for key in state_dict):
        state_dict = {key.removeprefix("model."): value for key, value in state_dict.items()}
    return state_dict


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in ("datasets", "fsspec", "huggingface_hub", "httpx", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if args.heavy_metrics_freq < 0:
        raise ValueError("--heavy_metrics_freq must be non-negative")

    set_seed(args.seed)

    if args.accelerator == "gpu":
        device = torch.device("cuda")
    elif args.accelerator == "mps":
        device = torch.device("mps")
    elif args.accelerator == "cpu":
        device = torch.device("cpu")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    precision_dtype = PRECISION_DTYPES[args.precision]
    log.info("[setup] device=%s precision=%s dtype=%s", device, args.precision, precision_dtype)

    loaders = create_dataloaders(
        data_root=args.data_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dataset_format=args.dataset_format,
        balanced_sampler=not args.no_balanced_sampler,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        imagefolder_open_class=args.open_class,
        imagefolder_closed_class=args.closed_class,
        mlodawski_open_label=args.mlodawski_open_label,
        mlodawski_closed_label=args.mlodawski_closed_label,
        mlodawski_crop_scale=args.mlodawski_crop_scale,
        pin_memory=device.type == "cuda",
    )
    log.info(
        "[data] format=%s train=%d val=%d test=%d",
        loaders.dataset_format,
        len(loaders.train_dataset),
        len(loaders.val_dataset),
        len(loaders.test_dataset) if loaders.test_dataset is not None else 0,
    )

    wandb_run = None
    if not args.no_wandb and args.wandb_mode != "disabled":
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            config={
                **vars(args),
                "dataset_format_resolved": loaders.dataset_format,
                "train_examples": len(loaders.train_dataset),
                "val_examples": len(loaders.val_dataset),
                "test_examples": len(loaders.test_dataset) if loaders.test_dataset is not None else 0,
                "device": str(device),
                "precision_dtype": str(precision_dtype),
            },
        )
        log.info("[wandb] initialized project=%s mode=%s", args.wandb_project, args.wandb_mode)

    try:
        model = BlinkNetIR(attention=args.attention, expand=args.expand).to(device)
        if device.type == "cuda":
            model.to(memory_format=torch.channels_last)

        if args.ckpt:
            model.load_state_dict(checkpoint_state_dict(args.ckpt, device))
            log.info("[checkpoint] loaded %s", args.ckpt)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs),
        )
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(device.type == "cuda" and precision_dtype == torch.float16),
        )
        pos_weight = torch.tensor([args.pos_weight], dtype=torch.float32, device=device)

        best_val_loss = float("inf")
        best_path = None
        best_epoch = None
        global_step = 0
        total_train_steps = len(loaders.train) * args.epochs

        if not args.ckpt:
            Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        for epoch in range(1, args.epochs + 1):
            if args.ckpt:
                break

            epoch_start = time.perf_counter()
            train_start = time.perf_counter()
            train_loss, train_metrics, global_step = train_one_epoch(
                model=model,
                loader=loaders.train,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                precision_dtype=precision_dtype,
                pos_weight=pos_weight,
                threshold=args.threshold,
                gradient_clip_val=args.gradient_clip_val,
                epoch=epoch,
                epochs=args.epochs,
                global_step=global_step,
                total_train_steps=total_train_steps,
                use_progress=not args.no_progress,
                heavy_metrics_freq=args.heavy_metrics_freq,
                wandb_run=wandb_run,
            )
            train_time = time.perf_counter() - train_start

            val_start = time.perf_counter()
            val_loss, val_metrics, val_best_f1, val_best_th = evaluate(
                model=model,
                loader=loaders.val,
                device=device,
                precision_dtype=precision_dtype,
                pos_weight=pos_weight,
                threshold=args.threshold,
            )
            val_time = time.perf_counter() - val_start
            scheduler.step()

            lr = optimizer.param_groups[0]["lr"]
            train_sps = len(loaders.train_dataset) / max(train_time, 1e-12)
            val_sps = len(loaders.val_dataset) / max(val_time, 1e-12)
            log.info(
                "[epoch %03d/%03d] lr=%.6g train_loss=%.4f train_f1_closed=%.4f "
                "val_loss=%.4f val_acc=%.4f val_f1_closed=%.4f val_ap_closed=%.4f "
                "val_best_f1=%.4f val_best_threshold=%.2f train_time=%.2fs val_time=%.2fs",
                epoch,
                args.epochs,
                lr,
                train_loss,
                train_metrics["f1_closed"],
                val_loss,
                val_metrics["acc"],
                val_metrics["f1_closed"],
                val_metrics["ap_closed"],
                val_best_f1,
                val_best_th,
                train_time,
                val_time,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": train_loss,
                        "train/acc": train_metrics["acc"],
                        "train/f1_closed": train_metrics["f1_closed"],
                        "val/loss": val_loss,
                        "val/acc": val_metrics["acc"],
                        "val/f1_closed": val_metrics["f1_closed"],
                        "val/ap_closed": val_metrics["ap_closed"],
                        "val/best_f1": val_best_f1,
                        "val/best_threshold": val_best_th,
                        "train/lr": lr,
                        "train/epoch": epoch,
                        "perf/epoch_time_sec": time.perf_counter() - epoch_start,
                        "perf/train_time_sec": train_time,
                        "perf/val_time_sec": val_time,
                        "perf/train_samples_per_sec": train_sps,
                        "perf/val_samples_per_sec": val_sps,
                    },
                    step=global_step,
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_path = Path(args.checkpoint_dir) / (
                    f"blink-epoch{epoch:03d}-val_loss{best_val_loss:.4f}.pt"
                )
                torch.save(
                    {
                        "epoch": epoch,
                        "best_metric": best_val_loss,
                        "best_metric_name": "val_loss",
                        "args": vars(args),
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    },
                    best_path,
                )
                log.info("[checkpoint] saved %s", best_path)

        if best_path is not None:
            model.load_state_dict(checkpoint_state_dict(best_path, device))
            log.info("[train] loaded best checkpoint: %s", best_path)
            if wandb_run is not None:
                import wandb

                artifact = wandb.Artifact(
                    name="blinknet-best-checkpoint",
                    type="model",
                    metadata={
                        "best_metric": best_val_loss,
                        "best_metric_name": "val_loss",
                        "best_epoch": best_epoch,
                        "checkpoint_path": str(best_path),
                    },
                )
                artifact.add_file(str(best_path))
                wandb_run.log_artifact(artifact)

        if loaders.test is not None:
            test_loss, test_metrics, test_best_f1, test_best_th = evaluate(
                model=model,
                loader=loaders.test,
                device=device,
                precision_dtype=precision_dtype,
                pos_weight=pos_weight,
                threshold=args.threshold,
            )
            log.info(
                "[test] loss=%.4f acc=%.4f precision_closed=%.4f recall_closed=%.4f "
                "f1_closed=%.4f ap_closed=%.4f best_f1=%.4f best_threshold=%.2f",
                test_loss,
                test_metrics["acc"],
                test_metrics["precision_closed"],
                test_metrics["recall_closed"],
                test_metrics["f1_closed"],
                test_metrics["ap_closed"],
                test_best_f1,
                test_best_th,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "test/loss": test_loss,
                        "test/acc": test_metrics["acc"],
                        "test/precision_closed": test_metrics["precision_closed"],
                        "test/recall_closed": test_metrics["recall_closed"],
                        "test/f1_closed": test_metrics["f1_closed"],
                        "test/ap_closed": test_metrics["ap_closed"],
                        "test/best_f1": test_best_f1,
                        "test/best_threshold": test_best_th,
                    },
                    step=global_step,
                )

        if args.export_onnx:
            export_path = Path(args.export_onnx)
            export_onnx(model, export_path, args.img_size)
            if args.export_fp16:
                export_fp16_onnx(export_path, Path(args.export_fp16))
            if args.quantize_int8:
                quantize_onnx_static(
                    fp32_path=export_path,
                    int8_path=Path(args.int8_out),
                    calibration_dataset=loaders.val_dataset,
                    calibration_samples=args.calibration_samples,
                    activation_dtype=args.int8_activation,
                    weight_dtype=args.int8_weight,
                )
        elif args.quantize_int8 or args.export_fp16:
            raise ValueError("--quantize_int8 and --export_fp16 require --export_onnx")
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()

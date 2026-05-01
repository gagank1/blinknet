#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data import create_dataloaders
from model import BlinkNetIR


def binary_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    logits = logits.detach().float().cpu().flatten()
    targets = targets.detach().float().cpu().flatten()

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
    cum_tp = torch.cumsum(sorted_targets, dim=0)
    ranks = torch.arange(1, len(sorted_targets) + 1, dtype=torch.float32)
    precision_at_k = cum_tp / ranks
    ap = (precision_at_k * sorted_targets).sum() / total_pos

    return {
        "acc": acc.item(),
        "precision_closed": precision.item(),
        "recall_closed": recall.item(),
        "f1_closed": f1.item(),
        "ap_closed": ap.item(),
    }


def best_f1_threshold(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[float, float]:
    best_f1 = 0.0
    best_th = 0.5

    for th in torch.linspace(0.05, 0.95, 19):
        metrics = binary_metrics_from_logits(logits, targets, threshold=float(th))
        if metrics["f1_closed"] > best_f1:
            best_f1 = metrics["f1_closed"]
            best_th = float(th)

    return best_f1, best_th


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    precision: str,
    pos_weight: torch.Tensor,
    threshold: float,
    gradient_clip_val: float,
) -> tuple[float, dict[str, float]]:
    model.train()

    total_loss = 0.0
    total_examples = 0
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True).float().view(-1)

        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, precision):
            logits = model(x).view(-1)
            loss = F.binary_cross_entropy_with_logits(
                logits,
                y,
                pos_weight=pos_weight,
            )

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

        batch_size = x.size(0)
        total_loss += loss.detach().float().item() * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().float().cpu())
        all_targets.append(y.detach().float().cpu())

    avg_loss = total_loss / max(1, total_examples)
    metrics = binary_metrics_from_logits(
        torch.cat(all_logits),
        torch.cat(all_targets),
        threshold=threshold,
    )
    return avg_loss, metrics


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    precision: str,
    pos_weight: torch.Tensor,
    threshold: float,
) -> tuple[float, dict[str, float], float, float]:
    model.eval()

    total_loss = 0.0
    total_examples = 0
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True).float().view(-1)

        with autocast_context(device, precision):
            logits = model(x).view(-1)
            loss = F.binary_cross_entropy_with_logits(
                logits,
                y,
                pos_weight=pos_weight,
            )

        batch_size = x.size(0)
        total_loss += loss.detach().float().item() * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().float().cpu())
        all_targets.append(y.detach().float().cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    metrics = binary_metrics_from_logits(logits, targets, threshold=threshold)
    best_f1, best_th = best_f1_threshold(logits, targets)
    avg_loss = total_loss / max(1, total_examples)
    return avg_loss, metrics, best_f1, best_th


def export_onnx(model: nn.Module, out_path: Path, img_size: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.eval().cpu()
    model.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    dummy = torch.randn(1, 1, img_size, img_size, dtype=torch.float32).contiguous()

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logit"],
        opset_version=17,
        do_constant_folding=True,
    )

    print(f"[export] FP32 ONNX written to: {out_path}")


class CalibrationReader:
    """
    ONNX Runtime static quantization calibration reader.
    Feeds normalized NCHW float32 eye crops.
    """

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
        print(f"[quant] preprocessed ONNX written to: {preprocessed}")
    except Exception as exc:
        print(f"[quant] quant_pre_process failed; quantizing raw model. Error: {exc}")
        model_for_quant = fp32_path

    reader = CalibrationReader(
        dataset=calibration_dataset,
        max_samples=calibration_samples,
    )
    quantize_static(
        model_input=str(model_for_quant),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
    )

    print(f"[quant] INT8 QDQ ONNX written to: {int8_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_root",
        default="datasets/mlodawski_closed-open-eyes",
        help=(
            "Dataset root. For the downloaded Mlodawski dataset this should "
            "contain data/dataset_*.parquet."
        ),
    )
    parser.add_argument(
        "--dataset_format",
        choices=["auto", "imagefolder", "mlodawski"],
        default="auto",
    )
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--val_fraction", type=float, default=0.10)
    parser.add_argument("--test_fraction", type=float, default=0.0)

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
    parser.add_argument(
        "--precision",
        default="auto",
        help="auto, 32-true, 16-mixed, bf16-mixed",
    )
    parser.add_argument("--gradient_clip_val", type=float, default=1.0)

    parser.add_argument("--ckpt", default=None, help="Optional checkpoint path to load")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--export_onnx", default=None, help="Optional output path for FP32 ONNX")
    parser.add_argument("--quantize_int8", action="store_true")
    parser.add_argument("--int8_out", default="artifacts/blink_int8_qdq.onnx")
    parser.add_argument("--calibration_samples", type=int, default=1024)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("medium")

    device = resolve_device(args.accelerator)
    precision = resolve_precision(args.precision, device)
    pin_memory = device.type == "cuda"

    print(f"[setup] device={device} precision={precision}")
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
        pin_memory=pin_memory,
    )
    print(
        "[data] "
        f"format={loaders.dataset_format} "
        f"train={len(loaders.train_dataset)} "
        f"val={len(loaders.val_dataset)} "
        f"test={len(loaders.test_dataset) if loaders.test_dataset is not None else 0}"
    )

    model = BlinkNetIR(attention=args.attention, expand=args.expand)
    model.to(device)
    model.to(memory_format=torch.channels_last)

    if args.ckpt:
        load_checkpoint(model, Path(args.ckpt), device)

    pos_weight = torch.tensor([args.pos_weight], dtype=torch.float32, device=device)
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
        enabled=(device.type == "cuda" and precision == "16-mixed"),
    )

    best_path: Path | None = None
    if not args.ckpt and args.epochs > 0:
        best_path = train(
            model=model,
            loaders=loaders,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            precision=precision,
            pos_weight=pos_weight,
            threshold=args.threshold,
            gradient_clip_val=args.gradient_clip_val,
            epochs=args.epochs,
            checkpoint_dir=Path(args.checkpoint_dir),
            args=vars(args),
        )

        if best_path is not None:
            print(f"[train] loading best checkpoint: {best_path}")
            load_checkpoint(model, best_path, device)

    if loaders.test is not None:
        test_loss, test_metrics, test_best_f1, test_best_th = evaluate(
            model=model,
            loader=loaders.test,
            device=device,
            precision=precision,
            pos_weight=pos_weight,
            threshold=args.threshold,
        )
        print(
            "[test] "
            f"loss={test_loss:.4f} "
            f"acc={test_metrics['acc']:.4f} "
            f"f1_closed={test_metrics['f1_closed']:.4f} "
            f"ap_closed={test_metrics['ap_closed']:.4f} "
            f"best_f1={test_best_f1:.4f} "
            f"best_threshold={test_best_th:.2f}"
        )

    if args.export_onnx:
        export_path = Path(args.export_onnx)
        export_onnx(model, export_path, args.img_size)

        if args.quantize_int8:
            quantize_onnx_static(
                fp32_path=export_path,
                int8_path=Path(args.int8_out),
                calibration_dataset=loaders.val_dataset,
                calibration_samples=args.calibration_samples,
            )
    elif args.quantize_int8:
        raise ValueError("--quantize_int8 requires --export_onnx")


def train(
    model: nn.Module,
    loaders: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    precision: str,
    pos_weight: torch.Tensor,
    threshold: float,
    gradient_clip_val: float,
    epochs: int,
    checkpoint_dir: Path,
    args: dict[str, Any],
) -> Path | None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_path: Path | None = None

    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = train_one_epoch(
            model=model,
            loader=loaders.train,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            precision=precision,
            pos_weight=pos_weight,
            threshold=threshold,
            gradient_clip_val=gradient_clip_val,
        )
        val_loss, val_metrics, val_best_f1, val_best_th = evaluate(
            model=model,
            loader=loaders.val,
            device=device,
            precision=precision,
            pos_weight=pos_weight,
            threshold=threshold,
        )
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"[epoch {epoch:03d}/{epochs:03d}] "
            f"lr={lr:.6g} "
            f"train_loss={train_loss:.4f} "
            f"train_f1_closed={train_metrics['f1_closed']:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['acc']:.4f} "
            f"val_f1_closed={val_metrics['f1_closed']:.4f} "
            f"val_ap_closed={val_metrics['ap_closed']:.4f} "
            f"val_best_f1={val_best_f1:.4f} "
            f"val_best_threshold={val_best_th:.2f}"
        )

        if val_best_f1 > best_f1:
            best_f1 = val_best_f1
            best_path = checkpoint_dir / f"blink-epoch{epoch:03d}-val_best_f1{best_f1:.4f}.pt"
            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_metric=best_f1,
                args=args,
            )
            print(f"[checkpoint] saved {best_path}")

    return best_path


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_metric: float,
    args: dict[str, Any],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_metric": best_metric,
            "args": args,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )


def load_checkpoint(model: nn.Module, path: Path, device: torch.device) -> None:
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    if any(key.startswith("model.") for key in state_dict):
        state_dict = {
            key.removeprefix("model."): value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    print(f"[checkpoint] loaded {path}")


def resolve_device(accelerator: str) -> torch.device:
    if accelerator == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if accelerator == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested with --accelerator gpu, but CUDA is unavailable")
        return torch.device("cuda")
    if accelerator == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested with --accelerator mps, but MPS is unavailable")
        return torch.device("mps")
    return torch.device("cpu")


def resolve_precision(precision: str, device: torch.device) -> str:
    if precision == "auto":
        return "16-mixed" if device.type == "cuda" else "32-true"
    if precision not in ("32-true", "16-mixed", "bf16-mixed"):
        raise ValueError("precision must be one of auto, 32-true, 16-mixed, bf16-mixed")
    if device.type == "cpu" and precision == "16-mixed":
        return "32-true"
    return precision


def autocast_context(device: torch.device, precision: str):
    if precision == "16-mixed" and device.type in ("cuda", "mps"):
        return torch.autocast(device_type=device.type, dtype=torch.float16)
    if precision == "bf16-mixed" and device.type in ("cuda", "cpu", "mps"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()

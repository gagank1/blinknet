# AGENTS.md

## Scope

This file applies to the whole BlinkNet repository.

BlinkNet is a small PyTorch eye-state classifier intended for low-latency blink
detection. Keep the maintained code in the repository root unless a future
package layout is explicitly requested.

For broader game goals and conversation history, see
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). It distinguishes current behavior,
proposed integration work, and retired approaches.

## Repository Map

- `train.py`: Native PyTorch training script, metrics, checkpointing, evaluation,
  device/precision selection, optional ONNX export, and optional INT8
  quantization.
- `model.py`: BlinkNet model architecture and small attention ablations.
- `data.py`: Dataset wrappers, transforms, Mlodawski parquet integration,
  ImageFolder compatibility, and `DataLoader` construction.
- `datasets/mlodawski_closed-open-eyes/`: Local downloaded dataset. It is
  ignored by git and should not be edited or committed.
- `requirements.txt`: Python dependencies.

## Development Commands

Use the local virtual environment when available:

```bash
.venv/bin/python -m py_compile train.py model.py data.py
.venv/bin/python train.py --epochs 0 --num_workers 0 --batch_size 8 --accelerator cpu --no_wandb --test_fraction 0.0
```

Typical training command:

```bash
.venv/bin/python train.py \
  --data_root datasets/mlodawski_closed-open-eyes \
  --dataset_format mlodawski \
  --epochs 10 \
  --batch_size 256
```

If `.venv` is unavailable, use the active Python environment after installing
`requirements.txt`.

## Architecture Guidance

- This repo favors KISS over DRY. Prefer direct, readable code over helper
  layers, wrapper types, and speculative extension points.
- Do not add abstractions, defensive branches, validation helpers, or generic
  plumbing unless the current requested behavior needs them.
- Keep training PyTorch-native. Do not introduce PyTorch Lightning unless the
  user explicitly asks for it.
- Keep model definitions in `model.py`.
- Keep dataset, transform, split, sampler, and dataloader logic in `data.py`.
- Keep orchestration, metrics, checkpointing, evaluation, and export behavior in
  `train.py`.
- WandB is the default experiment tracker for training. Keep it optional via
  `--no_wandb` / `--wandb_mode disabled`, and do not manually read or print API
  keys. Include loss/metric logging plus basic performance metrics such as step
  time and samples per second when touching training. Metrics that force device
  synchronization must be gated behind `--heavy_metrics_freq`; `0` disables
  them.
- Keep the `tqdm` progress bar optional via `--no_progress`.
- Default precision is `32-true`; precision strings map directly to
  `torch.dtype` values in `train.py`.
- Keep `channels_last` limited to CUDA. MPS backward currently fails with
  `channels_last` for this model, so MPS should use the default contiguous
  layout.
- Keep non-blocking tensor transfers limited to CUDA. MPS label transfers have
  shown corruption with `non_blocking=True` in this training loop.
- Preserve the model input contract: normalized grayscale tensors shaped
  `N x 1 x 64 x 64`.
- The model returns raw logits. Apply sigmoid outside the model for
  probabilities.

## Dataset Guidance

The primary dataset is the downloaded HuggingFace-style parquet dataset:

```text
datasets/mlodawski_closed-open-eyes/data/dataset_*.parquet
```

Each parquet row includes:

- `Image_data.file`: image bytes.
- `Label`: `open_eyes` or `closed_eyes`.
- `Left_eye_react` and `Right_eye_react`: eye boxes as `[x, y, width, height]`.

`data.py` intentionally turns each row into two examples by cropping the left
and right eye boxes. Preserve the label mapping unless the user asks for a
different target definition:

- `closed_eyes -> 1.0`
- `open_eyes -> 0.0`

The old ImageFolder-style path remains supported for compatibility:

```text
root/train/open
root/train/closed
root/val/open
root/val/closed
```

## Validation Baseline

Before handing off code changes, run:

```bash
.venv/bin/python -m py_compile train.py model.py data.py
.venv/bin/python train.py --epochs 0 --num_workers 0 --batch_size 8 --accelerator cpu --no_wandb --test_fraction 0.0
```

If dataset behavior, transforms, cropping, metrics, or the training loop changed,
also run a tiny train/eval pass or one short epoch as appropriate. Mention any
validation that was not run.

If MPS or CUDA is available and training code changed, also run a tiny
accelerator-backed training pass over a small subset. Do not rely only on CPU
checks for training-loop changes.

## Generated And Ignored Files

Do not edit or commit generated/local artifacts:

- `.venv/`
- `datasets/`
- `__pycache__/`
- `.pytest_cache/`
- `checkpoints/`
- `artifacts/`
- `wandb/`

Avoid creating large exported assets unless the user asks for them.

## Code Style

- Prefer straightforward typed Python over broad framework abstractions.
- Keep edits scoped to the requested behavior.
- Use deterministic seeds where the training/data split path already exposes
  one.
- Avoid adding runtime dependencies unless they materially simplify a requested
  feature.
- If ONNX or INT8 behavior is touched, remember that ONNX export needs `onnx`
  and INT8 quantization needs `onnxruntime`.

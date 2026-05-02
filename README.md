# BlinkNet

A tiny CNN inspired by MobileNet v2/v3. Designed to run ultra-low latency
real-time blink detection on mobile device CPUs.

## Project Layout

- `model.py`: BlinkNet architecture.
- `data.py`: Dataset wrappers, transforms, and PyTorch `DataLoader` creation.
- `train.py`: Native PyTorch training loop, checkpointing, evaluation, and optional ONNX export.

The training code is intentionally PyTorch-native. PyTorch Lightning is not
used.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

The default training path expects the downloaded
`MichalMlodawski/closed-open-eyes` parquet dataset at:

```bash
datasets/mlodawski_closed-open-eyes/data/dataset_*.parquet
```

Each parquet row contains a full face image, left/right eye boxes, and a
`Label` of `open_eyes` or `closed_eyes`. `data.py` turns each row into two
examples by cropping the left and right eye boxes, resizing each crop to
`64x64`, converting to grayscale, and mapping labels as:

- `closed_eyes` -> `1.0`
- `open_eyes` -> `0.0`

## Training

```bash
python train.py \
  --data_root datasets/mlodawski_closed-open-eyes \
  --dataset_format mlodawski \
  --epochs 10 \
  --batch_size 256
```

The script automatically uses MPS, CUDA, or CPU unless `--accelerator` is set.
Checkpoints are written to `checkpoints/`.

Training logs to the console with Python logging and shows a per-epoch `tqdm`
progress bar with the current batch step, total training steps, current loss,
running loss, learning rate, and samples per second. WandB is enabled by default
with project `blinknet`; it uses your existing WandB login or environment
variables. WandB also tracks step time, per-step throughput, train/validation
wall time, and train/validation samples per second. Synchronized per-step
accelerator timing is collected every 20 steps by default; disable it with
`--heavy_metrics_freq 0` or change the interval with `--heavy_metrics_freq N`.

The default precision is `32-true`. Override it with:

```bash
python train.py --precision bf16-mixed
```

`channels_last` is used only on CUDA. MPS uses the default contiguous layout
because this model's MPS backward path currently fails with `channels_last`.

Disable WandB for local smoke tests:

```bash
python train.py --no_wandb
```

Run WandB offline or choose a custom run name:

```bash
python train.py --wandb_mode offline --wandb_run_name local-debug
```

Disable the progress bar when capturing logs:

```bash
python train.py --no_progress
```

By default, the parquet dataset is split into 90% train, 5% validation, and 5%
test. Override the split fractions when needed:

```bash
python train.py --val_fraction 0.10 --test_fraction 0.0
```

## Validation

Compile the Python files and run a quick loader smoke test without training:

```bash
python -m py_compile train.py model.py data.py
python train.py --epochs 0 --num_workers 0 --batch_size 8 --accelerator cpu --no_wandb --test_fraction 0.0
```

For a tiny end-to-end training check, run a short CPU pass with a small batch.
Use a full run only when you are ready to spend the time over the whole dataset.

```bash
python train.py --epochs 1 --batch_size 32 --num_workers 0 --accelerator cpu --no_wandb
```

When MPS or CUDA is available and training-loop code changes, also run a tiny
accelerator-backed subset check rather than relying only on CPU validation.

## Export

ONNX export is optional:

```bash
python train.py --ckpt checkpoints/example.pt --export_onnx artifacts/blink_fp32.onnx
```

INT8 ONNX quantization additionally requires `onnxruntime`.

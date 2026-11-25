# BlinkNet

A tiny CNN inspired by MobileNet v2/v3. Designed to run ultra-low latency
real-time blink detection on mobile device CPUs.

See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the Flappy Nerd game goals,
deployment measurements, and model decisions.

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

Flappy Nerd ships the FP32 ONNX export from checkpoint `blink-epoch001-val_best_f10.9942.pt`.
The game passes both eyes in one batch to single-threaded ONNX Runtime Web WASM.
To export a checkpoint without training, run

```bash
.venv/bin/python train.py --ckpt checkpoints/blink-epoch001-val_best_f10.9942.pt \
  --epochs 0 --accelerator cpu --no_wandb --test_fraction 0 \
  --export_onnx artifacts/blinknet-fp32.onnx
```

For a CPU WASM comparison, export FP32 and calibrated unsigned-activation,
signed-weight models from the same checkpoint:

```bash
.venv/bin/python train.py --ckpt checkpoints/example.pt --epochs 0 --accelerator cpu --no_wandb \
  --export_onnx artifacts/blinknet-fp32.onnx --quantize_int8 --int8_activation uint8 \
  --int8_out artifacts/blinknet-u8s8.onnx
```

The ONNX models accept float32 `N × 1 × 64 × 64` inputs and return `N` raw
logits. The quantized model uses validation crops for calibration and preserves
the float32 input and output interface. Omit `--int8_activation uint8` to export
with signed activations.

Pass `--export_fp16 artifacts/blinknet-fp16.onnx` alongside `--export_onnx` to
also write an FP16 model with float32 input and output. For the 8-bit matrix, use
`--int8_activation uint8 --int8_weight int8` for U8S8, `--int8_activation int8
--int8_weight int8` for S8S8, and `--int8_activation uint8 --int8_weight uint8`
for U8U8. Choose a distinct `--int8_out` path for each pair.

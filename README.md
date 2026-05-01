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
  --epochs 25 \
  --batch_size 256
```

The script automatically uses MPS, CUDA, or CPU unless `--accelerator` is set.
Checkpoints are written to `checkpoints/`.

To keep a separate test split, set `--test_fraction`, for example:

```bash
python train.py --test_fraction 0.05
```

## Validation

Compile the Python files and run a quick loader smoke test without training:

```bash
python -m py_compile train.py model.py data.py
python train.py --epochs 0 --num_workers 0 --batch_size 8 --accelerator cpu
```

For a tiny end-to-end training check, run a short CPU pass with a small batch.
Use a full run only when you are ready to spend the time over the whole dataset.

```bash
python train.py --epochs 1 --batch_size 32 --num_workers 0 --accelerator cpu
```

## Export

ONNX export is optional:

```bash
python train.py --ckpt checkpoints/example.pt --export_onnx artifacts/blink_fp32.onnx
```

INT8 ONNX quantization additionally requires `onnxruntime`.

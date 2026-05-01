# BlinkNet

A tiny CNN inspired by MobileNet v2/v3. Designed to run ultra-low latency
real-time blink detection on mobile device CPUs.

## Project Layout

- `model.py`: BlinkNet architecture.
- `data.py`: Dataset wrappers, transforms, and PyTorch `DataLoader` creation.
- `train.py`: Native PyTorch training loop, checkpointing, evaluation, and optional ONNX export.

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

For a quick loader smoke test without training:

```bash
python train.py --epochs 0 --num_workers 0 --batch_size 8 --accelerator cpu
```

ONNX export is optional:

```bash
python train.py --ckpt checkpoints/example.pt --export_onnx artifacts/blink_fp32.onnx
```

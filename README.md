# BlinkNet

BlinkNet is a **34,097-parameter PyTorch model** that estimates whether an eye is closed. It powers [Blinky Bird](https://bird.kaushikcodes.com/), a browser game you control by blinking.

[Play the game](https://bird.kaushikcodes.com/) · [Game source](https://github.com/gagank1/Flappy-Nerd) · [Trained ONNX model](https://github.com/gagank1/Flappy-Nerd/blob/master/web-pixi/src/assets/blinknet-fp32.onnx) · [Design and benchmarks](PROJECT_CONTEXT.md)

## About the model

The game has to find a face, crop both eyes, and decide whether to flap while the next camera frame is arriving. BlinkNet keeps the classification step small with five inverted residual blocks, depthwise convolutions, and global average pooling. The browser runs both eyes together on a single WebAssembly thread.

In a [60 FPS Safari run on one iPhone](https://github.com/gagank1/Flappy-Nerd/tree/master/web-pixi#iphone-camera-findings), median classification time was **0.4 ms for both eyes**. Face localization took 6.1 ms. The game handles the timing of a blink separately so a sustained closure produces only one flap.

| Interface | Value |
| --- | --- |
| Input `input` | Float32 grayscale eye crops, shape `N × 1 × 64 × 64` |
| Normalization | Divide pixels by 255, subtract 0.5, then divide by 0.5 |
| Output `logit` | One raw logit per eye, shape `N` |
| Interpretation | `sigmoid(logit)` estimates the probability of a closed eye |

The [browser implementation](https://github.com/gagank1/Flappy-Nerd/tree/master/web-pixi/src) handles face detection, cropping, and the transition from open to closed eyes. This repository contains the [model](model.py), [data pipeline](data.py), and [training and export script](train.py).

## Quick start

Use Python 3.14 for the tested setup. From the repository root, create a virtual environment and verify the model interface with two synthetic eye crops.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python - <<'PY'
import torch
from model import BlinkNetIR

model = BlinkNetIR().eval()
with torch.inference_mode():
    logits = model(torch.zeros(2, 1, 64, 64))
print(logits.shape)  # torch.Size([2])
PY
```

This checks the architecture with random weights. To try the trained classifier immediately, [play Blinky Bird](https://bird.kaushikcodes.com/) or use the [FP32 export](https://github.com/gagank1/Flappy-Nerd/blob/master/web-pixi/src/assets/blinknet-fp32.onnx) with ONNX Runtime.

## Training data

BlinkNet was trained using [Closed Open Eyes by Michal Mlodawski](https://huggingface.co/datasets/MichalMlodawski/closed-open-eyes), available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). Download the Parquet files separately. Allow about 4 GB for the download plus space for the dataset cache.

```bash
hf download MichalMlodawski/closed-open-eyes --repo-type dataset \
  --include 'data/dataset_*.parquet' --local-dir datasets/mlodawski_closed-open-eyes
```

Each face supplies two eye crops with the same label. Closed eyes map to `1.0` and open eyes to `0.0`. The default split assigns 90% of **rows** to training, 5% to validation, and 5% to testing before cropping. This keeps both eyes from one image together. Different images of the same person may still appear in multiple splits.

For an ImageFolder dataset, put eye crops in `train/open`, `train/closed`, `val/open`, and `val/closed` under your data root. Pass `--dataset_format imagefolder --data_root PATH`. A matching `test/` directory is optional.

## Train and evaluate

First check that the loaders can read the dataset. Then train for ten epochs and export the checkpoint with the lowest validation loss.

```bash
python -m py_compile train.py model.py data.py
python train.py --epochs 0 --num_workers 0 --batch_size 8 --accelerator cpu --no_wandb --test_fraction 0.0

python train.py --epochs 10 --batch_size 256 --no_wandb \
  --export_onnx artifacts/blinknet-fp32.onnx
```

The script chooses MPS, CUDA, or CPU automatically and defaults to FP32. Checkpoints go to `checkpoints/`. Evaluation reports accuracy, closed-eye precision, recall, F1, and average precision. Use validation data for threshold selection and reserve the test set for final evaluation.

**Experiment tracking** is enabled by default. The commands above use `--no_wandb` to keep runs local. Omit it to log configuration, metrics, throughput, and the best checkpoint to the `blinknet` Weights & Biases project. Use `--wandb_mode offline` for offline tracking.

| Option | Effect |
| --- | --- |
| `--accelerator cpu`, `mps`, or `gpu` | Select a device explicitly. The GPU option selects CUDA. |
| `--precision bf16-mixed` or `16-mixed` | Enable mixed precision on compatible hardware. |
| `--heavy_metrics_freq 0` | Disable synchronized step timing, collected every 20 steps by default. |
| `--no_progress` | Hide the per-epoch progress bar. |
| `--attention se` or `spatial` | Train an attention variant. Use the same option when loading its checkpoint. |

## Export an existing checkpoint

Set `CKPT` to the path of a trusted checkpoint from your own run. The script still initializes the data loaders when training is skipped. Static INT8 calibration uses up to 1,024 validation crops by default.

```bash
python train.py --ckpt "$CKPT" --epochs 0 --accelerator cpu --no_wandb \
  --test_fraction 0 --export_onnx artifacts/blinknet-fp32.onnx \
  --export_fp16 artifacts/blinknet-fp16.onnx \
  --quantize_int8 --int8_activation uint8 --int8_weight int8 \
  --int8_out artifacts/blinknet-u8s8.onnx
```

All three exports retain float32 inputs and outputs with a dynamic batch dimension. For S8S8 or U8U8, set both integer types to `int8` or `uint8` and choose a distinct output path. See [why the game uses FP32 on WebAssembly](PROJECT_CONTEXT.md#why-the-game-ships-fp32-wasm) for the measured tradeoffs.

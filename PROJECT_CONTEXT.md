# BlinkNet design and evaluation

[Blinky Bird](https://bird.kaushikcodes.com/) runs face detection, eye classification, and blink detection in the browser. The goal is to translate a blink into a flap with low latency on a phone. The [game implementation and Safari measurements](https://github.com/gagank1/Flappy-Nerd/tree/master/web-pixi#iphone-camera-findings) describe the complete pipeline.

## Model architecture

The default [BlinkNetIR](model.py) has 34,097 trainable parameters. A stride-2, 3 × 3 convolution maps a grayscale crop to 16 channels, followed by batch normalization and ReLU6. Five inverted residual blocks use output channels `24 → 32 → 48 → 48 → 64` and strides `2, 2, 2, 1, 1`.

Each block expands the channel count by a factor of two with a 1 × 1 convolution, applies a 3 × 3 depthwise convolution, and projects back with a linear 1 × 1 convolution. The first two stages use batch normalization and ReLU6. A residual connection adds the input when the shape and stride permit it. Optional squeeze-and-excitation or spatial attention precedes global average pooling and a single-output linear layer.

Training uses binary cross-entropy with logits and optional positive-class weighting. The label is 1 for closed eyes and 0 for open eyes. Inference applies sigmoid outside the model.

## Matching eye crops across Python and the browser

[Training](data.py) uses eye rectangles from [Closed Open Eyes](https://huggingface.co/datasets/MichalMlodawski/closed-open-eyes). Each crop is centered on the annotated box with side length `max(width, height, 32) × 2.4` before clipping to the image boundary. The loader converts the crop to grayscale, resizes to 64 × 64, and normalizes with mean and standard deviation of 0.5.

Training adds random flips, small affine transforms, brightness and contrast changes, blur, and random erasing. Evaluation uses deterministic preprocessing.

BlazeFace supplies eye centers in the browser. Across 5,200 sampled annotations, the median ratio of eye width to inter-eye distance was 0.434. The [browser cropper](https://github.com/gagank1/Flappy-Nerd/blob/master/web-pixi/src/eye-crop.ts) uses that ratio to estimate eye width and applies the same 32-pixel floor and 2.4× expansion. The [browser tests](https://github.com/gagank1/Flappy-Nerd/blob/master/web-pixi/tests/blink.spec.ts) compare the normalized tensors with Python reference values, including crops at image boundaries.

## Turning eye scores into a flap

Both eyes must first have a closed probability below 0.30. A fresh frame with both probabilities at or above 0.925 triggers one flap. Another flap requires reopening both eyes and waiting out a 250 ms cooldown. Tracking loss or a gap longer than 150 ms disarms the detector.

The [blink gate](https://github.com/gagank1/Flappy-Nerd/blob/master/web-pixi/src/blink.ts) uses a higher threshold than the default 0.50 used for per-eye evaluation. A false positive in the game can end a run.

## Why the game ships FP32 WASM

The game scores both eyes in one call with shape `2 × 1 × 64 × 64`. The classifier needs to return CPU-readable scores. The following Safari tests compared the time for that call, including the cost of getting the results back.

| Experiment | Configuration | Median classification time |
| --- | --- | ---: |
| 30 FPS video callbacks | FP32, single-threaded WebAssembly | 0.58 ms |
| 30 FPS video callbacks | FP32, WebGPU | 3.22 ms |
| Warm thread-count comparison | FP32, one thread | 0.64 ms |
| Warm thread-count comparison | FP32, two threads | 0.36 ms |
| Warm thread-count comparison | U8S8, one thread | 0.66 ms |

Capture scheduling varied enough across test blocks to change which backend appeared fastest in a whole-pipeline replay. The game uses one WebAssembly thread given the small absolute saving from a second thread.

U8S8 uses unsigned 8-bit activations and signed 8-bit weights. The ONNX Runtime Web 1.31.1 WebAssembly trace showed fixed-SIMD dot products for pointwise convolutions and a separate widening multiply/add path for depthwise convolutions. The WebGPU trace showed dequantization, floating-point convolution, and CPU fallback. At a 0.50 probability cutoff, U8S8 and FP32 agreed on 12,651 of 12,656 validation eye crops. This measures agreement between exports, not accuracy against the labels.

## Training and export notes

The [training script](train.py) uses the default FP32 matmul policy. It limits channels-last layout and non-blocking transfers to CUDA. Earlier MPS runs encountered backward failures with channels-last layout and label corruption with non-blocking transfers.

The ONNX exporter targets opset 18 with a dynamic batch dimension and embedded weights. It omits PyTorch stack traces, which can include local file paths. FP16 and static 8-bit QDQ exports retain float32 inputs and outputs. Quantization uses per-channel weights and MinMax calibration with up to 1,024 validation crops by default.

## What the tests establish

The row-level split keeps the two eyes from one photo together. It does not guarantee separate subjects or sessions. An independent test set would help measure performance across lighting, eyewear, gaze, motion blur, and partial closures.

- **Per-eye classification** can be evaluated with closed-class precision, recall, F1, and average precision.
- **Game controls** need event-level checks for missed blinks, duplicate flaps, false flaps per minute, and median and p95 latency.

The November 2026 phone tests used one player and one iPhone. They establish camera cadence and latency from a triggering frame on that setup. The 60 FPS run did not measure physical eyelid onset or display scanout.

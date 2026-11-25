# Flappy Nerd Blink — project context

BlinkNet supplies the eye-state classifier for Flappy Nerd. Training runs in PyTorch. During gameplay the front camera, face detector, classifier, and jump gate all run locally in the browser. The game targets low input latency on iPhone Safari and also supports compatible desktop browsers. PixiJS handles rendering and prefers WebGPU with a WebGL fallback. [Game implementation and iPhone measurements](https://github.com/gagank1/Flappy-Nerd/tree/master/web-pixi#iphone-camera-findings)

## Verified current BlinkNet implementation

The existing project folder contains the classifier training repository. Its maintained files are `model.py`, `data.py`, and `train.py` in the root.

| Area | Current behavior |
| --- | --- |
| Model | `BlinkNetIR`, a small MobileNetV2-like inverted-residual CNN |
| Input | Grayscale, normally `N × 1 × 64 × 64`, normalized with mean `0.5` and standard deviation `0.5` |
| Labels | Closed eye = `1.0`; open eye = `0.0` |
| Output | One raw logit per eye; sigmoid is applied outside the model |
| Training | Native PyTorch, binary cross-entropy with logits; optional positive-class weighting |
| Default precision | `32-true` / FP32 |
| Attention | None by default; optional `se` and `spatial` variants |
| Data | Local `MichalMlodawski/closed-open-eyes` parquet files |
| Export | FP32 ONNX, optional FP16 conversion and static 8-bit QDQ quantization |

### Model architecture

The stem is a stride-2, 3×3 convolution from one channel to 16, followed by BatchNorm and ReLU6. Five inverted-residual blocks use output channels `24 → 32 → 48 → 48 → 64` and strides `2, 2, 2, 1, 1`. Default expansion is `2`.

Each block has a 1×1 expansion, a 3×3 depthwise convolution, and a linear 1×1 projection, with BatchNorm and ReLU6 in the expansion/depthwise stages. A residual connection is used when shape and stride permit. Optional attention comes near the end, followed by global average pooling and a single-output linear layer.

### Data and preprocessing

The default dataset location is `datasets/mlodawski_closed-open-eyes/data/dataset_*.parquet`. Each row supplies image bytes, an open/closed label, and left/right eye rectangles. The loader creates two examples per row.

Current crops are centered on the supplied eye boxes and expanded into square regions. The side length before image-boundary clipping is `max(box_width, box_height, 32) × crop_scale`; the default crop scale is `2.4`. Each crop is converted to grayscale, resized to 64×64, converted to a tensor, and normalized. Browser preprocessing must reproduce the meaningful parts of this crop and normalization contract.

Training adds flips, small affine changes, brightness/contrast jitter, blur, and random erasing. Evaluation uses deterministic preprocessing. ImageFolder datasets remain supported for compatibility.

The parquet split defaults to 90% training, 5% validation, and 5% test. **Rows are split before creating the two eye examples**, keeping the left and right eyes from the same row together. This is a random row split, not a verified subject- or video-disjoint split; generalization across subjects and recording sessions remains something to check.

### Training and export constraints

The current repository intentionally uses native PyTorch. The historical Lightning scripts are superseded. Device selection supports MPS, CUDA, and CPU, and WandB logging is optional.

Repository guidance limits `channels_last` and non-blocking tensor transfers to CUDA: the MPS training path encountered backward failures with the former and label-transfer corruption with the latter. Preserve these current safeguards instead of reintroducing older blanket recommendations about MPS layouts or mixed precision.

The exporter uses ONNX opset 18 and a dynamic batch dimension. It writes FP32 weights into a single file. The input is named `input` and the output `logit`. The game scores both eyes in a single call with shape `2 × 1 × 64 × 64`. Optional FP16 and calibrated 8-bit exports retain float32 input and output. Static QDQ uses per-channel weights and MinMax calibration with up to 1,024 validation crops by default.

Training uses the framework's default FP32 matmul policy. The old override was removed after MPS experiments. Its original motivation is uncertain.

## Deployed eye crops and jump policy

CPU BlazeFace supplies both eye centers. The median annotated eye width across 5,200 sampled training annotations was 0.434 times the inter-eye distance. The game uses this ratio to estimate eye width, applies the same 32-pixel floor and 2.4× expansion as training, clips to the frame, and resizes the grayscale crops to 64 × 64. Browser tests compare the normalized tensors with Python reference values, including crops at image boundaries.

Both eyes must register open (closed probability below 0.30) to arm. One fresh frame with both probabilities at or above 0.925 calls the game's jump hook. The gate consumes the closure, requires reopening, and enforces a 250 ms cooldown. Tracking loss or a gap longer than 150 ms disarms it.

## Why the game ships FP32 WASM

The live Safari classifier call includes both eyes and returns CPU-readable scores. In the 30 FPS callback comparison, median FP32 inference took 0.58 ms on single-threaded WASM and 3.22 ms on WebGPU. Capture scheduling varied across blocks, enough to change which backend appeared fastest on a whole-pipeline replay. In one warm thread-count sweep, two threads reduced FP32 inference from 0.64 to 0.36 ms. The game uses one thread given the small absolute saving.

The calibrated U8S8 export represents intermediate activations with unsigned 8-bit integers and weights with signed 8-bit integers. Scales and zero points map them to real values. The ORT Web 1.31.1 WASM trace found fixed-SIMD dot products for the pointwise convolutions and a separate widening multiply/add path for depthwise convolutions. Its single-thread median was 0.66 ms in the same sweep. The WebGPU trace showed dequantization, float convolution and CPU fallback. At a 0.50 probability cutoff, U8S8 and FP32 agreed on 12,651 of 12,656 validation eye crops. These results support shipping FP32 for this model and runtime.

## Dataset strategy and evaluation lessons

The later conversation recommended a simple three-part strategy: the Mlodawski dataset as the main training source, an independent dataset such as RT-BENE for external evaluation, and a small collection of actual browser-camera crops for threshold tuning and domain checks. Only the Mlodawski integration is verified in the current repository.

CEW, MRL, ZJU, HUST-LEBW, EyeBlink8, and other datasets appeared during exploration. They are historical options, not a requirement to assemble a large multi-dataset pipeline. Dataset availability, labeling conventions, and usage terms would need checking before adopting an additional source.

In the latest technical exchange, the user reported **over 99% validation accuracy and F1, with a 497 KB FP32 weights file**. These are user-reported results, not independently reproduced measurements. The artifact type was not specified, so file size should not be converted into a claimed parameter count or inference speed.

Evaluation should cover both levels:

- **Eye frames:** closed-class precision, recall, F1, and average precision / precision-recall behavior, with representative lighting, glasses, gaze, blur, and partial closures.
- **Game controls:** event precision/recall, false jumps per minute, missed blinks, duplicate jumps, and median/p95 detection latency after the complete temporal gate.

Keep threshold tuning separate from final test evaluation. Check duplicate images, subjects, recording sessions, and neighboring video frames across splits. Test the actual crop pipeline, including several minutes of open-eye footage while looking around and moving normally.

## Remaining measurement limits

The November 2026 phone tests used one player and one iPhone. They establish camera cadence and triggering-frame latency on that setup. Broader subject, lighting and eyewear coverage would be needed to estimate a population false-jump rate. Physical eyelid onset and display scanout were not measured at 60 FPS.

## Retired approaches retained as context

| Earlier approach | Why it appears in the history |
| --- | --- |
| Java through CheerpJ | Original route to the browser. The user observed roughly 10–20 FPS, motivating a rewrite. Retired for this project direction. |
| Rust + wgpu/WASM, including Vello | Explored for rendering performance; the user had implementation trouble and explicitly switched to PixiJS. Retired. |
| Phaser and BabylonJS | Alternatives considered while choosing a browser engine. PixiJS was the subsequent choice. |
| Native iOS/CoreML or bridge-based execution | Alternatives to an entirely browser-based experience. The user chose the browser route. |
| Lightning, ImageFolder-only starter scripts, earlier 96×96/two-block CNNs | Earlier training designs. Current native PyTorch, parquet integration, 64×64 inputs, and inverted-residual model supersede them. |

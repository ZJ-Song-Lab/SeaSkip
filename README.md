<h1 align="center">SeaSkip</h1>

<p align="center">
  <b>Cost-model-driven, out-of-graph early exit for SAR ship detection on static-graph edge NPUs</b>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Ultralytics 8.4.189" src="https://img.shields.io/badge/Ultralytics-8.4.189-111827?style=flat-square">
  <img alt="Atlas 200I DK A2" src="https://img.shields.io/badge/Board-Atlas%20200I%20DK%20A2-0B7A75?style=flat-square">
  <img alt="TinyGate 187,587 parameters" src="https://img.shields.io/badge/TinyGate-187%2C587%20params-2F855A?style=flat-square">
</p>

<p align="center">
  <img src="assets/readme/architecture.png" alt="SeaSkip architecture: a C++ AscendCL host orchestrator runs TinyGate on every patch and bypasses detector preprocessing and inference when p_empty exceeds tau" width="100%">
</p>

<p align="center">
  <sub><b>Out-of-graph early exit.</b> The CPU orchestrator runs a 187K-parameter gate on every patch; when <i>p</i><sub>empty</sub> &gt; &tau;, it bypasses the complete detector path. Both deployed models remain independent static ATC graphs.</sub>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;|&nbsp;
  <a href="#results-at-a-glance">Results</a> &nbsp;|&nbsp;
  <a href="#how-seaskip-works">Method</a> &nbsp;|&nbsp;
  <a href="#gallery">Gallery</a> &nbsp;|&nbsp;
  <a href="#reproducibility">Reproducibility</a> &nbsp;|&nbsp;
  <a href="#result-artifacts">Artifacts</a>
</p>

---

## Highlights

Maritime SAR scenes are dominated by empty water, but a static-graph edge NPU cannot branch inside its compiled graph on its own. A conventional host-side gate can also lose money if constructing its input and running it costs almost as much as the detector it avoids.

SeaSkip makes the trade-off explicit and keeps the deployed models static:

- **Decisions outside both graphs.** `gate.om` and `det.om` are compiled independently as FP16 static ATC graphs. A C++ AscendCL orchestrator runs the gate, applies softmax and the threshold on the CPU, and either launches the detector or skips its preprocessing, inference, and NMS entirely.
- **A 187,587-parameter three-state gate.** TinyGate consumes a 160×160 RGB view and predicts `empty`, `simple`, or `complex`. It is trained on 14,677 patches mined only from ship annotations, including 2,381 empty windows from HRSID borders, corners, and panoramas; no separate background-only dataset is required.
- **A cost model that includes CPU work.** Counting gate-input construction (`gprep`) as well as NPU inference reduces the complete gate path from 9.08 ms to **2.40 ms** per patch and the break-even detector-skip rate from 63.5% to **16.2%**.
- **Frozen thresholds and paired board measurements.** With `tau = 0.51` frozen on HRSID validation before test evaluation, five paired whole-stream runs at native 320×320 save **28.87%** mean wall-clock time (95% CI 21.92–35.83%) while pooled scene AP@50 changes from 0.8099 to 0.8079.

> [!IMPORTANT]
> The exit decision lives **outside both compiled OMs**. No dynamic control flow is required inside an ATC graph, and the detector graph and its weights are unchanged between always-on and SeaSkip runs.

---

## Results at a glance

Headline numbers use the final **v4 TinyGate** and an **FP16 YOLO11n** detector. In the primary protocol, the threshold is frozen on HRSID validation, then five paired `detonly` vs. `skip` whole-stream runs are measured on the same Atlas 200I DK A2, alternating run order by round.

| Dataset (native 320×320) | Scenes / patches | GT-empty | Skipped | Detector-only (ms/scene) | SeaSkip (ms/scene) | Saving, mean [95% CI] | Pooled scene AP@50 (full → SeaSkip) |
|:---|---:|---:|---:|---:|---:|---:|:---:|
| **HRSID test** | 1,962 / 17,658 | 66.32% | 61.37% | 171.46 ± 1.96 | 121.99 ± 10.31 | **28.87%** [21.92, 35.83] | 0.8099 → 0.8079 |
| **RSDD-SAR test** (zero-shot) | 2,000 / 8,000 | 46.30% | 42.32% | 73.56 ± 4.44 | 66.26 ± 1.38 | **9.60%** [0.92, 18.29] | 0.1377 → 0.1379 |

<p><sub>Latency is external whole-stream wall time per scene, including model loading, in-process warm-up, host processing, and teardown. Values are mean ± sample SD over five paired rounds; intervals are two-sided 95% <i>t</i> intervals. RSDD-SAR uses HRSID-trained weights, HRSID-validation-frozen thresholds, and rotated annotations converted to horizontal envelopes, with no retraining or threshold tuning.</sub></p>

| Skip safety at the frozen threshold | HRSID test | RSDD-SAR test |
|:---|---:|---:|
| Skipped patches | 10,836 (61.37%) | 3,386 (42.32%) |
| False-skipped patches | 191 | 244 |
| Unique GT matches lost vs. Full | 15 of 4,576 (0.33%; 12 / 1,962 scenes) | 1 of 781 (0.13%; 1 / 2,000 scenes) |
| Pooled AP@50:95, Full → SeaSkip | 0.5258 → 0.5245 | 0.0392 → 0.0393 |
| Macro AP@50, Full → SeaSkip | 0.9057 → 0.9036* | 0.2823 → 0.2814 |

<p><sub>Scene AP uses the accuracy protocol (score 0.001, patch NMS IoU 0.45, at most 300 boxes per patch, cross-window NMS IoU 0.45, match IoU 0.50); unique-GT-loss counts use the score-0.25 output operating point. *HRSID macro AP@50 is over the 1,961 GT-bearing scenes. HRSID validation was also used for checkpoint selection; test scenes remain held out. RSDD-SAR round-level savings are 15.44%, 12.33%, 12.24%, 10.51%, and −2.50%; the last round is slower with SeaSkip, and absolute RSDD accuracy is low, so this is not a zero-accuracy-loss claim.</sub></p>

> [!NOTE]
> The five-run intervals quantify repeatability on one board and one fixed stream; they are not a cross-device variance estimate. Controlled-sparsity replay (for example, 43.02% projected saving on a constructed 90%-empty 320-pixel stream) is reported separately from directly measured whole-stream runs.

### The cost model that drove the design

For a stream with detector-skip rate `r`, the no-gate baseline pays decode + detector preprocessing + detector inference on every patch. SeaSkip pays gate-input construction and gate inference on every patch, then runs the detector on the remaining `1 - r` fraction:

$$
T_{\mathrm{base}} = T_{\mathrm{dec}} + T_{\mathrm{prep}} + T_{\mathrm{det}},
\qquad
T_{\mathrm{skip}}(r) = T_{\mathrm{dec}} + T_{\mathrm{gprep}} + T_{\mathrm{gate}} + (1-r)\bigl(T_{\mathrm{prep}} + T_{\mathrm{det}}\bigr)
$$

$$
S(r) = r\bigl(T_{\mathrm{prep}} + T_{\mathrm{det}}\bigr) - \bigl(T_{\mathrm{gprep}} + T_{\mathrm{gate}}\bigr),
\qquad
r^{*} = \frac{T_{\mathrm{gprep}} + T_{\mathrm{gate}}}{T_{\mathrm{prep}} + T_{\mathrm{det}}}.
$$

| Gate version | Gate input | Gate path (ms/patch) | Break-even skip rate `r*` |
|:---|:---|---:|---:|
| v1 — YOLO11n-cls | 640×640 RGB | 9.08 | 63.5% |
| v2 — TinyGate | 640×640 RGB | 5.16 | 36.8% |
| v3 — TinyGate | 160×160, 4×4 block average | 6.38 | 36.2% |
| **v4 — TinyGate** | **160×160, stride-4 sampling** | **2.40** (1.79 `gprep` + 0.61 NPU) | **16.2%** |

<p><sub>Measured on the 7,848-patch 640×640 HRSID test stream across the four design iterations. For v4, the detector preprocessing and inference path costs 14.81 ms/patch, so the break-even skip rate is 2.40 / 14.81 = 16.2%. The native-320 stream (66.32% GT-empty; 61.37% skipped) is far past break-even; the 640-pixel design stream sits closer to it (17.57% GT-empty; 19.22% skipped under argmax).</sub></p>

### Frozen-threshold protocol

- **Decision rule.** Skip iff `float32(p_empty) > float32(tau)`. The rule does not require `empty` to be the argmax class; `tau = 1` disables all positive-probability skips.
- **Calibration grid.** 55 candidates: 0.50, 0.51, …, 0.99 plus 0.995, 0.999, 0.9995, 0.9999, and 1.0.
- **Eligibility and tie-breaking.** On HRSID validation scenes only, keep thresholds with zero additional unique-GT loss and pooled scene AP@50 drop ≤ 0.005 vs. Full; then maximize skipped fraction, minimize AP drop, maximize output recall, and maximize `tau`.
- **Frozen operating points.** `tau_320 = 0.51` and `tau_640 = 0.72` are locked before HRSID test evaluation. The same HRSID-trained models and `tau_320 = 0.51` are applied unchanged to RSDD-SAR.

### Wide-area functional check (host only)

On the original 24,000×16,000 LS-SSDD scene 01 (536 horizontal-box ships), 3,750 non-overlapping native-320 windows are 92.11% GT-empty. With both frozen ONNX models and `tau = 0.51`, SeaSkip skips 2,502 windows (66.72%) on the host; AP@50 changes from 0.0181 to 0.0184 and R@50 stays 0.1026. This is a host functional evaluation, **not** a board latency measurement, and its low absolute accuracy reflects detector domain shift.

---

## How SeaSkip works

<p align="center">
  <img src="assets/readme/pipeline.png" alt="SeaSkip execution pipeline: decode, gate input construction, gate.om, CPU softmax and skip decision, then conditional detector preprocessing, det.om and NMS" width="460">
</p>

### 1. Three-state supervision from ship annotations

Slide 640×640 windows with stride 160 over HRSID and SSDD training/validation images. A window is labeled from its ground-truth ships and scene tag:

$$
\ell(W)=\begin{cases}
\text{empty} & n=0,\\
\text{simple} & 1\le n\le 5 \;\wedge\; s_{\min}\ge 32\;\text{px} \;\wedge\; \text{offshore},\\
\text{complex} & \text{otherwise}.
\end{cases}
$$

This yields **14,677 training patches** (2,381 empty / 16.2%, 3,559 simple / 24.2%, 8,737 complex / 59.5%) and **821 validation patches** (128 / 186 / 507). All empty patches come from HRSID borders, corners, and panorama tiles; SSDD contributes inshore/offshore difficulty tags so the gate learns that nearshore clutter is *complex*, not empty.

<p align="center">
  <img src="assets/readme/gate_labels.jpg" alt="Sliding-window gate label construction: empty, simple and complex windows from HRSID, with 14,677 training patch class shares" width="100%">
</p>
<p align="center"><sub><b>Labels from ship-only annotations.</b> Sliding windows produce empty, simple, and complex patches without a separate background-image collection. Bars show class shares across 14,677 SSDD and HRSID training patches.</sub></p>

### 2. TinyGate: 187,587 parameters, raw logits

TinyGate is a small depthwise-separable CNN: a 7×7 convolution stem followed by four depthwise 3×3 / pointwise 1×1 blocks (32→64→128→256→512 channels), global average pooling, and a linear layer to three logits. The v4 input is a **160×160 RGB/255** decimated view (stride 4 from 640-pixel crops during training; stride 2 from native-320 test windows). It predicts raw logits; softmax is always applied on the CPU so the exported ONNX output and the C++ runtime share one exact protocol.

| Training recipe | Value |
|:---|:---|
| Optimizer / schedule | AdamW, lr `3e-4`, weight decay `0.01`, cosine annealing, 20 epochs |
| Batch / augmentation | 24; random horizontal and vertical flips |
| Loss | Cross-entropy with label smoothing `0.05` |
| Output / export | 3 raw logits; ONNX opset 13, input `images [1, 3, 160, 160]`, output `output0 [1, 3]` |
| Validation | 84.29% top-1; 0.891 empty recall; 0.0289 false-skip rate |

### 3. Host-side orchestration and static subgraphs

The evaluator decodes each JPEG once, constructs the 160×160 gate input, runs `gate.om`, applies CPU softmax, and branches **after** both graphs have returned. The gate path is `decode → gprep → gate`; the conditional path is `prep → det → NMS`. A skip bypasses the complete detector path and emits no boxes. The board evaluator exposes four modes for reproducible comparisons:

| Mode | Gate path | Detector path | Purpose |
|:---|:---|:---|:---|
| `gate` | Yes | No | Gate-only latency and decision audit |
| `detonly` | No | Yes | Always-on detector reference with no gate overhead |
| `full` | Yes | Always | Gate + detector reference for quality and accuracy |
| `skip` | Yes | Conditional | SeaSkip: run detector iff `p_empty <= tau` (or non-empty argmax when `tau < 0`) |

The C++ CLI supports both native windows:

```text
./seaskip_eval gate.om det.om patches_dir out.csv [gate|full|skip|detonly] [patch=640] [empty_threshold=-1]
```

### 4. Validation-frozen threshold

<p align="center">
  <img src="assets/readme/threshold_calibration.png" alt="HRSID threshold calibration schematic: patches ordered by p_empty with feasible thresholds, selected tau-star maximizing skips subject to safety constraints" width="100%">
</p>
<p align="center"><sub><b>Threshold calibration.</b> Squares represent patches ordered by <i>p</i><sub>empty</sub>; dots represent ships. Among feasible thresholds, &tau;* skips the most patches while preserving the validation safety constraints. The operating point is frozen before test evaluation.</sub></p>

---

## Gallery

Selected panels from the paper, generated from the repository's analysis scripts and copied to `assets/readme/` at GitHub-friendly resolution. Panels that diagnose the 640-pixel design-iteration stream are labeled as such; all headline timing and AP numbers in this README use the native 320×320 frozen-threshold protocol.

### Scene sparsity becomes skipped detector calls

<p align="center">
  <img src="assets/readme/scene_heatmap.jpg" alt="Gate empty probability over overlapping HRSID windows for mixed content, a ship-dense scene, and an open-water scene" width="100%">
</p>
<p align="center"><sub><b>From open water to ship-dense harbour.</b> Empty probability <i>p</i><sub>empty</sub> over overlapping windows. Solid green borders mark windows whose detector ran; dashed orange borders mark skipped windows; red marks ground-truth ships.</sub></p>

<p align="center">
  <img src="assets/readme/output_showcase.jpg" alt="SeaSkip on a mixed HRSID scene: input, gate belief, execution decision, output detections, and a 220 by 220 detection zoom" width="100%">
</p>
<p align="center"><sub><b>One mixed scene, end to end.</b> The gate skips two of four windows, cutting detector calls in half. The rightmost panel enlarges the marked region and shows detections with confidence scores.</sub></p>

### What changes near shore and offshore

<p align="center">
  <img src="assets/readme/domain_showcase.jpg" alt="SeaSkip decisions and detections in a dense harbour, sparse offshore traffic, and open water" width="76%">
</p>
<p align="center"><sub><b>Nearshore versus offshore behaviour.</b> Top: dense harbour, all four windows executed. Middle: sparse offshore traffic, two of four windows skipped. Bottom: open water, three of four windows skipped. Green borders mark executed windows; dashed orange borders mark skipped windows.</sub></p>

<p align="center">
  <img src="assets/readme/feature_heatmap.png" alt="Heatmaps of mean p_empty, argmax skip rate, and fraction of ship-bearing patches by intensity and log texture" width="100%">
</p>
<p align="center"><sub><b>Where the gate finds empty water.</b> Mean <i>p</i><sub>empty</sub>, argmax skip rate, and fraction of ship-bearing patches as functions of patch intensity and log texture on HRSID.</sub></p>

### Same-input detector comparison

<p align="center">
  <img src="assets/readme/sota_qualitative.jpg" alt="Qualitative comparison of YOLOv8n, RT-DETR-L, always-on YOLO11n, and SeaSkip on four HRSID patches" width="100%">
</p>
<p align="center"><sub><b>Selected detectors on four HRSID patches.</b> Always-on and SeaSkip share the same FP16 YOLO11n on the board; the gate only removes windows predicted to be empty. Green: true positive; magenta: false positive; yellow/orange: false negative; blue outline: skipped detector run.</sub></p>

### Learned gate versus CA-CFAR

<p align="center">
  <img src="assets/readme/cfar_compare.jpg" alt="SeaSkip and a tuned CA-CFAR prescreener on two HRSID scenes, showing input, SeaSkip output, CA-CFAR statistic, and CA-CFAR decision" width="100%">
</p>
<p align="center"><sub><b>Learned gate versus a classical prescreener.</b> On the 640-pixel stream, CA-CFAR costs 7.87 ms per patch on the board CPU versus 0.61 ms NPU inference for TinyGate, and its tuned operating point is 3.3× slower than the complete 2.40 ms gate path. In the upper scene it misses dim ships; in the lower scene it runs the detector on three empty windows while SeaSkip executes only the ship-bearing window.</sub></p>

### Where the milliseconds go

<table>
<tr>
<td width="50%" align="center" valign="top">
  <img src="assets/readme/cost_waterfall.png" alt="Cost breakdown of gate versions v1 to v4: input construction and NPU inference" width="100%"><br>
  <sub><b>Gate-path cost.</b> v4 splits 2.40 ms into 1.79 ms input construction and 0.61 ms NPU inference. Dotted line: 16.2% of detector path saved per skip.</sub>
</td>
<td width="50%" align="center" valign="top">
  <img src="assets/readme/latency_cumulative.png" alt="Cumulative latency and time saved by v4 over 7,848 HRSID 640-pixel patches" width="100%"><br>
  <sub><b>Cumulative latency.</b> Reconstructed from measured stage times over the 7,848-patch 640-pixel stream; v4 separates from the always-on path as skips accumulate.</sub>
</td>
</tr>
</table>

---

## Reproducibility

The analysis is designed to be rerun end to end. Datasets, derived patch images, model weights, ONNX/OM files, and large per-patch logs are not bundled because of size and licensing; aggregate JSON/CSV artifacts are included. Steps 1–4 and the PC analyses in Steps 6–7 run from the `data/` directory; the compilation and measurement commands in Steps 5–6 run on the Atlas board.

### 0. Recorded environment

| Component | Configuration used for the paper |
|:---|:---|
| Training PC | RTX 4060 Laptop, 8 GB; CUDA 12.1; PyTorch 2.5.1+cu121; Ultralytics 8.4.189 |
| Export | ONNX 1.23.2; Ascend ATC → FP16 `.om` |
| Edge board | Atlas 200I DK A2 (Ascend 310B4), aarch64 Linux; CANN 23.0.rc3; OpenCV 4.12 |
| Python | 3.12 recorded; analysis code also uses NumPy, Pillow, SciPy |

```bash
git clone https://github.com/ZJ-Song-Lab/SeaSkip.git
cd SeaSkip
python -m pip install -r requirements.txt
python -m pip install scipy   # needed by analyze_window_compare.py / analyze_tau_campaign.py
```

### 1. Prepare datasets

Download the datasets from their official sources and place them under `data/raw/`:

| Dataset | Role | Expected raw layout |
|:---|:---|:---|
| **SSDD** | Gate difficulty tags (inshore/offshore); detector baseline | VOC (`Annotations/` + `JPEGImages/`) **or** YOLO-HBB (`images/`, `labels_hbb/`, `labels/`) |
| **HRSID** | Gate labels, detector training, primary validation/test | COCO JSONs + images; optional `panoramas/` directory |
| **RSDD-SAR** | External zero-shot transfer | `JPEGImages/`, `Annotations/*.xml`, `ImageSets/{test,test_inshore,test_offshore}.txt` |
| **LS-SSDD** | Optional host wide-area check | `data/raw/LS-SSDD/01.jpg` + `01.xml` |

```bash
cd data

# SSDD — choose ONE converter matching your download layout; do not run both into one tree
python voc2yolo.py --voc-root raw/SSDD --out processed/ssdd
# OR
python ssdd2yolo.py --ssdd-root raw/SSDD --out processed/ssdd

# HRSID — COCO annotations; known official split is preserved. Panorama tiles are optional.
python coco2yolo.py --coco-root raw/HRSID --out processed/hrsid \
  --panorama-dir raw/HRSID/panoramas

# Optional integrity + distribution audit; writes samples to check_vis/
python check_dataset.py --visualize 20
```

To build an RSDD-SAR stream later, `build_patch_stream.py` reads `raw/RSDD-SAR/` directly; no `processed/rsdd` conversion step is required.

### 2. Mine gate patches

```bash
# Run from data/. Writes gate/gate_train.txt, gate/gate_val.txt, crops/ and manifest.jsonl.
python mine_gate_patches.py --datasets ssdd hrsid --patch 640 --stride 160 \
  --k-simple 5 --small-px 32 --save-crops
```

Expected output: **14,677 training** and **821 validation** patches. Empty windows are mined only from HRSID; SSDD adds 837 training patches with inshore/offshore scene tags.

### 3. Train the detector and TinyGate

```bash
# Detector baselines + legacy v1 gate (Windows PowerShell, from data/)
powershell -ExecutionPolicy Bypass -File train_chain.ps1
```

On Linux or when running steps manually, the two detector trainings invoked by the chain are:

```bash
yolo detect train model=yolo11n.pt data=processed/ssdd/ssdd.yaml   imgsz=640 epochs=150 batch=8 seed=42 project=runs/det name=ssdd_v1
yolo detect train model=yolo11n.pt data=processed/hrsid/hrsid.yaml imgsz=640 epochs=150 batch=8 seed=42 project=runs/det name=hrsid_v1
```

Train the final v4 gate and export `best.onnx` in one command:

```bash
python train_tiny_gate.py --v4
# -> runs/gate/v4/{best.pt, best.onnx, summary.json}
```

The optional binary-gate ablation uses the same protocol with two classes:

```bash
python train_tiny_gate_bin.py      # -> runs/gate/v4bin/
```

### 4. Build native-window patch streams

The edge-aligned sliding-window builder reproduces the exact scene and patch counts used in the paper:

```bash
# Primary native-320 HRSID test stream: 1,962 scenes -> 17,658 patches (9 windows/scene)
python build_patch_stream.py --dataset hrsid --split test --patch 320 --stride 320 \
  --out runs/window_compare/320/board

# Companion 640-pixel stream: 1,962 scenes -> 7,848 patches (4 windows/scene)
python build_patch_stream.py --dataset hrsid --split test --patch 640 --stride 640 \
  --out runs/window_compare/640/board

# Zero-shot RSDD-SAR test stream: 2,000 scenes -> 8,000 patches (4 windows/scene)
python build_patch_stream.py --dataset rsdd --split test --rsdd-root raw/RSDD-SAR \
  --patch 320 --stride 320 --out board/rsdd/320

# Validation streams used for threshold calibration (or pass a custom --out)
python build_patch_stream.py --dataset hrsid --split val --patch 320 --stride 320 \
  --out board/tau_calib/320
python build_patch_stream.py --dataset hrsid --split val --patch 640 --stride 640 \
  --out board/tau_calib/640
```

The 320-pixel manifest should report `n_scenes=1962`, `n_patches=17658`, and expected classes `empty=11711`, `simple=1916`, `complex=4031`. The 640-pixel manifest reports `n_patches=7848` and expected `1379 / 1808 / 4661`.

### 5. Export static ATC graphs and build the board evaluator

Export the HRSID detector from the same weights at both native sizes:

```bash
# Each export writes runs/det/hrsid_v1/weights/best.onnx, so save a copy after each size.
yolo export model=runs/det/hrsid_v1/weights/best.pt format=onnx imgsz=320
cp runs/det/hrsid_v1/weights/best.onnx det_hrsid_320.onnx

yolo export model=runs/det/hrsid_v1/weights/best.pt format=onnx imgsz=640
cp runs/det/hrsid_v1/weights/best.onnx det_hrsid.onnx
```

`train_tiny_gate.py --v4` has already exported the gate ONNX (`runs/gate/v4/best.onnx`) with input `images [1, 3, 160, 160]` and output `output0 [1, 3]` raw logits. Convert the three ONNX files to FP16 static `.om` graphs with the Ascend ATC toolchain; inspect tensor names in Netron, replace `Ascend310B4` with the SKU reported by your CANN installation if needed, and adjust precision flags for your ATC version if required:

```bash
# Expected deliverables on the board: gate_tiny_v4.om, det_hrsid_320.om, det_hrsid.om
atc --model=runs/gate/v4/best.onnx --framework=5 --output=gate_tiny_v4 \
    --input_format=NCHW --input_shape="images:1,3,160,160" \
    --soc_version=Ascend310B4 --precision_mode=allow_fp32_to_fp16

atc --model=det_hrsid_320.onnx --framework=5 --output=det_hrsid_320 \
    --input_format=NCHW --input_shape="images:1,3,320,320" \
    --soc_version=Ascend310B4 --precision_mode=allow_fp32_to_fp16

atc --model=det_hrsid.onnx --framework=5 --output=det_hrsid \
    --input_format=NCHW --input_shape="images:1,3,640,640" \
    --soc_version=Ascend310B4 --precision_mode=allow_fp32_to_fp16
```

Copy the runtime sources (`seaskip_eval.cpp`, `stb_image.h`, `stb_impl.cpp`, `cfar_eval.cpp`, and the desired `run_*.sh` driver) into one directory on the board and compile the evaluator there. In the published repo these live under `data/board/`; the latest native-window drivers are also under `data/board_deploy/`.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
g++ -O2 -std=c++17 seaskip_eval.cpp -o seaskip_eval \
  -I"$ASCEND_TOOLKIT_HOME/include" -L"$ASCEND_TOOLKIT_HOME/lib64" -lascendcl

# CA-CFAR baseline evaluator (optional)
g++ -O2 -std=c++17 cfar_eval.cpp stb_impl.cpp -o cfar_eval
```

The evaluator accepts a directory of JPEG crops and writes per-patch decisions, boxes, and stage timings to CSV plus a sidecar JSON:

```bash
# Run these on the board; patches_dir holds the JPEGs named 0000_0000.jpg, ...
./seaskip_eval gate_tiny_v4.om det_hrsid_320.om patches/hrsid_test_320 out_skip.csv skip 320 0.51
./seaskip_eval gate_tiny_v4.om det_hrsid_320.om patches/hrsid_test_320 out_detonly.csv detonly 320
./seaskip_eval gate_tiny_v4.om det_hrsid_320.om patches/hrsid_test_320 out_full.csv full 320
```

- `empty_threshold=-1` (default) uses argmax; a non-negative value skips iff `p_empty > empty_threshold`.
- `full` always executes the detector and is used as the accuracy/quality reference; `detonly` omits the gate and is the always-on timing baseline; `skip` is SeaSkip.
- The recorded campaign drivers are `run_window_compare.sh` (five balanced rounds of `detonly / full / skip` at 320 and 640) and `run_tau_campaign.sh` (frozen-threshold `detonly / skip` campaign); the latest versions are under `data/board_deploy/`, and `run_c10.sh` is under `data/board/`. They assume the recorded `~/seaskip/` layout and can be repointed via their top-of-file variables.

### 6. Calibrate, freeze, and run the primary board campaign

Run the HRSID validation `full` pass once per window size on the board to obtain `full.csv` and its sidecar JSON, then calibrate on the PC:

```bash
# On the board, for each window size (shown for 320):
#   ./seaskip_eval gate_tiny_v4.om det_hrsid_320.om patches/hrsid_val_320 full.csv full 320
# Copy full.csv and full.csv.json into data/runs/tau_calib/320/runs/.

# From data/. Set --manifest to your HRSID-val stream for the given window size.
python calibrate_scene_threshold.py calibrate \
  --manifest board/tau_calib/320/patch_stream_hrsid_val.json \
  --full runs/tau_calib/320/runs/full.csv \
  --protocol runs/tau_calib/selection_protocol.json \
  --out runs/tau_calib/320/selection.json

# After locking tau_320=0.51 and tau_640=0.72, verify a board skip run decision-by-decision:
python calibrate_scene_threshold.py verify \
  --manifest board/tau_calib/320/patch_stream_hrsid_val.json \
  --full runs/tau_calib/320/runs/full.csv \
  --skip runs/tau_calib/320/runs/skip.csv \
  --threshold 0.51 \
  --out runs/tau_calib/320/verify_skip.json
```

Record the two operating points in `runs/tau_calib/frozen_workpoints.json`: for each window size store `tau` (0.51 / 0.72), the calibrated `selection_json` path (for example `runs/tau_calib/320/selection.json`), and its `selection_sha256`. This frozen file drives both `run_tau_campaign.sh` and `analyze_tau_campaign.py`.

Run the five paired rounds on the board with the frozen thresholds, then download the per-run CSV/JSON/audit files into `data/runs/tau_test/` (HRSID) or `data/runs/rsdd_test/` (RSDD-SAR). The aggregation scripts validate run counts, file hashes, run order, threshold precision, and repeatability before computing results:

```bash
# From data/. On the board, the driver is:
#   TAU_320=0.51 TAU_640=0.72 ROUNDS=5 bash run_tau_campaign.sh
# For RSDD-SAR, also pass DATASET=rsdd, BASE=$root/rsdd_test, and the RSDD patch/manifest paths.

# Recompute headline frozen-threshold timing and scene metrics
python analyze_tau_campaign.py --dataset hrsid --root runs/tau_test --rounds 5
python analyze_tau_campaign.py --dataset rsdd --root runs/rsdd_test --rounds 5

# Optional: aggregate the argmax 320/640 multi-mode timing campaign
python analyze_window_compare.py --root runs/window_compare --rounds 5
```

The expected outputs are `runs/tau_test/tau_campaign_analysis.json`, `runs/rsdd_test/tau_campaign_analysis.json`, and `runs/window_compare/window_timing.json`. On the recorded runs, `status` is `pass`, `output_boxes_identical_across_rounds` is true, and full-mode and detonly-mode boxes match exactly.

### 7. Recompute secondary analyses and baselines

All legacy analyses use the 7,848-patch 640-pixel stream and are retained for the design-iteration, ablation, and baseline tables. Run from `data/` after restoring the corresponding board CSVs and logs:

```bash
# Gate quality + stage latency on the 640-pixel stream
python eval_board_m3m6.py --dataset hrsid \
  --full board/results_v4_hrsid_full.csv \
  --skip board/results_v4_hrsid_skip.csv \
  --gate board/results_v4_hrsid_gate.csv

# Skip-mode AP, safety threshold ROC, and measured-timing sparsity replay
python eval_skip_ap_roc.py --dataset hrsid --split test \
  --full board/results_v4_hrsid_full.csv \
  --skip board/results_v4_hrsid_skip.csv

# C10: five paired full/skip repetitions; expects ten CSVs under runs/board_eval/v4/c10/
# (run_c10.sh invokes ./seaskip_eval_v4, so rename or symlink the compiled evaluator to match)
python analyze_c10_confidence.py

# B7: three-class vs. binary gate
python eval_binary_ablation.py

# D13: false-skip structure and image statistics
python analyze_v4_failures.py

# C12: PC CA-CFAR tuning and test report; board counterpart: ./cfar_eval patches out.csv 6.93 1
python eval_cfar_baseline.py
```

The published aggregate outputs of these scripts are listed below. The per-patch board CSVs used by the 640-pixel scripts are not tracked; the bundled aggregate JSON/CSV files contain the numbers reported in the paper.

---

## Result artifacts

| Artifact under `data/runs/` | What it contains |
|:---|:---|
| `board_eval/results_snapshot.json` | v1–v4 iteration history and final 640-pixel system snapshot |
| `board_eval/v4/m3m6_hrsid_test.json` | Gate confusion, false skips, and 640-pixel board stage timings |
| `board_eval/v4/skip_ap_roc_hrsid_test.json` | Skip-mode AP, safety ROC, and sparsity replay on 7,848 patches |
| `board_eval/v4/c10_confidence.json`, `c10_summary.csv` | Five paired 640-pixel runs: per-pair values and mean/SD/min/max |
| `board_eval/v4/binary_ablation.json` | Three-class vs. binary gate parity and ablation metrics |
| `board_eval/v4/failure_analysis.json` | D13 false-skip structure and per-patch failure list |
| `board_eval/cfar/cfar_hrsid_test.json`, `results_cfar_board.csv` | CA-CFAR tuning grid, PC timing, board decisions |
| `gate/v4/summary.json`, `gate/v4bin/summary.json` | Gate training metrics, architecture summary, ONNX signature |

<p><sub>The legacy 640-pixel aggregate artifacts above are bundled. The native-320 campaign outputs (<code>window_compare/window_timing.json</code>, <code>tau_test/tau_campaign_analysis.json</code>, <code>rsdd_test/tau_campaign_analysis.json</code>, and the supplement metrics) are regenerated by the Step 6–7 commands and are not bundled.</sub></p>

Datasets under `data/raw/` and `data/processed/`, gate crops under `data/gate/`, patch JPEGs under `data/board/patches/`, `data/board/patch_stream_*.json`, model weights, and all `*.pt`, `*.onnx`, `*.om`, and `*.log` files are excluded by `.gitignore`.

---

## Third-party notice

`stb_image.h` is stb_image v2.30 by Sean Barrett and contributors, distributed under the public domain or MIT license at the user's option. Its original copyright and license text is retained in the header.

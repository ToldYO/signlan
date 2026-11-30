# Low-Latency Privacy-Preserving ASL Recognition via Coordinate Trajectory Tracking

This repository contains the complete implementation for **Weeks 1–10** of the American Sign Language (ASL) dynamic recognition system.

> **New here?** See [HOW_TO_RUN.md](HOW_TO_RUN.md) for step-by-step setup, the live demo, and how to reproduce the results.

> **Week 9 status.** Weeks 1–8 trained and tested on *rendered* hands, so those models do not recognize real signing. The live demo now uses the Week 9 models, which are trained on real WLASL clips with hand + body landmarks. See [Week 9: real video and the working demo](#week-9-real-video-and-the-working-demo).

The project investigates low-latency, privacy-preserving dynamic word-level sign language recognition from monocular webcam feeds. Rather than relying on computationally heavy 3D-CNNs operating directly on high-dimensional raw video frames, the architecture decouples geometric feature extraction from temporal sequence modeling:
1. **Geometric Feature Extraction**: Extracts 21 3D keypoints per hand and frame via Google MediaPipe Hands for up to two hands (63 float coordinates for one hand, 126 for two hands with stable dominant/non-dominant slots).
2. **Spatial Normalization**: Zero-centers coordinates at the wrist (Landmark 0) and scales by the Euclidean distance between the wrist and the middle-finger MCP joint (Landmark 9) for scale and translation invariance.
3. **Temporal Resampling**: Resamples variable-length coordinate trajectories (15–75 frames) to a uniform temporal window of $T = 30$ frames (1.0 second at 30 FPS).
4. **PyTorch Dataset & DataLoader**: Batches tensors into shapes of `(batch_size, 30, 63)` (or `(batch_size, 30, 126)`) with kinematic coordinate augmentations.
5. **Non-Deep-Learning Baselines**: Extracts 714 trajectory statistics (mean, variance, velocity, acceleration, path length) and evaluates **Random Forest** and **Support Vector Classifiers (SVC)**.
6. **Deep Temporal Sequence Modeling**:
   - **Bidirectional GRU (BiGRU)**: 2-layer BiGRU with self-attentive temporal pooling, focusing dynamically on key gesture inflection phases.
   - **1D Temporal Convolutional Network (1D-TCN)**: Dilated residual 1D convolutions ($d \in \{1, 2, 4, 8\}$, receptive field $RF = 61$ frames) providing ultra-low-latency ($<1.5$\,ms) inference.

---

## Repository Structure

```
handsignlang/
├── config/
│   └── vocabulary.json             # 30-word dynamic target vocabulary configuration
├── data/
│   ├── annotations/
│   │   ├── WLASL_v0.3.json         # Full WLASL index and video metadata
│   │   └── wlasl_30_subset.json    # Isolated 30-word subset metadata (547 instances)
│   ├── raw/                        # Video clips & generated benchmark instances
│   └── processed/
│       ├── cached_trajectories.npz # Cached pre-extracted keypoint trajectories
│       ├── benchmark_results.json  # Master benchmark results
│       └── benchmark_results_week3.json # Detailed Week 3 ablation study metrics
├── models/
│   ├── hand_landmarker.task        # MediaPipe HandLandmarker model bundle
│   ├── random_forest_baseline.joblib # Persisted Random Forest classifier
│   ├── svc_baseline.joblib          # Persisted Support Vector Classifier pipeline
│   ├── bigru_best.pth               # Trained BiGRU + Attention checkpoint
│   └── tcn_best.pth                 # Trained 1D-TCN checkpoint
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py           # WLASL metadata ingestion, subset isolation, synthetic clip generation
│   ├── keypoint_extractor.py       # MediaPipe HandLandmarker loop & missing frame linear interpolation
│   ├── preprocessor.py             # Spatial normalization & temporal spline resampling
│   ├── dataset.py                  # PyTorch ASLKeypointDataset, DataLoader & kinematic augmentations
│   ├── feature_extraction.py       # Trajectory feature engineering (spatial stats, velocity, acceleration)
│   ├── baselines.py                # ML baseline models (Random Forest, SVC) and Top-K evaluation
│   ├── models.py                   # Week 3 deep learning models (BiGRU, Attention, 1D-TCN)
│   ├── trainer.py                  # PyTorch training loop (AdamW, Cosine Annealing, early stopping)
│   └── profiler.py                 # Latency percentiles (p50, p95, p99), FPS throughput, and CPU profiling
├── scripts/
│   ├── run_week1_pipeline.py       # Week 1 end-to-end verification and profiling runner
│   ├── run_week2_pipeline.py       # Week 2 spatial norm, PyTorch DataLoader & ML baseline benchmarks
│   ├── run_week3_pipeline.py       # Week 3 deep models training, ablation study, and profiling
│   └── demo_webcam.py              # Real-time interactive webcam sign HUD supporting all models
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py            # Unit tests for preprocessing, interpolation, dataset, and baselines
│   └── test_week3_models.py        # Unit tests for BiGRU, Attention, 1D-TCN, and Trainer
├── report_week2.tex                # Week 2 LaTeX progress report
├── report_week3.tex                # Week 3 LaTeX progress report
├── bibliography.bib                # Project bibliography BibTeX entries
├── requirements.txt
└── README.md
```

---

## Week 1 Deliverables Summary

1. **Environment Configuration & Dependencies**:
   - Python 3.12 verified with `PyTorch 2.14.0+cpu`, `OpenCV 5.0.0`, `MediaPipe 1.0.1`, and `Scikit-Learn 1.9.0`.
   - Automatic model bundle fetching for MediaPipe's modern Tasks API (`models/hand_landmarker.task`).
2. **Data Ingestion and Subset Isolation**:
   - Downloaded and parsed `WLASL_v0.3.json`.
   - Filtered down to an initial target **30-word dynamic vocabulary subset** (greetings, common verbs, emergency terms, nouns, adjectives).
   - Isolated **547 instances** (Train: 383, Val: 94, Test: 70) and saved to `data/annotations/wlasl_30_subset.json`.
3. **Keypoint Extraction Script**:
   - Implemented `MediaPipeKeypointExtractor` with OpenCV stream reading.
   - Extracts 21 3D coordinates $(x, y, z)$ per frame ($63$ float features per frame).
   - Handled missing and occluded frames via **linear interpolation** with leading/trailing boundary fills.
4. **Frame Rate and Throughput Profiling**:
   - Measured average inference throughput: **43.7 FPS on standard CPU** (latency: 22.86 ms/frame).
   - Confirmed real-time operational feasibility exceeding the 30 FPS webcam standard without requiring GPU acceleration.
5. **Temporal Resampling Utility**:
   - Implemented `resample_temporal_trajectory` to convert variable-length sequences (15–75 frames) into a uniform $T = 30$ frames window.

---

## Week 2 Deliverables Summary

1. **Spatial Normalization**:
   - **Wrist Centering**: Zero-centers coordinates relative to Landmark 0 (wrist):
     $$P'_i = P_i - P_{\text{wrist}} \quad \forall i \in [0, 20]$$
   - **MCP Scale Normalization**: Scales by the Euclidean distance to Landmark 9 (middle MCP joint):
     $$d = \|P_{\text{mcp}} - P_{\text{wrist}}\|_2, \quad P''_i = \frac{P'_i}{d + \epsilon}$$
   - Formally proved scale and position invariance with max absolute difference $< 10^{-4}$ under arbitrary affine shifts.
2. **PyTorch Dataset and DataLoader**:
   - Implemented `ASLKeypointDataset` and `create_dataloaders`.
   - Yields batches of shape `(batch_size, 30, 63)` as `torch.FloatTensor`.
   - Includes kinematic data augmentations: coordinate Gaussian jittering, random spatial scaling, and in-plane rotation.
3. **Trajectory Feature Engineering**:
   - Implemented `extract_trajectory_features_single` and `extract_trajectory_features_batch`:
     - Mean, standard deviation, min, max, range per landmark.
     - Net displacement ($P_{T-1} - P_0$).
     - First-order velocity dynamics ($\Delta P / \Delta t$): mean, standard deviation, max velocity.
     - Second-order acceleration dynamics ($\Delta^2 P / \Delta t^2$): mean, max acceleration.
     - Cumulative 3D Euclidean path length per landmark.
4. **Non-Deep-Learning Baselines**:
   - Trained **Random Forest** (150 trees, balanced weights) and **Support Vector Classifier (SVC)** (RBF kernel, Standard Scaler).
   - Evaluated using **Top-1 Accuracy**, **Top-5 Accuracy**, and **Macro-Averaged F1-Score**.
   - Saved models to `models/` and exported metrics to `data/processed/benchmark_results.json`.

---

## Week 3 Deliverables Summary

1. **Bidirectional GRU with Temporal Attention Pooling**:
   - Built 2-layer BiGRU with hidden dimension $H = 128$, dropout regularization ($p = 0.3$), operating directly on coordinate tensors `(batch_size, 30, 63)` (and `(batch_size, 30, 126)` for dual hands).
   - Formulated self-attentive temporal pooling ($\alpha_t = \text{Softmax}(w^T \tanh(W h_t + b))$) and concatenated attention context with mean-pooled context to dynamically emphasize informative gesture phases.
2. **Dilated 1D Temporal Convolutional Network (1D-TCN)**:
   - Stacks 4 residual blocks with exponential dilation factors $d \in \{1, 2, 4, 8\}$ and kernel size $K = 3$.
   - Receptive field $RF = 61$ frames, strictly encompassing the full 30-frame sequence window.
   - Non-recurrent feed-forward execution yields peak inference throughput exceeding **760 FPS** on CPU.
3. **Dual-Hand (126-D) Expansion**:
   - Expanded tensor representation to 126 features ($42 \times 3$) with independent wrist-centering, middle MCP scale normalization, and automated zero-padding with presence indication.
4. **Comprehensive Ablation Study & Benchmarking**:
   - Compared **Random Forest**, **SVC**, **BiGRU + Attention**, and **1D-TCN**.
   - BiGRU achieves **76.67% Top-1** and **96.67% Top-5** accuracy (Macro F1: 73.33%), outperforming static baselines by $+23.3\%$ Top-1.
   - 1D-TCN achieves **73.33% Top-1** accuracy with an ultra-low latency of **1.22 ms** ($p_{95} = 1.81$ ms) on standard CPU.
   - Successfully disambiguates fine-grained geometric minimal pairs (*hello* vs. *goodbye*, *drink* vs. *eat*).
5. **Interactive Real-Time Webcam HUD**:
   - Updated `scripts/demo_webcam.py` with multi-model backend switching ('m' key) and real-time confidence HUD.

---

## Week 6 Deliverables Summary

1. **Repeated Stratified Cross-Validation** (`src/evaluation.py`):
   - 5 folds x 2 repeats over all 150 clips; every fold has 3 train / 1 validation / 1 test clip per gloss.
   - Reports mean ± standard deviation over 10 folds plus 95% bootstrap confidence intervals.
2. **Calibrated Late-Fusion Ensemble**:
   - Averages the temperature-scaled probabilities of all five deep models (fixed in advance, no test-set selection).
   - **73.67% ± 6.93% Top-1**, **94.67% Top-5**, **68.56% Macro F1**, versus 65.67% ± 9.56% for the best single model (1D-TCN).
3. **Paired Significance Testing**: Exact McNemar tests show the ensemble beats BiGRU (p < 0.001) and Random Forest (p = 0.002); the gain over the TCN is not significant (p = 0.33).
4. **Deployment Verification**:
   - Fixed ONNX export for all five deep models (TorchScript exporter, Transformer fast path disabled during export, ONNX-friendly velocity computation).
   - ONNX FP32 matches PyTorch predictions exactly and runs 0.70–1.08 ms per sequence; INT8 cuts TCN size from 2.60 MB to 0.70 MB with 98.7% Top-1 agreement.



---

## Week 9: real video and the working demo

Weeks 1–8 used a rendered benchmark (a drawn hand whose motion comes from a hash of the word), so those models never saw a real sign. On 149 real WLASL clips of the 30 words they score 2–7% Top-1 (chance: 3.3%). Week 9 replaces the input pipeline and retrains on real video.

1. **Real clips** (`scripts/download_wlasl_subset.py`): 149 of the 547 listed clips could still be downloaded, from 31 signers, 1–10 clips per word. YouTube clips need the optional `yt-dlp` package.
2. **Hand + body landmarks** (`src/body_extractor.py`): MediaPipe Pose runs next to the hand landmarker; hands are assigned to the signer's right/left by the nearest pose wrist; x is corrected for the video aspect ratio.
3. **Body-anchored features** (`src/sign_features.py`): same `(30, 126)` layout, but each hand's wrist slot stores the wrist position relative to the nose in shoulder widths, so the models see where on the body a sign is made. The sign is cut out of the clip where the hands are raised.
4. **Evaluation** (`scripts/run_week9_pipeline.py`), 5-fold cross-validation repeated twice:

   | Model | Top-1, stratified | Top-1, unseen signers | Top-5, unseen signers |
   |---|---|---|---|
   | **BiGRU + attention (selected)** | **77.5% ± 4.6%** | **75.8% ± 10.1%** | **91.3%** |
   | Ensemble of 5 deep models | 75.2% ± 6.7% | 72.4% ± 7.8% | 89.9% |
   | Transformer | 76.2% ± 3.3% | 71.1% ± 8.3% | 89.9% |
   | 1D-TCN | 67.5% ± 8.2% | 63.8% ± 9.0% | 86.2% |
   | Random forest | 53.2% ± 8.3% | 52.7% ± 8.1% | 83.9% |
   | Adaptive-motion ST-GCN | 46.7% ± 8.4% | 45.3% ± 11.0% | 79.5% |
   | ST-GCN | 45.7% ± 12.5% | 40.3% ± 9.1% | 78.2% |
   | SVC | 45.5% ± 8.8% | 38.3% ± 6.3% | 69.5% |

   Results are in `data/processed/benchmark_results_week9.json`; the demo models are in `models/week9/`.

### Run the live demo
```bash
python scripts/demo_webcam.py
```
- Sit so that your face, both shoulders and your hands are in view.
- Start with your hands down. Raise them, make **one** sign, and lower them again. The word appears when your hands are down.
- Keys: `q` quit, `m` next model, `SPACE` finish the current sign now, `c` clear the word list.
- `--model_type tcn` (or `bigru`, `transformer`, `stgcn`, `adaptive_motion_stgcn`, `random_forest`, `svc`, `ensemble`) starts with another model. `--video clip.mp4` runs on a video file instead of the camera.
- FOOD and EAT are the same sign in ASL, so the demo cannot tell them apart.

### Adapt the demo to yourself (recommended)
The models have seen about five examples per word, from other people. Recording your own examples makes the demo much more reliable for you:
```bash
python scripts/record_samples.py                # 5 recordings of each of the 30 words, about 10 minutes
python scripts/run_week10_pipeline.py --skip-cv # retrain the demo models with your recordings
```
Only hand and body landmarks are saved (in `data/user_samples/`), never video.

### Week 10: more signers (ASL Citizen)
[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (Desai et al., 2023) has webcam recordings by 52 everyday signers. The download script fetches only the clips of our words (977 clips, about 0.5 GB, from 46 signers) out of the 43 GB archive using HTTP range requests:
```bash
python scripts/download_asl_citizen_subset.py   # -> ~/datasets/asl_citizen/ (outside the repo)
python scripts/run_week10_pipeline.py           # both datasets: evaluation + demo models in models/week10
```
- **License:** non-commercial research use only, and the data (and anything derived from it) may not be redistributed. Keep `~/datasets/asl_citizen/` out of git and out of any upload. Cite Desai et al., 2023 (arXiv:2304.05934).
- EAT and FOOD are the same sign, so Week 10 merges them into one class, "eat / food" (29 classes; `--keep-food-eat-separate` restores 30).
- The demo loads `models/week10` automatically when it exists. After recording your own samples, retrain with `python scripts/run_week10_pipeline.py --skip-cv`.

### Reproduce Week 9 from scratch
```bash
python scripts/download_wlasl_subset.py   # real WLASL clips -> data/wlasl_videos/
python scripts/run_week9_pipeline.py      # extraction, both evaluations, final models, verification (about 25 minutes)
python tests/test_week9_real_video.py
```

---

### 1. Execute Week 1 Pipeline
Runs environment check, WLASL metadata ingestion, keypoint extraction, occlusion interpolation, throughput profiling, and temporal resampling:
```bash
python scripts/run_week1_pipeline.py
```

### 2. Execute Week 2 Pipeline
Runs spatial invariance verification, benchmark dataset generation, PyTorch DataLoader validation, trajectory feature engineering, baseline training (Random Forest & SVC), and evaluation:
```bash
python scripts/run_week2_pipeline.py
```

### 3. Execute Week 3 Pipeline
Executes keypoint extraction caching, DataLoader preparation, BiGRU + Attention training, 1D-TCN training, CPU latency profiling percentiles ($p_{50}, p_{95}, p_{99}$), and comparative ablation benchmarking:
```bash
python scripts/run_week3_pipeline.py
```

### 4. Run Real-Time Webcam Demo
See [Week 9: real video and the working demo](#week-9-real-video-and-the-working-demo). In short:
```bash
python scripts/demo_webcam.py
```

### 5. Execute Week 4 Pipeline
Trains the anatomical ST-GCN and lightweight Transformer, writes their checkpoints and benchmark JSON, and exports ONNX models. The Week 3 cache is reused.
```bash
python scripts/run_week4_pipeline.py

# Optional dynamic INT8 ONNX Runtime quantization (requires `pip install onnx onnxruntime`)
python scripts/run_week4_pipeline.py --quantize
```

### 6. Run Comprehensive Unit Tests
Executes the unit test suites:
```bash
# Pipeline & Preprocessing tests
python tests/test_pipeline.py

# Week 3 Deep Sequence Models & Trainer tests
python tests/test_week3_models.py

# Week 4 ST-GCN and Transformer tests
python tests/test_week4_models.py

# Week 5 adaptive graph, calibration, and robustness tests
python tests/test_week5_reliability.py

# Week 6 cross-validation statistics, ensembling, and ONNX export tests
python tests/test_week6_evaluation.py

# Week 7 two-hand slot assignment, interpolation, inter-hand encoding, and data tests
python tests/test_week7_two_hand.py
```

### 7. Execute Week 5 Pipeline
Trains a motion-aware adaptive ST-GCN, calibrates confidence on the validation split,
and evaluates clean accuracy plus landmark-noise and missing-frame robustness:
```bash
python scripts/run_week5_pipeline.py
```

### 8. Execute Week 6 Pipeline
Runs repeated stratified 5-fold cross-validation (5 folds x 2 repeats) for every model, a calibrated
probability-averaging ensemble, McNemar significance tests, and a PyTorch FP32 vs. ONNX FP32 vs. ONNX INT8
deployment benchmark (requires `pip install onnx onnxruntime` for the deployment step):
```bash
python scripts/run_week6_pipeline.py

# Cross-validation only
python scripts/run_week6_pipeline.py --skip-deployment
```
Results are written to `data/processed/benchmark_results_week6.json`; ONNX files go to `models/week6/`.

---

## Answers to Questions & Feedback

### Question 1: Single-hand (63-d) vs. Two-hand (126-d zero-padded) Representation
> **Recommendation:** We recommend adopting the **zero-padded 126-dimensional representation (42 keypoints $\times$ 3 coordinates)** as the standard tensor format across the pipeline.
>
> **Rationale:**
> 1. In WLASL, many vital signs (e.g., *"book"*, *"family"*, *"more"*, *"stop"*, *"house"*) are fundamentally two-handed signs. Restricting the architecture to 63 dimensions (single hand) artificially limits vocabulary scope and causes severe ambiguity when signs require interacting hands.
> 2. Zero-padding the second hand when absent preserves temporal and dimensional homogeneity for PyTorch batching without distorting single-handed trajectories.
> 3. We have implemented flexible support: single-hand mode outputs `(30, 63)` and dual-hand mode outputs `(30, 126)` seamlessly with automated zero-padding.

### Question 2: Top-1 Accuracy vs. Top-5 Accuracy & Macro-Averaged F1-Score
> **Recommendation:** We strongly recommend reporting **both Top-1 and Top-5 accuracy, accompanied by the Macro-Averaged F1-score**.
>
> **Rationale:**
> 1. **Top-5 Accuracy** is standard in sign language benchmarks (e.g., WLASL, MS-ASL, Signum) because sign language contains subtle fine-grained phonetic variations (minimal pairs differing only by minor finger curl or facial context). Top-5 demonstrates whether the model's posterior probability distribution consistently places the correct sign in the active candidate pool.
> 2. **Macro-Averaged F1-Score** is essential because real-world sign datasets exhibit natural class imbalance across words. Macro F1 weights every gloss equally, preventing the benchmark from being dominated by frequent signs and exposing per-class deficiencies.
> 3. Our evaluation module (`src/baselines.py`) computes and exports Top-1, Top-5, Macro F1, Weighted F1, precision, recall, and confusion matrices.

# How to Run This Project

This project recognizes 29 American Sign Language (ASL) words from a webcam. It tracks your hands and upper body with MediaPipe and classifies the movement with small neural networks. No video is stored or sent anywhere.

This guide takes you from downloading the code to running the live demo. The later sections show how to adapt the demo to your own signing and how to reproduce the reported results.

| I want to… | Go to | Time |
|---|---|---|
| Try the webcam demo | Steps 1–4 | about 15 minutes |
| Make the demo work better for me | Step 5 | about 20 minutes |
| Reproduce the Week 10 results (93.1%) | Step 6 | about 1.5 hours |
| Run the older weekly pipelines | Step 7 | varies |
| Build the PDF reports | Step 8 | a few minutes |

---

## 1. What you need

- **Python 3.12.** Other versions may fail to install MediaPipe, so use 3.12 if you can. Download it from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add Python to PATH"** in the installer.
- **Git**, to download the code ([git-scm.com](https://git-scm.com/downloads)). You can also download the ZIP from GitHub instead.
- **A webcam**, for the live demo.
- **An internet connection** the first time you run the code. Two MediaPipe model files (about 10 MB) are downloaded automatically.
- **About 3 GB of free disk space** for the Python packages. Add about 0.5 GB if you download the ASL Citizen data (Step 6).
- **No GPU is needed.** Everything runs on a normal laptop CPU.

The project was developed and tested on Windows 11 with Python 3.12, PyTorch 2.14 (CPU), MediaPipe 1.0.1, OpenCV 5.0, and scikit-learn 1.9. It should also work on macOS and Linux.

---

## 2. Download the code

```bash
git clone https://github.com/ToldYO/signlan.git
cd signlan
```

All commands below are run from inside this `signlan` folder.

---

## 3. Install the Python packages

Create a virtual environment, so these packages don't interfere with anything else on your computer.

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**macOS / Linux:**
```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

You'll see `(venv)` at the start of your terminal prompt while the environment is active. **Activate it again every time you open a new terminal**, or Python will not find the packages.

`requirements.txt` pins the exact library versions the models were saved with. Install from it as shown; do not upgrade those packages, or the saved models may not load.

Optional extras, only needed for the ONNX export steps of Weeks 4 and 6:
```bash
pip install onnx onnxruntime
```

### Check that the install worked
```bash
python -m unittest discover -s tests -p "test_*.py"
```
You should see `Ran 94 tests` and `OK` after about 20 seconds. Without the optional ONNX extras it says `OK (skipped=2)`, which is fine.

---

## 4. Run the live webcam demo

```bash
python scripts/demo_webcam.py
```

A window opens with your camera image, the tracked hand and body points, and the recognized word. The demo uses the final Week 10 models in `models/week10/`, which are included in the repository, so no training is needed.

### How to sign so the demo understands you
1. Sit so that your **face, both shoulders, and your hands** are in view. Good lighting helps.
2. Start with your **hands down**, below the bottom of the frame or resting in your lap.
3. **Raise your hands, make one sign, and lower your hands again.**
4. The word appears when your hands are down. A word shown as a *guess* had low confidence and is not added to the word list.

### Keys
| Key | Action |
|---|---|
| `q` | quit |
| `m` | switch to the next model |
| `SPACE` | finish the current sign now, without waiting for your hands to drop |
| `c` | clear the word list |

### Useful options
```bash
python scripts/demo_webcam.py --cam 1                # use a second camera
python scripts/demo_webcam.py --model_type bigru     # start with one model instead of the ensemble
python scripts/demo_webcam.py --video my_clip.mp4    # run on a video file instead of the camera
python scripts/demo_webcam.py --min_confidence 0.5   # only accept more confident answers
```
Models for `--model_type`: `ensemble` (default), `bigru`, `tcn`, `transformer`, `stgcn`, `adaptive_motion_stgcn`, `random_forest`, `svc`.

### The 29 words
hello, thank you, please, yes, no, sorry, goodbye, drink, eat / food, help, want, like, stop, go, see, come, need, water, friend, family, house, school, book, computer, good, bad, happy, sad, more.

EAT and FOOD are the same sign in ASL, so they count as one word. THANK YOU and GOOD are very similar signs and are the most common mix-up.

---

## 5. Make the demo work better for you (optional)

The models learned from other people's signing. Recording a few examples of your own usually makes the live demo noticeably more reliable for you.

**Step 5a. Get the ASL Citizen data first (Step 6a).** Retraining uses all the training data that is on your computer. The ASL Citizen clips are not included in the repository (see Step 6), so without them, retraining would replace the included models with weaker ones trained on far fewer clips.

**Step 5b. Record yourself:**
```bash
python scripts/record_samples.py
```
The script shows one word at a time and records 5 repetitions of each word, which takes about 10 minutes. For each one, start with your hands down, raise them, make the sign once, and lower them. Keys: `r` redo the last recording, `s` skip a word, `q` save and quit. You can stop at any time and continue later.

Only hand and body landmark coordinates are saved, in `data/user_samples/`. No video is saved, and the folder is excluded from git.

**Step 5c. Retrain the demo models with your recordings:**
```bash
python scripts/run_week10_pipeline.py --skip-cv
```
This takes several minutes. Then run the demo again (Step 4).

To go back to the original models at any time:
```bash
git checkout models/week10
```

---

## 6. Reproduce the Week 10 results

The results in `report_week10.tex` come from two datasets:

| Dataset | Clips | Included in the repository? |
|---|---|---|
| WLASL | 149 | The hand and body landmarks are included (`data/processed/wlasl_landmarks.npz`). The videos are not, but they are only needed to re-extract landmarks. |
| ASL Citizen | 972 | **No.** You have to download it yourself (below). |

### 6a. Download the ASL Citizen clips
```bash
python scripts/download_asl_citizen_subset.py
```
This fetches only the clips of the project's words (about 977 clips, 0.5 GB) out of the 43 GB ASL Citizen archive. It saves them to `datasets/asl_citizen/` in your **home folder**, outside the project. The first run of the pipeline then extracts their landmarks, which takes a while.

> **License.** ASL Citizen (Desai et al., 2023, Microsoft Research) may be used for non-commercial research only. The data and **anything derived from it may not be redistributed**. Do not copy it into the project folder, commit it, or upload it anywhere. The `.gitignore` already excludes it.

### 6b. Run the Week 10 pipeline
```bash
python scripts/run_week10_pipeline.py
```
This takes **about 75 minutes** on a laptop CPU. It runs:
1. the Week 9 models (WLASL only) on all ASL Citizen clips;
2. signer-independent 5-fold cross-validation, repeated twice, on all 1,121 clips;
3. final training of all models, which are saved to `models/week10/`;
4. a check that the saved models load and that the live demo gives the same answers.

Results are written to `data/processed/benchmark_results_week10.json`. Running the pipeline overwrites the included models and results. Training uses random augmentation, so expect numbers within about a point of the report, not identical ones.

Useful options: `--epochs 30` for a faster, rougher run; `--workers 4` to use fewer CPU cores; `--keep-food-eat-separate` to use the original 30 classes.

### 6c. Week 9 only (WLASL, no ASL Citizen needed)
```bash
python scripts/run_week9_pipeline.py      # about 25 minutes, results in benchmark_results_week9.json
```
To download the WLASL videos themselves (optional, only for re-extracting landmarks or the replay check):
```bash
python scripts/download_wlasl_subset.py   # -> data/wlasl_videos/
```
Many WLASL links are dead. In testing, 149 of 547 clips could be downloaded, and YouTube clips additionally need `pip install yt-dlp`.

---

## 7. The older weekly pipelines (Weeks 1–8)

Weeks 1–8 were trained and tested on a **rendered (computer-drawn) hand benchmark**, not on real signing. These pipelines test that the software works end to end. Their models **do not** recognize real signs, so use Steps 4–6 for anything about real accuracy.

```bash
python scripts/run_week1_pipeline.py   # environment check, data ingestion, keypoint extraction, profiling
python scripts/run_week2_pipeline.py   # normalization, DataLoader, Random Forest and SVC baselines
python scripts/run_week3_pipeline.py   # BiGRU and 1D-TCN training, ablation, latency
python scripts/run_week4_pipeline.py   # ST-GCN and Transformer, ONNX export (--quantize needs onnxruntime)
python scripts/run_week5_pipeline.py   # adaptive ST-GCN, calibration, robustness
python scripts/run_week6_pipeline.py   # cross-validation, ensemble, McNemar tests, ONNX deployment
python scripts/run_week7_pipeline.py   # two-hand features
python scripts/run_week8_pipeline.py   # motion features
```
Each script writes its results to `data/processed/benchmark_results_weekN.json` and its models to `models/` or `models/weekN/`. **Running them overwrites the results that are included in the repository.**

---

## 8. Build the PDF reports

The weekly reports are LaTeX files (`report_week2.tex` … `report_week10.tex`) that share `bibliography.bib`.

- **Easiest:** create a blank project on [Overleaf](https://www.overleaf.com/), upload the `.tex` file and `bibliography.bib`, and click *Recompile*.
- **Locally,** with a LaTeX distribution such as MiKTeX, TeX Live, or MacTeX installed:
  ```bash
  pdflatex report_week10.tex
  bibtex report_week10
  pdflatex report_week10.tex
  pdflatex report_week10.tex
  ```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'numpy'` (or torch, cv2, mediapipe) | The virtual environment is not active, or a different Python is running. Activate it (Step 3) and run `python --version` to check you are on 3.12. In VS Code, choose the `venv` interpreter with *Python: Select Interpreter*. |
| `TypeError: __cinit__() takes exactly 4 positional arguments`, `InconsistentVersionWarning`, or `No module named 'psutil'` | Packages were installed from an older copy of `requirements.txt` or upgraded afterwards. With the venv active, run `pip install -r requirements.txt` again to install the pinned versions. |
| `pip install` fails on `mediapipe` | Your Python version is not supported by MediaPipe. Install Python 3.12 and recreate the virtual environment. |
| The demo window is black or says the camera can't be opened | Close other apps that use the camera (Zoom, Teams). Try `--cam 1`. On macOS, allow camera access for the terminal in *System Settings → Privacy & Security → Camera*. |
| Error downloading `hand_landmarker.task` or `pose_landmarker_lite.task` | The first run needs internet access. Check your connection or firewall and run the command again. |
| The demo never shows a word | Make sure your shoulders and face are visible, start with your hands **down**, and lower them fully after each sign. Press `SPACE` to force a result. |
| The demo shows the wrong words | Check the lighting and framing first, then record your own samples (Step 5). |
| `run_week10_pipeline.py` prints `manifest.json not found; skipped` | The ASL Citizen data isn't downloaded, so only WLASL is used. Run Step 6a first. |
| Training is very slow or the computer freezes | Lower `--workers` (for example `--workers 2`) and `--epochs`. |

---

## Where things are

```
signlan/
├── scripts/
│   ├── demo_webcam.py                  # live demo (Step 4)
│   ├── record_samples.py               # record your own examples (Step 5)
│   ├── download_asl_citizen_subset.py  # ASL Citizen download (Step 6a)
│   ├── download_wlasl_subset.py        # WLASL download (Step 6c)
│   ├── run_week10_pipeline.py          # final evaluation and demo models (Step 6b)
│   └── run_week1_pipeline.py … run_week9_pipeline.py
├── src/                    # feature extraction, models, training, evaluation, live recognizer
├── models/week10/          # final demo models (ensemble of 5 deep models + 2 baselines)
├── data/processed/         # cached landmarks and all benchmark results (JSON)
├── config/vocabulary.json  # the word list
├── tests/                  # 94 unit tests
├── report_week*.tex        # weekly progress reports
└── README.md               # technical summary of each week
```

# How to Run This Project

This project recognizes 29 American Sign Language (ASL) words from a webcam. It tracks the hands and upper body with MediaPipe and classifies the movement with small neural networks. No video is stored or sent anywhere.

**To see the live demo, follow Steps 1–7 in order.** It takes about 15–20 minutes, most of it waiting for the install. The trained models are included, so nothing has to be trained. The other sections are optional.

| I want to… | Go to | Time |
|---|---|---|
| **Run the webcam demo** | **Steps 1–7** | **about 20 minutes** |
| Make the demo work better for me | Part B | about 20 minutes |
| Reproduce the Week 10 results (93.1%) | Part C | about 1.5 hours |
| Run the older weekly pipelines | Part D | varies |
| Build the PDF reports | Part E | a few minutes |

The steps below are for **Windows** (PowerShell). The commands for macOS and Linux are in the box at the end of Step 4.

---

# Part A: Run the demo

## Step 1. Install Python 3.12 and Git (skip what you already have)

- **Python 3.12** is required. Newer or older versions may not install MediaPipe or load the saved models. Download **Python 3.12** (not the newest version) from [python.org/downloads/windows](https://www.python.org/downloads/windows/). In the installer, tick **"Add python.exe to PATH"**.
- **Git**, from [git-scm.com/downloads](https://git-scm.com/downloads), with the default options. *Without Git:* on the [GitHub page](https://github.com/ToldYO/signlan), click **Code → Download ZIP** and unzip it. The folder is then called `signlan-main` instead of `signlan`.

You also need a **webcam**, an **internet connection**, and about **3 GB of free disk space**. No GPU is needed.

## Step 2. Open PowerShell and check Python

Open the Start menu, type **PowerShell**, and open **Windows PowerShell**. Run:

```powershell
py -3.12 --version
```

✅ You should see `Python 3.12.x`. Use the commands in Step 4 exactly as written.

❌ If it says `py is not recognized`, run `python --version` instead. If that shows `Python 3.12.x`, use `python` wherever Step 4 says `py -3.12`. If it shows any other version, install Python 3.12 (Step 1) and open a new PowerShell window.

## Step 3. Download the code

```powershell
cd $HOME
git clone https://github.com/ToldYO/signlan.git
cd signlan
```

✅ Your prompt now ends in `\signlan>`. **All later commands are run from this folder.**
(If you downloaded the ZIP, go to the unzipped folder instead, for example `cd $HOME\Downloads\signlan-main\signlan-main`.)

## Step 4. Install the packages (about 5–10 minutes)

Run these five commands one at a time:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

- The first command allows PowerShell to run the activation script. If it asks for confirmation, type `Y` and press Enter.
- ✅ After `Activate.ps1`, the prompt starts with **`(venv)`**. Everything is now installed into this folder only.
- ✅ The last command downloads about 1 GB and ends with `Successfully installed ...`.
- ⚠️ **Do not upgrade any packages afterwards.** `requirements.txt` pins the exact versions that the saved models need.

> **macOS / Linux:** in a terminal, run `cd ~`, the `git clone` and `cd signlan` lines from Step 3, then
> `python3.12 -m venv venv`, `source venv/bin/activate`, `python -m pip install --upgrade pip`, `pip install -r requirements.txt`.
> Continue with Step 5. These systems were not tested; the project was developed on Windows 11.

## Step 5. Check that the install worked (about 30 seconds)

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

✅ The output ends with `Ran 94 tests` and `OK (skipped=2)`. The two skipped tests need optional ONNX packages that the demo doesn't use. Warnings printed above this line are normal.

❌ If it says `FAILED` or `ModuleNotFoundError`, see [Troubleshooting](#troubleshooting).

## Step 6. Start the demo

```powershell
python scripts/demo_webcam.py
```

The first start takes up to a minute, because it downloads two small MediaPipe files (about 10 MB). ✅ A window opens with the camera image, the tracked hand and body points, and the recognized word. The models are the final Week 10 models in `models/week10/`.

If the window stays black or the camera can't be opened, close other apps that use the camera (Zoom, Teams, the Camera app) and try again, or run `python scripts/demo_webcam.py --cam 1`.

**Running it again later** (for example, in a new PowerShell window):
```powershell
cd $HOME\signlan
venv\Scripts\Activate.ps1
python scripts/demo_webcam.py
```

## Step 7. Make signs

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

# Part B: Make the demo work better for you (optional)

The models learned from other people's signing. Recording a few examples of your own usually makes the live demo noticeably more reliable for you.

**B1. Get the ASL Citizen data first (Part C, step C1).** Retraining uses all the training data that is on your computer. The ASL Citizen clips are not included in the repository (see Part C), so without them, retraining would replace the included models with weaker ones trained on far fewer clips.

**B2. Record yourself:**
```bash
python scripts/record_samples.py
```
The script shows one word at a time and records 5 repetitions of each word, which takes about 10 minutes. For each one, start with your hands down, raise them, make the sign once, and lower them. Keys: `r` redo the last recording, `s` skip a word, `q` save and quit. You can stop at any time and continue later.

Only hand and body landmark coordinates are saved, in `data/user_samples/`. No video is saved, and the folder is excluded from git.

**B3. Retrain the demo models with your recordings:**
```bash
python scripts/run_week10_pipeline.py --skip-cv
```
This takes several minutes. Then run the demo again (Step 6).

To go back to the original models at any time:
```bash
git checkout models/week10
```

---

# Part C: Reproduce the Week 10 results

The results in `report_week10.tex` come from two datasets:

| Dataset | Clips | Included in the repository? |
|---|---|---|
| WLASL | 149 | The hand and body landmarks are included (`data/processed/wlasl_landmarks.npz`). The videos are not, but they are only needed to re-extract landmarks. |
| ASL Citizen | 972 | **No.** You have to download it yourself (below). |

### C1. Download the ASL Citizen clips
```bash
python scripts/download_asl_citizen_subset.py
```
This fetches only the clips of the project's words (about 977 clips, 0.5 GB) out of the 43 GB ASL Citizen archive. It saves them to `datasets/asl_citizen/` in your **home folder**, outside the project. The first run of the pipeline then extracts their landmarks, which takes a while.

> **License.** ASL Citizen (Desai et al., 2023, Microsoft Research) may be used for non-commercial research only. The data and **anything derived from it may not be redistributed**. Do not copy it into the project folder, commit it, or upload it anywhere. The `.gitignore` already excludes it.

### C2. Run the Week 10 pipeline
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

### C3. Week 9 only (WLASL, no ASL Citizen needed)
```bash
python scripts/run_week9_pipeline.py      # about 25 minutes, results in benchmark_results_week9.json
```
To download the WLASL videos themselves (optional, only for re-extracting landmarks or the replay check):
```bash
python scripts/download_wlasl_subset.py   # -> data/wlasl_videos/
```
Many WLASL links are dead. In testing, 149 of 547 clips could be downloaded, and YouTube clips additionally need `pip install yt-dlp`.

---

# Part D: The older weekly pipelines (Weeks 1–8)

Weeks 1–8 were trained and tested on a **rendered (computer-drawn) hand benchmark**, not on real signing. These pipelines test that the software works end to end. Their models **do not** recognize real signs, so use Parts A–C for anything about real accuracy.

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

# Part E: Build the PDF reports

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

# Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'numpy'` (or torch, cv2, mediapipe) | The virtual environment is not active, or a different Python is running. Activate it with `venv\Scripts\Activate.ps1` (Step 4) and run `python --version` to check you are on 3.12. In VS Code, choose the `venv` interpreter with *Python: Select Interpreter*. |
| `TypeError: __cinit__() takes exactly 4 positional arguments`, `InconsistentVersionWarning`, or `No module named 'psutil'` | Packages were installed from an older copy of `requirements.txt` or upgraded afterwards. With the venv active, run `pip install -r requirements.txt` again to install the pinned versions. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, then run `venv\Scripts\Activate.ps1` again. |
| `(venv)` is missing from the prompt, or `pip`/`python` uses the wrong Python | The environment is not active (each new window needs it). Run `venv\Scripts\Activate.ps1` from the `signlan` folder. |
| `py -3.12` says `No suitable Python runtime found` | Python 3.12 is not installed. Install it (Step 1), open a new PowerShell window, and repeat Step 4 after deleting the `venv` folder. |
| `pip install` fails on `mediapipe` | Your Python version is not supported by MediaPipe. Install Python 3.12 and recreate the virtual environment. |
| The demo window is black or says the camera can't be opened | Close other apps that use the camera (Zoom, Teams). Try `--cam 1`. On macOS, allow camera access for the terminal in *System Settings → Privacy & Security → Camera*. |
| Error downloading `hand_landmarker.task` or `pose_landmarker_lite.task` | The first run needs internet access. Check your connection or firewall and run the command again. |
| The demo never shows a word | Make sure your shoulders and face are visible, start with your hands **down**, and lower them fully after each sign. Press `SPACE` to force a result. |
| The demo shows the wrong words | Check the lighting and framing first, then record your own samples (Part B). |
| `run_week10_pipeline.py` prints `manifest.json not found; skipped` | The ASL Citizen data isn't downloaded, so only WLASL is used. Run Part C, step C1 first. |
| Training is very slow or the computer freezes | Lower `--workers` (for example `--workers 2`) and `--epochs`. |

---

# Where things are

```
signlan/
├── scripts/
│   ├── demo_webcam.py                  # live demo (Step 6)
│   ├── record_samples.py               # record your own examples (Part B)
│   ├── download_asl_citizen_subset.py  # ASL Citizen download (C1)
│   ├── download_wlasl_subset.py        # WLASL download (C3)
│   ├── run_week10_pipeline.py          # final evaluation and demo models (C2)
│   └── run_week1_pipeline.py … run_week9_pipeline.py
├── src/                    # feature extraction, models, training, evaluation, live recognizer
├── models/week10/          # final demo models (ensemble of 5 deep models + 2 baselines)
├── data/processed/         # cached landmarks and all benchmark results (JSON)
├── config/vocabulary.json  # the word list
├── tests/                  # 94 unit tests
├── report_week*.tex        # weekly progress reports
└── README.md               # technical summary of each week
```

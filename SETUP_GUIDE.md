# VirtualConductor — Comprehensive Setup & Developer Guide

> **Purpose of this document:** A complete, from-scratch onboarding guide for any developer picking up this project. It covers the architecture, all scripts, all dependencies, common pitfalls, and every workflow you might run.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Layout](#2-repository-layout)
3. [Architecture Deep Dive](#3-architecture-deep-dive)
4. [Environment Setup](#4-environment-setup)
5. [Full Dependency Reference](#5-full-dependency-reference)
6. [Pretrained Checkpoints](#6-pretrained-checkpoints)
7. [Dataset — ConductorMotion100](#7-dataset--conductormotion100)
8. [Quick-Start: Running Inference on Your Own Music](#8-quick-start-running-inference-on-your-own-music)
9. [Extended Pipeline: Instrument Activity Overlay](#9-extended-pipeline-instrument-activity-overlay)
   - [9a. PANNs-based detection (recommended)](#9a-panns-based-detection-recommended)
   - [9b. Demucs-based detection (alternative)](#9b-demucs-based-detection-alternative)
   - [9c. MIDI extraction (experimental)](#9c-midi-extraction-experimental)
10. [Training from Scratch](#10-training-from-scratch)
    - [Step 1 — Contrastive Learning (M²S-Net)](#step-1--contrastive-learning-ms-net)
    - [Step 2 — Optional: hard-test M²S-Net](#step-2--optional-hard-test-ms-net)
    - [Step 3 — Generative Learning (M²S-GAN)](#step-3--generative-learning-ms-gan)
11. [Script Reference](#11-script-reference)
12. [Model Architecture Reference](#12-model-architecture-reference)
13. [Known Issues & Troubleshooting](#13-known-issues--troubleshooting)
14. [Reading the Code: Tips for New Contributors](#14-reading-the-code-tips-for-new-contributors)

---

## 1. Project Overview

**VirtualConductor** is a research system that generates realistic orchestral-conductor body-motion videos, driven purely by music audio. Given any music file, it:

1. Extracts a Mel spectrogram (90 Hz "music frames").
2. Passes it through a pretrained **Generator** (M²S-GAN) that produces a sequence of 13 2-D body keypoints at 30 fps.
3. Renders those keypoints as a stick-figure video and mixes the original audio back in.

As an extension developed on top of the original paper code, this repo also adds an **instrument-activity overlay pipeline** that uses [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) (Pretrained Audio Neural Networks) to detect which orchestral instruments are playing at each moment, and stamps that information on the rendered video.

**Key papers:**
- ICME 2021 (Best Demo): [VirtualConductor: Music-driven Conducting Video Generation System](https://arxiv.org/abs/2108.04350)
- JCST 2022: [Self-Supervised Music-Motion Synchronization Learning for Music-Driven Conducting Motion Generation](https://link.springer.com/article/10.1007/s11390-022-2030-z)

---

## 2. Repository Layout

```
VirtualConductor/
│
├── SETUP_GUIDE.md              ← You are here
├── README.md                   ← Original upstream README (paper-focused)
│
│── ── Core training/eval scripts (root) ──────────────────────────────────────
├── M2SNet_train.py             Stage 1: contrastive learning (trains M²S-Net)
├── M2SNet_eval.py              Evaluator for M²S-Net
├── M2SGAN_train.py             Stage 2: generative learning (trains M²S-GAN Generator)
├── M2SGAN_eval.py              Evaluator for M²S-GAN
│
│── ── Extended pipeline scripts (additions by Daiwik) ────────────────────────
├── check_feasibility.py        Simple end-to-end inference test (CUDA-only)
├── check_feasibility_activity.py  Full activity-overlay pipeline (CPU/CUDA)
├── extract_activity.py         Demucs-based RMS activity extractor (alternative)
├── extract_midi.py             Basic Pitch MIDI extractor + piano-roll visualiser
│
│── ── Utilities ──────────────────────────────────────────────────────────────
├── nump_check.py               Debug helper: probes all installed packages for NumPy ABI conflicts
├── models.json                 (Currently empty — reserved for future model registry)
│
├── models/                     PyTorch model definitions
│   ├── Generator.py            M²S-GAN Generator (MusicEncoder + TCN decoder)
│   ├── Discriminator.py        1-D CNN Discriminator
│   ├── M2SNet.py               M²S-Net (contrastive sync classifier)
│   ├── MusicEncoder.py         Shared CNN music encoder
│   ├── MotionEncoder.py        Motion encoder (used in sync loss)
│   ├── TCN.py                  Dilated Temporal Convolutional Network
│   └── ST_GCN/                 Spatial-Temporal Graph Convolutional Network (auxiliary)
│
├── utils/                      Dataset, losses, training helpers
│   ├── dataset.py              ConductorMotionDataset (loads mel.npy + motion.npy)
│   ├── loss.py                 SyncLoss, RDE, SCE, gradient penalty, feature matching
│   ├── motion_utils.py         Keypoint visualisation (vis_motion, vis_img, smooth_motion)
│   ├── music_utils.py          extract_mel_feature() — librosa Mel spectrogram
│   └── train_utils.py          PairBuilder (hard/easy negative sampling), freeze/unfreeze
│
├── checkpoints/
│   ├── M2SNet/
│   │   ├── M2SNet_official_pretrained.pt        ← use for Stage 2 training
│   │   ├── M2SNet_test_official_pretrained.pt   ← use for MPE evaluation
│   │   └── hard/                                ← your trained checkpoints go here
│   └── M2SGAN/
│       ├── M2SGAN_official_pretrained.pt        ← use for inference
│       └── hard/                                ← your trained checkpoints go here
│
├── audioset_tagging_cnn/       PANNs repo (cloned as a git submodule / subdirectory)
│   ├── pytorch/models.py       Cnn14, Cnn14_DecisionLevelMax, etc.
│   ├── metadata/
│   │   └── class_labels_indices.csv  ← AudioSet 527-class label map
│   └── Cnn14_mAP=0.431.pth    ← PANNs pretrained checkpoint (~312 MB)
│
├── ProspectiveCup/             Competition sub-project (Prospective Cup track)
│   ├── README.md               Competition-specific instructions
│   ├── train.py                Competition training entry point
│   ├── eval.py                 Competition evaluation entry point
│   ├── test_unseen.py          Batch inference for unseen audio files
│   ├── models/                 Competition model variants
│   ├── utils/                  music_utils.py, motion_utils.py (same API as root utils)
│   └── test/
│       ├── test_samples/       Drop your .mp3/.wav files here for quick inference
│       └── result/             Generated videos land here
│
├── assets/                     Images used in README.md
├── environment.yml             Conda environment spec (pinned versions)
└── requirements.txt            pip requirements (alternative to conda)
```

---

## 3. Architecture Deep Dive

### The Two-Stage Approach

```
┌──────────────────────────────────────────────────────────────────┐
│  STAGE 1 — Contrastive Learning  (M²S-Net)                       │
│                                                                  │
│  Input: (music_clip, motion_clip) pairs                          │
│  Task:  binary classifier → "are these in sync?"                 │
│  Output: learned MusicEncoder + MotionEncoder embeddings         │
│                                                                  │
│  MusicEncoder ──┐                                                │
│                 ├──► M²S-Net head ──► sync probability (0–1)     │
│  MotionEncoder ─┘                                                │
└──────────────────────────┬───────────────────────────────────────┘
                           │  Transfer MusicEncoder weights
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  STAGE 2 — Generative Learning  (M²S-GAN)                        │
│                                                                  │
│  Generator:                                                      │
│    MusicEncoder (pretrained, frozen) ──► 64-dim music features   │
│    Noise vector (8-dim) ──► ConvTranspose upsampling ──► 64-dim  │
│    Concat (128-dim) ──► Dilated TCN ──► 13 × 2 keypoints @ 30fps │
│                                                                  │
│  Discriminator:  1-D CNN on keypoint sequences                   │
│  Losses:  adversarial (WGAN-GP) + sync loss (MotionEncoder) + MSE│
└──────────────────────────────────────────────────────────────────┘
```

### Key Rates and Dimensions

| Signal | Rate | Shape per 60s clip |
|---|---|---|
| Mel spectrogram (input) | 90 Hz | `(5400, 128)` |
| Generator noise | one vector per second | `(N_sec, 8)` |
| Keypoint output (motion) | 30 Hz | `(1800, 13, 2)` |
| PANNs framewise output | ~100 Hz | `(frames, 527)` |

### PANNs Instrument Activity (Extension)

The `check_feasibility_activity.py` module adds a real-time instrument-detection overlay using `Cnn14_DecisionLevelMax` from the [audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn) repo. This model outputs per-frame probabilities across all 527 AudioSet classes at ~100 fps. A keyword filter narrows down the 527 classes to only orchestral-relevant ones, consecutive active frames are merged into time intervals, and those intervals are rendered as a text overlay on the video.

---

## 4. Environment Setup

> **Recommended:** Use the `environment.yml` Conda spec. The key version constraints are non-trivial and `pip install` alone often leads to NumPy ABI conflicts.

> **⚠️ Python version:** The repo was developed and tested with **Python 3.10** (as reflected by the pinned packages in `requirements.txt`). The upstream paper used Python 3.6, but the extended scripts (`check_feasibility_activity.py`, `extract_activity.py`, `extract_midi.py`) require Python 3.8+ for walrus operators and f-string features. **Use Python 3.10** to match the tested environment exactly.

### 4.1 Prerequisites

| Tool | Required version | Where to get it | Notes |
|---|---|---|---|
| Anaconda / Miniconda | any | [miniconda](https://docs.conda.io/en/latest/miniconda.html) | Strongly preferred over bare pip |
| Python | **3.10** | via conda (see below) | Matches the pinned `requirements.txt` |
| CUDA Toolkit | **11.3** | [nvidia.com](https://developer.nvidia.com/cuda-11.3.0-download-archive) | CPU-only works for inference only |
| cuDNN | **8.2.1** | [nvidia.com (account required)](https://developer.nvidia.com/rdp/cudnn-archive) | Must match CUDA 11.3 |
| ffmpeg | any | via conda-forge (see below) | **Do not use a system-level ffmpeg** — it conflicts with moviepy |
| Git | any | [git-scm.com](https://git-scm.com/) | For cloning |
| 7-Zip / WinRAR | any | — | Needed to extract the `.rar` dataset archives |

**GPU notes:**
- Any NVIDIA GPU with **≥6 GB VRAM** works for inference.
- Training requires **≥8 GB VRAM** (12 GB recommended; the paper used a Titan Xp).
- CPU-only systems can run `check_feasibility_activity.py` and `extract_activity.py` / `extract_midi.py`, but PANNs inference will be significantly slower (~2–4 min per 3-minute piece).
- AMD / Apple Silicon GPUs are **not supported** — the code uses PyTorch's CUDA backend directly.

### 4.2 Create the Conda Environment

**Option A — use the provided spec (recommended):**

```bash
conda env create -f environment.yml
conda activate VirtualConductor
```

The `environment.yml` file pins every package to the exact versions tested. If this fails (e.g., the CUDA version on your machine differs), use Option B.

**Option B — build manually for Python 3.10 + CUDA 11.3:**

```bash
conda create -n VirtualConductor python=3.10 -y
conda activate VirtualConductor

# PyTorch 1.12.1 with CUDA 11.3 — exact versions from requirements.txt
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

# System-level ffmpeg — MUST come from conda-forge, not pip or system package manager
conda install ffmpeg -c conda-forge -y

# Core inference + training packages (pinned versions from requirements.txt)
pip install \
    librosa==0.11.0 \
    matplotlib==3.10.7 \
    scipy==1.15.3 \
    tqdm==4.67.1 \
    moviepy==2.2.1 \
    opencv-python==4.12.0.88 \
    tensorboard==2.20.0 \
    numpy==1.26.4
```

**Option C — different CUDA version:**

If you have CUDA 11.6 or 11.7, substitute the matching PyTorch wheel from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). All other packages are CUDA-agnostic and can be installed identically. CUDA 12.x requires PyTorch ≥ 2.0 — **not tested with this repo**.

### 4.3 Install PANNs Dependencies

The PANNs `audioset_tagging_cnn` code is already present as the `audioset_tagging_cnn/` subdirectory inside this repo. You do **not** need to clone it separately. Its single pip dependency is:

```bash
pip install torchlibrosa
```

`torchlibrosa` provides GPU-accelerated mel spectrogram computation used inside `Cnn14_DecisionLevelMax`. Without it the PANNs model will fail to import.

`check_feasibility_activity.py` adds `audioset_tagging_cnn/` to `sys.path` at runtime via `--panns-root`, so no `pip install -e .` is required for the PANNs repo itself.

### 4.4 Install Optional Packages

These are **not** needed for the core inference or training pipeline:

```bash
# ── extract_activity.py (Demucs source-separation)
#    Demucs will auto-download its model weights (~900 MB) on first run.
pip install demucs

# ── extract_midi.py (Basic Pitch MIDI extraction)
#    Requires TensorFlow internally; installs it automatically.
pip install basic-pitch pretty_midi
```

**Platform notes for optional packages:**
- `demucs` requires `ffmpeg` to be accessible on `PATH`. Since we install it via conda-forge, this is satisfied automatically inside the activated environment.
- `basic-pitch` installs TensorFlow as a dependency. On Windows this additionally requires the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

### 4.5 Verify Your Environment

Run the numpy compatibility checker (recommended after any `pip install` that could silently downgrade NumPy):

```bash
python nump_check.py 2>&1 | tail -20
```

Look for `No obvious package produced a NumPy ABI warning`. If you see warnings, the report will name the offending package. Common fix:

```bash
# Example: opencv-python compiled against a different NumPy
pip install opencv-python==4.12.0.88
```

Also verify PyTorch can see your GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Expected output (GPU machine): `1.12.1+cu113 True NVIDIA GeForce RTX ...`

---

## 5. Full Dependency Reference

This section lists every package required by the project, grouped by role. The **pinned version** column shows what is in the tested environment (`requirements.txt`). You do not need to specify every version manually if you use Option A or B from §4.2 — this table is for reference and debugging.

### Core Deep Learning

| Package | Pinned version | Why it's needed |
|---|---|---|
| `torch` | `1.12.1+cu113` | All model forward/backward passes |
| `torchvision` | `0.13.1+cu113` | Image transforms (used indirectly) |
| `torchaudio` | `0.12.1+cu113` | Audio I/O utilities |
| `numpy` | `1.26.4` | Array operations throughout; PANNs and librosa both require NumPy ≥ 1.21 |
| `scipy` | `1.15.3` | Signal processing (used by librosa) |
| `numba` | `0.62.1` | JIT compilation backend for librosa; must be compatible with your NumPy |
| `llvmlite` | `0.45.1` | Required by numba |

> **⚠️ NumPy version lock:** `numpy==1.26.4` is the last NumPy 1.x release. NumPy 2.x breaks binary ABI compatibility with many compiled extensions (`numba`, older `opencv` builds). Do not upgrade to NumPy 2.x unless you also rebuild every binary package.

### Audio Processing

| Package | Pinned version | Why it's needed |
|---|---|---|
| `librosa` | `0.11.0` | Mel spectrogram extraction (`utils/music_utils.py`) |
| `audioread` | `3.0.1` | Audio decoding backend used by librosa |
| `soundfile` | `0.13.1` | Fast audio I/O (WAV, FLAC) |
| `soxr` | `1.0.0` | High-quality resampling used by librosa |
| `torchlibrosa` | any | GPU-accelerated spectrogram for PANNs (`Cnn14_DecisionLevelMax`) |

### Video Rendering

| Package | Pinned version | Why it's needed |
|---|---|---|
| `moviepy` | `2.2.1` | Mux audio onto rendered AVI → final MP4 |
| `imageio` | `2.37.0` | Frame I/O backend for moviepy |
| `imageio-ffmpeg` | `0.6.0` | Bundled ffmpeg binary for imageio |
| `opencv-python` | `4.12.0.88` | Frame rendering, `cv2.VideoWriter` for AVI output |
| `pillow` | (pinned via conda) | Image utilities |

> **⚠️ moviepy 2.x API changes:** `moviepy==2.2.1` uses updated method names compared to moviepy 1.x. The code in `check_feasibility_activity.py` uses `subclipped()` and `with_audio()` (moviepy 2.x API). `check_feasibility.py` still uses the old `set_audio()` (moviepy 1.x API) — this is a known inconsistency. If you need to run both, stick to `moviepy==2.2.1` and note that `check_feasibility.py` may emit a deprecation warning.

### Visualisation & Logging

| Package | Pinned version | Why it's needed |
|---|---|---|
| `matplotlib` | `3.10.7` | Dataset visualisation, loss/metric plots |
| `tensorboard` | `2.20.0` | Training monitoring (`tensorboard --logdir runs`) |
| `tensorboard-data-server` | `0.7.2` | High-performance data backend for TensorBoard |
| `tqdm` | `4.67.1` | Progress bars in training loops and PANNs inference |

### Optional — Demucs (§9b)

| Package | Required version | Notes |
|---|---|---|
| `demucs` | any recent | Installs PyTorch-based source separation; will auto-download `htdemucs_6s` model weights (~900 MB) on first run |

### Optional — MIDI Extraction (§9c)

| Package | Required version | Notes |
|---|---|---|
| `basic-pitch` | any recent | Spotify's pitch tracker; pulls in TensorFlow as a dependency |
| `pretty_midi` | any recent | MIDI parsing and piano-roll visualisation |

### Platform-Specific Notes

**Windows:**
- Install the [Microsoft Visual C++ Redistributable 2015–2022](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) — required by PyTorch, TensorFlow, and several compiled Python extensions.
- Use **PowerShell** or **Anaconda Prompt** for all commands. Git Bash may have path issues with conda.
- Audio paths with spaces (e.g., `Beethoven Symphony 7.mp3`) must be quoted or escaped in shell commands.
- `ffmpeg` from conda-forge is self-contained inside the conda environment. If you have a system-level ffmpeg (from Chocolatey, Scoop, etc.), the conda version takes precedence when the environment is activated — this is the desired behaviour.

**Linux (Ubuntu 20.04 / 22.04):**
- The `environment.yml` was generated on Windows. On Linux, recreate manually using Option B in §4.2.
- Replace `conda install ffmpeg -c conda-forge` with your distro's package manager only as a fallback — the conda-forge version is preferred.
- If running on a headless server (no display), set `export MPLBACKEND=Agg` before running any matplotlib-dependent scripts.

**macOS (Intel):**
- CUDA is not available on macOS. All GPU-dependent modules will fall back to CPU.
- `check_feasibility.py` calls `.cuda()` unconditionally and **will crash** on macOS; use `check_feasibility_activity.py` instead.
- Install ffmpeg via Homebrew as a fallback: `brew install ffmpeg`.

**macOS (Apple Silicon / M1/M2/M3):**
- PyTorch 1.12.1 has limited MPS support. Training scripts have not been tested on MPS.
- PANNs inference may work with `device = torch.device('mps')` but has not been validated.

---

## 6. Pretrained Checkpoints

All official pretrained weights ship inside the repo:

| File | Size | Used by | Notes |
|---|---|---|---|
| `checkpoints/M2SGAN/M2SGAN_official_pretrained.pt` | ~1.5 MB | `check_feasibility.py`, `check_feasibility_activity.py`, `ProspectiveCup/test_unseen.py` | Main generator — use for all inference |
| `checkpoints/M2SNet/M2SNet_official_pretrained.pt` | ~0.7 MB | `M2SGAN_train.py` (`--M2SNet`) | Transfer MusicEncoder weights to Generator at start of Stage 2 |
| `checkpoints/M2SNet/M2SNet_test_official_pretrained.pt` | ~0.7 MB | `M2SGAN_eval.py` (`--M2SNet_test`) | Used only to compute MPE (Mean Perceptual Error) metric; skip if not evaluating |
| `audioset_tagging_cnn/Cnn14_mAP=0.431.pth` | ~312 MB | `check_feasibility_activity.py` (`--panns-checkpoint`) | PANNs Cnn14 pretrained on AudioSet; required for instrument detection |

> **Note:** The PANNs checkpoint (`Cnn14_mAP=0.431.pth`) is large (~312 MB) and is stored directly in the `audioset_tagging_cnn/` directory. It is tracked in Git LFS (if configured) or may need to be downloaded separately from the [PANNs releases page](https://github.com/qiuqiangkong/audioset_tagging_cnn/releases) if it appears as a Git LFS pointer file without the actual weights.

If you train your own models, new checkpoints are saved automatically to `checkpoints/M2SNet/<mode>/` and `checkpoints/M2SGAN/<mode>/` (or whichever `--mode` you choose).

---

## 7. Dataset — ConductorMotion100

The dataset is **not included** in the repository. Download the three splits:

| Split | Link | Samples |
|---|---|---|
| Train | [Baidu Pan](https://pan.baidu.com/s/1Pmtr7V7-9ChJqQp04NOyZg?pwd=3209) / [Google Drive](https://drive.google.com/drive/folders/1I2eFM-vEbqVXtD4sUPmGFSeNZeu_5JMu?usp=sharing) | 5,268 |
| Validation | [Baidu Pan](https://pan.baidu.com/s/1B5JrZnFCFvI9ABkuJeWoFQ?pwd=3209) | 290 |
| Test | [Baidu Pan](https://pan.baidu.com/s/18ecHYk9b4YM5YTcBNn37qQ?pwd=3209) | 293 |

Extract all three `.rar` files into a single directory (referred to as `<Your Dataset Dir>` in commands below). The expected layout:

```
<Your Dataset Dir>/
  train/
    0/    mel.npy   motion.npy
    1/    mel.npy   motion.npy
    ...
    5268/ mel.npy   motion.npy
  val/
    0/ ... 290/
  test/
    0/ ... 293/
```

Each sample covers **60 seconds** of data:
- `mel.npy` → shape `(5400, 128)` — Mel spectrogram at 90 Hz, 128 frequency bins
- `motion.npy` → shape `(1800, 13, 2)` — 13 keypoints × (x,y), at 30 Hz

To confirm the dataset looks correct, run:

```bash
python utils/dataset.py --dataset_dir <Your Dataset Dir>
```

This will visualise a mel spectrogram heatmap and a motion keypoint plot for the first sample.

---

## 8. Quick-Start: Running Inference on Your Own Music

This is the fastest way to see results. You need only a music file and the pretrained Generator checkpoint.

### Using the ProspectiveCup test script

```bash
# From the ProspectiveCup/ subdirectory:
cd ProspectiveCup

# Copy your music file(s) into the test samples folder
cp /path/to/your/music.mp3 test/test_samples/

# Run inference (must have a CUDA GPU)
python test_unseen.py --model ../checkpoints/M2SGAN/M2SGAN_official_pretrained.pt
```

Output videos are written to `test/result/<timestamp>/`. Each video is a stick-figure conductor animation with your music as the audio track.

> **Note:** `test_unseen.py` calls `.cuda()` unconditionally, so a GPU is required. For CPU-only inference, use `check_feasibility_activity.py` instead (it auto-detects CPU/CUDA).

### Using the root-level feasibility check (CUDA-only)

```bash
# From the repo root:
python check_feasibility.py
```

This script has its paths hardcoded at the bottom of the file. Edit these three lines if needed:

```python
model_path = 'checkpoints/M2SGAN/M2SGAN_official_pretrained.pt'
audio_path = 'ProspectiveCup/test/test_samples/Beethoven Symphony 7.mp3'
output_dir = 'ProspectiveCup/test/result/'
```

This renders **two** side-by-side conductor figures: the raw generated motion and a version with the arm keypoints shifted slightly downward (to visualise the effect of a simple post-processing transform).

---

## 9. Extended Pipeline: Instrument Activity Overlay

`check_feasibility_activity.py` is the most feature-complete script in the repo. It chains:

1. **PANNs inference** → detect which orchestral instruments are active at each frame
2. **M²S-GAN inference** → generate conductor motion
3. **Overlay rendering** → stamp instrument names on the video frame-by-frame
4. **Audio mux** → combine video + original audio into a final `.mp4`

**Dependencies required for this script** (all in §5):
- `torch`, `numpy`, `librosa`, `opencv-python`, `moviepy`, `tqdm` — core packages
- `torchlibrosa` — PANNs import requirement
- `audioset_tagging_cnn/` subdirectory — must be present (it's in the repo)
- `audioset_tagging_cnn/Cnn14_mAP=0.431.pth` — PANNs checkpoint

### 9a. PANNs-based detection (recommended)

This is the primary workflow. It uses the `Cnn14_DecisionLevelMax` model from the PANNs library, which produces frame-level predictions at ~100 fps across all 527 AudioSet classes.

**Full command:**

```bash
python check_feasibility_activity.py \
    --panns-root   audioset_tagging_cnn \
    --panns-checkpoint audioset_tagging_cnn/Cnn14_mAP=0.431.pth \
    --audio        ProspectiveCup/test/test_samples/Beethoven\ Symphony\ 7.mp3 \
    --model        checkpoints/M2SGAN/M2SGAN_official_pretrained.pt \
    --output-dir   output/beethoven
```

**All arguments:**

| Argument | Required | Default | Description |
|---|---|---|---|
| `--panns-root` | ✅ | — | Path to `audioset_tagging_cnn/` repo root |
| `--panns-checkpoint` | ✅ | — | Path to PANNs `.pth` file |
| `--audio` | ✅ | — | Path to input music file (mp3, wav, flac, etc.) |
| `--model` | ✅ | — | Path to M²S-GAN Generator `.pt` checkpoint |
| `--output-dir` | ❌ | `output` | Directory where output files are written |
| `--activity-json` | ❌ | `None` | Pre-computed activity JSON (skips PANNs inference if provided) |
| `--chunk-sec` | ❌ | `30.0` | Max audio chunk in seconds fed to PANNs at once. **Reduce if you run out of VRAM.** |
| `--confidence` | ❌ | `0.3` | Per-frame probability threshold (0–1) for an instrument to count as "active" |

**Output files** (all written to `--output-dir`):

| File | Description |
|---|---|
| `activity_panns.json` | Instrument activity intervals detected by PANNs (only written if `--activity-json` was not provided) |
| `activity_video_final.mp4` | Final rendered video with overlay + audio |

**Re-using a pre-computed activity file** (skip PANNs to save time on repeated runs):

```bash
python check_feasibility_activity.py \
    --panns-root audioset_tagging_cnn \
    --panns-checkpoint audioset_tagging_cnn/Cnn14_mAP=0.431.pth \
    --audio  ProspectiveCup/test/test_samples/Beethoven\ Symphony\ 7.mp3 \
    --model  checkpoints/M2SGAN/M2SGAN_official_pretrained.pt \
    --activity-json output/beethoven/activity_panns.json \
    --output-dir output/beethoven_v2
```

**How the PANNs integration works internally:**

1. `load_panns_model()` — loads `Cnn14_DecisionLevelMax` from `audioset_tagging_cnn/pytorch/models.py` using `strict=False` (the standard Cnn14 checkpoint is compatible with the framewise variant's conv backbone; the new att-head weights stay randomly initialised but are unused).
2. All parameters are frozen (`requires_grad = False`) since we are inference-only.
3. Audio is loaded at 32,000 Hz (PANNs' native sample rate) and chunked to avoid OOM.
4. `framewise_output` shape `[1, T, 527]` is extracted per chunk, concatenated.
5. The `_ORCHESTRAL_KEYWORDS` list filters the 527 AudioSet classes to ~30 orchestral-relevant ones.
6. `frames_to_intervals()` converts per-frame boolean activity into `{start, end}` time intervals, merging gaps ≤ 0.5s.

**Tuning tips:**

- Increase `--confidence` (e.g., `0.5`) to be more selective — less noise, fewer false positives.
- Decrease `--confidence` (e.g., `0.15`) to catch quieter instruments.
- Decrease `--chunk-sec` (e.g., `10.0`) if you hit CUDA OOM errors.
- On CPU: PANNs inference is slow but functional. A 3-minute piece takes ~2–4 minutes on CPU.

### 9b. Demucs-based detection (alternative)

`extract_activity.py` uses Facebook's Demucs source-separation model to split the audio into stems, then measures RMS energy per stem to detect activity. It's less accurate for orchestral music than PANNs but produces a `{drums, bass, piano, strings}` breakdown.

```bash
python extract_activity.py
```

Edit the paths at the bottom of the file:

```python
audio_file = r"C:\VirtualConductor\ProspectiveCup\test\test_samples\Beethoven Symphony 7.mp3"
out_dir    = r"C:\VirtualConductor\ProspectiveCup\test\result"
```

**Outputs:**
- `<out_dir>/demucs_outputs/htdemucs_6s/<basename>/` — separated stems (wav files)
- `<out_dir>/activity.json` — activity intervals per stem

The resulting JSON is format-compatible with `check_feasibility_activity.py`'s `--activity-json` argument, so you can chain them:

```bash
python extract_activity.py  # produces activity.json
python check_feasibility_activity.py \
    --panns-root audioset_tagging_cnn \
    --panns-checkpoint audioset_tagging_cnn/Cnn14_mAP=0.431.pth \
    --audio  ... \
    --model  ... \
    --activity-json output/activity.json
```

### 9c. MIDI extraction (experimental)

`extract_midi.py` uses Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch) model to transcribe the audio to MIDI, then visualises the piano roll.

```bash
python extract_midi.py
```

Edit paths at the bottom of the file. Outputs:
- `<out_dir>/<basename>_basic_pitch.mid` — MIDI file
- `<out_dir>/<basename>_midi_visualization.png` — Piano-roll plot

> **Note:** Basic Pitch works well for melodic signals (piano, vocals, single-instrument recordings) but degrades on dense orchestral audio. Treat this as exploratory/experimental.

---

## 10. Training from Scratch

> **Hardware:** A GPU with ≥8 GB VRAM is strongly recommended. The original paper used a Titan Xp. Training times listed are with a Titan Xp (12 GB).

Training follows two sequential stages. Both stages consume the ConductorMotion100 dataset (see §6).

### Step 1 — Contrastive Learning (M²S-Net)

Trains a synchrony classifier that learns to distinguish between music-motion pairs that are in sync vs. out of sync. The learned music and motion encoders are transferred to the Generator in Stage 2.

```bash
python M2SNet_train.py \
    --dataset_dir <Your Dataset Dir> \
    --mode hard
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--mode` | `hard` | Negative sampling strategy: `easy`, `hard` (recommended), `super_hard`, `hard_test` |
| `--dataset_dir` | `Dataset` | Root directory of ConductorMotion100 |
| `--num_epoch` | `400` | Total training epochs |
| `--batch_size` | `10` | Batch size |
| `--sample_length` | `30` | Excerpt length in seconds loaded from dataset |
| `--clip_length` | `10` | Length of sampled pairs for contrastive learning (seconds) |
| `--evaluate_epoch` | `10` | How often (in epochs) to run evaluation |

**Monitoring:**

```bash
tensorboard --logdir runs
```

Checkpoints are saved to `checkpoints/M2SNet/<mode>/`.

**Estimated time:** ~36 hours on Titan Xp.

### Step 2 — Optional: hard-test M²S-Net

Train a second M²S-Net on the **test set** (to be used later as the perceptual metric during M²S-GAN evaluation). Skip this if you don't need the MPE score.

```bash
python M2SNet_train.py \
    --dataset_dir <Your Dataset Dir> \
    --mode hard_test
```

**Estimated time:** ~2.5 hours.

### Step 3 — Generative Learning (M²S-GAN)

Trains the Generator (and Discriminator) using the learned music encoder from Stage 1.

```bash
python M2SGAN_train.py \
    --dataset_dir <Your Dataset Dir> \
    --M2SNet checkpoints/M2SNet/hard/M2SNet_last.pt \
    --mode hard
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--dataset_dir` | `Dataset` | Root directory of ConductorMotion100 |
| `--M2SNet` | `checkpoints/M2SNet/hard/M2SNet_last.pt` | Pretrained M²S-Net checkpoint (from Stage 1) |
| `--M2SNet_test` | `checkpoints/M2SNet/hard_test/M2SNet_last.pt` | Hard-test M²S-Net for MPE metric (Step 2) |
| `--transfer_music_encoder` | `True` | Copy MusicEncoder weights from M²S-Net → Generator |
| `--train_music_encoder` | `False` | Whether to fine-tune the transferred MusicEncoder |
| `--epoch_num` | `200` | Total training epochs |
| `--batch_size` | `20` | Batch size |
| `--sample_length` | `30` | Excerpt length (seconds) |
| `--CRITIC_ITERS` | `5` | Discriminator update steps per Generator step (WGAN) |
| `--lr` | `0.0005` | Learning rate for both G and D (RMSprop) |
| `--w_adv` | `1` | Weight of adversarial loss |
| `--w_sync` | `0.05` | Weight of sync (perceptual) loss |
| `--w_mse` | `0` | Weight of MSE loss (disabled by default) |
| `--w_gp` | `10` | Weight of gradient penalty |

**Monitoring:**

```bash
tensorboard --logdir runs
```

Checkpoints are saved to `checkpoints/M2SGAN/<mode>/`.

**Estimated time:** ~28 hours on Titan Xp.

---

## 11. Script Reference

### Root-level scripts

| Script | Purpose | CUDA required? |
|---|---|---|
| `M2SNet_train.py` | Train Stage 1 (contrastive) | ✅ |
| `M2SNet_eval.py` | Evaluate M²S-Net | ✅ |
| `M2SGAN_train.py` | Train Stage 2 (generative) | ✅ |
| `M2SGAN_eval.py` | Evaluate M²S-GAN | ✅ |
| `check_feasibility.py` | Basic end-to-end inference smoke test | ✅ (hardcoded `.cuda()`) |
| `check_feasibility_activity.py` | Full activity-overlay inference pipeline | ❌ (auto CPU/CUDA) |
| `extract_activity.py` | Demucs-based instrument activity extraction | ❌ |
| `extract_midi.py` | Basic Pitch MIDI extraction + piano roll | ❌ |
| `nump_check.py` | Diagnose NumPy ABI conflicts in environment | ❌ |

### ProspectiveCup/ sub-project scripts

| Script | Purpose |
|---|---|
| `test_unseen.py` | Batch inference on audio files in `test/test_samples/` |
| `train.py` | Competition training entry point |
| `eval.py` | Competition evaluation entry point |

---

## 12. Model Architecture Reference

### Generator (`models/Generator.py`)

```
Input:
  music    (B, T_mel, 128)   — Mel spectrogram at 90 Hz
  noise    (B, T_sec, 8)     — Gaussian noise, one vector per second

Pipeline:
  music  → MusicEncoder → (B, T_mel, 64)
  noise  → ConvTranspose1d stack (4 layers) → BatchNorm → (B, T_mel, 64)
  concat → (B, T_mel, 128)
         → Dilated TCN (6 layers, kernel=5, channels=64) → FC → Sigmoid
         → (B, T_mel, 26)
         → reshape → (B, T_mel, 13, 2)    ← 13 keypoints, (x,y) ∈ [0,1]

Output:  motion sequence at 30 Hz  (stride 3 from 90 Hz)
```

### M²S-Net (`models/M2SNet.py`)

```
Input:  music (B, T, 128) + motion (B, T, 13, 2)
        music  → MusicEncoder  → embedding
        motion → MotionEncoder → embedding
        element-wise product   → sync probability per frame
Output: (B, T, 1) — sync score
```

### Discriminator (`models/Discriminator.py`)

1-D CNN operating on keypoint sequences `(B, T, 26)`. Outputs a scalar realism score (WGAN, no sigmoid).

---

## 13. Known Issues & Troubleshooting

### "CUDA out of memory" during PANNs inference

Reduce the chunk size:

```bash
python check_feasibility_activity.py ... --chunk-sec 10.0
```

### NumPy ABI warnings / import errors

Run `python nump_check.py 2>&1 | grep -E "WARNING|ERROR"` to find the offending package. Typical culprits: `opencv-python`, `numba`, `librosa`. Reinstall to a version consistent with your NumPy version.

### `moviepy` / `ffmpeg` errors on video writing

Ensure `ffmpeg` was installed via conda-forge (not a system package):

```bash
conda install ffmpeg -c conda-forge -y
```

Do not mix a system-level ffmpeg with the conda environment's moviepy.

### `strict=False` warning from PANNs model loading

Expected. The log line `[PANNs] Note – N new parameters not in checkpoint` is normal. The standard Cnn14 checkpoint was trained without the DecisionLevelMax attention head; those new parameters are randomly initialised but only perform max-pooling over sigmoid frame scores, so they require no training.

### `check_feasibility.py` fails on CPU

`check_feasibility.py` calls `.cuda()` unconditionally. Use `check_feasibility_activity.py` instead, which uses `torch.device('cuda' if torch.cuda.is_available() else 'cpu')` throughout.

### `test_unseen.py` KeyError on motion file

The script expects audio files (not directories) to be placed directly inside `test/test_samples/`. Make sure you don't have nested subdirectories there.

### Video has no audio / audio is desynced

Verify that `moviepy` can read your audio format:

```python
from moviepy.editor import AudioFileClip
clip = AudioFileClip("your_file.mp3")
print(clip.duration)
```

If it raises an error, try converting your audio to wav first:

```bash
ffmpeg -i your_file.mp3 your_file.wav
```

---

## 14. Reading the Code: Tips for New Contributors

1. **Start with `check_feasibility_activity.py`** — it is the most self-contained and well-documented file in the repo. It demonstrates the full forward pass of every component.

2. **The Mel spectrogram is the universal bridge.** Music enters all models as a 128-bin Mel spectrogram at 90 Hz. `utils/music_utils.py::extract_mel_feature()` is the single function responsible for this.

3. **Motion is always `(T, 13, 2)`.** 13 body keypoints in (x, y) coordinates normalised to `[0, 1]`. Keypoints 9 and 10 are the hands/wrists (used for hand-trace visualisation in `vis_motion_with_activity`).

4. **Training uses `ConductorMotionDataset`** (`utils/dataset.py`). It loads 60-second clips and randomly samples shorter sub-clips of `sample_length` seconds. The `PairBuilder` in `utils/train_utils.py` then creates matched/mismatched pairs for contrastive learning.

5. **`ProspectiveCup/` is a self-contained sub-project.** It duplicates some utilities (`utils/music_utils.py`, `utils/motion_utils.py`) to avoid import path issues when run from inside its own directory. If you make changes to the root `utils/`, check whether `ProspectiveCup/utils/` also needs updating.

6. **PANNs is imported lazily.** `check_feasibility_activity.py` does not `import` the PANNs models at the top of the file — it adds `panns_root` to `sys.path` inside `load_panns_model()` based on the `--panns-root` CLI argument. This means you can run any other script in the repo without installing PANNs.

7. **`environment.yml` pins Python to 3.6.** This is intentional: the original paper code was written for Python 3.6 / PyTorch 1.10. Running on Python 3.9+ may work but is not officially tested. If you want to upgrade, the most likely breakpoints are `moviepy` API changes (e.g., `set_audio` → `with_audio`, `subclip` → `subclipped`) and `torch.load` warnings about `weights_only`.

# Neural Motion Path

Official implementation of **Neural Motion Path (NMP)**, a path-based interactive authoring system for pre-rendered character animation.  
Published in *IEEE Transactions on Visualization and Computer Graphics (TVCG)*, 2026.

> **[Paper](https://ieeexplore.ieee.org/document/11519541)** | **Project Page** (TODO) | **[Checkpoints](https://drive.google.com/drive/folders/1e7spLVowngMnwC1uq0dFhZ5rLxVwAiLd?usp=sharing)** | Code: this repo

---

## News

- **[2026]** Paper published in IEEE Transactions on Visualization and Computer Graphics (TVCG).

---

## Overview

NMP lets users edit full-body motion by manipulating **motion paths** — 3D joint trajectories — without specifying rotations. Given a user-edited path, the system infers plausible poses and enforces precise end-effector constraints in real time.

**Architecture:**

- **Motion Generator (MG)**: Synthesizes pose sequences frame-by-frame from a ±1-second context motion path. Uses a RotationNet (prevents average-pose collapse under position-only input) and a PoseNet, both based on a parameter-blended Mixture-of-Experts network.
- **Constraint Imposer (CI)**: Applies residual corrections at selected end effectors using an Explicit-Weight Sparse Expert Model (EW-SEM). Guarantees zero adjustment on unconstrained frames.

Runtime: ~58 fps on RTX 3070 + i5-13600KF. Edit-to-feedback latency: 0.016 s.

---

## How to Install

Requires Python 3.10, PyTorch 2.9.1, and CUDA 12.8.

```bash
conda env create -f environment.yml
conda activate nmp
```

Key packages installed:

| Package | Purpose |
|---|---|
| `pytorch=2.9.1`, `pytorch-cuda=12.8` | Training and inference |
| `numpy` | Motion data and matrix operations |
| `pyyaml` | Config loading (`settings/*.yaml`) |
| `tqdm` | Preprocessing progress |
| `matplotlib` | Training log plotting |
| `open3d` | Standalone demo viewer |

---

## Pretrained Checkpoints

Place the following files under `demo/data/pretrained/`:

```
demo/data/pretrained/
├── mogen_state.pth                # Motion Generator weights
├── mogen-train-normalization.npz  # MG input/output normalization
├── conimp_state.pth               # Constraint Imposer weights
├── conimp-train-normalization.npz # CI normalization
├── setting_config.yaml            # Config used at training time
└── setting_flag.yaml              # Flags used at training time
```

> Download the pretrained checkpoint archive from **[Google Drive](https://drive.google.com/drive/folders/1e7spLVowngMnwC1uq0dFhZ5rLxVwAiLd?usp=sharing)**.

If you train from scratch, copy the saved weights and the config backup from `data/training_results/` to this directory. See the [Training](#training) section.

---

## Dataset

NMP trains on **[LaFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)** (77 sequences, 496,672 frames, 30 fps). The train/eval split follows the original LaFAN1 protocol: subjects 1–4 for training, subject 5 for evaluation.

**Step 1 — Download LaFAN1:**

```bash
git lfs install
git clone https://github.com/ubisoft/ubisoft-laforge-animation-dataset
```

The BVH files are located under `ubisoft-laforge-animation-dataset/lafan1/`.

**Step 2 — Organize the data:**

Copy the BVH files for subjects 1–4 into both training directories (the same files go in each):

```
data/
└── mocap/
    ├── LaFAN1-mogen-train/    # subjects 1–4 BVH files (Motion Generator)
    └── LaFAN1-conimp-train/   # subjects 1–4 BVH files (Constraint Imposer)
```

> Directory names are derived from the `model.dataset` value in `settings/flag.yaml` (`"LaFAN1"` by default). The names are case-sensitive on Linux/macOS.

**Step 3 — Preprocess** — converts BVH files into `.npz` tensors (run from repository root):

```bash
python data_loaders/preprocessing.py
```

Output datasets are written to `data/io/`. Normalization statistics (mean/std) are saved alongside the dataset and are required for training and inference.

---

## How to Run

All commands should be run from the **repository root**.

### Training

1. Edit `settings/flag.yaml` to choose what to train:

```yaml
train_mogen: true   # Train Motion Generator
train_conimp: true  # Train Constraint Imposer
```

2. Run training:

```bash
python training/train.py
```

Training logs and model weights are saved to `data/training_results/`.

Key hyperparameters (from `settings/config.yaml`):

| Parameter | Value |
|---|---|
| Batch size | 256 |
| Learning rate | 1e-4 (AdamW) |
| Weight decay | 0.0025 |
| Scheduler | CosineAnnealingWarmRestarts |
| MG training epochs | 300 |
| CI training epochs | 300 |

> Training takes ~7.8 h for MG and ~11 h for CI on a single Titan RTX.

After training, copy model weights and config files from `data/training_results/` to `demo/data/pretrained/` to use them in the demo.

### Inference

The demo viewer loads pretrained weights and renders NMP-generated motion in an Open3D window.

**Step 1 — Convert a BVH file to the demo input format:**

```bash
python demo/export_bvh_json.py demo/data/130_walk3_subject4.bvh \
    --out demo/input_from_bvh.json
```

A sample BVH (`demo/data/130_walk3_subject4.bvh`) is included.

**Step 2 — Launch the viewer:**

```bash
python demo/open3d_viewer.py
```

To specify a different input file or checkpoint directory:

```bash
python demo/open3d_viewer.py <path/to/input.json> --pretrained-dir <path/to/pretrained/>
```

**Viewer keyboard controls:**

| Key | Action |
|---|---|
| `Space` | Play / Pause |
| `Q` | Cycle hand trajectory lift (4 levels) |
| `W` | Cycle body height compression (4 levels) |
| `E` | Cycle root trajectory compression (4 levels) |
| `R` | Cycle lateral expansion (4 levels) |

---

## Quick Start

Run the demo using the included sample BVH (pre-converted JSON is already in the repo):

```bash
# 1. Activate environment
conda activate nmp

# 2. Launch Open3D viewer (requires pretrained weights in demo/data/pretrained/)
python demo/open3d_viewer.py
```

---

## Citation

If you use this code, please cite our paper and the LaFAN1 dataset:

```bibtex
@article{yi2026nmp,
  title     = {Neural Motion Path: a Path-based Authoring System for Pre-rendered Character Animation},
  author    = {Yi, Jiwon and Lee, Yoonsang},
  journal   = {IEEE Transactions on Visualization and Computer Graphics},
  year      = {2026},
  pages     = {1--14},
  doi       = {10.1109/TVCG.2026.3693253},
  publisher = {IEEE}
}

@article{harvey2020robust,
  title     = {Robust Motion In-Betweening},
  author    = {Harvey, F{\'e}lix G and Yurick, Mike and Nowrouzezahrai, Derek and Pal, Christopher},
  journal   = {ACM Transactions on Graphics},
  volume    = {39},
  number    = {4},
  pages     = {60:1--60:12},
  year      = {2020},
  publisher = {ACM}
}
```

---

## License

The **source code** in this repository is released under the [MIT License](LICENSE).

The pretrained model weights are trained on [LaFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0) and are intended for non-commercial research use only.

---

## Acknowledgements

- Motion capture dataset: [**LaFAN1**](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Harvey et al., 2020, CC BY-NC-ND 4.0)
- 3D visualization: **Open3D**
- Deep learning: **PyTorch**

---

## TODO

- [ ] Add project page URL to the header

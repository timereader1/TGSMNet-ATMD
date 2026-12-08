# Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection (AAAI 2027)

[![arXiv](https://img.shields.io/badge/arXiv-2612.10663-b31b1b.svg)](https://arxiv.org/abs/2612.10663)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official PyTorch implementation of **TGSMNet**, **TGSMNet-S**, and **ATMD**
(*Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection*, AAAI 2027).

This repository provides the TGSMNet temporal-window teacher, the causal streaming
TGSMNet-S student, the ATMD distillation objective, unified training and evaluation
entry points, six pretrained checkpoints, and reference evaluation outputs on
IRSatVideo-LEO, NUDT-MIRSDT-HiNo, and TSIRMT.

## Overview

<p align="center">
  <img src="assets/framework.png" width="100%" alt="TGSMNet, TGSMNet-S, and ATMD Framework Overview"/>
</p>

*Framework overview of Asymmetric Temporal Modulation Distillation (ATMD) transferring window-level temporal discrimination from TGSMNet to the lightweight streaming student TGSMNet-S.*

## Directory Structure

```text
.
|-- train_teacher.py             # Train the TGSMNet teacher
|-- infer_teacher.py             # Evaluate the TGSMNet teacher
|-- train_student.py             # Train TGSMNet-S with ATMD
|-- infer_student.py             # Run streaming TGSMNet-S inference
|-- model/                       # TGSMNet and TGSMNet-S
|-- utils/                       # Unified data processing, losses, and metrics
|-- causal-conv1d/               # Modified causal-conv1d (v1.0.0) source
|-- mamba/                       # Modified mamba-ssm (v1.0.1) source
|-- assets/                      # Figures for documentation
|-- weights/                     # Six reference checkpoints
`-- results/                     # Reference teacher/student inference outputs
```

The `mirsdt` command-line name denotes the NUDT-MIRSDT-HiNo dataset.
All four entry-point scripts support `leo`, `mirsdt`, and `tsirmt` directly;
there are no additional training or inference wrappers.

## Data Processing

Data processing is consolidated into two modules:

- `utils/teacher_dataset.py` reads sequence clips for teacher training,
  teacher evaluation, and teacher-guided student training.
- `utils/student_stream_dataset.py` reads ordered frames for causal student
  inference and marks each scene boundary so the student state can be reset.

Both modules support all three datasets. Dataset-specific split files,
directory layouts, image extensions, normalization statistics, crop sizes,
sample rates, batch sizes, and alignment sizes are declared once in
`utils/experiment_config.py`.

## Requirements

The code was tested with Python 3.10, PyTorch 2.1.1, CUDA 11.8,
`causal-conv1d==1.0.0`, and `mamba-ssm==1.0.1`. This repository includes the
modified `causal-conv1d/` and `mamba/` packages required by TGSMNet and
TGSMNet-S (providing the bidirectional temporal/spatial scan modes used by the
teacher and the causal `step()` interface used by the streaming student).

Install the Python dependencies and build the bundled custom packages from
source:

```bash
# 1. Install PyTorch (CUDA 11.8) and base dependencies
pip install -r requirements.txt

# 2. Install the modified causal-conv1d and mamba-ssm packages from local source
pip install --no-build-isolation --no-deps ./causal-conv1d
pip install --no-build-isolation --no-deps ./mamba
```

Alternatively, if you already have `mamba-ssm==1.0.1` installed, you can replace
`mamba_ssm/modules/mamba_simple.py` in your active environment with the
standalone `mamba_simple.py` (which matches `mamba/mamba_ssm/modules/mamba_simple.py`).

## Dataset Layout

Pass one dataset directory with `--data_dir`, or pass the parent containing all
three datasets with `--data_root`. In the latter case, the expected directory
names are:

```text
datasets/
|-- IRSatVideo-LEO/
|-- NUDT-MIRSDT-HiNo/
`-- TSIRMT/
```

Datasets are not redistributed. Use the official dataset releases and splits.
Training uses each dataset's training split; evaluation uses its official
validation or test split as configured in `utils/experiment_config.py`.

## Default Configuration

| Dataset | CLI name | Training sample rate | Inference sample rate | Inference padding (`--align_size`) | Batch size |
| --- | --- | ---: | ---: | ---: | ---: |
| IRSatVideo-LEO | `leo` | 5 | 1 | 32 | 6 |
| NUDT-MIRSDT-HiNo | `mirsdt` | 2 | 1 | 32 | 6 |
| TSIRMT | `tsirmt` | 2 | 1 | 8 | 6 |

These defaults apply to both teacher and student training. The unified release
uses 24-frame clips, seed 42, 40 teacher epochs, 120 student epochs, AdamW, and
a cosine-annealing scheduler. Teacher and student learning rates are `5e-4`
and `3e-4`, respectively. Explicit command-line arguments override the
registry defaults.

Teacher and student inference both use sample rate 1 for all datasets, so no
evaluation frames are skipped. During inference, input frames are padded to a
spatial multiple of `32` for `leo` (IRSatVideo-LEO) and `mirsdt`
(NUDT-MIRSDT-HiNo), and `8` for `tsirmt` (TSIRMT); both `infer_teacher.py` and
`infer_student.py` apply these dataset-specific defaults automatically unless
overridden with `--align_size`. Student inference processes frames sequentially,
clears cached states at scene boundaries, and uses the fixed state-decay factor
`0.98` for all three datasets.

## Reference Weights

```text
weights/
|-- teacher_LEO.pth
|-- student_LEO.pth
|-- teacher_MIRSDT.pth
|-- student_MIRSDT.pth
|-- teacher_TSIRMT.pth
`-- student_TSIRMT.pth
```

Teacher checkpoints contain `model_state_dict`. Student checkpoints contain
`student_state_dict` together with the training metadata saved by the ATMD
trainer. The unified entry points select the matching checkpoint automatically.

## Training

The teacher and student have separate direct entry points. Run commands from
this directory:

```bash
python train_teacher.py --dataset leo --data_root /path/to/datasets
python train_student.py --dataset leo --data_root /path/to/datasets
```

Replace `leo` with `mirsdt` or `tsirmt`. To use a single dataset directory,
replace `--data_root` with `--data_dir`.

TGSMNet is frozen during student training. ATMD supervises the raw TSFiLM
scale/shift tensors at S4 and S8 and applies background-only prediction-level
suppression.

## Inference

Teacher window inference:

```bash
python infer_teacher.py --dataset leo --data_root /path/to/datasets
```

Student streaming inference:

```bash
python infer_student.py --dataset leo --data_root /path/to/datasets
```

The default checkpoint is resolved from `weights/`. Generated outputs are
written below `outputs/<dataset>/` unless `--save_dir` is supplied. The bundled
reference outputs are stored separately below `results/` and are never
overwritten by the default evaluation command.

For controlled ablations, `train_student.py` exposes `--seed`, `--workers`,
`--val_workers`, `--no_kd`, `--beta_fg`, `--beta_bg`, and `--gamma`; the
default values preserve the released Full ATMD protocol. Each training run
writes `run_config.json`, and streaming inference writes a structured
`metrics.json` containing the decay factor, checkpoint hash, and checkpoint
metadata.

## Reference Results

All reference outputs are stored under `results/<dataset>/{teacher,student}/`.

| Model | IRSatVideo-LEO ($P_d$/$F_a$/AUC) | NUDT-MIRSDT-HiNo ($P_d$/$F_a$/AUC) | TSIRMT ($P_d$/$F_a$/AUC) | #Params (M) | GFLOPs | FPS |
| --- | :---: | :---: | :---: | ---: | ---: | ---: |
| **TGSMNet (Teacher)** | 96.43 / 0.04 / 98.52 | 64.34 / 1.09 / 95.49 | 91.37 / 34.25 / 98.94 | 1.001 | 3.00 | 445.04 |
| **TGSMNet-S (Student)** | 94.25 / 0.16 / 98.68 | 63.04 / 1.75 / 95.07 | 86.95 / 46.52 / 98.84 | 0.266 | 0.73 | 468.95 |

$P_d$ and AUC are reported in $10^{-2}$, and $F_a$ in $10^{-5}$.

### Detection--Efficiency Trade-off

<p align="center">
  <img src="assets/tradeoff.png" width="65%" alt="Detection-Efficiency Trade-off on IRSatVideo-LEO"/>
</p>

### Qualitative Comparison

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative Comparison across Three Benchmarks"/>
</p>

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{zhou2027atmd,
  title={Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection},
  author={Zhou, Xiang and Li, Ruojing and Wang, Yingqian and Zhang, Xin and Ying, Xinyi and Chen, Huaiyu and Chen, Jun},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

Original code in this release is provided under the Apache License 2.0.
See `LICENSE` for details. The bundled `causal-conv1d/` and `mamba/` packages
retain their original licenses (see `causal-conv1d/LICENSE` and `mamba/LICENSE`).

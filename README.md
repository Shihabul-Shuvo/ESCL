<div align="center">

<h1>When Does Retention Prevent Correction?<br>Evidence-Selective Updates for Medical Vision-Language Models</h1>

</div>

## Overview

When a medical model is updated, it should keep its correct answers on cases that show the finding without a shortcut cue
(Group 1), and it should correct its false alarms on cases that show the cue without the finding (Group 2). Ordinary
fine-tuning may correct the false alarms but forget the correct answers. Retention methods keep old behavior as a whole,
so they may also keep the false alarms. We call this the **retention-correction conflict**.

**ESCL** (evidence-selective continual learning) measures two evidence responses at the old checkpoint by masking
released region references against matched control regions: the finding response $F$ and the shortcut response $S$.
Their signed gradients are stored as a compact low-rank memory before the learner loses the old images. During the
update, a **finding floor** penalizes a predicted drop of $F$ and a **shortcut ceiling** penalizes a predicted rise of
$S$, with no replay of old images and no old teacher model.

| | Experiment 1 (`exp1`) | Experiment 2 (`exp2`) | Experiment 3 (`exp3`) |
|:---|:---|:---|:---|
| Question | Is this skin lesion a melanoma? | Is a pneumothorax visible on the current chest radiograph? | Same as Experiment 2 |
| Images and label | ISIC 2019 | SIIM-ACR | NIH ChestX-ray14, Google expert labels |
| Finding region | IMA++ lesion masks | SIIM-ACR pneumothorax masks | Not used |
| Shortcut status | DermArtifactDB ink labels | Synthetic marker, known by construction | NEATX drain labels |
| Shortcut region | Missouri S&T ink masks | Exact marker mask | Not used |
| Hypotheses | H1 to H4 | H1 to H4 | H1 |

## Method

The VLM answers one fixed yes/no question. Both complete answers are scored with teacher forcing, and the margin is
$m_w(x) = \log p_w(\text{yes} \mid x, q) - \log p_w(\text{no} \mid x, q)$. The control-corrected drop of a region $R$ is

$$D_w(x, R) = \frac{1}{K}\sum_{j=1}^{K} m_w\big(I(x, C_j)\big) - m_w\big(I(x, R)\big),$$

and the response $\mathcal{R}_{b,r}$ is its mean over the eligible cases of stratum $b$. The memory stores the truncated
SVD of $\nabla_w \mathcal{R}_{b,r}(w_0)$ for every LoRA factor, together with the anchor
$a_{b,r} = \sum_l \langle \tilde G_{b,r,l}, w_{0,l} \rangle_F$, so the predicted change is
$\delta_{b,r}(w) = \sum_l \langle \tilde G_{b,r,l}, w_l \rangle_F - a_{b,r}$. The update minimizes

$$L(w) = L_\text{new}(w) + \lambda\Big(\sum_b \pi_{b,F}\Big[\tfrac{-\delta_{b,F} - \epsilon_{b,F}}{s_{b,F}}\Big]_+^2
+ \sum_b \pi_{b,S}\Big[\tfrac{\delta_{b,S} - \epsilon_{b,S}}{s_{b,S}}\Big]_+^2\Big).$$

## Quick start

1. [Install](#installation) the environment and get access to MedGemma.
2. [Get the data](#data) and set the data paths.
3. [Check your setup](#step-1-check-your-setup): `bash scripts/check.sh`. Fix every line marked `FAIL`.
4. [Run the experiments](#step-2-run-the-experiments): `bash scripts/run_full.sh`.

The check runs a few training steps on a few cases, so it takes a small fraction of the full run, which takes many hours.
Setup problems such as a missing folder, package or model access show up in the first minute, before any training
starts. Always run the check first, so that a memory error or a crash in a later stage shows up early and not hours into
the run.

## Repository structure

```
.
├── main.py                 entry point; runs the pipeline stage by stage
├── models/
│   └── vlm.py              frozen VLM with one LoRA adapter, teacher-forced yes/no margin
├── util/
│   ├── datasets.py         ISIC 2019, SIIM-ACR and NIH loaders, unit-level partitions, old and incoming streams
│   ├── masking.py          background-fill and blur operators, matched control regions, synthetic marker
│   ├── memory.py           evidence responses, signed gradients, SVD memory, anchors, floor and ceiling
│   ├── train.py            Stage 0, the evidence-selective update and all comparators
│   ├── metrics.py          correction, regression, transitions, incoming-cohort metrics
│   ├── bootstrap.py        paired bootstrap over independence units
│   ├── engine.py           split, Stage 0, memory, memory validation and update stages
│   ├── evaluate.py         premise checks, operating-point selection, test endpoints and decision rule
│   ├── report.py           figures and CSV tables
│   ├── check.py            setup check, short run of every stage, runtime estimate
│   └── utils.py
├── scripts/
│   ├── env.sh              environment, model caches and data paths of each experiment
│   ├── check.sh            setup check for each experiment
│   └── run_full.sh         all three experiments
└── requirements.txt
```

The environment (`.venv/`), model caches (`.cache/`), data (`data/`) and outputs (`results/`) stay inside the repository
folder and are ignored by git.

## Installation

You need Linux with an NVIDIA GPU of about 24 GB with bfloat16 support (A100, H100, L40S, A6000, RTX 3090 or newer;
not V100, T4 or P100), Python 3.11, and about 30 GB of free disk space for the model cache and outputs, plus space for
the datasets. From the repository folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts use the environment in `.venv/` inside the repository folder, so create it there. Without Python 3.11 on
the system, create the same folder with conda: `conda create -p .venv python=3.11`, then `conda activate ./.venv` and
`pip install -r requirements.txt`. On Linux, the PyTorch package from PyPI includes CUDA. If the check reports that
PyTorch cannot see the GPU although `nvidia-smi` works, install the PyTorch 2.15.0 build that matches the CUDA driver
from pytorch.org. On Windows, install the CUDA build of PyTorch 2.15.0 from pytorch.org first.

The backbone is [MedGemma-4B-IT](https://huggingface.co/google/medgemma-4b-it). Accept its terms on Hugging Face, then
log in with a read token:

```bash
hf auth login
```

The weights (about 9 GB) download on the first run and are cached in `.cache/`.

## Data

The scripts read the data folders from environment variables. Set the variables of the experiments you run:

| Variable | Content | Experiment | Source |
|:---|:---|:---|:---|
| `DATA_ROOT` | Annotation folder with `metadata/` and `manifest/` | `exp1`, `exp3` | Project lead, or public sources (see below) |
| `ISIC_IMAGES` | ISIC 2019 training images | `exp1` | [ISIC 2019 challenge](https://challenge.isic-archive.com/data/#2019) |
| `IMA_MASKS` | IMA++ lesion masks (`segs.zip`, unzipped) | `exp1` | [Zenodo 14201693](https://zenodo.org/records/14201693) |
| `INK_MASKS` | Missouri S&T ink-mark masks (`ISIC_2019_Inkmark_Masks.zip`, unzipped) | `exp1` | [Scholars' Mine, research data 15](https://scholarsmine.mst.edu/research_data/15/) (download in a browser) |
| `SIIM_ROOT` | SIIM-ACR training DICOM files and the RLE mask CSV | `exp2` | [Kaggle](https://www.kaggle.com/competitions/siim-acr-pneumothorax-segmentation) (accept the competition rules first) |
| `NIH_IMAGES` | NIH ChestX-ray14 PNG images | `exp3` | [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) |

For example:

```bash
export DATA_ROOT=/data/escl/annotations
export ISIC_IMAGES=/data/isic2019/ISIC_2019_Training_Input
export IMA_MASKS=/data/ima_plus_plus/segs
export INK_MASKS=/data/ink_masks
export SIIM_ROOT=/data/siim-acr
export NIH_IMAGES=/data/nih-chestxray14
```

The annotation folder holds the label and cohort files that the code reads:

| File | Experiment | Source |
|:---|:---|:---|
| `manifest/exp1_isic_ink_cohort.csv` | `exp1` | Project lead only (built by us, see below) |
| `metadata/nih_chestxray14/Data_Entry_2017_v2020.csv` | `exp3` | [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) or its [Hugging Face mirror](https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset) |
| `metadata/google_expert_labels/google2019_nih-chest-xray-labels.csv.gz` | `exp3` | [TorchXRayVision](https://github.com/mlmed/torchxrayvision) (Majkowska et al., 2020) |
| `metadata/neatx_drain_labels/NIH-CX14_TubeAnnotations_NonExperts_aggregated.csv` | `exp3` | [NEATX, Zenodo 14944064](https://zenodo.org/records/14944064) |

The three `exp3` files are public, and you can download them yourself. The `exp1` cohort file is not online. We built
it from ISIC 2019, DermArtifactDB, and IMA++ metadata, and IMA++ has a no-derivatives license, so the file is not in
this repository. Ask the project lead for the annotation folder, which holds all four files with the same cohort that
the project lead uses. If you copy it to `data/` inside the repository, you can leave `DATA_ROOT` unset.

Experiment 3 uses every NIH image it finds, so download the full image set. A missing mask or label is never read as a
negative. Images without a file are dropped and counted in the log.

## Step 1: check your setup

```bash
bash scripts/check.sh                     # all three experiments
EXPERIMENTS=exp2 bash scripts/check.sh    # one experiment
```

For each experiment, the check does four things:

1. It checks the Python packages against `requirements.txt`, the GPU, its memory and bfloat16 support, access to
   MedGemma, and the free disk space.
2. It loads the data, builds the full split, prints the images per role and group, and counts the memory cases that
   have matched control regions for $F$ and $S$.
3. It runs every stage on 4 cases per label and shortcut status, with the real model, image size, batch size and
   number of control regions, but with 3 training steps in place of 1,000 and 300.
4. It times the training steps and the scoring, and it estimates the hours of the full run on your machine.

The first check takes longer, because MedGemma downloads and Experiment 2 converts the SIIM-ACR DICOM files to PNG once.
The full run reuses both.

Every item is marked `OK`, `WARN` or `FAIL`. A `FAIL` stops the check before the model runs, and a `WARN` does not, but
read it. The summary at the end looks like this:

```
exp1: READY, estimated full run about 14.2 h
exp2: NOT READY, see results/logs/check_exp2.log
exp3: READY, estimated full run about 6.8 h
```

`run_full.sh` trains Experiment 2 at three marker associations, so multiply its estimate by three. The full log is in
`results/logs/check_<experiment>.log`, and the results of every item and the estimate are in
`results/<experiment>/check/check.json`. The check writes only to `results/<experiment>/check/`, and the full run never
reads that folder.

| Message | What to do |
|:---|:---|
| `packages: not installed` or `versions differ` | Run `pip install -r requirements.txt` inside `.venv` |
| `device: PyTorch cannot see a CUDA GPU` | Run on a GPU node; if `nvidia-smi` works there, install the PyTorch build that matches the driver |
| `device: ... no bfloat16 support` | Use a newer GPU (see [Installation](#installation)) |
| `model: ... cannot be loaded` | Accept the MedGemma terms on Hugging Face and run `hf auth login`; on GPU nodes without internet, see [Running on a cluster](#running-on-a-cluster) |
| `data: folder not found for --ink-root` | Set the matching variable from the [data table](#data), here `INK_MASKS` |
| `data: empty: ...` | A role or group has no images; check the image folder and the annotation folder |
| `F response: 0 of ... memory cases` (`WARN`) | The finding memory will be empty; tell the team before the full run |
| `CUDA out of memory` during the short run | Add `--grad-checkpointing` or `--micro-batch 2` (or 1) to both scripts; each step still uses 16 images, so the method does not change |

Arguments after the script name go to `main.py`, for example `bash scripts/check.sh --micro-batch 2`.

## Step 2: run the experiments

```bash
bash scripts/run_full.sh                  # exp1, exp2 at 90/10, 75/25 and 50/50 marker associations, exp3
EXPERIMENTS=exp2 bash scripts/run_full.sh # one experiment
```

Each stage caches its outputs. After an interruption, run the same command again and the pipeline resumes. Add
`--overwrite` to recompute. Logs are written to `results/logs/`.

You can also run the stages one at a time:

```bash
python main.py --experiment exp1 --stage split --data-root ... --image-root ... --mask-root ... --ink-root ...
python main.py --experiment exp1 --stage old
python main.py --experiment exp1 --stage premise
python main.py --experiment exp1 --stage memory
python main.py --experiment exp1 --stage validate
python main.py --experiment exp1 --stage update
python main.py --experiment exp1 --stage evaluate
python main.py --experiment exp1 --stage report
```

| Stage | Description |
|:---|:---|
| `split` | Patient, then lesion, then image units in five partitions; old stream, corrective and comparison streams of equal size and prevalence |
| `old` | Stage 0: LoRA adapter trained on the old stream; fixed decision threshold on old development data |
| `premise` | $F$ and $S$ on development cases with both masking operators and a sham target (H2); premise checks; scales $s_{b,r}$ |
| `memory` | Signed gradients of every response and stratum on the memory-estimation partition, plus the sham-target gradients |
| `validate` | Derivative check, compression check, prediction check on held-out development cases (H3), operating range |
| `update` | Every method from the same old adapter on both streams with the same budget, each penalty weight in `--lambdas` |
| `evaluate` | Operating points on development data within the three limits, locked test endpoints, paired intervals, decision rule (H1, H4) |
| `report` | Figures and CSV tables |
| `check` | Setup check and a short run of every stage on a few cases, with a runtime estimate (Step 1) |

Experiment 3 skips `premise`, `memory` and `validate` and runs only the comparators that need no regions.

| Group | Methods (`--methods`) |
|:---|:---|
| Simple baselines | `frozen`, `ordinary`, `balanced`, `threshold` |
| Retention methods | `output`, `pct`, `l2` |
| Our rule and ablations | `finding`, `shortcut`, `joint`, `symmetric`, `joint-dense` |
| Memory controls | `random`, `sham` |
| Region-based methods | `rcl`, `region` |

### Default configuration

| Setting | Flag | Default |
|:---|:---|:---|
| LoRA on language-model query and value projections | `--lora-rank`, `--lora-alpha` | 8, 16 |
| AdamW learning rate, images per step | `--lr`, `--batch-size` | 1e-4, 16 |
| Stage 0 steps, update budget | `--old-steps`, `--steps` | 1000, 300 |
| Matched control regions $K$ | `--k-controls` | 3 |
| SVD ranks compared with the dense memory | `--ranks` | 1 2 4 |
| Tolerance $\epsilon$ (in units of $s$) | `--epsilon` | 0.2 |
| Penalty weights tried | `--lambdas` | 0.1 1 10 |
| Old-stream cue rate among positives and negatives | `--old-cue-rates` | exp1 0.3 0.03, exp2 0.9 0.1 |
| Corrective-stream cue rate among positives and negatives | `--new-cue-rates` | exp1 0.0 0.3, exp2 0.5 0.5 |
| Absolute regression limit, limit relative to the comparator | `--regression-limit`, `--regression-margin` | 0.10, 0.05 |
| Non-inferiority margin for incoming balanced accuracy | `--ba-margin` | 0.03 |
| Main comparator | `--comparator` | `finding` |
| Bootstrap resamples | `--n-boot` | 1000 |

The cue rates, tolerances, limits and penalty weights are fixed on development data before the test data are examined.
Run `python main.py --help` for the full list.

## Running on a cluster

On a shared cluster with Slurm, install the environment and download the model on a login node, then run the check and
the experiments as GPU jobs.

1. Clone the repository on project or scratch storage, not in a small home folder. The model cache, the SIIM-ACR PNG
   cache and the outputs need about 30 GB.
2. On a login node, install the environment (see [Installation](#installation)), run `hf auth login`, and download
   MedGemma into the repository cache:

   ```bash
   source scripts/env.sh
   .venv/bin/hf download google/medgemma-4b-it
   ```

3. Submit one job per experiment, so that the experiments run in parallel on separate GPUs. For example, for
   Experiment 2:

   ```bash
   #!/bin/bash
   #SBATCH --job-name=escl-exp2
   #SBATCH --gres=gpu:1
   #SBATCH --cpus-per-task=8
   #SBATCH --mem=64G
   #SBATCH --time=48:00:00
   cd /path/to/repo
   export DATA_ROOT=/path/to/annotations SIIM_ROOT=/path/to/siim-acr HF_HUB_OFFLINE=1
   EXPERIMENTS=exp2 bash scripts/check.sh
   ```

   Add the partition and account that your cluster requires. When the log ends with `READY`, change the last line to
   `EXPERIMENTS=exp2 bash scripts/run_full.sh` and submit the job again. `HF_HUB_OFFLINE=1` makes the job use the
   downloaded model without internet access.

4. If a job reaches its time limit, submit it again. Finished stages and finished training runs are skipped.

## Outputs

Each experiment writes to `results/<experiment>/`. The `report/` folder holds:

| File | Content |
|:---|:---|
| `fig_tradeoff` | Correction against regression for every method and stream, with the regression limit |
| `fig_responses` | $F$ and $S$ against a sham target for both masking operators (H2) |
| `fig_prediction` | Predicted against observed response change along the development updates (H3) |
| `tab_data.csv` | Images, units and positives per role and group |
| `tab_premise.csv` | Responses, sham targets and premise checks |
| `tab_memory.csv` | Derivative, compression and prediction checks, operating range |
| `tab_main.csv` | Correction, regression, incoming-cohort metrics, correction gain and decision |
| `tab_transitions.csv` | The four old-to-new transitions per group |
| `tab_training.csv` | Penalty activation, runtime overhead, distance from $w_0$, range flags, predicted and observed changes |

### Working on the code without a GPU

The check also runs on a CPU with a small stand-in model and a few images, which is enough to test a code change. Its
numbers carry no meaning:

```bash
bash scripts/check.sh --smoke --model HuggingFaceTB/SmolVLM-256M-Instruct --device cpu --dtype float32 \
    --processor-kwargs '{"do_image_splitting": false}' --image-size 256 --batch-size 2 --micro-batch 2
```

## Intended use

This repository is for research on continual learning of medical vision-language models. It is not a medical device
and must not be used for clinical diagnosis or treatment decisions. The datasets and pretrained models remain subject
to their own licenses.

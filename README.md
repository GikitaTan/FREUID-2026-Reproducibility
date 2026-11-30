# FREUID 2026 document-fraud research archive

> This repository contains the single-model E050 reproduction for the FREUID
> Challenge 2026 and serves as a long-term research and learning archive for
> high-resolution identity document fraud detection. It preserves failed
> experiments, intermediate configurations, diagnostic tools, and design
> decisions alongside the competition submission code.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the final checkpoint, the
official data layout, and commands for running inference directly in Python.
The technical report in [`report/`](report/) details the model equations,
the progression of experiments after E027, the reasons for failed experiments,
and the final E050 training procedure.

## Recommended reading order

1. For a technical retrospective covering input tiling, model equations,
   loss functions, and experiments E027 through E051, see
   [`report/freuid_technical_report.pdf`](report/freuid_technical_report.pdf).
2. For run records, paths, metrics, and conclusions for each experiment, see
   [`EXPERIMENTS.md`](EXPERIMENTS.md).
3. The [`configs/`](configs/) directory contains runnable hyperparameter
   configurations. Start by comparing E023, E034, E040, E044c, and E050.
4. The model forward pass, training objectives, and data transforms are
   implemented in [`src/model.py`](src/model.py), [`src/train.py`](src/train.py),
   and [`src/dataset.py`](src/dataset.py), respectively.
5. To download the released weights and reproduce the final inference run, see
   [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Project goals

This project began as an entry in the Kaggle competition **The FREUID Challenge
2026 - IJCAI-ECAI** and now also serves as a personal research and learning
project. The task is to classify images of identity documents as bona fide or
as attacks, which include fraudulent or forged documents.

The official competition listing is available at
[IJCAI-ECAI 2026 Competitions](https://2026.ijcai.org/competitions/).

The current baseline uses **ConvNeXt-Tiny** from `timm` for binary
classification. The primary evaluation metrics are AUC, AuDET, and
APCER@1%BPCER.

A spot check of `train_sample` images confirmed the current label mapping
(`label=0` for bona fide and `label=1` for attack). The submission column
contains attack probabilities. Verify the exact submission requirements
against Kaggle's Evaluation page before submitting.

## Dataset overview

The raw dataset is stored in `data/`. The initial inventory recorded the
following:

- `train_labels.csv` has 69,352 rows with the fields
  `id,image_path,label,is_digital,type`.
- `train_sample_labels.csv` has 13 rows and the same fields as the training
  labels file.
- `sample_submission.csv` has 142,818 rows with the fields `id,label`.
- `train/train/` contains 69,352 JPEG images.
- `train_sample/train_sample/` contains 13 JPEG images.
- `public_test/public_test/` contains 7,821 JPEG images.

The official IJCAI competition page lists 7,821 validation images for the
preliminary phase and 134,997 test images for the final phase. Together they
account for all 142,818 submission rows. The local dataset contains only the
preliminary public-test images.

The extracted data has nested directories with the same name. For example, the
CSV path `train/example.jpeg` resolves to `data/train/train/example.jpeg`.
The code must resolve this layout and treat the original data as read-only.

## Project structure

```text
.
├── configs/                  # Experiment configurations, including YAML files
├── data/                     # Read-only raw competition data
├── notebooks/                # Data exploration and visualization
├── outputs/
│   ├── runs/                 # A separate directory for each training run
│   │   └── <run_id>/
│   │       ├── checkpoints/  # best.pt and last.pt for the run
│   │       ├── predictions/  # Inference results for the run
│   │       ├── config.yaml   # Snapshot of the initial effective configuration
│   │       ├── events.jsonl  # Startup and resume events
│   │       ├── metrics.jsonl # Per-epoch metrics
│   │       ├── run.json      # Environment, device, and model metadata
│   │       └── train.log     # Plain-text training log
│   └── shared/               # Resources shared across runs
│       ├── data_audit.json
│       └── model_cache/      # Cache for pretrained model weights
├── src/
│   ├── dataset.py            # Dataset, image loading, and path resolution
│   ├── model.py              # ConvNeXt-Tiny baseline
│   ├── train.py              # Training entry point
│   ├── infer.py              # Inference and submission generation
│   ├── metrics.py            # Local validation metrics
│   ├── audit_data.py         # Read-only audit of data integrity and image properties
│   └── utils.py              # Random seed, directory, and logging utilities
├── EXPERIMENTS.md            # Log of experiments and findings
├── PROGRESS.md               # Current status and starting point when resuming work
├── TODO.md                   # Next tasks
├── README.md                 # Project overview
└── requirements.txt          # Python dependencies
```

## Environment setup

Use these PowerShell commands to set up the environment. Adjust them as needed
for your CUDA and PyTorch versions.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The following environment was installed and verified:

- Python 3.12
- PyTorch 2.9.0+cu128
- torchvision 0.24.0+cu128
- CUDA runtime 12.8 / cuDNN 9.10
- NVIDIA RTX 3080 12GB, driver 572.61
- timm 1.0.27
- Jupyter, Albumentations, Matplotlib, and Seaborn

The project downloads the `convnext_tiny.fb_in1k` pretrained weights from
Meta's official public file host and caches them in
`outputs/shared/model_cache/`. This keeps setup independent of Hugging Face
access.

## Training and inference

Regenerate the read-only data audit report.

```powershell
python -m src.audit_data
```

Run a smoke test that loads one training batch and one validation batch,
skipping model initialization and training.

```powershell
python -m src.train --config configs/baseline.yaml --smoke-test
```

Start a full training run.

```powershell
python -m src.train --config configs/baseline.yaml
```

Each run automatically gets its own output directory, for example:

```text
outputs/runs/20260609_173000_123456_convnext_tiny_baseline/
```

To set a readable run ID, use the following command.

```powershell
python -m src.train `
  --config configs/baseline.yaml `
  --run-id baseline_fold0
```

Training stops if the specified run directory already exists. Use `--resume`
to continue that run from a checkpoint.

```powershell
python -m src.train `
  --config configs/baseline.yaml `
  --resume outputs/runs/<run_id>/checkpoints/last.pt
```

Resuming continues writing to the original run directory and saves a separate
`resume_config_<timestamp>.yaml`. The original `config.yaml` and `run.json`
are retained.

Run inference on the public test set and generate a complete submission.

```powershell
python -m src.infer `
  --config configs/baseline.yaml `
  --checkpoint outputs/runs/<run_id>/checkpoints/best.pt
```

The default output is `outputs/runs/<run_id>/predictions/submission.csv`.
Use `--output` to specify a different file.

With the 7,821 public-test images currently available, the inference script
does the following:

1. Preserves all 142,818 rows and the original ID order in
   `sample_submission.csv`.
2. Writes model probabilities for the 7,821 public-test IDs.
3. Fills the 134,997 unreleased private-test IDs with a fixed value. These IDs
   are excluded from preliminary scoring.

The default private-test placeholder is `0.0`. Set
`inference.private_fill_value` in the configuration or override it on the
command line.

```powershell
python -m src.infer `
  --config configs/baseline.yaml `
  --checkpoint outputs/runs/<run_id>/checkpoints/best.pt `
  --private-fill-value 0.5
```

Use `--max-batches 2` for debugging. Unprocessed public IDs retain placeholder
values, and the script warns that the debug output is unsuitable for submission.

The implementation includes a dataset and data loader, a stratified validation
split, training and validation loops, AMP, checkpointing, training resumption,
base metrics, and local public-test inference.

The current AuDET implementation uses trapezoidal integration over the linear
DET curve, with BPCER on the x-axis and APCER on the y-axis. Lower is better.
On linear axes, AuDET equals `1 - AUC`. If the official evaluator uses
normal-deviate coordinates or partial DET integration, use its implementation.

The official composite metric is computed as follows.

```text
g_audet = 1 - AuDET
g_apcer = 1 - APCER@1%BPCER
FREUID = 1 - 2 * g_audet * g_apcer / (g_audet + g_apcer)
```

Lower FREUID is better. Training saves the checkpoint with the lowest
validation FREUID as `best.pt`. Validation ranks raw FP32 logits directly
when computing ROC-based metrics. This avoids ties at `1.0` when sigmoid
saturates under AMP or FP16, which can distort APCER@1%BPCER.

## Baseline v1

The first full ConvNeXt-Tiny baseline produced these results:

- Run directory `outputs/runs/baseline_v1/`
- Training setup of 10 epochs, 224×224 inputs, batch size 32, AMP, and 4 workers
- Best checkpoint at epoch 4
- Validation AUC of 0.9999967
- Validation AuDET of 0.0000033
- Validation APCER@1%BPCER of 0.0001704
- Validation FREUID of approximately 0.0000868
- Public FREUID of 0.21614
- Submission file `outputs/runs/baseline_v1/predictions/submission.csv`

The near-perfect validation score warrants caution when assessing
generalization. The audit found zero exact duplicate files and zero overlapping
IDs between training and validation. A single run with a strict pHash-grouped
split still achieved an AUC of 0.999669. Consistent visual traces left by the
attack generation process are the leading explanation.

## Validation strategy

- Use a fixed random seed of `42`.
- For a quick baseline, use a random split stratified by `type × label` and
  reserve 20% for validation.
- For cross-type diagnostics, use five-fold leave-one-type-out validation.
  Each fold holds out one entire document type.
- `configs/type_5fold.yaml` uses a batch size of 64, 3,000 optimizer steps per
  fold, full validation every 100 steps, and a constant learning rate of 1e-4.
- The initial augmentation uses only mild ColorJitter. This avoids mirroring
  text with horizontal flips or cutting out localized evidence with random
  crops.
- pHash grouping can help keep document templates separated. Use cross-type
  or source-group validation to assess generalization.

Run five-fold training.

```powershell
python -m src.train_cv `
  --config configs/type_5fold.yaml `
  --cv-id type_5fold_steps_v2
```

Each fold writes to a separate `outputs/runs/<cv_id>_fold.../` directory, and
the five-fold summary is written to `outputs/cv/<cv_id>/summary.json`.

After all five folds finish, run ensemble inference.

```powershell
python -m src.infer_cv `
  --config configs/type_5fold.yaml `
  --cv-id type_5fold_steps_v2 `
  --checkpoint-kind best
```

Each fold saves its submission in its own `predictions/` directory. By default,
the averaged submission is saved to
`outputs/cv/type_5fold_steps_v2/submission_best_mean.csv`. Set
`--checkpoint-kind` to `last` to write the last-checkpoint ensemble to
`submission_last_mean.csv`.

## Metric plots

After a training run completes successfully, the run directory contains the
following generated files:

```text
outputs/runs/<run_id>/plots/
├── dashboard.png
├── train_loss.png
├── learning_rate.png
├── validation_freuid.png
├── ... plots for the remaining numeric metrics
└── manifest.json
```

Plots use optimizer steps on the x-axis for step-based training and epochs for
older epoch-based runs. If an older metrics file lacks FREUID, the plotting
code computes it from AuDET and APCER before plotting.

Five-fold cross-validation also generates these plots:

```text
outputs/cv/<cv_id>/plots/
├── best_fold_metrics.png
├── folds_validation_freuid.png
├── folds_validation_auc.png
└── ... remaining five-fold comparison plots
```

Generate plots for all existing outputs.

```powershell
python -m src.plot_metrics --all
```

To generate plots for specific directories, pass the run and CV paths.

```powershell
python -m src.plot_metrics `
  --run outputs/runs/<run_id> `
  --cv outputs/cv/<cv_id>
```

Audit validation predictions and grouped metrics for a checkpoint.

```powershell
python -m src.audit_validation `
  --checkpoint outputs/runs/<run_id>/checkpoints/best.pt
```

Run low-resolution controls to check for shortcut learning.

```powershell
python -m src.audit_shortcuts --image-size 16
python -m src.audit_shortcuts `
  --image-size 32 `
  --output outputs/shared/low_resolution_32px_shortcut_audit.json
```

## Project workflow

After changing code, running an experiment, or finding an issue, update the
project records.

1. Update `PROGRESS.md` with the current status, findings, and next steps.
2. Update `EXPERIMENTS.md` with the parameters, results, and reasons for any
   failures. Record failed experiments as well.
3. Update the task statuses in `TODO.md`.

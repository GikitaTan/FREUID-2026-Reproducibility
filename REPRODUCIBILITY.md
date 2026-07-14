# FREUID 2026 project archive and reproducibility guide

This repository contains the source code and configurations for the selected
single-model E050 submission to the FREUID Challenge 2026. The selected public
leaderboard score was **0.00286** (lower is better).

Beyond the frozen submission path, the repository is intentionally maintained as a
study archive. `EXPERIMENTS.md` preserves successful and failed trials, the numbered
YAML files make the model lineage inspectable, and the technical report explains the
post-E027 development in detail. The release checkpoint is the shortest reproduction
path; the rest of the repository is meant to support understanding, modification,
and reuse.

- Repository: <https://github.com/GikitaTan/FREUID-2026-Reproducibility>
- Frozen code tag: `reproducibility-code-freeze`
- Frozen code commit: `985854b67636fd7672ab1d4c615ead88922812d9`
- Final checkpoint release: `e050-final`
- License: MIT

The native Python workflow below is the supported reproduction path. Raw
competition data and generated submissions are not redistributed.

## Selected model

E050 is a 27.82M-parameter ConvNeXt-Tiny region-MIL model. Each document is
letterboxed to a 1536 x 960 canvas and divided into a 2 x 3 grid of six
480 x 512 patches. A shared backbone feeds common, portrait, and stripe-based
text heads. Two calibrated group logits are fused with noisy-OR pooling and a
five-document-type affine calibration plus a global fallback.

The final fine-tuning stage uses BCE, a low-weight hard-pair ranking loss,
2% region evidence dropout, and 5% specialized-head residual dropout. The
training-time dropouts are disabled at inference. The exact configuration is
[`configs/e050_e040_patch_dropout_p02_head_residual_p05_seed2032_halfep.yaml`](configs/e050_e040_patch_dropout_p02_head_residual_p05_seed2032_halfep.yaml).

## Environment

The reference run used:

- Python 3.12
- PyTorch 2.9.0 with CUDA 12.8
- torchvision 0.24.0
- timm 1.0.27
- NVIDIA RTX 4090 24 GB for the final full-test inference

Create an environment and install the project dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build explicitly if the generic resolver does
not select the correct wheel for the local system.

## Competition data

Authentication must be configured through Kaggle/KaggleHub. Download the
official competition archive into `data/`:

```bash
python - <<'PY'
import kagglehub

path = kagglehub.competition_download(
    "the-freuid-challenge-2026-ijcai-ecai",
    output_dir="data",
)
print(path)
PY
```

The inference command below expects this layout:

```text
data/
  sample_submission.csv
  public_test/public_test/*.jpeg
  private_test/private_test/*.jpeg
```

If KaggleHub extracts the private release into another directory, pass that
directory with `--private-test-dir`.

## Final checkpoint

Download the inference-only checkpoint from the GitHub release. The checkpoint
must remain below a directory named `checkpoints` because the run-path helper
uses that directory to place logs and predictions.

```bash
mkdir -p reproduction_run/checkpoints
gh release download e050-final \
  --repo GikitaTan/FREUID-2026-Reproducibility \
  --pattern 'e050_inference.pt' \
  --dir reproduction_run/checkpoints
sha256sum reproduction_run/checkpoints/e050_inference.pt
```

Expected SHA-256:
`447ea44e0da5219a3579aa17e93475a9ef227abf03cc957aa8a870d08ea3a116`.

The checkpoint contains the final model state and the exact model/data/training
configuration. It does not contain optimizer or scheduler states because they
are unnecessary for inference.

## Reproduce the final submission

```bash
python -m src.infer \
  --config configs/e059_e050_released_private_inference.yaml \
  --checkpoint reproduction_run/checkpoints/e050_inference.pt \
  --private-test-dir data/private_test/private_test \
  --public-metadata-csv outputs/shared/public_document_types.csv \
  --output reproduction_run/predictions/submission.csv
```

The output must contain 142,818 rows with columns `id,label`, preserve the
official sample-submission order, contain finite scores in `[0,1]`, and cover
all 7,821 public plus 134,997 private images. On the reference RTX 4090,
batch-size-10 inference over all 142,818 images took approximately 23 minutes.

## Training code

All experiment configurations and training entry points are included. E050 is
a continuation of the E034/E040 model lineage, and its configuration records
the required initialization checkpoint. The final-stage command is:

```bash
python -m src.train \
  --config configs/e050_e040_patch_dropout_p02_head_residual_p05_seed2032_halfep.yaml
```

The released final checkpoint is the authoritative artifact for reproducing
the selected submission. Private labels were never used for training, model
selection, calibration, or post-processing.

## Verification

```bash
python -m unittest discover -s tests -q
python -m compileall -q src tests
```

The technical report source and PDF are in [`report/`](report/).

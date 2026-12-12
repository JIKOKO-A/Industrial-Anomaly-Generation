# IndustryGuard Gen

Conditional DDPM-based synthesis of localized industrial defects using a healthy
image and a spatial mask, with the goal of improving anomaly detection.

## Project status

The project implementation and 20k-step full-data experiment are complete.
All 3,629 healthy MVTec AD training images across all 15 categories were used
to train the pooled structured conditional DDPM; no training image was withheld.
The 1,725 official test images were reserved for final evaluation.

Final macro official-test AUROC is:

- PaDiM: 0.8458 image / 0.9297 pixel
- Structured procedural detector: 0.7735 image / 0.6437 pixel
- Structured DDPM detector, EMA: 0.8593 image / 0.7366 pixel
- Structured DDPM detector, raw: 0.7369 image / 0.6605 pixel

These are single-seed exploratory results from a dataset that informed earlier
development choices, not a blind or confirmatory benchmark.

## Repository layout

```text
configs/                 Experiment and dataset configuration
data/                    Dataset instructions; actual data stays untracked
docs/                    Architecture and experiment documentation
scripts/                 Command-line entry points
src/industryguard/       Python package
tests/                   Automated tests
outputs/                 Checkpoints, generated samples, and metrics (untracked)
```

## Environment setup

Python 3.12 is available through the Windows `py` launcher. Create an isolated
environment from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the CUDA-enabled PyTorch build for Windows (CUDA 13.2), then install the
project and development tools:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For other platforms or newer installation options, use the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/).
Run commands after activating `.venv`.

Verify that PyTorch can see the GPU:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The verified environment is Python 3.12 with PyTorch `2.15.0+cu132` on an
NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GB of VRAM. Initial model
experiments will use conservative image sizes and batch sizes.

## Healthy-only detector baseline

Run the initial PaDiM-style baseline on `bottle` and `wood`:

```powershell
python scripts/train_padim_baseline.py
```

The script fits only on `train/good`, evaluates on the official test split, and
writes per-category checkpoints and image-/pixel-level AUROC to
`outputs/baseline/padim/`. To run all categories, pass them explicitly with
`--categories`; see `python scripts/train_padim_baseline.py --help` for options.
Because the official test split has already been consulted during development,
all resulting test metrics are descriptive and exploratory.

Run the healthy-only reference on all 15 categories with:

```powershell
python scripts/train_padim_baseline.py --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper --batch-size 8 --output-dir outputs/baseline/padim_all_15_exploratory
```

The summary JSON contains per-category image- and pixel-level AUROC.

## Procedural synthetic examples

Generate and inspect initial healthy/mask/defect triplets:

```powershell
python scripts/generate_synthetic_samples.py
```

The paired dataset API is `SyntheticDefectDataset`; it uses another healthy
training image as the defect texture donor and preserves pixels outside each
generated mask. The default `baseline` texture style retains the original
augmentation. The opt-in `structured` style reduces per-channel color jitter and
grain, applies a shared low-frequency brightness field, and feathers mask edges
more broadly.

Compare both target styles on the same saved held-out split:

```powershell
python scripts/compare_synthetic_styles.py --split-file outputs/ddpm_generalization/bottle_wood_seed0/data_split.json --categories bottle wood --samples-per-category 4 --image-size 128
```

Train the held-out DDPM experiment with structured targets using
`--synthetic-style structured`; the default remains `baseline`.

## Conditional DDPM

Run a short CUDA training experiment on the development categories:

```powershell
python scripts/train_conditional_ddpm.py --steps 2000 --batch-size 2 --base-channels 16
python scripts/sample_conditional_ddpm.py --checkpoint outputs/ddpm/conditional_ddpm.pt --sampling-steps 20
```

Sampling uses EMA weights by default; pass `--weights raw` to use the online
weights. Increase `--steps` for longer experiments; the default is 10,000.
Checkpoints and sample previews are written under `outputs/`.

To isolate model optimization from dataset diversity, overfit one fixed
synthetic pair and sample with all diffusion timesteps:

```powershell
python scripts/diagnose_ddpm_overfit.py --category bottle --steps 5000 --sampling-steps 1000 --base-channels 16
```

The diagnostic writes a preview, checkpoint, and masked-region MAE under
`outputs/ddpm_diagnostics/`. In the initial `bottle` run, masked MAE fell from
0.345 after 1,000 steps to 0.040 after 5,000; intact-region maximum error stayed
below `1.5e-8`. This confirms the model can fit a fixed pair with more
optimization, but does not establish generalization across images or defect
types. The diffusion tests also include an oracle noise predictor that
reconstructs the known target, checking the forward-noise and DDIM equations.

To test generalization, use a reproducible per-category split of healthy
`train/good` images. Training and validation donors are drawn only from their
respective partitions; official test data is not used:

```powershell
python scripts/diagnose_ddpm_generalization.py --categories bottle wood --steps 5000 --sampling-steps 100
```

The run saves the split, checkpoint, metrics, and held-out preview under
`outputs/ddpm_generalization/`. In the first seed-0 run, the split was 167/42
images for `bottle` and 198/49 for `wood`. Eight held-out samples were generated;
maximum intact-region error was `1.5e-8`. The reported masked change measures
whether the output differs from its condition inside the mask; it is not a
realism score, so inspect the preview before drawing conclusions.

To continue training from a saved model on the same split, pass its checkpoint
and use a new output directory. Model weights are loaded, but optimizer state is
reinitialized:

```powershell
python scripts/diagnose_ddpm_generalization.py --initialize-checkpoint outputs/ddpm_generalization/bottle_wood_seed0/conditional_ddpm.pt --steps 5000 --sampling-steps 1000 --output-dir outputs/ddpm_generalization/bottle_wood_seed0_10k
```

In the 10,000-step continuation, intact-region error remained below `1.5e-8`.
Comparing 100 versus 1,000 sampling steps did not materially change the earlier
held-out preview, so remaining texture artifacts are not explained by fast
sampling alone. The structured targets were more coherent in the paired
preview, and a 10,000-step DDPM run reduced color speckling but still adds some
fine texture noise. The second-seed run also preserved intact regions but
produced visibly different held-out textures, so generator stability remains
unresolved.

The pooled 15-category diagnostic run uses structured targets, a seed-0
healthy-image train/validation split, 10,000 steps, 128-pixel images, and 100
DDIM sampling steps:

```powershell
python scripts/diagnose_ddpm_generalization.py --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper --synthetic-style structured --steps 10000 --sampling-steps 100 --validation-samples 2 --batch-size 2 --base-channels 16 --seed 0 --output-dir outputs/ddpm_generalization/all_15_structured_seed0_10k
```

The noise-prediction loss averaged 0.9424 over the first 50 steps and 0.0186
over the last 50. Across 30 held-out samples, maximum intact-region error was
`1.49e-8`; this verifies composition, not realism. The saved visual preview
shows inconsistent masked textures and artifacts in some categories. Inspect
`outputs/ddpm_generalization/all_15_structured_seed0_10k/heldout_samples.png`
before using the checkpoint for other experiments.

To compare online and EMA weights under matched sampling noise, rerun with
`--ema-decay 0.999` and a separate output directory:

```powershell
python scripts/diagnose_ddpm_generalization.py --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper --synthetic-style structured --steps 10000 --sampling-steps 100 --validation-samples 2 --batch-size 2 --base-channels 16 --ema-decay 0.999 --seed 0 --output-dir outputs/ddpm_generalization/all_15_structured_seed0_10k_ema
```

The preview places raw and EMA generations beside the same held-out condition,
mask, and synthetic target. The metrics include masked MAE to that synthetic
target; this measures target adherence, not anomaly realism. The detector
evaluator uses EMA weights automatically when a checkpoint contains them;
`--generator-weights raw` selects online weights explicitly.

The matched run reproduced the earlier raw checkpoint exactly. Across the 30
held-out pairs, EMA reduced mean masked MAE to the synthetic target from 0.1865
to 0.1111 and had lower error on 23 pairs. The maximum intact-region error
remained `1.49e-8`. The side-by-side preview still contains category-specific
artifacts, so this is a measurable refinement rather than evidence of realistic
defect synthesis.

The single-detector-seed comparison was rerun for both raw and EMA weights with
the same synthetic-pair seed; the official test split was not loaded. Validation
macro image/pixel AUROC was 0.9479/0.9837 for raw DDPM targets and 0.9615/0.9802
for EMA targets, compared with 0.9094/0.9653 for procedural targets. EMA-DDPM
exceeded procedural targets in 6/15 categories for image AUROC and 7/15 for
pixel AUROC in this run. EMA did not improve every metric over raw weights, so
target-adherence improvement should not be interpreted as a general
detector-performance gain. See
`outputs/detection_experiment/all_15_structured_seed0_raw_validation/metrics.json`
and
`outputs/detection_experiment/all_15_structured_seed0_ema_validation/metrics.json`.

To check variability from detector initialization, the procedural and EMA-DDPM
detectors were then trained with four detector seeds (0-3) on the same
generator, synthetic training pairs, and held-out synthetic validation pairs.
Macro image/pixel AUROC mean ± sample standard deviation over these four
detector seeds was 0.8940 ± 0.0257 / 0.9647 ± 0.0057 for procedural targets
and 0.9557 ± 0.0158 / 0.9735 ± 0.0057 for EMA-DDPM targets. EMA-DDPM scored
higher in a mean of 6.75/15 categories for image AUROC and 8.00/15 for pixel
AUROC (averaged across seeds). These repeats quantify detector-training
variability only; the generator, data split, and synthetic pairs are fixed.
Eight validation pairs per category is still a small sample. Aggregated results
are in
`outputs/detection_experiment/all_15_structured_seed0_ema_multi_detector_seed_validation.json`.

Reproduce the additional detector seeds without loading MVTec's official test
split:

```powershell
foreach ($seed in 1, 2, 3) {
    python scripts/evaluate_synthetic_detectors.py `
        --split-file outputs/ddpm_generalization/all_15_structured_seed0_10k_ema/data_split.json `
        --generator-checkpoint outputs/ddpm_generalization/all_15_structured_seed0_10k_ema/conditional_ddpm.pt `
        --generator-weights ema `
        --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper `
        --synthetic-samples 32 --validation-samples 8 --epochs 8 --batch-size 8 `
        --sampling-steps 100 --seed 0 --detector-seed $seed `
        --output-dir "outputs/detection_experiment/all_15_structured_seed0_ema_detector_seed$seed"
}

python scripts/summarize_detector_seeds.py `
    --output outputs/detection_experiment/all_15_structured_seed0_ema_multi_detector_seed_validation.json `
    outputs/detection_experiment/all_15_structured_seed0_ema_validation/metrics.json `
    outputs/detection_experiment/all_15_structured_seed0_ema_detector_seed1/metrics.json `
    outputs/detection_experiment/all_15_structured_seed0_ema_detector_seed2/metrics.json `
    outputs/detection_experiment/all_15_structured_seed0_ema_detector_seed3/metrics.json
```

## Synthetic anomaly detector pilot

The detector experiment's default mode trains on the training partition and
reports metrics on held-out synthetic pairs; it does not load the official test
split:

```powershell
python scripts/evaluate_synthetic_detectors.py --split-file outputs/ddpm_generalization/bottle_wood_seed0/data_split.json --generator-checkpoint outputs/ddpm_generalization/bottle_wood_structured_seed0_10k/conditional_ddpm.pt --categories bottle wood --synthetic-samples 64 --validation-samples 16 --epochs 20 --sampling-steps 100
```

The held-out synthetic validation results were:

| Category | Method | Synthetic image AUROC | Synthetic pixel AUROC |
|---|---|---:|---:|
| bottle | Structured procedural | 1.000 | 0.988 |
| bottle | Structured DDPM | 1.000 | 0.995 |
| wood | Structured procedural | 0.828 | 0.995 |
| wood | Structured DDPM | 1.000 | 0.997 |

These scores measure how well the detector recognizes held-out synthetic
defects; they do not establish performance on real anomalies. A separate
32-sample, 8-epoch pilot evaluated once on the official test split and produced
lower results than PaDiM. That pilot informed subsequent development, so those
test scores are exploratory rather than an unbiased final benchmark. Use
`--evaluate-test` only after freezing a method; do not use those test results to
tune it.

The all-category pilot can be reproduced with:

```powershell
python scripts/evaluate_synthetic_detectors.py --split-file outputs/ddpm_generalization/all_15_structured_seed0_10k/data_split.json --generator-checkpoint outputs/ddpm_generalization/all_15_structured_seed0_10k/conditional_ddpm.pt --padim-metrics outputs/baseline/padim_all_15_exploratory/metrics.json --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper --synthetic-samples 32 --validation-samples 8 --epochs 8 --batch-size 8 --sampling-steps 100 --seed 0 --output-dir outputs/detection_experiment/all_15_structured_seed0_pilot --evaluate-test
```

| Method | Macro image AUROC | Macro pixel AUROC |
|---|---:|---:|
| PaDiM, healthy-only | 0.8458 | 0.9297 |
| U-Net, structured procedural targets | 0.6653 | 0.5955 |
| U-Net, structured DDPM targets | 0.7555 | 0.7498 |

Both U-Net variants use 32 synthetic training samples per category and 8
epochs. The DDPM variant improves on the procedural variant in 11/15 categories
for both metrics, while PaDiM remains higher in macro AUROC. The 8-pair
synthetic validation is small and often scores near 1.0; it should not be read
as evidence of realistic generation or real-anomaly generalization. Per-category
results are in
`outputs/detection_experiment/all_15_structured_seed0_pilot/metrics.json`.

## Dataset

## Full-data protocol

The completed all-category pipeline is configured to use every healthy image in
`train/good` across all 15 MVTec AD categories:

- `3,629` healthy training images are available in total.
- `1,725` official test images are reserved for final evaluation.
- Use `--validation-fraction 0` to disable a training/validation holdout and train
  on every healthy training image.
- Keep `--evaluate-test` for the final frozen-model evaluation only.
- The full-data synthetic-detector command can generate one pair from every
  healthy training image with `--synthetic-samples all`.

Example:

```powershell
python scripts/diagnose_ddpm_generalization.py `
    --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper `
    --synthetic-style structured --validation-fraction 0 `
    --steps 20000 --sampling-steps 100 --batch-size 1 `
    --base-channels 16 --ema-decay 0.999 --seed 0 `
    --output-dir outputs/ddpm_generalization/all_15_full_training_seed0_20k
```

## Completed 20k full-data result

All 3,629 healthy MVTec AD training images across 15 categories were used by the
pooled structured conditional DDPM. The official 1,725-image test split was
reserved for final evaluation. Training loss averaged 0.9440 over the first
50 steps and 0.0075 over the final 50 steps.

The frozen full-data models produced the following macro AUROC on the official
test split:

| Method | Image AUROC | Pixel AUROC |
|---|---:|---:|
| PaDiM, healthy-only | 0.8458 | 0.9297 |
| Structured procedural detector | 0.7735 | 0.6437 |
| Structured DDPM detector, EMA | 0.8593 | 0.7366 |
| Structured DDPM detector, raw | 0.7369 | 0.6605 |

EMA weights were the stronger DDPM checkpoint in this matched comparison:
they won image AUROC on 14/15 categories and pixel AUROC on 10/15 categories
against raw weights. The EMA synthetic detector exceeded PaDiM image AUROC but
did not exceed PaDiM pixel AUROC. Metrics are from one detector seed; synthetic
and official-test performance is not a blind confirmatory benchmark.

Download the original MVTec AD dataset from the
[official page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and
extract it under `data/raw/mvtec_ad/`, preserving the category directory names.
See [data/README.md](data/README.md) for the expected layout and split policy.

Do not commit dataset files, checkpoints, or generated outputs. Review and comply
with the dataset's license before use.

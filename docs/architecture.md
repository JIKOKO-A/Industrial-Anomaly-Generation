# Initial architecture

## Data flow

1. Load a healthy MVTec AD training image.
2. Create a synthetic spatial mask and a synthetic defect target for generator
   training; no test anomalies are used for training.
3. Condition a DDPM U-Net on the healthy image, mask, and diffusion timestep.
4. Generate the defect inside the mask and composite the original healthy image
   outside it to preserve intact regions.
5. Train an anomaly detector with original healthy data, then with healthy data
   augmented by generated defects.
6. Evaluate frozen detectors on the official MVTec AD test split. In the
   current project, an earlier pilot has already informed development, so
   further results on that split are exploratory rather than blind estimates.

## Module responsibilities

- `data`: dataset indexing, loading, and transforms.
- `masks`: synthetic mask creation and mask validation.
- `synthesis`: construction of paired synthetic training examples.
- `diffusion`: noise schedule, forward process, and sampling.
- `models`: conditional U-Net architecture.
- `detection`: detector training and inference.
- `evaluation`: image-level and pixel-level metrics and result export.
- `utils`: reproducibility, device selection, and shared utilities.

## Initial constraints

- Develop first on `bottle` and `wood`, then expand to all 15 categories.
- Start with conservative image and batch sizes because the available GPU has
  4 GB of VRAM.
- Keep test anomalies and masks out of training. The official MVTec test split
  has been inspected in a development pilot; confirmatory claims require an
  external evaluation set that has not informed model choices.
- Compare against a detector baseline before claiming that generated data helps.

## Healthy-only baseline

The initial detector baseline is PaDiM-style: a pretrained ResNet18 extracts
multiscale features, and a regularized Gaussian distribution is fit independently
at each feature-map location using only `train/good` images. Mahalanobis
distances form an anomaly map. Image-level and pixel-level AUROC are computed
against the untouched test split. The first run uses `bottle` and `wood` at
128 × 128 resolution; scores are baselines, not tuned results.

## Synthetic training pairs

`SyntheticDefectDataset` wraps only the healthy training split and returns the
healthy condition image, a texture-corrupted target using another healthy
training image as a donor, and a binary irregular mask. Defect areas start
between 2% and 15% of the image. Donors are selected only from the provided
healthy training dataset; pixels outside the mask are copied from the original
exactly. These cut-paste samples are an initial source of paired training data,
not a substitute for real defect textures or the final DDPM.

## Conditional DDPM

The compact U-Net receives the noisy target, healthy condition image, binary
mask, and timestep. The linear-beta Gaussian diffusion objective predicts the
added noise, weighting masked pixels more heavily than intact pixels. Training
images are normalized internally from `[0, 1]` to `[-1, 1]`. Sampling uses DDIM
steps and re-imposes the noised healthy image outside the mask at every step;
the final output copies those pixels exactly from the condition.
Training maintains a warm-started exponential moving average (EMA) of the
U-Net parameters; generated previews use the EMA weights by default.

# Dataset storage

Keep downloaded and processed dataset files out of version control. The root
`.gitignore` excludes `data/raw/` and `data/processed/`.

## Google Drive storage

Store the MVTec AD download in a private Google Drive folder, for example
`IndustryGuard-Gen/mvtec_ad/`. Do not publicly share or redistribute the dataset;
check and follow the current MVTec AD license terms.

For training, either sync/download the Drive folder locally to
`data/raw/mvtec_ad/` (the default project path), or pass its local path with
`--data-root`:

```powershell
python scripts/train_padim_baseline.py --data-root "C:\path\to\mvtec_ad"
```

Keep the dataset itself out of GitHub. The repository contains these instructions
and expects the data folder to be provided separately.

Expected MVTec AD layout:

```text
data/raw/mvtec_ad/
├── bottle/
│   ├── train/good/
│   ├── test/
│   └── ground_truth/
├── ...
└── wood/
    ├── train/good/
    ├── test/
    └── ground_truth/
```

The initial development subset is `bottle` and `wood`; the final benchmark
should include all 15 categories. Use only `train/good` for training the
generator and detector. Keep `test/` and `ground_truth/` for evaluation only.

The official download is available from the
[MVTec AD page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).
Check its current license terms before using or redistributing the data.

## Dataset loader

The initial PyTorch loader indexes only `train/good` when `split="train"`.
For evaluation, `split="test"` returns each test image with a binary mask
(all-zero for `good`) and category/defect metadata:

```python
from torch.utils.data import DataLoader
from industryguard.data import MvtecADDataset

train_data = MvtecADDataset(
    root="data/raw/mvtec_ad",
    split="train",
    categories=["bottle", "wood"],
    image_size=128,
)
train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
```

By default, the loader uses all recognized category folders present under the
dataset root. The test split should be used only for evaluation.

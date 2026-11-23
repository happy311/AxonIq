# checkpoints/

The app loads **3** model checkpoints from this folder — one per slice orientation (axial, coronal, sagittal) — and
refuses to start if any file's SHA-256 is not pinned in `SHA256SUMS`.

The weights are **not** in the repo (`*.pt` is git-ignored). Put them here as described below.

## Current model: stage 1, Dice + BCE, fold 0

Trained with `training/02_train_stage1_dice_bce.ipynb` on data from
`training/01_preprocessing_v2_flair_only.ipynb` (cell `stage1_flair__affine_n4on`). The notebook leaves, per orientation,
a **bare `state_dict`**:

```
dice_bce__axial__f0.best.pt     dice_bce__axial__f0.done.json
dice_bce__coronal__f0.best.pt   dice_bce__coronal__f0.done.json
dice_bce__sagittal__f0.best.pt  dice_bce__sagittal__f0.done.json
```

Convert them (this checks they really are the app's architecture, wraps them with orientation/modality metadata and
writes the SHA-256 pins):

```bash
python scripts/convert_checkpoints.py --src /path/to/folder/with/the/3/best.pt/files
#   --out checkpoints   (default)      --config dice_bce (default)      --fold 0 (default)
#   --replace           move any older *.pt in --out aside instead of refusing
```

Result:

```
checkpoints/
├── axoniq_dice_bce_axial_f0.pt
├── axoniq_dice_bce_coronal_f0.pt
├── axoniq_dice_bce_sagittal_f0.pt
└── SHA256SUMS
```

If you copy the raw `*.best.pt` files here instead, startup fails with a message pointing at this script.

## Format the loader expects (what the converter writes)

```python
{
    "model_state":          <state_dict of build_model(7): smp.Unet resnet34 + SCSE, wrapped in PaddedUnetWrapper>,
    "orientation":           "axial" | "coronal" | "sagittal",
    "modalities":            ["FLAIR"],      # must equal config.CELL_MODALITIES
    "in_channels":           7,              # 2*STACK_HALF+1 slices; must equal what the pipeline feeds
    "fold": 0, "validation_fold_dice": 0.64, "best_epoch": 16, "config_name": "dice_bce",   # metadata
}
```

Exactly one checkpoint per orientation; a missing, duplicated, wrong-modality or wrong-`in_channels` file fails startup
with an explicit message. Check `GET /health` → `mri_engine.ready` / `init_error`.

## Weights and preprocessing go together

These weights expect the preprocessing in `api/mri_engine/preprocessing.py` (N4 → native-space FLAIR brain extraction →
**Affine** registration to **MNI152NLin6Asym** → brain mask → percentile clip → WhiteStripe → mask again → crop/pad to
182×218×182). Swapping in weights trained on different preprocessing (e.g. SyN, or the old MNI152NLin2009cAsym grid)
needs the matching change there. `tests/test_mri_preprocessing.py` checks the app against a frozen copy of the
notebook's functions.

## Verify on a real scan

```bash
python scripts/check_parity.py --scan some_flair.nii.gz               # runs the app's preprocessing, prints QC
python scripts/check_parity.py --scan some_flair.nii.gz --reference ref.npy   # + compares with the notebook's output
python scripts/check_parity.py --scan some_flair.nii.gz --predict     # + runs the 3-model ensemble
```
(See the script's `--help` for how to produce `ref.npy` from the notebook.)

## Reported limits (training notebook, fold 0, threshold 0.5, min lesion 10 voxels)

| | volume Dice | lesion sensitivity | small-lesion (<15 vox) sensitivity |
|---|---|---|---|
| internal validation | 0.689 | 0.68 | 0.24 |
| external (Open MS) | 0.586 | 0.29 | 0.07 |

The app prints these limits in every MRI report (`MODEL_VALIDATION` in `api/mri_engine/config.py` — update it when the
weights change), because lesion counts from this model are likely underestimates.

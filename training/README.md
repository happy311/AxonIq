# training/

The two notebooks the deployed MRI model comes from (kept here for provenance and so the app can be checked against them):

* `01_preprocessing_v2_flair_only.ipynb` — builds the datasets; its `_chain_core` / `preprocess_for_inference` is the
  preprocessing the app must reproduce (`api/mri_engine/preprocessing.py`; checked in `tests/test_mri_preprocessing.py`
  against the frozen helper copies in `tests/reference_preprocessing.py`).
* `02_train_stage1_dice_bce.ipynb` — trains one U-Net per orientation (config `dice_bce`, stage 1). Its `best.pt` files are
  converted for the app with `scripts/convert_checkpoints.py` (see `checkpoints/README.md`).

If you retrain, update `MODEL_VALIDATION` in `api/mri_engine/config.py` with the new numbers, regenerate
`tests/reference_preprocessing.py` from the new notebook if the preprocessing changed, and re-run
`python scripts/check_parity.py` on a real scan.

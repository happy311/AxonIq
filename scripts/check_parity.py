#!/usr/bin/env python3
"""
Check the app's MRI preprocessing (and optionally the whole model) on ONE REAL scan.

Why: the unit tests prove the app's helpers equal the training notebook's and that the chain works on synthetic phantoms,
but only a real scan can show that registration, brain extraction and normalisation behave on your data. Run this once
after changing weights/preprocessing, on the machine that has the ANTs/TemplateFlow/ANTsPyNet assets (the Docker image).

    python scripts/check_parity.py --scan flair.nii.gz
    python scripts/check_parity.py --scan flair.nii.gz --reference ref.npy
    python scripts/check_parity.py --scan flair.nii.gz --predict [--save-mask pred_template_space.nii.gz]

--reference compares against the notebook's own output for the same scan. Produce it in the notebook
(training/01_preprocessing_v2_flair_only.ipynb, after the cell defining preprocess_for_inference) with:

    cell = <the stage-1 cell dict, i.e. modalities ["FLAIR"], apply_n4 True, reg_type "Affine">
    stack, brain, ctx = preprocess_for_inference("flair.nii.gz", cell)      # add in_template=True for MSLesSeg-style input
    np.save("ref.npy", stack[0])

ANTs registration and N4 are not bit-reproducible across machines/versions, so the comparison is tolerance based
(PASS: same shape, brain-mask Dice > 0.97, intensity correlation > 0.98 inside the brain).
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("JWT_SECRET", "parity-script-only-" + "k4J5m6" * 8)
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True, type=Path)
    ap.add_argument("--reference", type=Path, help="ref.npy produced by the notebook for the same scan")
    ap.add_argument("--predict", action="store_true", help="also run the 3-model ensemble from the checkpoints folder")
    ap.add_argument("--save-mask", type=Path, help="with --predict: write the template-space lesion mask here")
    ap.add_argument("--prestripped", action="store_true", help="the scan is already skull-stripped")
    a = ap.parse_args()

    import numpy as np
    from api.mri_engine import config as C
    from api.mri_engine.preprocessing import preprocess_flair_case

    print(f"scan      : {a.scan}")
    print(f"pipeline  : {C.CELL_NAME} | template {C.TEMPLATE_TF_NAME} | {C.REG_TYPE_OF_TRANSFORM} | target {C.TARGET_SHAPE}")
    pre = preprocess_flair_case(str(a.scan), prestripped=a.prestripped)
    arr, bm = pre.arrays["FLAIR"], pre.brain_mask > 0
    ok = True

    print("\n== preprocessing QC ==")
    for k, v in pre.info.items():
        print(f"  {k:34s}: {v}")
    inside, outside = arr[bm], arr[~bm]
    print(f"\n  output shape/dtype               : {arr.shape} {arr.dtype}")
    print(f"  brain voxels / volume            : {int(bm.sum())} / {bm.sum() * float(np.prod(pre.spacing)) / 1e6:.3f} L")
    print(f"  inside brain  mean/std/min/max   : {inside.mean():.3f} / {inside.std():.3f} / {inside.min():.2f} / {inside.max():.2f}")
    print(f"  outside brain max |x| (must be 0): {float(np.abs(outside).max()) if outside.size else 0.0}")
    if arr.shape != tuple(C.TARGET_SHAPE):
        ok = False; print("  FAIL: wrong output shape")
    if outside.size and np.abs(outside).max() != 0:
        ok = False; print("  FAIL: background is not exactly zero (training data had background == 0)")
    if pre.info["quality_warnings"]:
        print("  WARNINGS:"); [print("   -", w) for w in pre.info["quality_warnings"]]

    if a.reference:
        ref = np.load(a.reference)
        print("\n== comparison with the notebook's output ==")
        if ref.shape != arr.shape:
            print(f"  FAIL: reference shape {ref.shape} != app shape {arr.shape}"); ok = False
        else:
            rb = ref != 0
            dice = 2 * (rb & bm).sum() / max(rb.sum() + bm.sum(), 1)
            both = rb & bm
            corr = float(np.corrcoef(ref[both], arr[both])[0, 1]) if both.sum() > 10 else float("nan")
            mad = float(np.abs(ref[both] - arr[both]).mean()) if both.sum() else float("nan")
            print(f"  brain-mask Dice (ref!=0 vs app)  : {dice:.4f}")
            print(f"  intensity correlation in overlap : {corr:.4f}")
            print(f"  mean |difference| in overlap     : {mad:.4f}   (intensities are in WhiteStripe units, i.e. ~SDs)")
            good = dice > 0.97 and corr > 0.98
            print("  " + ("PASS" if good else "FAIL — the app's preprocessing differs from the notebook's on this scan"))
            ok &= bool(good)

    if a.predict:
        import numpy as np
        from api.mri_engine.checkpoints import load_ensemble
        from api.mri_engine.model import predict_volume_probs_multimod
        from api.mri_engine.postprocess import suppress_small_components
        from scipy import ndimage
        models = load_ensemble()
        probs = np.mean([predict_volume_probs_multimod(m, pre.arrays, ax) for m, ax, _o, _f in models], axis=0)
        mask = (probs > 0.5).astype(np.uint8)
        probs, mask = suppress_small_components(probs, mask)
        _, n = ndimage.label(mask)
        print(f"\n== prediction ==\n  lesion voxels: {int(mask.sum())}   lesions (6-conn): {n}   "
              f"volume: {mask.sum() * float(np.prod(pre.spacing)):.0f} mm3   mean prob inside brain: {probs[bm].mean():.4f}")
        if a.save_mask:
            import nibabel as nib
            from api.mri_engine.preprocessing import template_nifti_affine
            aff = template_nifti_affine() if tuple(pre.template.shape) == tuple(C.TARGET_SHAPE) else None
            nib.save(nib.Nifti1Image(mask, aff if aff is not None else np.eye(4)), str(a.save_mask))
            print(f"  wrote {a.save_mask} (template space — overlay it on the MNI152NLin6Asym template)")

    print("\nRESULT:", "OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

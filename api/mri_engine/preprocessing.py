"""
FLAIR preprocessing — must stay IDENTICAL to the chain the model was trained on.

This is the deployment half of the training notebook "01 — Unified Config, Manifest & Preprocessing (v2, FLAIR only)"
(``_chain_core`` / ``preprocess_for_inference``). The helper functions below are ports of the notebook's, kept
line-for-line where they touch pixel values; ``tests/reference_preprocessing.py`` freezes the notebook's originals and
``tests/test_mri_preprocessing.py`` checks the two agree numerically. If you change anything here, retrain or re-verify.

Chain (single FLAIR scan in):

    N4 bias correction (training parameters)
      -> brain extraction of the N4 FLAIR in NATIVE space (own network; never an organiser mask)
      -> Affine registration of the *skull-stripped* FLAIR to the template   [or: resample only, when the scan is
         genuinely already on the template grid]
      -> warp N4 FLAIR + brain mask to template space
      -> multiply by the brain mask -> percentile clip (inside the brain) -> WhiteStripe -> multiply by the mask
         again (background is exactly 0) -> centre crop / zero pad to TARGET_SHAPE

What changed versus the previous deployment (which matched an older model):
  * template MNI152NLin2009cAsym -> MNI152NLin6Asym (the 182x218x182 grid the data was trained on)
  * SyN -> Affine
  * skull-strip AFTER registration of the whole head -> skull-strip FIRST (native space), register the stripped brain
  * brain-mask multiply and percentile clip were OFF -> now ON (background is 0 after normalisation)
  * N4 default parameters -> the training parameters
  * "skip registration if the shape is 182x218x182" -> skip only if the physical grid really matches the template
"""
from __future__ import annotations
import itertools
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np
import nibabel as nib
import ants
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema

from api.mri_engine import config as _cfg
from api.mri_engine.config import (
    TEMPLATE_CACHE, CLIP_PCT, NORMALIZE_METHOD, N4_PARAMS, BRAIN_VOLUME_L_RANGE, GRID_MATCH_TOL_MM,
    SKULLSTRIP_PROB_THRESH, SKULLSTRIP_ATTEMPTS, SKULLSTRIP_RETRY_WAIT_S,
    MODALITY_TO_ANTSPYNET, REG_TYPE_OF_TRANSFORM, TEMPLATE_TF_NAME, TEMPLATE_RES_MM,
)
from api.mri_engine.utils import crop_or_pad_to_shape, uncrop_or_unpad

_tpl_cache: dict = {}


# ══════════════════════════════════════════════════════════════════════════
# Template
# ══════════════════════════════════════════════════════════════════════════
def _try_antspynet_extraction(head, modality="t1", attempts=SKULLSTRIP_ATTEMPTS, wait_s=SKULLSTRIP_RETRY_WAIT_S):
    import antspynet                       # lazy: TensorFlow is heavy and only needed here
    last_exc = None
    for i in range(attempts):
        try:
            prob = antspynet.brain_extraction(head, modality=modality, verbose=False)
            return ndimage.binary_fill_holes(prob.numpy() > SKULLSTRIP_PROB_THRESH).astype(np.uint8)
        except Exception as e:
            last_exc = e
            if i < attempts - 1:
                time.sleep(wait_s)
    raise last_exc


def _morphological_skull_strip(arr, res_mm):
    """Network-free fallback brain mask (identical to the training notebook's)."""
    fg = arr[arr > 0]
    head_mask = ndimage.binary_fill_holes(arr > np.percentile(fg, 5))
    erode_vox = max(3, int(7 / res_mm))
    eroded = ndimage.binary_erosion(head_mask, iterations=erode_vox)
    labeled, n_comp = ndimage.label(eroded)
    if n_comp > 0:
        sizes = ndimage.sum(eroded, labeled, range(1, n_comp + 1))
        eroded = labeled == (int(np.argmax(sizes)) + 1)
    dilate_vox = max(1, erode_vox - 2)
    bmask = ndimage.binary_dilation(eroded, iterations=dilate_vox)
    return ndimage.binary_fill_holes(bmask).astype(bool)


def load_icbm152_template(tf_name: str, res_mm: int):
    """The brain-only T1w template (an ANTs image), cached. Only ever skull-strips the template head itself."""
    key = (tf_name, res_mm)
    if key in _tpl_cache:
        return _tpl_cache[key]
    dst = os.path.join(TEMPLATE_CACHE, f"{tf_name}_res{res_mm:02d}_brain.nii.gz")
    if not os.path.exists(dst):
        import templateflow.api as tflow       # lazy

        def _tf_get(**kw):
            try:
                p = tflow.get(tf_name, resolution=res_mm, **kw)
            except Exception:
                return None
            items = p if isinstance(p, list) else [p]
            return str(items[0]) if items else None

        brain_p = _tf_get(suffix="T1w", desc="brain", extension="nii.gz")
        if brain_p and os.path.exists(brain_p):
            shutil.copy(brain_p, dst)
        else:
            t1w_p = _tf_get(suffix="T1w", extension="nii.gz")
            if not t1w_p or not os.path.exists(t1w_p):
                raise RuntimeError(f"TemplateFlow has no T1w for {tf_name} @ {res_mm}mm")
            t1w = nib.load(t1w_p)
            mask_p = _tf_get(suffix="mask", desc="brain", extension="nii.gz")
            if mask_p and os.path.exists(mask_p):
                bmask = nib.load(mask_p).get_fdata() > 0
            else:
                head = ants.image_read(t1w_p)
                try:
                    bmask = _try_antspynet_extraction(head, modality="t1").astype(bool)
                except Exception:
                    bmask = _morphological_skull_strip(t1w.get_fdata(dtype=np.float32), res_mm)
            brain = t1w.get_fdata(dtype=np.float32) * bmask
            nib.save(nib.Nifti1Image(brain, t1w.affine, t1w.header), dst)
    img = ants.image_read(dst)
    _tpl_cache[key] = img
    return img


def template_nifti_affine(tf_name: str = TEMPLATE_TF_NAME, res_mm: int = TEMPLATE_RES_MM):
    """Affine of the cached template NIfTI (for writing masks that overlay the template). None if unavailable."""
    p = os.path.join(TEMPLATE_CACHE, f"{tf_name}_res{res_mm:02d}_brain.nii.gz")
    return nib.load(p).affine if os.path.exists(p) else None


# ══════════════════════════════════════════════════════════════════════════
# Skull-strip (native space) — port of the notebook's helpers
# ══════════════════════════════════════════════════════════════════════════
def n4_bias_correct_ants(img):
    """N4 with the parameters the training data was corrected with (N4_PARAMS)."""
    return ants.n4_bias_field_correction(
        img, shrink_factor=N4_PARAMS["shrink_factor"],
        convergence=dict(iters=[N4_PARAMS["iters_per_level"]] * N4_PARAMS["fitting_levels"],
                         tol=N4_PARAMS["convergence_threshold"]))


def _largest_cc(m):
    m = np.asarray(m, dtype=bool)
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def _fg_mask(arr):
    """Foreground = clearly non-background. A bare `arr > 0` is fooled by interpolation/blur tails (1e-6 values)."""
    pos = arr[arr > 0]
    if pos.size == 0:
        return np.zeros(arr.shape, bool)
    return arr > 1e-3 * np.percentile(pos, 99)


def is_skull_stripped(arr, spacing):
    nz = _fg_mask(arr)
    vol_l = nz.sum() * float(np.prod(spacing)) / 1e6
    return bool((~nz).mean() > 0.30 and vol_l < 2.0)


def run_skull_strip(img, modality_key="FLAIR"):
    """Real brain-extraction network if available, else the morphological fallback. Returns (uint8 mask, method)."""
    modality_arg = MODALITY_TO_ANTSPYNET.get(modality_key.upper(), "t1")
    try:
        return _try_antspynet_extraction(img, modality=modality_arg), "antspynet.brain_extraction"
    except Exception as e:
        print(f"  [skull-strip] WARNING: antspynet.brain_extraction unavailable/failed ({type(e).__name__}: {e}); "
              f"using the morphological fallback.")
        return _morphological_skull_strip(img.numpy(), float(img.spacing[0])).astype(np.uint8), "morph_fallback"


def strip_native_flair(flair_img, prestripped_flag: bool = False):
    """Brain mask of the N4 FLAIR in NATIVE space (an ANTs mask image) + QC info. Already-stripped input
    (detected, or flagged) just gets its foreground; otherwise the FLAIR brain-extraction network runs."""
    arr = flair_img.numpy()
    detected = is_skull_stripped(arr, flair_img.spacing)
    if prestripped_flag or detected:
        m = _largest_cc(ndimage.binary_fill_holes(_fg_mask(arr)))
        method = "prestripped"
    else:
        mask, method = run_skull_strip(flair_img, "FLAIR")
        m = _largest_cc(ndimage.binary_fill_holes(mask > 0))
    brain_l = m.sum() * float(np.prod(flair_img.spacing)) / 1e6
    lo, hi = BRAIN_VOLUME_L_RANGE
    info = dict(strip_method=method, strip_detected_prestripped=bool(detected),
                brain_volume_l=round(float(brain_l), 3), strip_ok=bool(lo <= brain_l <= hi))
    return flair_img.new_image_like(m.astype(np.float32)), info


# ══════════════════════════════════════════════════════════════════════════
# Intensity — port of the notebook's helpers (numeric parity is tested)
# ══════════════════════════════════════════════════════════════════════════
def percentile_clip(arr, brain_mask, pct=CLIP_PCT):
    vals = arr[brain_mask > 0]
    if vals.size == 0:
        return arr
    lo, hi = np.percentile(vals, pct)
    return np.clip(arr, lo, hi)


def whitestripe_normalize(arr, brain_mask, smooth_sigma=2.0, n_bins=256):
    vals = arr[brain_mask > 0]
    if vals.size < 100:
        return arr, False
    hist, edges = np.histogram(vals, bins=n_bins)
    hist_s = gaussian_filter1d(hist.astype(float), sigma=smooth_sigma)
    centers = 0.5 * (edges[:-1] + edges[1:])
    peaks = argrelextrema(hist_s, np.greater)[0]
    if len(peaks) == 0:
        return arr, False
    mode_val = centers[peaks[np.argmax(hist_s[peaks])]]
    band = 0.15 * (vals.max() - vals.min())
    nawm_vals = vals[(vals > mode_val - band) & (vals < mode_val + band)]
    if nawm_vals.size < 50:
        return arr, False
    mean, std = nawm_vals.mean(), nawm_vals.std()
    if std < 1e-6:
        return arr, False
    return (arr - mean) / std, True


def nyul_fallback_normalize(arr, brain_mask):
    vals = arr[brain_mask > 0]
    p1, p99 = np.percentile(vals, [1, 99])
    return (arr - p1) / max(p99 - p1, 1e-6)


def normalize_intensity(arr, brain_mask, method=None):
    method = method or NORMALIZE_METHOD
    if method == "whitestripe":
        normed, ok = whitestripe_normalize(arr, brain_mask)
        if ok:
            return normed, "whitestripe"
        return nyul_fallback_normalize(arr, brain_mask), "nyul_fallback"
    if method == "nyul":
        return nyul_fallback_normalize(arr, brain_mask), "nyul"
    if method == "none":
        return arr, "none"
    raise ValueError(f"Unknown NORMALIZE_METHOD={method!r}")


# ══════════════════════════════════════════════════════════════════════════
# Template-grid test (decides "register" vs "resample only")
# ══════════════════════════════════════════════════════════════════════════
def _phys_bbox(img):
    """Physical-space bounding box of an ANTs image (orientation-convention independent)."""
    o = np.array(img.origin); s = np.array(img.spacing); d = np.array(img.direction).reshape(3, 3)
    n = np.array(img.shape) - 1
    pts = np.array([o + d @ (s * np.array(c) * n) for c in itertools.product([0, 1], repeat=3)])
    return pts.min(0), pts.max(0)


def scan_on_template_grid(img, template, tol_mm: float = GRID_MATCH_TOL_MM) -> bool:
    """True only if the scan's voxel grid coincides with the template's (shape AND physical bounding box).
    A scan that merely has the same shape but a different position/orientation must still be registered."""
    if tuple(img.shape) != tuple(template.shape):
        return False
    if not np.allclose(img.spacing, template.spacing, atol=0.02):
        return False
    smin, smax = _phys_bbox(img)
    tmin, tmax = _phys_bbox(template)
    return bool(np.allclose(smin, tmin, atol=tol_mm) and np.allclose(smax, tmax, atol=tol_mm))


# ══════════════════════════════════════════════════════════════════════════
# The chain
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class Preprocessed:
    arrays: dict                 # {"FLAIR": float32 array in template space, TARGET_SHAPE, background == 0}
    brain_mask: np.ndarray       # uint8, same shape
    template: object             # ANTs image the scan was warped onto
    spacing: tuple               # template voxel size (mm)
    info: dict                   # QC / provenance, shown in the report
    ctx: dict = field(default_factory=dict)   # what map_prediction_to_native needs


def read_flair(path: str):
    """Read the upload as an ANTs 3-D image. A 4-D file (or a (X,Y,Z,1) one) contributes its first volume."""
    img = nib.load(path)
    n_vols = int(img.shape[3]) if img.ndim == 4 else 1
    if img.ndim == 3:
        return ants.image_read(path), n_vols
    first = nib.Nifti1Image(np.asarray(img.dataobj)[..., 0], img.affine)
    fd, tmp = tempfile.mkstemp(suffix=".nii.gz"); os.close(fd)
    try:
        nib.save(first, tmp)
        return ants.image_read(tmp), n_vols
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def preprocess_flair_case(flair_path: str, template=None, target_shape=None,
                          prestripped: bool = False) -> Preprocessed:
    """Full preprocessing of one uploaded FLAIR. ``template``/``target_shape`` default to the configured ones
    (parameters exist so tests can run the identical code on a small synthetic grid)."""
    template = template if template is not None else load_icbm152_template(TEMPLATE_TF_NAME, TEMPLATE_RES_MM)
    target_shape = tuple(target_shape or _cfg.TARGET_SHAPE)

    flair_raw, n_vols = read_flair(flair_path)
    flair_n4 = n4_bias_correct_ants(flair_raw)
    brain_nat, strip = strip_native_flair(flair_n4, prestripped)

    t0 = time.time()
    on_grid = scan_on_template_grid(flair_raw, template)
    if on_grid:
        reg_type, inv = "identity", []

        def warp(im, nn):
            return ants.resample_image_to_target(im, template, interp_type="nearestNeighbor" if nn else "linear")
    else:
        reg_type = REG_TYPE_OF_TRANSFORM
        reg = ants.registration(fixed=template, moving=ants.mask_image(flair_n4, brain_nat),
                                type_of_transform=reg_type)
        fwd, inv = list(reg["fwdtransforms"]), list(reg["invtransforms"])

        def warp(im, nn):
            return ants.apply_transforms(fixed=template, moving=im, transformlist=fwd,
                                         interpolator="nearestNeighbor" if nn else "linear")
    reg_s = time.time() - t0

    bm_t = ndimage.binary_fill_holes(_largest_cc(warp(brain_nat, True).numpy() > 0.5))
    a = warp(flair_n4, False).numpy().astype(np.float32) * bm_t
    a = percentile_clip(a, bm_t)
    a, norm_method = normalize_intensity(a, bm_t)
    arr = crop_or_pad_to_shape((a * bm_t).astype(np.float32), target_shape)
    bm_crop = crop_or_pad_to_shape(bm_t.astype(np.uint8), target_shape)

    warnings = []
    if not strip["strip_ok"]:
        warnings.append(f"brain volume {strip['brain_volume_l']} L is outside the plausible "
                        f"{BRAIN_VOLUME_L_RANGE[0]}–{BRAIN_VOLUME_L_RANGE[1]} L range — brain extraction may have failed")
    if strip["strip_method"] == "morph_fallback":
        warnings.append("the brain-extraction network was unavailable; a coarser fallback mask was used")
    if norm_method != "whitestripe":
        warnings.append("WhiteStripe normalisation could not be applied; a percentile fallback was used")
    lost = int(bm_t.sum() - bm_crop.sum())
    if lost > 0:
        warnings.append(f"{lost} brain voxels fell outside the model's field of view")
    if n_vols > 1:
        warnings.append(f"the file holds {n_vols} volumes; only the first was analysed")

    info = dict(
        registration_mode="identity" if on_grid else reg_type.lower(),
        on_template_grid=bool(on_grid),
        skull_strip_method=strip["strip_method"],
        skull_strip_detected_prestripped=strip["strip_detected_prestripped"],
        brain_volume_l=strip["brain_volume_l"], strip_ok=strip["strip_ok"],
        norm_method=norm_method, template=TEMPLATE_TF_NAME, registration_seconds=round(reg_s, 1),
        native_shape=tuple(int(x) for x in flair_raw.shape),
        native_spacing=tuple(round(float(s), 3) for s in flair_raw.spacing),
        quality_warnings=warnings,
    )
    print(f"  [preprocess] reg={info['registration_mode']} strip={info['skull_strip_method']} "
          f"brain={info['brain_volume_l']}L norm={norm_method} warnings={len(warnings)}")
    ctx = dict(reg_type=reg_type, inv=inv, native_ref=flair_raw, in_template=bool(on_grid))
    return Preprocessed({"FLAIR": arr}, bm_crop, template, tuple(template.spacing), info, ctx)


def map_prediction_to_native(pred, ctx, template, interpolator="nearestNeighbor"):
    """Map a prediction in cropped template space back onto the scan's native FLAIR grid (ANTs image).
    For rigid/affine the inverse transform needs ``whichtoinvert`` (without it the forward transform is applied twice)."""
    full = uncrop_or_unpad(np.asarray(pred, dtype=np.float32), template.shape)
    img = template.new_image_like(full)
    if ctx["in_template"]:
        return ants.resample_image_to_target(img, ctx["native_ref"], interp_type=interpolator)
    which = [True] + [False] * (len(ctx["inv"]) - 1) if ctx["reg_type"] in ("Rigid", "Affine") else None
    return ants.apply_transforms(fixed=ctx["native_ref"], moving=img, transformlist=ctx["inv"],
                                 whichtoinvert=which, interpolator=interpolator)

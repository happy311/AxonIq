"""
FROZEN REFERENCE — verbatim copies of the helper functions in the training notebook
``training/01_preprocessing_v2_flair_only.ipynb`` (cell numbers noted per function).

Do NOT edit and do NOT import from application code. tests/test_mri_preprocessing.py compares the app's ports of these
functions against them numerically, so any drift between training-time and serving-time preprocessing fails a test.
Regenerate (don't hand-edit) if the notebook changes.
"""
import itertools
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema

# notebook cell 4
N4_PARAMS = dict(fitting_levels=4, iters_per_level=50, shrink_factor=4, convergence_threshold=0.001)
CLIP_PCT = (0.5, 99.5)
TARGET_SHAPE = (182, 218, 182)
NORMALIZE_METHOD = "whitestripe"


# notebook cell 12
def _largest_cc(m):
    m = np.asarray(m, dtype=bool)
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)

# notebook cell 12
def _fg_mask(arr):
    """Foreground = clearly non-background. A bare `arr > 0` is fooled by interpolation/blur tails (1e-6 values)."""
    pos = arr[arr > 0]
    if pos.size == 0:
        return np.zeros(arr.shape, bool)
    return arr > 1e-3 * np.percentile(pos, 99)

# notebook cell 12
def is_skull_stripped(arr, spacing):
    nz = _fg_mask(arr)
    vol_l = nz.sum() * float(np.prod(spacing)) / 1e6
    return bool((~nz).mean() > 0.30 and vol_l < 2.0)

# notebook cell 12
def percentile_clip(arr, brain_mask, pct=CLIP_PCT):
    vals = arr[brain_mask > 0]
    if vals.size == 0:
        return arr
    lo, hi = np.percentile(vals, pct)
    return np.clip(arr, lo, hi)

# notebook cell 12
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

# notebook cell 12
def nyul_fallback_normalize(arr, brain_mask):
    vals = arr[brain_mask > 0]
    p1, p99 = np.percentile(vals, [1, 99])
    return (arr - p1) / max(p99 - p1, 1e-6)

# notebook cell 12
def normalize_intensity(arr, brain_mask):
    normed, ok = whitestripe_normalize(arr, brain_mask)
    if ok:
        return normed, "whitestripe"
    return nyul_fallback_normalize(arr, brain_mask), "nyul_fallback"

# notebook cell 10
def _morphological_skull_strip(arr, res_mm):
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

# notebook cell 12
def _slabs(src_shape, tgt_shape):
    s_src, s_dst = [], []
    for d in range(3):
        src, tgt = src_shape[d], tgt_shape[d]
        if src >= tgt:
            start = (src - tgt) // 2
            s_src.append(slice(start, start + tgt)); s_dst.append(slice(0, tgt))
        else:
            pad = (tgt - src) // 2
            s_src.append(slice(0, src)); s_dst.append(slice(pad, pad + src))
    return tuple(s_src), tuple(s_dst)

# notebook cell 12
def crop_or_pad_to_shape(arr, target_shape=None):
    target_shape = tuple(target_shape or TARGET_SHAPE)
    out = np.zeros(target_shape, dtype=arr.dtype)
    s_src, s_dst = _slabs(arr.shape, target_shape)
    out[s_dst] = arr[s_src]
    return out

# notebook cell 12
def uncrop_or_unpad(arr_cropped, original_shape):
    """Exact inverse of crop_or_pad_to_shape for voxels that survived the crop (cropped-away voxels become 0)."""
    out = np.zeros(tuple(original_shape), dtype=arr_cropped.dtype)
    s_src, s_dst = _slabs(original_shape, arr_cropped.shape)
    out[s_src] = arr_cropped[s_dst]
    return out

# notebook cell 10
def _phys_bbox(img):
    """Physical-space bounding box of an ANTs image (orientation-convention independent)."""
    o = np.array(img.origin); s = np.array(img.spacing); d = np.array(img.direction).reshape(3, 3)
    n = np.array(img.shape) - 1
    pts = np.array([o + d @ (s * np.array(c) * n) for c in itertools.product([0, 1], repeat=3)])
    return pts.min(0), pts.max(0)

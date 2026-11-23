from __future__ import annotations
import numpy as np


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


def crop_or_pad_to_shape(arr, target_shape=None):
    """Centre-crop / zero-pad to target_shape (default: config.TARGET_SHAPE, read at call time)."""
    if target_shape is None:
        from api.mri_engine import config
        target_shape = config.TARGET_SHAPE
    target_shape = tuple(target_shape)
    out = np.zeros(target_shape, dtype=arr.dtype)
    s_src, s_dst = _slabs(arr.shape, target_shape)
    out[s_dst] = arr[s_src]
    return out


def uncrop_or_unpad(arr_cropped, original_shape):
    """Exact inverse of crop_or_pad_to_shape for voxels that survived the crop (cropped-away voxels become 0)."""
    out = np.zeros(tuple(original_shape), dtype=arr_cropped.dtype)
    s_src, s_dst = _slabs(original_shape, arr_cropped.shape)
    out[s_src] = arr_cropped[s_dst]
    return out

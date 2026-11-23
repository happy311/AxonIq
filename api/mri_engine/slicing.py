"""
Slice stacking for the 2.5D networks — torch-free so it can be tested without PyTorch.

Mirrors the training notebook's ``stack_slices``: each network input is the slice itself plus STACK_HALF
neighbours on each side along the orientation axis, EDGE-CLAMPED (the first/last slice is repeated) so that
EVERY slice of the volume can be predicted. (The previous deployment skipped the first and last STACK_HALF
slices and left them at probability 0.)
"""
from __future__ import annotations
import numpy as np

from api.mri_engine.config import STACK_HALF


def stack_slices(vol: np.ndarray, axis: int, idx: int, half: int = STACK_HALF) -> np.ndarray:
    """(2*half+1, H, W) float32 stack of neighbouring slices around ``idx`` (edge-clamped)."""
    n = vol.shape[axis]
    ids = [min(max(idx + o, 0), n - 1) for o in range(-half, half + 1)]
    return np.stack([np.take(vol, i, axis=axis) for i in ids], axis=0).astype(np.float32)


def slice_indices(vol_shape, axis: int) -> range:
    """All slice indices along ``axis`` (edge slices included)."""
    return range(vol_shape[axis])

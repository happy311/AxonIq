"""Torch-free checks: the deployed constants equal the training notebook's, and slice stacking is edge-clamped."""
import numpy as np
import pytest

from api.mri_engine import config as C
from api.mri_engine.slicing import stack_slices, slice_indices

# What the training notebook ("train-last", cell 2/8) uses — keep literal so a config drift fails loudly.
NB = dict(STACK_HALF=3, IN_CHANNELS=7, AXIS={"axial": 2, "coronal": 1, "sagittal": 0},
          ORIENTATIONS=["axial", "coronal", "sagittal"], TARGET_SHAPE=(182, 218, 182), THRESHOLD=0.5,
          MIN_LESION_VOXELS=10)


def test_deployed_constants_match_the_training_notebook():
    assert C.STACK_HALF == NB["STACK_HALF"] and C.IN_CHANNELS == NB["IN_CHANNELS"]
    assert C.AXIS_FOR_ORIENTATION == NB["AXIS"] and C.ORIENTATIONS == NB["ORIENTATIONS"]
    assert tuple(C.TARGET_SHAPE) == NB["TARGET_SHAPE"]
    assert C.MIN_COMPONENT_VOXELS == NB["MIN_LESION_VOXELS"]
    assert C.CELL_MODALITIES == ["FLAIR"]


def test_stage1_affine_n4_pipeline_is_configured():
    assert C.REG_TYPE_OF_TRANSFORM == "Affine"
    assert C.TEMPLATE_TF_NAME == "MNI152NLin6Asym" and C.TEMPLATE_RES_MM == 1
    assert C.CELL_NAME == "stage1_flair__affine_n4on"
    assert C.N4_PARAMS == dict(fitting_levels=4, iters_per_level=50, shrink_factor=4, convergence_threshold=0.001)
    assert tuple(C.CLIP_PCT) == (0.5, 99.5) and C.NORMALIZE_METHOD == "whitestripe"
    assert C.PREPROCESS_STEPS_BASE["brain_mask_multiply"] and C.PREPROCESS_STEPS_BASE["percentile_clip"]
    assert C.SKULLSTRIP_PROB_THRESH == 0.5 and C.MODALITY_TO_ANTSPYNET["FLAIR"] == "flair"   # native-space FLAIR network


def _notebook_stack(vol, axis, idx, half=3):      # the notebook's stack_slices, single modality, verbatim logic
    n = vol.shape[axis]
    ids = [min(max(idx + o, 0), n - 1) for o in range(-half, half + 1)]
    return np.concatenate([np.stack([np.take(v, i, axis=axis) for i in ids], axis=0) for v in [vol]], axis=0).astype(np.float32)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_stack_slices_equals_notebook_for_every_slice_including_edges(axis):
    vol = np.random.default_rng(axis).random((9, 11, 10)).astype(np.float32)
    for idx in slice_indices(vol.shape, axis):
        a, b = stack_slices(vol, axis, idx), _notebook_stack(vol, axis, idx)
        assert a.shape == b.shape == (7,) + tuple(s for k, s in enumerate(vol.shape) if k != axis)
        assert np.array_equal(a, b)


def test_every_slice_is_predicted_and_edges_repeat_the_border_slice():
    vol = np.arange(5 * 4 * 6, dtype=np.float32).reshape(5, 4, 6)
    assert list(slice_indices(vol.shape, 2)) == list(range(6))               # old code skipped the first/last 3
    first = stack_slices(vol, 2, 0)
    assert all(np.array_equal(first[i], vol[:, :, 0]) for i in range(4))     # offsets -3..0 all clamp to slice 0
    last = stack_slices(vol, 2, 5)
    assert all(np.array_equal(last[i], vol[:, :, 5]) for i in range(3, 7))

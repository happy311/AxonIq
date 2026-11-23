"""
Preprocessing must equal the training notebook's. Two layers:
  * numeric parity of every pixel-touching helper against tests/reference_preprocessing.py (verbatim notebook code);
  * the real ANTs chain (N4 -> native strip -> Affine -> mask/clip/WhiteStripe -> crop) on synthetic phantoms.
Skipped automatically where antspyx is not installed.
"""
import numpy as np
import pytest

ants = pytest.importorskip("ants")

import reference_preprocessing as ref                      # noqa: E402  (frozen notebook code)
from mri_phantom import make_head, ants_image, save_nifti, SHAPE, SPACING   # noqa: E402
from api.mri_engine import preprocessing as P, config as C                    # noqa: E402
from api.mri_engine.utils import crop_or_pad_to_shape, uncrop_or_unpad         # noqa: E402


# ── numeric parity with the notebook ─────────────────────────────────────────
@pytest.fixture(scope="module")
def brain_vol():
    arr, brain = make_head(shape=(40, 46, 40), seed=11)
    return arr * brain, brain


def test_n4_parameters_equal_the_notebooks():
    assert P.N4_PARAMS == ref.N4_PARAMS and tuple(P.CLIP_PCT) == ref.CLIP_PCT == tuple(C.CLIP_PCT)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_clip_then_whitestripe_is_bit_identical_to_the_notebook(seed):
    arr, brain = make_head(shape=(40, 46, 40), seed=seed, noise=20)
    x = arr * brain
    ours, nm_o = P.normalize_intensity(P.percentile_clip(x, brain), brain)
    theirs, nm_t = ref.normalize_intensity(ref.percentile_clip(x, brain), brain)
    assert nm_o == nm_t == "whitestripe" and np.array_equal(ours, theirs)


def test_normalisation_fallback_paths_match_the_notebook():
    x = np.random.default_rng(5).random((6, 6, 6)).astype(np.float32)
    tiny = np.zeros_like(x, bool); tiny[:2, :2, :2] = True            # < 100 voxels -> WhiteStripe cannot run
    a, ma = P.normalize_intensity(x, tiny); b, mb = ref.normalize_intensity(x, tiny)
    assert ma == mb == "nyul_fallback" and np.array_equal(a, b)


def test_foreground_and_prestripped_detection_match_the_notebook(brain_vol):
    x, _ = brain_vol
    blurry = x.copy(); blurry[x == 0] = 1e-6                          # interpolation tails must not count as brain
    for arr in (x, blurry, x + 5.0):
        assert np.array_equal(P._fg_mask(arr), ref._fg_mask(arr))
        assert P.is_skull_stripped(arr, SPACING) == ref.is_skull_stripped(arr, SPACING)
    assert P.is_skull_stripped(x, SPACING) is True


def test_largest_component_and_morph_strip_match_the_notebook():
    m = np.zeros((20, 20, 20), bool); m[2:8, 2:8, 2:8] = True; m[12:14, 12:14, 12:14] = True
    assert np.array_equal(P._largest_cc(m), ref._largest_cc(m))
    head, _ = make_head(shape=(40, 46, 40), skull=True, seed=4)
    assert np.array_equal(P._morphological_skull_strip(head, 4.0), ref._morphological_skull_strip(head, 4.0))


@pytest.mark.parametrize("shape", [(10, 10, 10), (50, 61, 47), (48, 56, 48), (91, 20, 33)])
def test_crop_pad_and_uncrop_match_the_notebook(shape):
    a = np.random.default_rng(7).random(shape).astype(np.float32)
    assert np.array_equal(crop_or_pad_to_shape(a, SHAPE), ref.crop_or_pad_to_shape(a, SHAPE))
    c = crop_or_pad_to_shape(a, SHAPE)
    assert np.array_equal(uncrop_or_unpad(c, shape), ref.uncrop_or_unpad(c, shape))


def test_default_target_shape_is_read_from_config_at_call_time(monkeypatch):
    monkeypatch.setattr(C, "TARGET_SHAPE", (12, 12, 12))
    assert crop_or_pad_to_shape(np.ones((20, 20, 20), np.float32)).shape == (12, 12, 12)


# ── template-grid decision ───────────────────────────────────────────────────
@pytest.fixture(scope="module")
def template():
    arr, brain = make_head(contrast="t1", lesions=False, seed=1)
    return ants_image(arr * brain), brain


def test_grid_match_needs_shape_and_physical_position(template):
    tpl, _ = template
    same = ants_image(np.zeros(SHAPE, np.float32), origin=tpl.origin)
    assert P.scan_on_template_grid(same, tpl) is True
    assert P._phys_bbox(same)[0].tolist() == ref._phys_bbox(same)[0].tolist()
    moved = ants_image(np.zeros(SHAPE, np.float32), origin=(40.0, 0.0, 0.0))   # same SHAPE, 40 mm elsewhere
    assert P.scan_on_template_grid(moved, tpl) is False
    coarser = ants_image(np.zeros((32, 37, 32), np.float32), spacing=(6, 6, 6))
    assert P.scan_on_template_grid(coarser, tpl) is False


# ── the real chain on phantoms ───────────────────────────────────────────────
def test_scan_on_template_grid_is_resampled_not_registered(template, tmp_path):
    tpl, _ = template
    arr, brain = make_head(seed=2)
    r = P.preprocess_flair_case(save_nifti(arr * brain, tmp_path / "s.nii.gz", origin=tpl.origin),
                                template=tpl, target_shape=SHAPE)
    a, bm = r.arrays["FLAIR"], r.brain_mask > 0
    assert r.info["registration_mode"] == "identity" and r.info["skull_strip_method"] == "prestripped"
    assert r.info["norm_method"] == "whitestripe" and r.info["strip_ok"] and not r.info["quality_warnings"]
    assert a.shape == SHAPE and a.dtype == np.float32 and r.spacing == tuple(tpl.spacing)
    assert np.all(a[~bm] == 0.0)                      # background is EXACTLY zero (brain-mask multiply after normalising)
    assert a[bm].std() > 0 and np.abs(a[bm]).max() < 50


def test_displaced_regridded_scan_is_registered_affinely_and_lands_on_the_template(template, tmp_path):
    tpl, tpl_brain = template
    sp, sh = (3.0, 3.0, 3.0), (66, 76, 66)
    arr, brain = make_head(shape=sh, spacing=sp, shift_mm=(20, -14, 10), seed=3)
    r = P.preprocess_flair_case(save_nifti(arr * brain, tmp_path / "s.nii.gz", spacing=sp), template=tpl, target_shape=SHAPE)
    assert r.info["registration_mode"] == "affine" and r.info["on_template_grid"] is False
    mb = r.brain_mask > 0
    dice = 2 * (mb & tpl_brain).sum() / (mb.sum() + tpl_brain.sum())
    assert dice > 0.93, dice                          # without registration this would be ~0.3
    assert np.all(r.arrays["FLAIR"][~mb] == 0.0)


def test_map_prediction_back_to_native_inverts_the_registration(template, tmp_path):
    tpl, _ = template
    sp, sh = (3.0, 3.0, 3.0), (66, 76, 66)
    arr, brain = make_head(shape=sh, spacing=sp, shift_mm=(20, -14, 10), seed=3)
    r = P.preprocess_flair_case(save_nifti(arr * brain, tmp_path / "s.nii.gz", spacing=sp), template=tpl, target_shape=SHAPE)
    back = P.map_prediction_to_native(r.brain_mask.astype(np.float32), r.ctx, tpl).numpy() > 0.5
    assert back.shape == sh
    dice = 2 * (back & brain).sum() / (back.sum() + brain.sum())
    assert dice > 0.93, dice                          # forgetting whichtoinvert gives ~0.3 here


def test_identity_path_maps_back_exactly(template, tmp_path):
    tpl, _ = template
    arr, brain = make_head(seed=2)
    r = P.preprocess_flair_case(save_nifti(arr * brain, tmp_path / "s.nii.gz", origin=tpl.origin), template=tpl, target_shape=SHAPE)
    back = P.map_prediction_to_native(r.brain_mask.astype(np.float32), r.ctx, tpl).numpy() > 0.5
    assert 2 * (back & brain).sum() / (back.sum() + brain.sum()) > 0.97


def test_skull_on_scan_without_the_network_uses_the_flagged_fallback(template, tmp_path, monkeypatch):
    tpl, _ = template
    monkeypatch.setattr(P, "_try_antspynet_extraction", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no weights")))
    sp, sh = (3.0, 3.0, 3.0), (66, 76, 66)
    arr, _ = make_head(shape=sh, spacing=sp, skull=True, seed=3)
    r = P.preprocess_flair_case(save_nifti(arr, tmp_path / "s.nii.gz", spacing=sp), template=tpl, target_shape=SHAPE)
    assert r.info["skull_strip_method"] == "morph_fallback"
    assert any("fallback" in w for w in r.info["quality_warnings"])      # the user is told, not silently degraded


def test_four_d_input_uses_first_volume_and_warns(template, tmp_path):
    import nibabel as nib
    tpl, _ = template
    arr, brain = make_head(seed=2)
    vol = (arr * brain)
    A = np.diag([-4.0, -4.0, 4.0, 1.0])
    p = tmp_path / "four.nii.gz"
    nib.save(nib.Nifti1Image(np.stack([vol, vol * 0.5], axis=3), A), str(p))
    r = P.preprocess_flair_case(str(p), template=tpl, target_shape=SHAPE)
    assert any("2 volumes" in w for w in r.info["quality_warnings"]) and r.arrays["FLAIR"].shape == SHAPE

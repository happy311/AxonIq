"""
Model inference, checkpoint conversion/loading and the whole pipeline — with tiny random-weight models and a synthetic
phantom, so no trained weights, downloads or GPU are needed. Skipped where torch / smp / antspyx are missing.
"""
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("ants")

from mri_phantom import make_head, ants_image, save_nifti, SHAPE, SPACING          # noqa: E402
from api.mri_engine import config as C, checkpoints as CK                            # noqa: E402
from api.mri_engine.model import build_model, predict_volume_probs_multimod, MODEL_ARCH_NAME  # noqa: E402
from api.mri_engine.slicing import stack_slices                                      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("convert_checkpoints", ROOT / "scripts" / "convert_checkpoints.py")
conv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(conv)


def _random_model(seed):
    torch.manual_seed(seed)
    m = build_model(C.IN_CHANNELS, pretrained=False).eval()
    for mod in m.modules():                                   # non-trivial BN statistics
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.1); mod.running_var.uniform_(0.5, 1.5)
    return m


@pytest.fixture(scope="module")
def _big():
    """The only big files in this module (~0.6 GB): bare state_dicts like the notebook leaves, and their converted form.
    Built ONCE and deleted when the module finishes (a checkpoint is ~100 MB; don't multiply them across tests)."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="axoniq_ckpt_") as root:
        root = Path(root)
        src, out = root / "kaggle_output", root / "converted"
        src.mkdir()
        models = {}
        for i, o in enumerate(C.ORIENTATIONS):
            models[o] = _random_model(i)
            torch.save(models[o].state_dict(), src / f"dice_bce__{o}__f0.best.pt")
            json.dump(dict(config_name="dice_bce", orientation=o, fold=0, best_val_volume_dice=0.64 + i / 100,
                           best_epoch=16, epochs_run=31, arch=MODEL_ARCH_NAME), open(src / f"dice_bce__{o}__f0.done.json", "w"))
        conv.convert(src, out, "dice_bce", 0)
        yield dict(src=src, out=out, models=models)


def _link_tree(src: Path, dst: Path, pattern="*"):
    """Hard-link (or copy, if the filesystem refuses) files into dst: zero extra disk for the big checkpoint files."""
    import os
    import shutil
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob(pattern):
        if not f.is_file():
            continue
        if f.stat().st_size < 1_000_000:                      # small files (SHA256SUMS, json) are COPIED: tests rewrite
            shutil.copy(f, dst / f.name)                       # them in place, which must never touch the shared original
            continue
        try:
            os.link(f, dst / f.name)                           # big, read-only checkpoints: linked
        except OSError:
            shutil.copy(f, dst / f.name)


@pytest.fixture
def notebook_output(_big, tmp_path):
    """(src_dir, models): a private directory of hard links to the notebook-style files."""
    import shutil
    d = tmp_path / "kaggle_output"
    _link_tree(_big["src"], d)
    yield d, _big["models"]
    shutil.rmtree(d, ignore_errors=True)                      # pytest keeps old tmp dirs; the links hold the only copies


@pytest.fixture
def ckpt_dir(tmp_path, monkeypatch):
    d = tmp_path / "checkpoints"
    monkeypatch.setattr(CK, "CHECKPOINT_DIR", str(d))
    import api.core.config as core
    monkeypatch.setattr(core, "MRI_CHECKPOINT_SHA256_FILE", str(d / "SHA256SUMS"))
    yield d
    import shutil
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def converted(_big, ckpt_dir):
    """ckpt_dir populated with the converted checkpoints + SHA256SUMS (hard links)."""
    _link_tree(_big["out"], ckpt_dir)
    return ckpt_dir


# ── inference ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_predict_covers_every_slice_and_equals_a_naive_per_slice_run(axis):
    m = _random_model(3)
    vol = np.random.default_rng(axis).random((13, 14, 15)).astype(np.float32)
    probs = predict_volume_probs_multimod(m, {"FLAIR": vol}, axis, batch_size=4)
    assert probs.shape == vol.shape and probs.dtype == np.float32
    assert 0.0 <= probs.min() and probs.max() <= 1.0
    ref = np.zeros_like(vol); view = np.moveaxis(ref, axis, 0)
    with torch.no_grad():
        for s in range(vol.shape[axis]):
            x = torch.from_numpy(stack_slices(vol, axis, s))[None]
            view[s] = torch.sigmoid(m(x))[0, 0].numpy()
    assert np.allclose(probs, ref, atol=1e-5)
    first, last = np.take(probs, 0, axis=axis), np.take(probs, vol.shape[axis] - 1, axis=axis)
    assert first.max() > 0 and last.max() > 0           # the old code left these edge slices at exactly 0


# ── converter ────────────────────────────────────────────────────────────────
def test_converter_produces_pinned_checkpoints_the_loader_accepts(_big, converted):
    names = sorted(p.name for p in _big["out"].glob("*.pt"))
    assert names == [f"axoniq_dice_bce_{o}_f0.pt" for o in sorted(C.ORIENTATIONS)]
    sums = (converted / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == 3
    for line in sums:
        digest, name = line.split()
        assert hashlib.sha256((converted / name).read_bytes()).hexdigest() == digest

    loaded = CK.load_ensemble()
    assert [(o, ax) for _, ax, o, _ in loaded] == [(o, C.AXIS_FOR_ORIENTATION[o]) for o in C.ORIENTATIONS]
    x = torch.randn(1, C.IN_CHANNELS, 64, 64)
    for model, _ax, o, fold in loaded:
        assert fold == 0
        with torch.no_grad():
            assert torch.allclose(model(x), _big["models"][o](x), atol=1e-6)     # the very same weights, per orientation


def test_converter_records_validation_metadata(_big):
    d = torch.load(_big["out"] / "axoniq_dice_bce_sagittal_f0.pt", weights_only=True)
    assert d["orientation"] == "sagittal" and d["modalities"] == ["FLAIR"] and d["in_channels"] == 7
    assert abs(d["validation_fold_dice"] - 0.66) < 1e-9 and d["best_epoch"] == 16 and d["arch"] == MODEL_ARCH_NAME


def _tiny_state_dict(in_channels=7):
    """Looks like the training wrapper's state_dict as far as the converter's first checks go, but is a few bytes."""
    return {"base_model.encoder.conv1.weight": torch.zeros(64, in_channels, 7, 7)}


def test_converter_refuses_wrong_channels_wrong_arch_and_missing_files(tmp_path):
    src, out = tmp_path / "s", tmp_path / "o"
    src.mkdir()
    for o in C.ORIENTATIONS:
        torch.save(_tiny_state_dict(5), src / f"dice_bce__{o}__f0.best.pt")             # 5 != 7 channels
    with pytest.raises(SystemExit, match="in_channels"):
        conv.convert(src, out, "dice_bce", 0)
    (src / "dice_bce__axial__f0.best.pt").unlink()
    with pytest.raises(SystemExit, match="not found"):
        conv.convert(src, out, "dice_bce", 0)


def test_converter_rejects_a_state_dict_that_is_not_the_apps_architecture(tmp_path):
    src = tmp_path / "s"; src.mkdir()
    torch.save(_tiny_state_dict(7), src / "dice_bce__axial__f0.best.pt")               # right first layer, rest missing
    with pytest.raises(SystemExit, match="does not match the app's architecture"):
        conv.convert(src, tmp_path / "o", "dice_bce", 0)


def test_converter_rejects_a_foreign_state_dict(tmp_path):
    src = tmp_path / "s"; src.mkdir()
    torch.save({"weight": torch.zeros(3)}, src / "dice_bce__axial__f0.best.pt")
    with pytest.raises(SystemExit, match="training wrapper"):
        conv.convert(src, tmp_path / "o", "dice_bce", 0)


def test_converter_never_silently_overwrites_other_checkpoints(notebook_output, tmp_path, ckpt_dir):
    src, _ = notebook_output
    ckpt_dir.mkdir(); (ckpt_dir / "old_fold0_axial.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="--replace"):
        conv.convert(src, ckpt_dir, "dice_bce", 0)                                    # refuses before reading any weights
    try:
        conv.convert(src, ckpt_dir, "dice_bce", 0, replace=True)      # the one test that really re-converts (~300 MB)
        assert not (ckpt_dir / "old_fold0_axial.pt").exists()
        assert list(ckpt_dir.glob("_replaced_*/old_fold0_axial.pt"))
        assert len(CK.load_ensemble()) == 3                  # moved-aside files do not count as extra checkpoints
    finally:
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)


# ── loader guard rails ───────────────────────────────────────────────────────
def _pin(dir_: Path, *names):
    (dir_ / "SHA256SUMS").write_text("\n".join(f"{hashlib.sha256((dir_ / n).read_bytes()).hexdigest()}  {n}" for n in names))


def test_loader_points_at_the_converter_when_given_a_bare_state_dict(ckpt_dir):
    ckpt_dir.mkdir()
    for o in C.ORIENTATIONS:
        torch.save(_tiny_state_dict(7), ckpt_dir / f"dice_bce__{o}__f0.best.pt")
    _pin(ckpt_dir, *[f"dice_bce__{o}__f0.best.pt" for o in C.ORIENTATIONS])
    with pytest.raises(CK.CheckpointError, match="convert_checkpoints"):
        CK.load_ensemble()


def test_loader_rejects_a_checkpoint_whose_hash_is_not_the_pinned_one(converted):
    sums = (converted / "SHA256SUMS").read_text().splitlines()
    digest, name = sums[0].split()
    sums[0] = f"{'0' * 64}  {name}"                          # as if the file had been modified after pinning
    (converted / "SHA256SUMS").write_text("\n".join(sums))   # (rewrites the pin file, not the 100 MB checkpoint)
    with pytest.raises(CK.CheckpointError, match="SHA-256 mismatch"):
        CK.load_ensemble()


def test_loader_refuses_an_unpinned_checkpoint(converted):
    (converted / "SHA256SUMS").write_text("")
    with pytest.raises(CK.CheckpointError, match="no pinned SHA-256"):
        CK.load_ensemble()


def test_loader_rejects_a_checkpoint_with_the_wrong_stack_depth(ckpt_dir):
    ckpt_dir.mkdir()
    torch.save(dict(model_state={}, orientation="axial", modalities=["FLAIR"], in_channels=5), ckpt_dir / "a.pt")
    _pin(ckpt_dir, "a.pt")
    with pytest.raises(CK.CheckpointError, match="in_channels"):
        CK.load_ensemble()


def test_loader_rejects_a_checkpoint_for_other_modalities(ckpt_dir):
    ckpt_dir.mkdir()
    torch.save(dict(model_state={}, orientation="axial", modalities=["FLAIR", "T1"], in_channels=14), ckpt_dir / "a.pt")
    _pin(ckpt_dir, "a.pt")
    with pytest.raises(CK.CheckpointError, match="modalities"):
        CK.load_ensemble()


# ── whole pipeline: upload -> preprocess -> 3-model ensemble -> report ───────
@pytest.fixture
def engine(converted, monkeypatch, tmp_path):
    for name, attrs in {"templateflow": {}, "templateflow.api": {"get": None}, "nilearn": {}, "nilearn.datasets": {}}.items():
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                mod = types.ModuleType(name); mod.__dict__.update(attrs); monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["nilearn"].datasets = sys.modules["nilearn.datasets"]
    sys.modules["templateflow"].api = sys.modules["templateflow.api"]
    from api.mri_engine import pipeline, preprocessing, config

    tpl_arr, tpl_brain = make_head(contrast="t1", lesions=False, seed=1)
    template = ants_image(tpl_arr * tpl_brain)
    monkeypatch.setattr(preprocessing, "load_icbm152_template", lambda *a, **k: template)
    monkeypatch.setattr(config, "TARGET_SHAPE", SHAPE)
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(pipeline, "build_zone_atlas", lambda t: (np.zeros(SHAPE, np.uint8), SPACING))
    monkeypatch.setattr(pipeline, "_loaded_models", CK.load_ensemble())
    monkeypatch.setattr(pipeline, "_ready", True)
    return pipeline, template


def test_pipeline_end_to_end_on_a_phantom(engine, tmp_path):
    pipeline, template = engine
    arr, brain = make_head(seed=2)
    scan = save_nifti(arr * brain, tmp_path / "flair.nii.gz", origin=template.origin)
    rep = pipeline.run_pipeline(scan, "case_test")

    assert rep["model"]["cell_name"] == "stage1_flair__affine_n4on" and rep["model"]["n_models_in_ensemble"] == 3
    pre = rep["preprocessing"]
    assert pre["registration_mode"] == "identity" and pre["norm_method"] == "whitestripe" and pre["template"] == "MNI152NLin6Asym"
    txt = rep["report_text"]
    assert "IDENTITY" in txt and "MODEL LIMITATION" in txt and "UNDERESTIMATES" in txt
    assert "QUALITY WARNINGS" not in txt                                  # a clean scan produces no warnings
    assert rep["validation"]["external_small_lesion_sensitivity"] == 0.068
    assert set(rep["overall"]) == {"total_lesions", "total_voxels", "total_volume_mm3"}
    import nibabel as nib
    mask = nib.load(rep["_output_files"]["mask"]).get_fdata()
    assert mask.shape == SHAPE and set(np.unique(mask)) <= {0, 1}


def test_pipeline_report_lists_quality_warnings_for_a_degraded_strip(engine, tmp_path, monkeypatch):
    pipeline, template = engine
    from api.mri_engine import preprocessing
    monkeypatch.setattr(preprocessing, "_try_antspynet_extraction", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    sp, sh = (3.0, 3.0, 3.0), (66, 76, 66)
    arr, _ = make_head(shape=sh, spacing=sp, skull=True, seed=3)
    rep = pipeline.run_pipeline(save_nifti(arr, tmp_path / "skull.nii.gz", spacing=sp), "case_skull")
    assert "AFFINE" in rep["report_text"] and "QUALITY WARNINGS" in rep["report_text"]
    assert "fallback" in rep["report_text"]

#!/usr/bin/env python3
"""
Convert the training notebook's checkpoints into what the app loads.

The notebook ("train-last") saves, per run, a BARE ``model.state_dict()``:

    dice_bce__axial__f0.best.pt   dice_bce__coronal__f0.best.pt   dice_bce__sagittal__f0.best.pt
    (+ dice_bce__<orientation>__f0.done.json with the validation Dice — optional but used if present)

The app's loader (api/mri_engine/checkpoints.py) wants a dict that also says which orientation / modality the
weights are for, and it refuses any file whose SHA-256 is not pinned. This script does both:

    python scripts/convert_checkpoints.py --src /path/to/folder/with/the/3/.best.pt/files
    python scripts/convert_checkpoints.py --src ./kaggle_output --out checkpoints --config dice_bce --fold 0

For every orientation it
  1. loads the state_dict with ``weights_only=True`` and checks it really is the app's architecture
     (strict load into build_model(), correct in_channels, finite output on a dummy input),
  2. writes ``<out>/axoniq_<config>_<orientation>_f<fold>.pt``  (dict: model_state, orientation, modalities, in_channels,
     fold, validation_fold_dice, best_epoch, config_name, arch, stack_half),
  3. writes ``<out>/SHA256SUMS`` so the app accepts exactly these files.

Existing *.pt files in <out> are never silently overwritten: pass --replace to move them aside (into
<out>/_replaced_<timestamp>/, which the loader ignores).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("JWT_SECRET", "convert-script-only-" + "q9X8w7" * 8)     # api.core imports require one; unused here
sys.path.insert(0, str(ROOT))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_one(src: Path, name: str) -> Path:
    hits = sorted(src.rglob(name))
    if not hits:
        raise SystemExit(f"ERROR: {name} not found under {src}")
    if len(hits) > 1:
        raise SystemExit(f"ERROR: {name} found {len(hits)} times under {src}: {[str(h) for h in hits]} — keep one.")
    return hits[0]


def convert(src: Path, out: Path, config: str, fold: int, replace: bool = False) -> list[Path]:
    import torch
    from api.mri_engine.config import (ORIENTATIONS, CELL_MODALITIES, STACK_HALF, IN_CHANNELS)
    from api.mri_engine.model import build_model, MODEL_ARCH_NAME

    out.mkdir(parents=True, exist_ok=True)
    ours = {f"axoniq_{config}_{o}_f{fold}.pt" for o in ORIENTATIONS}
    existing = [p for p in out.glob("*.pt") if p.name not in ours]
    if existing:
        if not replace:
            raise SystemExit("ERROR: other checkpoints are already in " + str(out) + ": "
                             + ", ".join(p.name for p in existing)
                             + "\n       The app needs exactly 3 (one per orientation). Re-run with --replace to move "
                               "them aside, or choose another --out.")
        aside = out / f"_replaced_{time.strftime('%Y%m%d-%H%M%S')}"
        aside.mkdir()
        for p in existing:
            shutil.move(str(p), aside / p.name)
        print(f"moved {len(existing)} old checkpoint(s) to {aside}")

    written: list[Path] = []
    for o in ORIENTATIONS:
        key = f"{config}__{o}__f{fold}"
        best = find_one(src, f"{key}.best.pt")
        sd = torch.load(best, map_location="cpu", weights_only=True)
        if not isinstance(sd, dict) or not sd:
            raise SystemExit(f"ERROR: {best.name} is not a state_dict")
        if "model_state" in sd:
            raise SystemExit(f"ERROR: {best.name} is already in the app format — copy it instead of converting.")
        if not all(str(k).startswith("base_model.") for k in sd):
            bad = [k for k in sd if not str(k).startswith("base_model.")][:3]
            raise SystemExit(f"ERROR: {best.name} does not look like the training wrapper's state_dict "
                             f"(unexpected keys {bad}). Was it saved from a DataParallel / different model?")
        w = sd.get("base_model.encoder.conv1.weight")
        in_ch = int(w.shape[1]) if w is not None else None
        if in_ch != IN_CHANNELS:
            raise SystemExit(f"ERROR: {best.name} has in_channels={in_ch}, the app feeds {IN_CHANNELS} "
                             f"(2*{STACK_HALF}+1 slices x {len(CELL_MODALITIES)} modality).")

        model = build_model(in_ch, pretrained=False)
        try:
            model.load_state_dict(sd, strict=True)
        except RuntimeError as e:
            raise SystemExit(f"ERROR: {best.name} does not match the app's architecture:\n{str(e)[:600]}")
        model.eval()
        with torch.no_grad():
            y = model(torch.zeros(1, in_ch, 64, 64))
        if not torch.isfinite(y).all():
            raise SystemExit(f"ERROR: {best.name} produced non-finite output on a dummy input")

        meta = {}
        done = best.with_name(f"{key}.done.json")
        if done.is_file():
            meta = json.load(open(done))
            if meta.get("orientation") not in (None, o) or meta.get("fold") not in (None, fold):
                raise SystemExit(f"ERROR: {done.name} says orientation={meta.get('orientation')} fold={meta.get('fold')}")
            if meta.get("arch") not in (None, MODEL_ARCH_NAME):
                raise SystemExit(f"ERROR: {done.name} says arch={meta.get('arch')!r}, the app builds {MODEL_ARCH_NAME!r}")
        dice = meta.get("best_val_volume_dice")
        ckpt = {
            "model_state": {k: v.detach().cpu().contiguous() for k, v in sd.items()},
            "orientation": o,
            "modalities": list(CELL_MODALITIES),
            "in_channels": in_ch,
            "fold": int(fold),
            "validation_fold_dice": float(dice) if dice is not None else None,
            "best_epoch": int(meta["best_epoch"]) if meta.get("best_epoch") is not None else None,
            "config_name": config,
            "arch": MODEL_ARCH_NAME,
            "stack_half": STACK_HALF,
        }
        dst = out / f"axoniq_{config}_{o}_f{fold}.pt"            # must equal the names in `ours` above
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(ckpt, tmp)
        os.replace(tmp, dst)
        # prove the file round-trips under the loader's restricted unpickler
        back = torch.load(dst, map_location="cpu", weights_only=True)
        assert back["orientation"] == o and back["in_channels"] == in_ch
        written.append(dst)
        d = f"{dice:.4f}" if isinstance(dice, float) else "n/a"
        print(f"  ok  {best.name:36s} -> {dst.name}  (val volume-Dice {d})")

    sums = out / "SHA256SUMS"
    with open(sums, "w", encoding="utf-8") as f:
        for p in written:
            f.write(f"{sha256_of(p)}  {p.name}\n")
    print(f"wrote {sums}")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder containing <config>__<orientation>__f<fold>.best.pt")
    ap.add_argument("--out", default=ROOT / "checkpoints", type=Path, help="default: ./checkpoints")
    ap.add_argument("--config", default="dice_bce", help="training config name in the filenames (default: dice_bce)")
    ap.add_argument("--fold", default=0, type=int)
    ap.add_argument("--replace", action="store_true", help="move other *.pt in --out aside instead of refusing")
    a = ap.parse_args()
    if not a.src.is_dir():
        raise SystemExit(f"ERROR: --src {a.src} is not a folder")
    paths = convert(a.src, a.out, a.config, a.fold, a.replace)
    print(f"\nDone: {len(paths)} checkpoints in {a.out}. Start the app (or `docker compose up`) and check GET /health "
          f"-> mri_engine.ready == true.")


if __name__ == "__main__":
    main()

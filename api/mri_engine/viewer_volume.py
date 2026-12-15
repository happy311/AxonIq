"""
Stored NIfTI scan → compact 8-bit volume for the doctor's three-plane viewer.

The browser needs nothing but a flat byte array plus its dimensions, so the viewer works under the
strict CSP (no third-party scripts) and never has to parse NIfTI/DICOM itself.

Layout (documented because the JS depends on it)
  - The volume is reoriented to the closest RAS+ canonical frame: array axis 0 = x (towards patient's
    Right), axis 1 = y (Anterior), axis 2 = z (Superior).
  - Bytes are written so that  index = (k * ny + j) * nx + i   (i = x fastest, then y, then z).
  - Intensities are windowed to 0..255 using the 1st..99.5th percentile of non-zero voxels.
  - If the volume is huge it is strided down so the byte count stays below MAX_VOXELS.
"""
from __future__ import annotations

import gzip
import os
import tempfile
import threading

import nibabel as nib
import numpy as np

MAX_VOXELS = 48_000_000                      # ≈ 48 MB raw before gzip
_gate = threading.Semaphore(2)               # decoding a big volume is memory hungry


def _window_to_uint8(data: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nz = v[v != 0]
    sample = nz if nz.size >= 100 else v.ravel()
    if sample.size > 2_000_000:                                   # percentile on a subsample is plenty
        sample = sample[:: max(1, sample.size // 2_000_000)]
    lo, hi = np.percentile(sample, [1.0, 99.5]) if sample.size else (0.0, 1.0)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(v.min()), float(v.max())
        if hi <= lo:
            return np.zeros(v.shape, np.uint8)
    return np.clip((v - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def nifti_to_viewer_volume(nifti_path: str) -> tuple[bytes, tuple[int, int, int], tuple[float, float, float]]:
    """Return (raw bytes, (nx, ny, nz), (dx, dy, dz) in mm)."""
    with _gate:
        img = nib.as_closest_canonical(nib.load(nifti_path))
        data = np.asanyarray(img.dataobj)
        while data.ndim > 3:                                      # 4-D → first volume
            data = data[..., 0]
        if data.ndim != 3:
            raise ValueError("Scan is not a 3-D volume")
        zooms = [float(np.linalg.norm(img.affine[:3, k])) or 1.0 for k in range(3)]

        step = 1
        while (data.shape[0] // step) * (data.shape[1] // step) * (data.shape[2] // step) > MAX_VOXELS:
            step += 1
        if step > 1:
            data = data[::step, ::step, ::step]
            zooms = [z * step for z in zooms]

        u8 = _window_to_uint8(data)                               # shape (nx, ny, nz)
        nx, ny, nz = u8.shape
        flat = np.ascontiguousarray(u8.transpose(2, 1, 0))        # (nz, ny, nx) C-order → i fastest
        return flat.tobytes(), (nx, ny, nz), (zooms[0], zooms[1], zooms[2])


def make_viewer_payload_from_stored(stored_path: str, suffix: str, tmp_dir: str) -> tuple[bytes, tuple, tuple]:
    """Decrypt the stored scan to a private temp file, build the gzip'd volume, always delete the temp.
    Returns (gzip bytes, dims, spacing)."""
    from api.core.crypto import decrypt_file
    os.makedirs(tmp_dir, exist_ok=True)
    fd, plain = tempfile.mkstemp(suffix=suffix or ".nii.gz", dir=tmp_dir)
    os.close(fd)
    try:
        decrypt_file(stored_path, plain)
        raw, dims, spacing = nifti_to_viewer_volume(plain)
    finally:
        try:
            os.unlink(plain)
        except OSError:
            pass
    return gzip.compress(raw, compresslevel=4), dims, spacing

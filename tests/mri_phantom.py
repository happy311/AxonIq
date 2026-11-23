"""Synthetic head/brain phantoms for MRI pipeline tests (no real patient data, no downloads)."""
from __future__ import annotations
import numpy as np
from scipy import ndimage

SPACING = (4.0, 4.0, 4.0)
SHAPE = (48, 56, 48)                    # ~1.0 L "brain" at 4 mm voxels


def _d2(shape, spacing, center_mm, radii_mm):
    g = np.indices(shape).astype(np.float64)
    out = 0.0
    for a in range(3):
        out = out + ((g[a] * spacing[a] - center_mm[a]) / radii_mm[a]) ** 2
    return out


def make_head(shape=SHAPE, spacing=SPACING, shift_mm=(0, 0, 0), skull=False, lesions=True, contrast="flair",
              seed=0, noise=12.0):
    """Ellipsoid 'brain' (WM + brighter cortex shell + dark ventricles [+ bright lesions] [+ skull and scalp])."""
    rng = np.random.default_rng(seed)
    ctr = [(shape[a] - 1) / 2 * spacing[a] + shift_mm[a] for a in range(3)]
    rad = (58.0, 72.0, 58.0)                                     # mm
    d_brain = _d2(shape, spacing, ctr, rad)
    brain = d_brain < 1
    vent = _d2(shape, spacing, ctr, (11, 24, 11)) < 1
    cortex = brain & (d_brain > 0.72)
    wm, gm, csf = (500.0, 640.0, 40.0) if contrast == "flair" else (700.0, 450.0, 120.0)
    img = np.zeros(shape, np.float32)
    img[brain] = wm
    img[cortex] = gm
    img[vent & brain] = csf
    if lesions and contrast == "flair":
        for off in [(-20, 0, 6), (18, 8, -10), (0, -18, 14), (24, -6, 4)]:
            m = _d2(shape, spacing, [ctr[a] + off[a] for a in range(3)], (5.5, 5.5, 5.5)) < 1
            img[m & brain & ~vent] = 1100.0
    if skull:
        shell = (_d2(shape, spacing, ctr, (66, 80, 66)) < 1) & ~brain
        scalp = (_d2(shape, spacing, ctr, (76, 90, 76)) < 1) & ~(_d2(shape, spacing, ctr, (66, 80, 66)) < 1)
        img[shell] = 120.0
        img[scalp] = 380.0
    img = ndimage.gaussian_filter(img, 0.6)
    img = img + rng.normal(0, noise, shape).astype(np.float32) * (img > 5)
    return np.clip(img, 0, None).astype(np.float32), brain


def ants_image(arr, spacing=SPACING, origin=(0.0, 0.0, 0.0)):
    import ants
    return ants.from_numpy(arr.astype(np.float32), origin=tuple(origin), spacing=tuple(spacing))


def save_nifti(arr, path, spacing=SPACING, origin=(0.0, 0.0, 0.0)):
    """Write with an LPS-style ANTs-consistent affine (diag(-sx,-sy,sz) + RAS origin)."""
    import nibabel as nib
    A = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0])
    A[:3, 3] = [-origin[0], -origin[1], origin[2]]
    nib.save(nib.Nifti1Image(arr, A), str(path))
    return str(path)

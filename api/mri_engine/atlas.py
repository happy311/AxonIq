from __future__ import annotations
import os
import shutil

import numpy as np
import nibabel as nib
import ants
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
import templateflow.api as tflow
from nilearn import datasets as nl_datasets

from api.mri_engine.config import (
    TEMPLATE_CACHE, TEMPLATE_TF_NAME, TEMPLATE_RES_MM, TARGET_SHAPE,
    ATLAS_DATASET_DIR, GM_PROB_THRESH, WM_PROB_THRESH, CSF_PROB_THRESH,
    PERIVENTRICULAR_DIST_MM, JUXTACORTICAL_DIST_MM, INFRATENTORIAL_Z_FRACTION,
    ZONE_NAMES,
)
from api.mri_engine.utils import crop_or_pad_to_shape

_zone_atlas_cache = {}

def _tissue_probseg_path(tf_name, res_mm, label):
    return os.path.join(
        TEMPLATE_CACHE,
        f"{tf_name}_res{res_mm:02d}_label-{label}_probseg.nii.gz"
    )
def _get_tissue_probseg(tf_name, res_mm, label):
    dst = _tissue_probseg_path(tf_name, res_mm, label)

    if not os.path.exists(dst):
        try:
            p = tflow.get(
                tf_name,
                resolution=res_mm,
                label=label,
                suffix="probseg",
                extension="nii.gz"
            )

            items = p if isinstance(p, list) else ([p] if p else [])

            if not items:
                raise FileNotFoundError(
                    f"TemplateFlow returned no {label} probability map"
                )

            src = str(items[0])

            if not os.path.isfile(src):
                raise FileNotFoundError(f"TemplateFlow file missing: {src}")

            os.makedirs(TEMPLATE_CACHE, exist_ok=True)
            shutil.copy2(src, dst)

        except Exception as e:
            raise RuntimeError(
                f"Could not fetch TemplateFlow tissue probseg "
                f"label={label} for {tf_name} res={res_mm}: {e}"
            ) from e

    return nib.load(dst).get_fdata(dtype=np.float32)


def generate_tissue_probsegs_from_template(template):
    """
    Generate approximate CSF, GM and WM posterior maps from the
    existing skull-stripped T1 template using ANTs Atropos.

    This is a fallback when TemplateFlow does not provide probseg files.
    It does NOT generate population-average tissue probability maps.
    """
    os.makedirs(TEMPLATE_CACHE, exist_ok=True)

    labels = ("CSF", "GM", "WM")
    paths = {
        label: _tissue_probseg_path(
            TEMPLATE_TF_NAME, TEMPLATE_RES_MM, label
        )
        for label in labels
    }

    missing = [label for label in labels if not os.path.isfile(paths[label])]

    if not missing:
        print("[atlas] All tissue probability maps already exist")
        return

    print(
        "[atlas] Generating approximate tissue maps using ANTs Atropos:",
        missing
    )

    arr = template.numpy().astype(np.float32)

    if not np.isfinite(arr).all():
        raise RuntimeError("Template contains NaN or infinite values")

    # The template is skull-stripped, so its nonzero voxels define
    # the segmentation mask.
    # Ignore tiny nonzero interpolation tails outside the brain.
    positive = arr[arr > 0]

    if positive.size == 0:
        raise RuntimeError("Cannot generate tissue maps: empty template")

    threshold = 1e-3 * np.percentile(positive, 99)
    mask = arr > threshold
    # Retain only the largest connected component.
    components, count = ndimage.label(mask)

    if count == 0:
        raise RuntimeError("Cannot generate tissue maps: empty template mask")

    sizes = ndimage.sum(mask, components, range(1, count + 1))
    mask = components == (int(np.argmax(sizes)) + 1)

    if int(mask.sum()) < 10000:
        raise RuntimeError(
            f"Template mask unexpectedly small: {int(mask.sum())} voxels"
        )

    mask_img = ants.from_numpy(
        mask.astype(np.uint32),
        origin=template.origin,
        spacing=template.spacing,
        direction=template.direction
    )

    # Three intensity classes: low, middle, high.
    result = ants.atropos(
        a=template,
        x=mask_img,
        i="Kmeans[3]",
        m="[0.1,1x1x1]",
        c="[5,0]"
    )

    probabilities = result["probabilityimages"]

    if len(probabilities) != 3:
        raise RuntimeError(
            f"Atropos returned {len(probabilities)} classes, expected 3"
        )

    # Verify geometry and determine the class order using
    # posterior-weighted mean T1 intensity.
    class_means = []
    probability_arrays = []

    for index, prob_img in enumerate(probabilities):
        if prob_img.shape != template.shape:
            raise RuntimeError(
                f"Atropos probability {index} has wrong shape: "
                f"{prob_img.shape} vs {template.shape}"
            )

        if not np.allclose(prob_img.spacing, template.spacing):
            raise RuntimeError("Atropos probability spacing mismatch")

        if not np.allclose(prob_img.origin, template.origin):
            raise RuntimeError("Atropos probability origin mismatch")

        if not np.allclose(prob_img.direction, template.direction):
            raise RuntimeError("Atropos probability direction mismatch")

        prob = prob_img.numpy().astype(np.float32)
        probability_arrays.append(prob)
        if not np.isfinite(prob).all():
            raise RuntimeError("Atropos produced non-finite probabilities")

        if prob.min() < -1e-4 or prob.max() > 1.0001:
            raise RuntimeError(
                f"Invalid posterior range: {prob.min()} to {prob.max()}"
            )

        weights = prob[mask]
        intensities = arr[mask]

        if float(weights.sum()) <= 0:
            raise RuntimeError(
                f"Atropos class {index} has zero posterior mass"
            )

        mean_intensity = float(
            np.sum(weights * intensities) / np.sum(weights)
        )

        class_means.append((mean_intensity, index))

# Verify that the three posterior probabilities sum to 1
# inside the brain segmentation mask.
    prob_sum = np.sum(
        np.stack(probability_arrays, axis=0),
        axis=0
    )

    if not np.allclose(
        prob_sum[mask],
        1.0,
        atol=1e-3,
        rtol=0.0
    ):
        max_deviation = float(
            np.max(np.abs(prob_sum[mask] - 1.0))
        )
        raise RuntimeError(
            "Atropos posterior probabilities do not sum to 1 "
            f"inside the mask. Maximum deviation: {max_deviation:.6f}"
        )
    class_means.sort()

    if not (
        class_means[0][0] < class_means[1][0] < class_means[2][0]
    ):
        raise RuntimeError(
            f"Cannot establish tissue intensity ordering: {class_means}"
        )

    # For a conventional T1w image:
    # lowest intensity = CSF, middle = GM, highest = WM.
    ordered_labels = ("CSF", "GM", "WM")

    print("[atlas] Atropos tissue intensity means:")
    for label, (mean, index) in zip(ordered_labels, class_means):
        print(f"  {label}: mean={mean:.5f}, class={index}")

        if os.path.exists(paths[label]):
            continue

        ants.image_write(
            probabilities[index],
            paths[label]
        )

    # Verify all three saved maps.
    for label in labels:
        if not os.path.isfile(paths[label]):
            raise RuntimeError(f"Missing generated tissue map: {label}")

        saved = ants.image_read(paths[label])

        if saved.shape != template.shape:
            raise RuntimeError(
                f"Saved {label} map shape mismatch: {saved.shape}"
            )

        values = saved.numpy()

        if not np.isfinite(values).all() or float(values.max()) <= 0:
            raise RuntimeError(f"Invalid generated {label} map")

        print(
            f"[atlas] {label}: shape={saved.shape}, "
            f"range=({values.min():.4f}, {values.max():.4f})"
        )

    print("[atlas] Tissue probability maps generated successfully")

def _resample_labels_to_template(label_nifti_path, template, label_indices):
    atlas_img = ants.image_read(label_nifti_path)
    resampled = ants.resample_image_to_target(atlas_img, template, interp_type="genericLabel")
    arr = resampled.numpy()
    mask = np.isin(np.round(arr).astype(np.int32), label_indices)
    return mask


def _atlas_data_dir():
    expected_fsl_dir = os.path.join(ATLAS_DATASET_DIR, "fsl")
    if os.path.isdir(ATLAS_DATASET_DIR) and os.path.isdir(expected_fsl_dir):
        print(f"[atlas] Using pre-downloaded atlases from {ATLAS_DATASET_DIR}")
        return ATLAS_DATASET_DIR
    print(f"[atlas] Pre-downloaded atlas dataset not found at {ATLAS_DATASET_DIR} -- "
          f"will attempt a live nilearn download instead.")
    return None


def build_zone_atlas_harvard_aal(template):
    shape = template.shape
    spacing = template.spacing
    data_dir = _atlas_data_dir()

    wm = _get_tissue_probseg(TEMPLATE_TF_NAME, TEMPLATE_RES_MM, "WM")
    if wm.shape != shape:
        src_img = ants.from_numpy(wm.astype(np.float32))
        wm = ants.resample_image_to_target(src_img, template, interp_type="linear").numpy()
    wm_mask = wm > WM_PROB_THRESH

    ho_sub = nl_datasets.fetch_atlas_harvard_oxford(
        "sub-maxprob-thr25-1mm", symmetric_split=False, data_dir=data_dir
    )
    ho_sub_labels = list(ho_sub.labels)
    ho_sub_path = ho_sub.maps if isinstance(ho_sub.maps, str) else ho_sub.filename

    def _indices_matching(names, keyword):
        return [i for i, n in enumerate(names) if keyword.lower() in n.lower()]

    ventricle_idx = _indices_matching(ho_sub_labels, "Lateral Ventricle")
    brainstem_idx = _indices_matching(ho_sub_labels, "Brain-Stem")
    assert ventricle_idx, "Harvard-Oxford subcortical atlas: no 'Lateral Ventricle' label found"
    assert brainstem_idx, "Harvard-Oxford subcortical atlas: no 'Brain-Stem' label found"

    ventricle_mask = _resample_labels_to_template(ho_sub_path, template, ventricle_idx)
    brainstem_mask = _resample_labels_to_template(ho_sub_path, template, brainstem_idx)

    ho_cort = nl_datasets.fetch_atlas_harvard_oxford(
        "cort-maxprob-thr25-1mm", symmetric_split=False, data_dir=data_dir
    )
    ho_cort_labels = list(ho_cort.labels)
    ho_cort_path = ho_cort.maps if isinstance(ho_cort.maps, str) else ho_cort.filename
    cortex_idx = [i for i in range(1, len(ho_cort_labels))]
    cortex_mask = _resample_labels_to_template(ho_cort_path, template, cortex_idx)

    aal = nl_datasets.fetch_atlas_aal(data_dir=data_dir)
    aal_labels = list(aal.labels)
    aal_indices_raw = [int(i) for i in aal.indices]
    aal_path = aal.maps
    cerebellum_names = [n for n in aal_labels if ("cerebel" in n.lower() or "vermis" in n.lower())]
    cerebellum_values = [aal_indices_raw[aal_labels.index(n)] for n in cerebellum_names]
    assert cerebellum_values, "AAL atlas: no cerebellum/vermis labels found"
    cerebellum_mask = _resample_labels_to_template(aal_path, template, cerebellum_values)

    infratentorial_mask = brainstem_mask | cerebellum_mask

    dist_from_ventricle = distance_transform_edt(~ventricle_mask, sampling=spacing)
    dist_from_cortex = distance_transform_edt(~cortex_mask, sampling=spacing)

    zone = np.zeros(shape, dtype=np.uint8)
    remaining = wm_mask.copy()

    periventricular = remaining & (dist_from_ventricle <= PERIVENTRICULAR_DIST_MM)
    zone[periventricular] = 1
    remaining &= ~periventricular

    juxtacortical = remaining & (dist_from_cortex <= JUXTACORTICAL_DIST_MM)
    zone[juxtacortical] = 2
    remaining &= ~juxtacortical

    infratentorial = remaining & infratentorial_mask
    zone[infratentorial] = 3
    remaining &= ~infratentorial

    zone[remaining] = 4

    zone = crop_or_pad_to_shape(zone, target_shape=TARGET_SHAPE)
    return zone, spacing


def build_zone_atlas_heuristic(template):
    shape = template.shape
    spacing = template.spacing

    gm = _get_tissue_probseg(TEMPLATE_TF_NAME, TEMPLATE_RES_MM, "GM")
    wm = _get_tissue_probseg(TEMPLATE_TF_NAME, TEMPLATE_RES_MM, "WM")
    csf = _get_tissue_probseg(TEMPLATE_TF_NAME, TEMPLATE_RES_MM, "CSF")

    if gm.shape != shape:
        def _resample_to_template(arr):
            src_img = ants.from_numpy(arr.astype(np.float32))
            return ants.resample_image_to_target(src_img, template, interp_type="linear").numpy()
        gm, wm, csf = _resample_to_template(gm), _resample_to_template(wm), _resample_to_template(csf)

    gm_mask = gm > GM_PROB_THRESH
    wm_mask = wm > WM_PROB_THRESH
    csf_mask = csf > CSF_PROB_THRESH

    brain_mask = (gm + wm + csf) > 0.1
    border_touch = np.zeros_like(csf_mask)
    border_touch[0, :, :] = border_touch[-1, :, :] = True
    border_touch[:, 0, :] = border_touch[:, -1, :] = True
    border_touch[:, :, 0] = border_touch[:, :, -1] = True
    eroded_brain = ndimage.binary_erosion(brain_mask, iterations=3)
    ventricle_mask = csf_mask & eroded_brain & (~border_touch)

    dist_from_ventricle = distance_transform_edt(~ventricle_mask, sampling=spacing)
    dist_from_cortex = distance_transform_edt(~gm_mask, sampling=spacing)

    z_cutoff = max(int(round(INFRATENTORIAL_Z_FRACTION * shape[2])), 1)
    infratentorial_mask = np.zeros(shape, dtype=bool)
    infratentorial_mask[:, :, :z_cutoff] = True

    zone = np.zeros(shape, dtype=np.uint8)
    remaining = wm_mask.copy()

    periventricular = remaining & (dist_from_ventricle <= PERIVENTRICULAR_DIST_MM)
    zone[periventricular] = 1
    remaining &= ~periventricular

    juxtacortical = remaining & (dist_from_cortex <= JUXTACORTICAL_DIST_MM)
    zone[juxtacortical] = 2
    remaining &= ~juxtacortical

    infratentorial = remaining & infratentorial_mask
    zone[infratentorial] = 3
    remaining &= ~infratentorial

    zone[remaining] = 4

    zone = crop_or_pad_to_shape(zone, target_shape=TARGET_SHAPE)
    return zone, spacing


def build_zone_atlas(template):
    """One-time construction of an integer zone-label volume, cached process-wide."""
    key = id(template)
    if key in _zone_atlas_cache:
        return _zone_atlas_cache[key]

    try:
        zone, spacing = build_zone_atlas_harvard_aal(template)
        method = "Harvard-Oxford + AAL"
    except Exception as e:
        print(f"[atlas] WARNING: Harvard-Oxford/AAL atlas build failed ({e}); "
              f"falling back to the tissue-probability heuristic.")
        zone, spacing = build_zone_atlas_heuristic(template)
        method = "tissue-probability heuristic"

    _zone_atlas_cache[key] = (zone, spacing)
    print(f"  zone atlas built ({method}): {zone.shape} | voxel counts -> "
          + ", ".join(f"{ZONE_NAMES[k]}={int((zone==k).sum())}" for k in ZONE_NAMES))
    return zone, spacing

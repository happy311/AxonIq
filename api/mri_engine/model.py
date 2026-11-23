from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from api.mri_engine.config import CELL_MODALITIES, DEVICE
from api.mri_engine.slicing import stack_slices, slice_indices

MODEL_ARCH_NAME = "smp_unet_resnet34_scse_imagenet"


class PaddedUnetWrapper(nn.Module):
    def __init__(self, base_model, multiple=32):
        super().__init__()
        self.base_model = base_model
        self.multiple = multiple

    def forward(self, x):
        h, w = x.shape[-2], x.shape[-1]
        pad_h = (self.multiple - h % self.multiple) % self.multiple
        pad_w = (self.multiple - w % self.multiple) % self.multiple
        if pad_h or pad_w:
            x = F.pad(x, [0, pad_w, 0, pad_h])
        out = self.base_model(x)
        if pad_h or pad_w:
            out = out[..., :h, :w]
        return out


def build_model(in_channels, out_channels=1, encoder_name="resnet34", pretrained=False):
    base = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights="imagenet" if pretrained else None,
        decoder_attention_type="scse",
        in_channels=in_channels,
        classes=out_channels,
        activation=None,
    )
    return PaddedUnetWrapper(base, multiple=32)


@torch.no_grad()
def predict_volume_probs_multimod(model, mod_arrs: dict, axis, batch_size=16):
    """Probability volume for ONE orientation. Every slice is predicted (edge-clamped stacks), like the
    training notebook's ``predict_volume_probs``."""
    any_vol = next(iter(mod_arrs.values()))
    prob_vol = np.zeros(any_vol.shape, dtype=np.float32)
    idxs = list(slice_indices(any_vol.shape, axis))
    view = np.moveaxis(prob_vol, axis, 0)               # writable view: view[s] is the slice at index s
    for start in range(0, len(idxs), batch_size):
        batch_idx = idxs[start:start + batch_size]
        x = np.stack([
            np.concatenate([stack_slices(mod_arrs[m], axis, s) for m in CELL_MODALITIES], axis=0)
            for s in batch_idx
        ], axis=0)
        probs = torch.sigmoid(model(torch.from_numpy(x).to(DEVICE)).float()).cpu().numpy()[:, 0]
        view[batch_idx[0]:batch_idx[-1] + 1] = probs
    return prob_vol

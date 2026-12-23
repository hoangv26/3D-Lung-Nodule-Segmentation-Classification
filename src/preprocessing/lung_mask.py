"""Automated 3D lung parenchyma mask extraction for chest CT volumes."""

import numpy as np
from monai.config import KeysCollection
from monai.transforms import MapTransform
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    label as cc_label,
)


def extract_lung_mask(
    volume_hu: np.ndarray,
    hu_threshold: float = -320.0,
    dilation_iters: int = 5,
    closing_iters: int = 3,
    keep_top_k: int = 2,
    min_volume_fraction: float = 0.05,
) -> np.ndarray:
    """Extract a dilated 3D lung parenchyma mask from a chest CT volume in HU.

    Uses 2D axial border-air removal (X/Y borders only, NOT Z top/bottom slices!)
    because the trachea or lung apex/base frequently touches z=0 or z=-1 in chest CTs.
    If the resulting mask is suspiciously small (< min_volume_fraction), safely falls
    back to an all-ones mask so lung nodules are never discarded.
    """
    vol = np.asarray(volume_hu, dtype=np.float32)
    if vol.ndim != 3:
        return np.ones(vol.shape, dtype=np.uint8)

    h, w, d = vol.shape
    internal_air = np.zeros(vol.shape, dtype=bool)

    # Clear outside air per axial slice (touching X/Y image edges only)
    for z in range(d):
        sl = vol[:, :, z] < hu_threshold
        labeled_2d, num_2d = cc_label(sl)
        if num_2d == 0:
            continue

        border_ids = set()
        border_ids.update(np.unique(labeled_2d[0, :]).tolist())
        border_ids.update(np.unique(labeled_2d[-1, :]).tolist())
        border_ids.update(np.unique(labeled_2d[:, 0]).tolist())
        border_ids.update(np.unique(labeled_2d[:, -1]).tolist())
        border_ids.discard(0)

        keep_slice = (labeled_2d > 0) & (~np.isin(labeled_2d, list(border_ids)))
        if np.any(keep_slice):
            keep_slice = binary_fill_holes(keep_slice)
            internal_air[:, :, z] = keep_slice

    # Keep the largest 3D internal air components (left & right lungs)
    labeled_3d, num_3d = cc_label(internal_air)
    if num_3d == 0:
        return np.ones(vol.shape, dtype=np.uint8)

    counts = np.bincount(labeled_3d.ravel())
    counts[0] = 0
    sorted_ids = np.argsort(counts)[::-1]
    keep_ids = [int(i) for i in sorted_ids[:keep_top_k] if counts[i] > 0]
    if len(keep_ids) == 0:
        return np.ones(vol.shape, dtype=np.uint8)

    largest_size = counts[keep_ids[0]]
    refined_ids = [i for i in keep_ids if counts[i] >= 0.1 * largest_size]
    lung_mask = np.isin(labeled_3d, refined_ids)

    if closing_iters > 0:
        lung_mask = binary_closing(lung_mask, iterations=closing_iters)
    lung_mask = binary_fill_holes(lung_mask)
    if dilation_iters > 0:
        lung_mask = binary_dilation(lung_mask, iterations=dilation_iters)

    # Safety fallback: never wipe out the CT volume if segmentation of lungs looks invalid
    if lung_mask.mean() < min_volume_fraction:
        return np.ones(vol.shape, dtype=np.uint8)

    return lung_mask.astype(np.uint8)


class ExtractLungMaskd(MapTransform):
    """MONAI dictionary transform that computes a lung mask and suppresses non-lung HU voxels."""

    def __init__(
        self,
        keys: KeysCollection = ("image",),
        mask_key: str = "lung_mask",
        hu_threshold: float = -320.0,
        hu_fill_value: float = -1000.0,
        dilation_iters: int = 5,
        closing_iters: int = 3,
        mask_image: bool = True,
        allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)
        self.mask_key = mask_key
        self.hu_threshold = hu_threshold
        self.hu_fill_value = hu_fill_value
        self.dilation_iters = dilation_iters
        self.closing_iters = closing_iters
        self.mask_image = mask_image

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            img = d[key]
            arr = img[0].detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img[0])
            lmask = extract_lung_mask(
                arr,
                hu_threshold=self.hu_threshold,
                dilation_iters=self.dilation_iters,
                closing_iters=self.closing_iters,
            )
            if self.mask_image:
                masked_arr = np.where(lmask > 0, arr, self.hu_fill_value).astype(np.float32)
                if hasattr(img, "clone"):
                    out_img = img.clone()
                    out_img[0] = out_img.new_tensor(masked_arr)
                    d[key] = out_img
                else:
                    out_img = np.array(img, copy=True)
                    out_img[0] = masked_arr
                    d[key] = out_img
            d[self.mask_key] = lmask[np.newaxis, ...]
        return d

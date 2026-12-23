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
) -> np.ndarray:
    """Extract a dilated 3D lung parenchyma mask from a chest CT volume in HU.

    Uses HU thresholding, border-air removal, largest connected component selection
    (left/right lungs), hole filling, and dilation so juxtapleural nodules attached
    to the chest wall are retained inside the mask.
    """
    vol = np.asarray(volume_hu, dtype=np.float32)
    air_mask = vol < hu_threshold

    # Identify connected components of low-HU (air) regions
    labeled, num_features = cc_label(air_mask)
    if num_features == 0:
        return np.ones(vol.shape, dtype=np.uint8)

    # Remove components touching the image border (outside air around the patient)
    border_labels = set()
    for axis in range(3):
        first = np.take(labeled, 0, axis=axis)
        last = np.take(labeled, -1, axis=axis)
        border_labels.update(np.unique(first).tolist())
        border_labels.update(np.unique(last).tolist())
    border_labels.discard(0)

    # Measure sizes of remaining internal air cavities
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    for bl in border_labels:
        counts[bl] = 0

    internal_ids = np.argsort(counts)[::-1]
    keep_ids = [int(i) for i in internal_ids[:keep_top_k] if counts[i] > 0]

    if len(keep_ids) == 0:
        # Fallback: avoid wiping out the entire volume if thresholding finds no internal cavity
        return np.ones(vol.shape, dtype=np.uint8)

    lung_mask = np.isin(labeled, keep_ids)

    # Also keep secondary lung component if split cleanly (at least 10% of largest)
    largest_size = counts[keep_ids[0]]
    refined_ids = [i for i in keep_ids if counts[i] >= 0.1 * largest_size]
    lung_mask = np.isin(labeled, refined_ids)

    # Fill internal vessels/nodules and close small gaps along the pleura
    lung_mask = binary_fill_holes(lung_mask)
    if closing_iters > 0:
        lung_mask = binary_closing(lung_mask, iterations=closing_iters)
    if dilation_iters > 0:
        lung_mask = binary_dilation(lung_mask, iterations=dilation_iters)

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
            # Expect channel-first tensor/MetaTensor (1, H, W, D)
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

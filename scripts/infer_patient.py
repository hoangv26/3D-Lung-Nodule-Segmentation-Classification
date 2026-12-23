"""End-to-end CADx inference: CT (.nii.gz) -> Lung Mask -> 3D U-Net -> Volume (mm^3) -> 3D DenseNet-121."""

import argparse
import json
import math
import os
import sys
from typing import List
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    CropForegroundd,
    DeleteItemsd,
    EnsureChannelFirstd,
    LoadImaged,
    ScaleIntensityRanged,
    Spacingd,
)
from scipy.ndimage import center_of_mass, label as cc_label

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.networks import build_classification_model, build_segmentation_model
from src.preprocessing.lung_mask import ExtractLungMaskd


def crop_roi_from_isotropic(vol_norm: np.ndarray, center: tuple, roi_size: int) -> np.ndarray:
    half = roi_size // 2
    pad = np.pad(vol_norm, ((half, half), (half, half), (half, half)), mode="constant", constant_values=0.0)
    cx, cy, cz = int(round(center[0])) + half, int(round(center[1])) + half, int(round(center[2])) + half
    roi = pad[cx - half : cx - half + roi_size, cy - half : cy - half + roi_size, cz - half : cz - half + roi_size]
    if roi.shape != (roi_size, roi_size, roi_size):
        out = np.zeros((roi_size, roi_size, roi_size), dtype=np.float32)
        s = [min(roi.shape[i], roi_size) for i in range(3)]
        out[:s[0], :s[1], :s[2]] = roi[:s[0], :s[1], :s[2]]
        roi = out
    return np.ascontiguousarray(roi, dtype=np.float32)


def save_overlay(img_np: np.ndarray, pred_mask: np.ndarray, slice_idx: int, save_path: str, title: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img_np[:, :, slice_idx], cmap="gray")
    axes[0].set_title(f"Lung-Masked CT (Slice {slice_idx})")
    axes[1].imshow(img_np[:, :, slice_idx], cmap="gray")
    if pred_mask[:, :, slice_idx].sum() > 0:
        axes[1].contour(pred_mask[:, :, slice_idx], colors="red", linewidths=1.5)
    axes[1].set_title(title)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end 3D Lung Nodule Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input chest CT NIfTI (.nii.gz)")
    parser.add_argument("--config", type=str, default=os.path.join(REPO_ROOT, "configs", "default.yaml"))
    parser.add_argument("--seg-ckpt", type=str, required=True, help="Path to best_3d_unet.pth")
    parser.add_argument("--cls-ckpt", type=str, required=True, help="Path to best_3d_densenet.pth")
    parser.add_argument("--out-dir", type=str, default="inference_outputs", help="Output directory for report/mask")
    parser.add_argument("--min-volume-mm3", type=float, default=14.0, help="Ignore predicted specks smaller than this")
    parser.add_argument("--max-nodules", type=int, default=10, help="Maximum top candidate nodules (by volume) to classify")
    parser.add_argument("--threshold", type=float, default=0.5, help="Malignancy probability threshold")
    parser.add_argument("--save-mask", action="store_true", help="Save predicted binary nodule mask (.nii.gz)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prep_cfg = cfg["preprocessing"]
    seg_cfg = cfg["segmentation"]
    cls_cfg = cfg["classification"]

    target_spacing = tuple(prep_cfg["target_spacing"])
    hu_min = float(prep_cfg["hu_min"])
    hu_max = float(prep_cfg["hu_max"])
    patch_size = tuple(seg_cfg["patch_size"])
    roi_size = int(cls_cfg["roi_size"])
    use_lung_mask = bool(seg_cfg.get("use_lung_mask", True))
    lung_hu_threshold = float(seg_cfg.get("lung_hu_threshold", -320.0))

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build exact same preprocessing as training
    t_list = [
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Spacingd(keys=["image"], pixdim=target_spacing, mode=("bilinear",)),
    ]
    if use_lung_mask:
        t_list.extend([
            ExtractLungMaskd(
                keys=["image"],
                mask_key="lung_mask",
                hu_threshold=lung_hu_threshold,
                hu_fill_value=hu_min,
            ),
            CropForegroundd(keys=["image"], source_key="lung_mask", margin=16),
            DeleteItemsd(keys=["lung_mask"]),
        ])
    t_list.append(
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True)
    )

    sample = Compose(t_list)({"image": args.image})
    img_t = sample["image"].unsqueeze(0).to(device)
    img_np = sample["image"][0].cpu().numpy().astype(np.float32)

    # Load models
    seg_model = build_segmentation_model().to(device)
    seg_model.load_state_dict(torch.load(args.seg_ckpt, map_location=device, weights_only=True))
    seg_model.eval()

    cls_model = build_classification_model().to(device)
    cls_model.load_state_dict(torch.load(args.cls_ckpt, map_location=device, weights_only=True))
    cls_model.eval()

    # Step 1: 3D Nodule Segmentation
    with torch.no_grad():
        logits = sliding_window_inference(img_t, patch_size, 2, seg_model)
        pred_mask = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

    if args.save_mask:
        affine = np.diag([target_spacing[0], target_spacing[1], target_spacing[2], 1.0])
        nib.save(nib.Nifti1Image(pred_mask, affine), os.path.join(args.out_dir, "pred_mask.nii.gz"))

    # Step 2: Connected components -> Volume (mm^3) & Equivalent Diameter (mm)
    voxel_vol_mm3 = float(target_spacing[0] * target_spacing[1] * target_spacing[2])
    labeled, num_cc = cc_label(pred_mask)

    candidates: List[dict] = []
    if num_cc > 0:
        counts = np.bincount(labeled.ravel())
        for cid in range(1, num_cc + 1):
            vox = int(counts[cid])
            vol_mm3 = vox * voxel_vol_mm3
            if vol_mm3 < args.min_volume_mm3:
                continue
            eq_diam_mm = (6.0 * vol_mm3 / math.pi) ** (1.0 / 3.0)
            com = center_of_mass(labeled == cid)
            candidates.append({
                "component_id": cid,
                "voxels": vox,
                "volume_mm3": round(vol_mm3, 2),
                "equiv_diameter_mm": round(eq_diam_mm, 2),
                "centroid": [round(float(c), 1) for c in com],
            })

    candidates.sort(key=lambda r: r["volume_mm3"], reverse=True)
    candidates = candidates[: args.max_nodules]

    # Step 3: Malignancy Classification on each detected nodule
    with torch.no_grad():
        for idx, cand in enumerate(candidates, start=1):
            roi = crop_roi_from_isotropic(img_np, tuple(cand["centroid"]), roi_size)
            x = torch.from_numpy(roi).unsqueeze(0).unsqueeze(0).to(device)
            prob_mal = float(torch.softmax(cls_model(x), dim=1)[0, 1].item())
            cand["nodule_rank"] = idx
            cand["malignancy_prob"] = round(prob_mal, 4)
            cand["prediction"] = "Malignant" if prob_mal >= args.threshold else "Benign"

    report = {
        "image": args.image,
        "target_spacing_mm": list(target_spacing),
        "use_lung_mask": use_lung_mask,
        "num_detected_nodules": len(candidates),
        "nodules": candidates,
    }
    report_path = os.path.join(args.out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"=== CADx Inference Report: {os.path.basename(args.image)} ===")
    print(f"Detected nodules (>= {args.min_volume_mm3} mm^3): {len(candidates)}")
    for c in candidates:
        print(
            f"  #{c['nodule_rank']:02d} | Volume: {c['volume_mm3']:8.2f} mm^3 "
            f"(~{c['equiv_diameter_mm']:.1f} mm) | P(malignant): {c['malignancy_prob']:.4f} "
            f"-> {c['prediction']}"
        )

    if len(candidates) > 0:
        top_slice = int(round(candidates[0]["centroid"][2]))
        title = (
            f"Top Nodule: {candidates[0]['volume_mm3']:.1f} mm^3 | "
            f"{candidates[0]['prediction']} ({candidates[0]['malignancy_prob']:.2f})"
        )
    else:
        top_slice = img_np.shape[2] // 2
        title = "No nodule detected"

    overlay_path = os.path.join(args.out_dir, "inference_overlay.png")
    save_overlay(img_np, pred_mask, top_slice, overlay_path, title)
    print(f"Saved report to {report_path} and overlay to {overlay_path}")


if __name__ == "__main__":
    main()

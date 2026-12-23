"""Plot training curves and 3D segmentation prediction overlays."""

import os
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np
import torch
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

from src.preprocessing.lung_mask import ExtractLungMaskd


def plot_training_curves(
    epochs: List[int],
    train_losses: List[float],
    val_epochs: List[int],
    val_metrics: List[float],
    metric_name: str,
    title: str,
    save_path: str,
) -> None:
    """Save a 2-panel training loss and validation metric plot."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_losses, marker="o", color="tab:blue")
    axes[0].set_title(f"{title} - Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    if len(val_metrics) > 0:
        axes[1].plot(val_epochs, val_metrics, marker="s", color="tab:green")
    axes[1].set_title(f"{title} - Val {metric_name}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(metric_name)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_seg_sample_overlay(
    model: torch.nn.Module,
    val_file: dict,
    target_spacing: tuple,
    hu_min: float,
    hu_max: float,
    patch_size: tuple,
    save_path: str,
    device: Optional[torch.device] = None,
    use_lung_mask: bool = True,
    lung_hu_threshold: float = -320.0,
) -> None:
    """Run inference on one validation scan and save CT / GT / Prediction slice overlay."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_list = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(keys=["image", "label"], pixdim=target_spacing, mode=("bilinear", "nearest")),
    ]
    if use_lung_mask:
        t_list.extend([
            ExtractLungMaskd(
                keys=["image"],
                mask_key="lung_mask",
                hu_threshold=lung_hu_threshold,
                hu_fill_value=hu_min,
            ),
            CropForegroundd(keys=["image", "label"], source_key="lung_mask", margin=16),
            DeleteItemsd(keys=["lung_mask"]),
        ])
    t_list.append(
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True)
    )

    sample = Compose(t_list)(val_file)
    img = sample["image"].unsqueeze(0).to(device)
    gt = sample["label"][0].cpu().numpy()

    model.eval()
    with torch.no_grad():
        pred_logits = sliding_window_inference(img, patch_size, 2, model)
        pred = torch.argmax(pred_logits, dim=1)[0].cpu().numpy()

    img_np = img[0, 0].cpu().numpy()
    best_slice = int(np.argmax(gt.sum(axis=(0, 1)))) if gt.sum() > 0 else img_np.shape[2] // 2

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_np[:, :, best_slice], cmap="gray")
    axes[0].set_title(f"CT Input (Slice {best_slice})")

    axes[1].imshow(img_np[:, :, best_slice], cmap="gray")
    axes[1].contour(gt[:, :, best_slice], colors="lime", linewidths=1.5)
    axes[1].set_title("Ground Truth Mask (Green)")

    axes[2].imshow(img_np[:, :, best_slice], cmap="gray")
    axes[2].contour(pred[:, :, best_slice], colors="red", linewidths=1.5)
    axes[2].set_title("3D U-Net Prediction (Red)")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

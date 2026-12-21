"""Train 3D U-Net segmentation model using MONAI."""

import os
from typing import Tuple
import pandas as pd
import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import (
    AsDiscrete,
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    ScaleIntensityRanged,
    Spacingd,
)

from src.evaluation.visualize import plot_training_curves, save_seg_sample_overlay
from src.models.networks import build_segmentation_model


def train_segmentation(
    seg_df: pd.DataFrame,
    out_dir: str,
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    patch_size: Tuple[int, int, int] = (96, 96, 96),
    batch_size: int = 2,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    val_interval: int = 2,
    train_split: float = 0.8,
    plot_dir: str = "outputs",
) -> Tuple[list, list]:
    """Train 3D U-Net on NIfTI volumes/masks and save best checkpoint."""
    os.makedirs(out_dir, exist_ok=True)
    records = seg_df.to_dict(orient="records")
    if len(records) < 2:
        raise ValueError("Need at least 2 scans to split into train and validation.")

    split_idx = max(1, min(len(records) - 1, int(len(records) * train_split)))
    train_recs = records[:split_idx]
    val_recs = records[split_idx:]
    train_pids = [r["patient_id"] for r in train_recs]
    val_pids = [r["patient_id"] for r in val_recs]

    train_files = [{"image": r["image"], "label": r["label"]} for r in train_recs]
    val_files = [{"image": r["image"], "label": r["label"]} for r in val_recs]
    print(f"[Segmentation] Train scans: {len(train_files)} | Val scans: {len(val_files)}")

    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(keys=["image", "label"], pixdim=target_spacing, mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=2,
            neg=1,
            num_samples=2,
            allow_smaller=True,
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(keys=["image", "label"], pixdim=target_spacing, mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True),
    ])

    train_ds = CacheDataset(data=train_files, transform=train_transforms, cache_rate=1.0)
    val_ds = CacheDataset(data=val_files, transform=val_transforms, cache_rate=1.0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = build_segmentation_model().to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred = AsDiscrete(argmax=True, to_onehot=2)
    post_label = AsDiscrete(to_onehot=2)

    best_dice = 0.0
    ckpt_path = os.path.join(out_dir, "best_3d_unet.pth")
    train_losses, val_epochs, val_dices = [], [], []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(inputs)
                    loss = loss_fn(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= max(1, len(train_loader))
        train_losses.append(epoch_loss)

        if epoch % val_interval == 0 or epoch == epochs:
            model.eval()
            dice_metric.reset()
            with torch.no_grad():
                for val_batch in val_loader:
                    v_in, v_lbl = val_batch["image"].to(device), val_batch["label"].to(device)
                    if use_amp:
                        with torch.amp.autocast("cuda"):
                            v_out = sliding_window_inference(v_in, patch_size, 2, model)
                    else:
                        v_out = sliding_window_inference(v_in, patch_size, 2, model)
                    v_out = [post_pred(i) for i in decollate_batch(v_out)]
                    v_lbl = [post_label(i) for i in decollate_batch(v_lbl)]
                    dice_metric(y_pred=v_out, y=v_lbl)
            val_dice = dice_metric.aggregate().item()
            val_epochs.append(epoch)
            val_dices.append(val_dice)
            if val_dice >= best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), ckpt_path)
            print(f"[Seg] Epoch {epoch:02d}/{epochs} | Train Loss: {epoch_loss:.4f} | Val Dice: {val_dice:.4f}")
        else:
            print(f"[Seg] Epoch {epoch:02d}/{epochs} | Train Loss: {epoch_loss:.4f}")

    print(f"Saved best 3D U-Net (Val Dice={best_dice:.4f}) to {ckpt_path}")
    plot_training_curves(
        epochs=list(range(1, epochs + 1)),
        train_losses=train_losses,
        val_epochs=val_epochs,
        val_metrics=val_dices,
        metric_name="Dice",
        title="3D U-Net Segmentation",
        save_path=os.path.join(plot_dir, "seg_training_curves.png"),
    )
    save_seg_sample_overlay(
        model=model,
        val_file=val_files[0],
        target_spacing=target_spacing,
        hu_min=hu_min,
        hu_max=hu_max,
        patch_size=patch_size,
        save_path=os.path.join(plot_dir, "seg_prediction_sample.png"),
        device=device,
    )
    return train_pids, val_pids

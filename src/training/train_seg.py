"""Train 3D U-Net segmentation model using MONAI with lung masking, disk cache, resume, and early stopping."""

import json
import os
from typing import List, Optional, Tuple
import pandas as pd
import torch
from monai.data import DataLoader, Dataset, PersistentDataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss, DiceFocalLoss, TverskyLoss
from monai.metrics import ConfusionMatrixMetric, DiceMetric
from monai.transforms import (
    AsDiscrete,
    Compose,
    CropForegroundd,
    DeleteItemsd,
    EnsureChannelFirstd,
    LoadImaged,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)

from src.evaluation.visualize import plot_training_curves, save_seg_sample_overlay
from src.models.networks import build_segmentation_model
from src.preprocessing.lung_mask import ExtractLungMaskd


def _make_dataset(files: list, transform: Compose, cache_dir: Optional[str]):
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        return PersistentDataset(data=files, transform=transform, cache_dir=cache_dir)
    return Dataset(data=files, transform=transform)


def _build_seg_loss(loss_type: str) -> torch.nn.Module:
    lt = loss_type.lower()
    if lt == "dice_focal":
        return DiceFocalLoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_focal=1.0, gamma=2.0)
    if lt == "tversky":
        # alpha > beta penalizes False Positives harder to improve Dice on tiny nodules
        return TverskyLoss(to_onehot_y=True, softmax=True, alpha=0.7, beta=0.3)
    if lt == "dice_ce":
        return DiceCELoss(to_onehot_y=True, softmax=True)
    raise ValueError(f"Unsupported segmentation loss_type: {loss_type}")


def _evaluate_seg(
    model: torch.nn.Module,
    loader: DataLoader,
    patch_size: Tuple[int, int, int],
    device: torch.device,
    use_amp: bool,
    post_pred: AsDiscrete,
    post_label: AsDiscrete,
) -> Tuple[float, float]:
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    cm_metric = ConfusionMatrixMetric(
        include_background=False,
        metric_name="sensitivity",
        reduction="mean",
    )
    model.eval()
    with torch.no_grad():
        for batch in loader:
            v_in, v_lbl = batch["image"].to(device), batch["label"].to(device)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    v_out = sliding_window_inference(v_in, patch_size, 2, model)
            else:
                v_out = sliding_window_inference(v_in, patch_size, 2, model)
            v_out_post = [post_pred(i) for i in decollate_batch(v_out)]
            v_lbl_post = [post_label(i) for i in decollate_batch(v_lbl)]
            dice_metric(y_pred=v_out_post, y=v_lbl_post)
            cm_metric(y_pred=v_out_post, y=v_lbl_post)

    dice = float(dice_metric.aggregate().item())
    sens = float(cm_metric.aggregate()[0].item())
    dice_metric.reset()
    cm_metric.reset()
    return dice, sens


def train_segmentation(
    seg_df: pd.DataFrame,
    out_dir: str,
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    patch_size: Tuple[int, int, int] = (96, 96, 96),
    batch_size: int = 2,
    num_workers: int = 2,
    epochs: int = 40,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_interval: int = 2,
    patience: int = 10,
    loss_type: str = "dice_focal",
    use_lung_mask: bool = True,
    lung_hu_threshold: float = -320.0,
    num_samples: int = 4,
    pos_weight: int = 3,
    neg_weight: int = 1,
    train_split: float = 0.8,
    train_pids: Optional[List[str]] = None,
    val_pids: Optional[List[str]] = None,
    test_pids: Optional[List[str]] = None,
    cache_dir: Optional[str] = None,
    resume: bool = False,
    plot_dir: str = "outputs",
) -> Tuple[list, list]:
    """Train 3D U-Net on NIfTI volumes/masks with lung parenchyma masking and disk caching."""
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    df = seg_df.copy()
    df["patient_id"] = df["patient_id"].astype(str)

    if train_pids is None or val_pids is None:
        records = df.to_dict(orient="records")
        if len(records) < 2:
            raise ValueError("Need at least 2 scans to split into train and validation.")
        split_idx = max(1, min(len(records) - 1, int(len(records) * train_split)))
        train_df = df.iloc[:split_idx]
        val_df = df.iloc[split_idx:]
        test_df = pd.DataFrame(columns=df.columns)
        train_pids = train_df["patient_id"].tolist()
        val_pids = val_df["patient_id"].tolist()
    else:
        train_df = df[df["patient_id"].isin(set(map(str, train_pids)))]
        val_df = df[df["patient_id"].isin(set(map(str, val_pids)))]
        test_df = df[df["patient_id"].isin(set(map(str, test_pids or [])))]

    train_files = [{"image": r["image"], "label": r["label"]} for r in train_df.to_dict(orient="records")]
    val_files = [{"image": r["image"], "label": r["label"]} for r in val_df.to_dict(orient="records")]
    test_files = [{"image": r["image"], "label": r["label"]} for r in test_df.to_dict(orient="records")]
    print(
        f"[Segmentation] Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)} | "
        f"LungMask={use_lung_mask} | Loss={loss_type}"
    )

    base_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(keys=["image", "label"], pixdim=target_spacing, mode=("bilinear", "nearest")),
    ]
    if use_lung_mask:
        base_transforms.extend([
            ExtractLungMaskd(
                keys=["image"],
                mask_key="lung_mask",
                hu_threshold=lung_hu_threshold,
                hu_fill_value=hu_min,
            ),
            CropForegroundd(keys=["image", "label"], source_key="lung_mask", margin=16),
            DeleteItemsd(keys=["lung_mask"]),
        ])
    base_transforms.extend([
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True),
        SpatialPadd(keys=["image", "label"], spatial_size=patch_size, mode="constant"),
    ])

    train_transforms = Compose(
        base_transforms
        + [
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=patch_size,
                pos=pos_weight,
                neg=neg_weight,
                num_samples=num_samples,
                allow_smaller=False,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
            RandShiftIntensityd(keys=["image"], offsets=0.05, prob=0.3),
            RandScaleIntensityd(keys=["image"], factors=0.08, prob=0.3),
            RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.02),
        ]
    )
    eval_transforms = Compose(base_transforms)

    cache_suffix = "_lm_pad" if use_lung_mask else "_pad"
    seg_cache_tr = os.path.join(cache_dir, f"seg_train{cache_suffix}") if cache_dir else None
    seg_cache_va = os.path.join(cache_dir, f"seg_val{cache_suffix}") if cache_dir else None
    seg_cache_te = os.path.join(cache_dir, f"seg_test{cache_suffix}") if cache_dir else None

    train_ds = _make_dataset(train_files, train_transforms, seg_cache_tr)
    val_ds = _make_dataset(val_files, eval_transforms, seg_cache_va)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = build_segmentation_model().to(device)
    loss_fn = _build_seg_loss(loss_type)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    post_pred = AsDiscrete(argmax=True, to_onehot=2)
    post_label = AsDiscrete(to_onehot=2)

    best_ckpt = os.path.join(out_dir, "best_3d_unet.pth")
    last_ckpt = os.path.join(out_dir, "last_3d_unet.pth")

    start_epoch = 1
    best_dice = -1.0
    no_improve_checks = 0
    train_losses, val_epochs, val_dices, val_sens_list = [], [], [], []

    if resume and os.path.exists(last_ckpt):
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_dice = float(state.get("best_dice", -1.0))
        no_improve_checks = int(state.get("no_improve_checks", 0))
        train_losses = state.get("train_losses", [])
        val_epochs = state.get("val_epochs", [])
        val_dices = state.get("val_dices", [])
        val_sens_list = state.get("val_sens_list", [])
        print(f"[Seg] Resumed from epoch {start_epoch - 1} (best Val Dice={best_dice:.4f})")

    for epoch in range(start_epoch, epochs + 1):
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

        scheduler.step()
        epoch_loss /= max(1, len(train_loader))
        train_losses.append(epoch_loss)

        if epoch % val_interval == 0 or epoch == epochs:
            val_dice, val_sens = _evaluate_seg(
                model, val_loader, patch_size, device, use_amp, post_pred, post_label
            )
            val_epochs.append(epoch)
            val_dices.append(val_dice)
            val_sens_list.append(val_sens)

            if val_dice > best_dice:
                best_dice = val_dice
                no_improve_checks = 0
                torch.save(model.state_dict(), best_ckpt)
            else:
                no_improve_checks += 1

            print(
                f"[Seg] Epoch {epoch:02d}/{epochs} | Train Loss: {epoch_loss:.4f} | "
                f"Val Dice: {val_dice:.4f} | Val Sens: {val_sens:.4f}"
            )
        else:
            print(f"[Seg] Epoch {epoch:02d}/{epochs} | Train Loss: {epoch_loss:.4f}")

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_dice": best_dice,
            "no_improve_checks": no_improve_checks,
            "train_losses": train_losses,
            "val_epochs": val_epochs,
            "val_dices": val_dices,
            "val_sens_list": val_sens_list,
        }, last_ckpt)

        if patience > 0 and no_improve_checks >= patience:
            print(f"[Seg] Early stopping triggered at epoch {epoch} (no improvement for {patience} val checks).")
            break

    if os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    test_metrics = None
    if len(test_files) > 0:
        test_ds = _make_dataset(test_files, eval_transforms, seg_cache_te)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=num_workers)
        t_dice, t_sens = _evaluate_seg(
            model, test_loader, patch_size, device, use_amp, post_pred, post_label
        )
        test_metrics = {"dice": t_dice, "sensitivity": t_sens}
        print(f"[Seg] TEST Set -> Dice: {t_dice:.4f} | Sensitivity: {t_sens:.4f}")

    history = {
        "train_losses": train_losses,
        "val_epochs": val_epochs,
        "val_dices": val_dices,
        "val_sensitivity": val_sens_list,
        "best_val_dice": best_dice,
        "test_metrics": test_metrics,
        "use_lung_mask": use_lung_mask,
        "loss_type": loss_type,
    }
    with open(os.path.join(plot_dir, "seg_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Saved best 3D U-Net (Val Dice={best_dice:.4f}) to {best_ckpt}")
    plot_training_curves(
        epochs=list(range(1, len(train_losses) + 1)),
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
        use_lung_mask=use_lung_mask,
        lung_hu_threshold=lung_hu_threshold,
    )
    return train_pids, val_pids

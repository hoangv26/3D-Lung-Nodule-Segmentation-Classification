"""Train 3D DenseNet-121 malignancy classifier on isotropic 3D nodule ROIs."""

import json
import os
from typing import Dict, List, Optional, Tuple
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.evaluation.visualize import plot_training_curves
from src.models.networks import build_classification_model


class NoduleROIDataset(Dataset):
    """3D ROI dataset cropping isotropic (1x1x1 mm) patches centered on each pulmonary nodule."""

    def __init__(
        self,
        df: pd.DataFrame,
        processed_dir: str,
        roi_size: int = 48,
        target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        hu_min: float = -1000.0,
        hu_max: float = 400.0,
        is_train: bool = False,
        jitter_voxels: int = 3,
    ):
        self.df = df.reset_index(drop=True)
        self.processed_dir = processed_dir
        self.roi_size = roi_size
        self.half = roi_size // 2
        self.target_spacing = np.array(target_spacing, dtype=np.float32)
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.is_train = is_train
        self.jitter_voxels = jitter_voxels if is_train else 0
        self._cache: Dict[int, np.ndarray] = {}
        self._preload_rois()

    def __len__(self) -> int:
        return len(self.df)

    def _preload_rois(self) -> None:
        """Pre-extract small isotropic local boxes grouped by patient so Drive .nii.gz is read only once."""
        # Sort access by patient_id so each patient volume is decompressed once
        margin_mm = self.half + max(self.jitter_voxels, 4) + 2
        box_size = margin_mm * 2
        grouped = self.df.groupby("patient_id", sort=False)

        for pid, group in grouped:
            vol_path = os.path.join(self.processed_dir, f"{pid}_vol.nii.gz")
            img = nib.load(vol_path)
            vol = np.asarray(img.dataobj, dtype=np.float32)
            hdr_spacing = np.array(img.header.get_zooms()[:3], dtype=np.float32)

            for idx, row in group.iterrows():
                if {"spacing_x", "spacing_y", "spacing_z"}.issubset(row.index):
                    spacing = np.array(
                        [float(row["spacing_x"]), float(row["spacing_y"]), float(row["spacing_z"])],
                        dtype=np.float32,
                    )
                else:
                    spacing = hdr_spacing

                spacing = np.where(spacing > 0, spacing, 1.0)
                zoom_factors = spacing / self.target_spacing

                half_raw = np.ceil(margin_mm / spacing).astype(int)
                center = np.array([int(row["cx"]), int(row["cy"]), int(row["cz"])], dtype=int)

                starts = center - half_raw
                ends = center + half_raw
                pad_before = np.maximum(0, -starts)
                pad_after = np.maximum(0, ends - np.array(vol.shape))

                c_starts = np.maximum(0, starts)
                c_ends = np.minimum(np.array(vol.shape), ends)
                local = vol[c_starts[0]:c_ends[0], c_starts[1]:c_ends[1], c_starts[2]:c_ends[2]]

                if np.any(pad_before > 0) or np.any(pad_after > 0):
                    local = np.pad(
                        local,
                        tuple((int(pad_before[i]), int(pad_after[i])) for i in range(3)),
                        mode="constant",
                        constant_values=self.hu_min,
                    )

                local = np.clip(local, self.hu_min, self.hu_max)
                local = (local - self.hu_min) / (self.hu_max - self.hu_min)
                local_iso = zoom(local, zoom=zoom_factors, order=1).astype(np.float32)

                # Store compact centered cube (float16 saves RAM while keeping precision for CT)
                c = np.array(local_iso.shape, dtype=int) // 2
                pad_iso = np.pad(
                    local_iso,
                    ((margin_mm, margin_mm), (margin_mm, margin_mm), (margin_mm, margin_mm)),
                    mode="constant",
                    constant_values=0.0,
                )
                cp = c + margin_mm
                cube = pad_iso[
                    cp[0] - margin_mm : cp[0] - margin_mm + box_size,
                    cp[1] - margin_mm : cp[1] - margin_mm + box_size,
                    cp[2] - margin_mm : cp[2] - margin_mm + box_size,
                ]
                self._cache[int(idx)] = np.ascontiguousarray(cube, dtype=np.float16)

    def _extract_isotropic_roi(self, idx: int) -> np.ndarray:
        local_iso = self._cache[idx].astype(np.float32)
        jitter = (
            np.random.randint(-self.jitter_voxels, self.jitter_voxels + 1, size=3)
            if self.is_train and self.jitter_voxels > 0
            else np.zeros(3, dtype=np.int32)
        )
        iso_center = np.array(local_iso.shape, dtype=int) // 2 + jitter
        p = self.half
        roi_pad = np.pad(local_iso, ((p, p), (p, p), (p, p)), mode="constant", constant_values=0.0)
        ic = iso_center + p
        roi = roi_pad[
            ic[0] - p : ic[0] - p + self.roi_size,
            ic[1] - p : ic[1] - p + self.roi_size,
            ic[2] - p : ic[2] - p + self.roi_size,
        ]
        if roi.shape != (self.roi_size, self.roi_size, self.roi_size):
            out = np.zeros((self.roi_size, self.roi_size, self.roi_size), dtype=np.float32)
            s = [min(roi.shape[i], self.roi_size) for i in range(3)]
            out[:s[0], :s[1], :s[2]] = roi[:s[0], :s[1], :s[2]]
            roi = out
        return roi

    def _augment(self, roi: np.ndarray) -> np.ndarray:
        for axis in (0, 1, 2):
            if np.random.rand() < 0.5:
                roi = np.flip(roi, axis=axis)
        k = np.random.randint(0, 4)
        if k > 0:
            roi = np.rot90(roi, k=k, axes=(0, 1))
        if np.random.rand() < 0.3:
            scale = np.random.uniform(0.92, 1.08)
            shift = np.random.uniform(-0.05, 0.05)
            roi = np.clip(roi * scale + shift, 0.0, 1.0)
        if np.random.rand() < 0.2:
            roi = np.clip(roi + np.random.normal(0.0, 0.02, size=roi.shape), 0.0, 1.0)
        return np.ascontiguousarray(roi, dtype=np.float32)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        roi = self._extract_isotropic_roi(idx)
        if self.is_train:
            roi = self._augment(roi)
        return torch.from_numpy(roi).unsqueeze(0), torch.tensor(int(row["label"]), dtype=torch.long)


def _compute_cls_metrics(trues: List[int], probs: List[float], threshold: float = 0.5) -> Dict[str, Optional[float]]:
    preds = [1 if p >= threshold else 0 for p in probs]
    auc = float(roc_auc_score(trues, probs)) if len(set(trues)) == 2 else None
    sens = float(recall_score(trues, preds, pos_label=1, zero_division=0))
    spec = float(recall_score(trues, preds, pos_label=0, zero_division=0))
    f1 = float(f1_score(trues, preds, zero_division=0))
    return {"auc": auc, "sensitivity": sens, "specificity": spec, "f1": f1}


def _evaluate_cls(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Optional[float]]:
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model(x)
            else:
                out = model(x)
            prob = torch.softmax(out.float(), dim=1)[:, 1].cpu().numpy()
            probs.extend(prob.tolist())
            trues.extend(y.numpy().tolist())
    return _compute_cls_metrics(trues, probs)


def train_classification(
    cls_df: pd.DataFrame,
    processed_dir: str,
    out_dir: str,
    train_pids: List[str],
    val_pids: List[str],
    test_pids: Optional[List[str]] = None,
    roi_size: int = 48,
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    jitter_voxels: int = 3,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    batch_size: int = 8,
    num_workers: int = 2,
    epochs: int = 40,
    lr: float = 1e-4,
    weight_decay: float = 1e-3,
    label_smoothing: float = 0.05,
    patience: int = 12,
    resume: bool = False,
    plot_dir: str = "outputs",
) -> None:
    """Train 3D DenseNet-121 using patient-level splits, isotropic ROIs, and class weighting."""
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    valid_df = cls_df[cls_df["label"].isin([0, 1])].copy()
    valid_df["patient_id"] = valid_df["patient_id"].astype(str)

    train_df = valid_df[valid_df["patient_id"].isin(set(map(str, train_pids)))].reset_index(drop=True)
    val_df = valid_df[valid_df["patient_id"].isin(set(map(str, val_pids)))].reset_index(drop=True)
    test_df = valid_df[valid_df["patient_id"].isin(set(map(str, test_pids or [])))].reset_index(drop=True)

    print(
        f"[Classification] Train ROIs: {len(train_df)} (benign={(train_df['label']==0).sum()}, "
        f"mal={(train_df['label']==1).sum()}) | Val ROIs: {len(val_df)} | Test ROIs: {len(test_df)}"
    )
    if len(train_df) == 0 or len(val_df) == 0:
        print("Skipping classification training: insufficient labeled nodules in train or val split.")
        return

    train_loader = DataLoader(
        NoduleROIDataset(
            train_df, processed_dir, roi_size, target_spacing, hu_min, hu_max,
            is_train=True, jitter_voxels=jitter_voxels,
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        NoduleROIDataset(
            val_df, processed_dir, roi_size, target_spacing, hu_min, hu_max,
            is_train=False,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = build_classification_model().to(device)

    # Inverse-frequency class weights to handle benign/malignant imbalance
    n0 = max(1, int((train_df["label"] == 0).sum()))
    n1 = max(1, int((train_df["label"] == 1).sum()))
    total = n0 + n1
    class_weights = torch.tensor([total / (2.0 * n0), total / (2.0 * n1)], dtype=torch.float32, device=device)

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_ckpt = os.path.join(out_dir, "best_3d_densenet.pth")
    last_ckpt = os.path.join(out_dir, "last_3d_densenet.pth")

    start_epoch = 1
    best_auc = -1.0
    no_improve = 0
    train_losses, val_epochs, val_aucs, val_sens_list, val_spec_list = [], [], [], [], []

    if resume and os.path.exists(last_ckpt):
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_auc = float(state.get("best_auc", -1.0))
        no_improve = int(state.get("no_improve", 0))
        train_losses = state.get("train_losses", [])
        val_epochs = state.get("val_epochs", [])
        val_aucs = state.get("val_aucs", [])
        val_sens_list = state.get("val_sens_list", [])
        val_spec_list = state.get("val_spec_list", [])
        print(f"[Cls] Resumed from epoch {start_epoch - 1} (best Val AUC={best_auc:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model(x)
                    loss = criterion(out, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
            tr_loss += loss.item()

        scheduler.step()
        avg_tr_loss = tr_loss / max(1, len(train_loader))
        train_losses.append(avg_tr_loss)

        metrics = _evaluate_cls(model, val_loader, device, use_amp)
        auc_val = metrics["auc"]
        val_sens_list.append(metrics["sensitivity"])
        val_spec_list.append(metrics["specificity"])

        if auc_val is not None:
            val_epochs.append(epoch)
            val_aucs.append(auc_val)
            if auc_val > best_auc:
                best_auc = auc_val
                no_improve = 0
                torch.save(model.state_dict(), best_ckpt)
            else:
                no_improve += 1
        elif epoch == epochs and best_auc < 0:
            torch.save(model.state_dict(), best_ckpt)

        auc_str = f"{auc_val:.4f}" if auc_val is not None else "N/A (single class in val)"
        print(
            f"[Cls] Epoch {epoch:02d}/{epochs} | Train Loss: {avg_tr_loss:.4f} | "
            f"Val AUC: {auc_str} | Sens: {metrics['sensitivity']:.4f} | Spec: {metrics['specificity']:.4f}"
        )

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_auc": best_auc,
            "no_improve": no_improve,
            "train_losses": train_losses,
            "val_epochs": val_epochs,
            "val_aucs": val_aucs,
            "val_sens_list": val_sens_list,
            "val_spec_list": val_spec_list,
        }, last_ckpt)

        if patience > 0 and auc_val is not None and no_improve >= patience:
            print(f"[Cls] Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs).")
            break

    if os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    test_metrics = None
    if len(test_df) > 0:
        test_loader = DataLoader(
            NoduleROIDataset(
                test_df, processed_dir, roi_size, target_spacing, hu_min, hu_max,
                is_train=False,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        test_metrics = _evaluate_cls(model, test_loader, device, use_amp)
        t_auc = f"{test_metrics['auc']:.4f}" if test_metrics["auc"] is not None else "N/A"
        print(
            f"[Cls] TEST Set -> AUC: {t_auc} | Sens: {test_metrics['sensitivity']:.4f} | "
            f"Spec: {test_metrics['specificity']:.4f} | F1: {test_metrics['f1']:.4f}"
        )

    history = {
        "train_losses": train_losses,
        "val_epochs": val_epochs,
        "val_aucs": val_aucs,
        "val_sensitivity": val_sens_list,
        "val_specificity": val_spec_list,
        "best_val_auc": best_auc,
        "test_metrics": test_metrics,
    }
    with open(os.path.join(plot_dir, "cls_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(
        epochs=list(range(1, len(train_losses) + 1)),
        train_losses=train_losses,
        val_epochs=val_epochs,
        val_metrics=val_aucs,
        metric_name="AUC-ROC",
        title="3D DenseNet-121 Classification",
        save_path=os.path.join(plot_dir, "cls_training_curves.png"),
    )
    print(f"Saved 3D DenseNet-121 checkpoint to {best_ckpt}")

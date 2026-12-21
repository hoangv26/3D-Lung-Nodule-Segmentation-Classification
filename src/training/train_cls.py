"""Train 3D DenseNet-121 malignancy classifier on cropped 3D nodule ROIs."""

import os
from typing import List
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.evaluation.visualize import plot_training_curves
from src.models.networks import build_classification_model


class NoduleROIDataset(Dataset):
    """3D ROI dataset cropping fixed patches centered on each pulmonary nodule."""

    def __init__(
        self,
        df: pd.DataFrame,
        processed_dir: str,
        roi_size: int = 48,
        hu_min: float = -1000.0,
        hu_max: float = 400.0,
    ):
        self.df = df.reset_index(drop=True)
        self.processed_dir = processed_dir
        self.half = roi_size // 2
        self.hu_min = hu_min
        self.hu_max = hu_max

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        vol_path = os.path.join(self.processed_dir, f"{row['patient_id']}_vol.nii.gz")
        vol = nib.load(vol_path).get_fdata()
        vol = np.clip(vol, self.hu_min, self.hu_max)
        vol = (vol - self.hu_min) / (self.hu_max - self.hu_min)

        p = self.half
        vol_pad = np.pad(vol, ((p, p), (p, p), (p, p)), mode="constant", constant_values=0.0)
        cx, cy, cz = int(row["cx"]) + p, int(row["cy"]) + p, int(row["cz"]) + p
        roi = vol_pad[cx - p : cx + p, cy - p : cy + p, cz - p : cz + p].astype(np.float32)

        return torch.from_numpy(roi).unsqueeze(0), torch.tensor(int(row["label"]), dtype=torch.long)


def train_classification(
    cls_df: pd.DataFrame,
    processed_dir: str,
    out_dir: str,
    train_pids: List[str],
    val_pids: List[str],
    roi_size: int = 48,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    batch_size: int = 4,
    epochs: int = 20,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    plot_dir: str = "outputs",
) -> None:
    """Train 3D DenseNet-121 using patient-level splits to prevent data leakage."""
    os.makedirs(out_dir, exist_ok=True)
    valid_df = cls_df[cls_df["label"].isin([0, 1])].reset_index(drop=True)
    train_df = valid_df[valid_df["patient_id"].isin(set(train_pids))].reset_index(drop=True)
    val_df = valid_df[valid_df["patient_id"].isin(set(val_pids))].reset_index(drop=True)

    print(f"[Classification] Train ROIs: {len(train_df)} | Val ROIs: {len(val_df)}")
    if len(train_df) == 0 or len(val_df) == 0:
        print("Skipping classification training: insufficient labeled nodules in train or val split.")
        return

    train_loader = DataLoader(
        NoduleROIDataset(train_df, processed_dir, roi_size, hu_min, hu_max),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        NoduleROIDataset(val_df, processed_dir, roi_size, hu_min, hu_max),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_classification_model().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    ckpt_path = os.path.join(out_dir, "best_3d_densenet.pth")
    best_auc = -1.0
    train_losses, val_epochs, val_aucs = [], [], []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        probs, trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x.to(device))
                prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                probs.extend(prob)
                trues.extend(y.numpy())

        auc_val = None
        if len(set(trues)) == 2:
            auc_val = roc_auc_score(trues, probs)
            if auc_val >= best_auc:
                best_auc = auc_val
                torch.save(model.state_dict(), ckpt_path)
        elif epoch == epochs and best_auc < 0:
            torch.save(model.state_dict(), ckpt_path)

        auc_str = f"{auc_val:.4f}" if auc_val is not None else "N/A (single class in val)"
        avg_tr_loss = tr_loss / max(1, len(train_loader))
        train_losses.append(avg_tr_loss)
        if auc_val is not None:
            val_epochs.append(epoch)
            val_aucs.append(auc_val)
        print(f"[Cls] Epoch {epoch:02d}/{epochs} | Train Loss: {avg_tr_loss:.4f} | Val AUC-ROC: {auc_str}")

    plot_training_curves(
        epochs=list(range(1, epochs + 1)),
        train_losses=train_losses,
        val_epochs=val_epochs,
        val_metrics=val_aucs,
        metric_name="AUC-ROC",
        title="3D DenseNet-121 Classification",
        save_path=os.path.join(plot_dir, "cls_training_curves.png"),
    )
    print(f"Saved 3D DenseNet-121 checkpoint to {ckpt_path}")

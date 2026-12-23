"""End-to-end CLI pipeline: Download LIDC-IDRI -> Preprocess -> Train 3D U-Net -> Train 3D DenseNet-121."""

import argparse
import json
import os
import random
import sys
import numpy as np
import pandas as pd
import torch
import yaml

# Ensure repository root is on sys.path when invoked as `python scripts/run_pipeline.py`
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.preprocessing.lidc_downloader import download_lidc_subset
from src.preprocessing.prepare_dataset import prepare_nifti_dataset
from src.training.train_cls import train_classification
from src.training.train_seg import train_segmentation
from src.utils.splits import split_patients


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D Lung Nodule Segmentation & Classification Pipeline")
    parser.add_argument("--config", type=str, default=os.path.join(REPO_ROOT, "configs", "default.yaml"))
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "prepare", "seg", "cls"],
        help="Pipeline stage to run (use 'prepare' once, then 'seg'/'cls' repeatedly without re-downloading)",
    )
    parser.add_argument("--num-scans", type=int, default=None, help="Override number of LIDC-IDRI scans to download")
    parser.add_argument("--start-idx", type=int, default=0, help="Start index in TCIA CT series list")
    parser.add_argument("--epochs-seg", type=int, default=None, help="Override segmentation epochs")
    parser.add_argument("--epochs-cls", type=int, default=None, help="Override classification epochs")
    parser.add_argument("--raw-dir", type=str, default=None, help="Directory for raw DICOM/XML downloads")
    parser.add_argument("--processed-dir", type=str, default=None, help="Directory for processed NIfTI/CSV outputs")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory for MONAI PersistentDataset disk cache")
    parser.add_argument("--out-dir", type=str, default="checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--plot-dir", type=str, default="outputs", help="Directory to save plots and JSON metrics")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible splits and training")
    parser.add_argument("--delete-raw", action="store_true", help="Delete raw DICOM folders after NIfTI export")
    parser.add_argument("--resume", action="store_true", help="Resume training from last_*.pth checkpoints")
    parser.add_argument("--resplit", action="store_true", help="Recompute and overwrite splits.json")
    return parser.parse_args()


def load_or_create_splits(
    seg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    processed_dir: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    resplit: bool = False,
):
    splits_path = os.path.join(processed_dir, "splits.json")
    if os.path.exists(splits_path) and not resplit:
        with open(splits_path, "r", encoding="utf-8") as f:
            s = json.load(f)
        print(
            f"[Splits] Loaded {splits_path} -> Train: {len(s['train'])}, "
            f"Val: {len(s['val'])}, Test: {len(s['test'])}"
        )
        return s["train"], s["val"], s["test"]

    train_pids, val_pids, test_pids = split_patients(
        seg_df=seg_df,
        cls_df=cls_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    os.makedirs(processed_dir, exist_ok=True)
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "train": train_pids, "val": val_pids, "test": test_pids}, f, indent=2)
    print(
        f"[Splits] Saved {splits_path} -> Train: {len(train_pids)}, "
        f"Val: {len(val_pids)}, Test: {len(test_pids)}"
    )
    return train_pids, val_pids, test_pids


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    split_cfg = cfg.get("splits", {"train_split": 0.7, "val_split": 0.15, "test_split": 0.15})
    seg_cfg = cfg["segmentation"]
    cls_cfg = cfg["classification"]

    seed = args.seed if args.seed is not None else int(data_cfg.get("seed", 42))
    seed_everything(seed)

    num_scans = args.num_scans if args.num_scans is not None else data_cfg["num_scans"]
    raw_dir = args.raw_dir or data_cfg["raw_dir"]
    processed_dir = args.processed_dir or data_cfg["processed_dir"]
    cache_dir = args.cache_dir if args.cache_dir is not None else data_cfg.get("cache_dir")
    delete_raw = args.delete_raw or bool(data_cfg.get("delete_raw", False))
    epochs_seg = args.epochs_seg if args.epochs_seg is not None else seg_cfg["epochs"]
    epochs_cls = args.epochs_cls if args.epochs_cls is not None else cls_cfg["epochs"]

    seg_csv = os.path.join(processed_dir, "seg_metadata.csv")
    cls_csv = os.path.join(processed_dir, "cls_metadata.csv")

    if args.mode in ("all", "prepare"):
        scans = download_lidc_subset(
            raw_dir=raw_dir,
            num_scans=num_scans,
            start_idx=args.start_idx,
            collection=data_cfg["collection"],
            modality=data_cfg["modality"],
        )
        seg_df, cls_df = prepare_nifti_dataset(
            scans=scans,
            processed_dir=processed_dir,
            consensus_level=data_cfg["consensus_level"],
            benign_max=data_cfg["benign_max_malignancy"],
            malignant_min=data_cfg["malignant_min_malignancy"],
            raw_dir=raw_dir,
            delete_raw=delete_raw,
        )
    else:
        if not (os.path.exists(seg_csv) and os.path.exists(cls_csv)):
            raise FileNotFoundError(
                f"Metadata CSVs not found in {processed_dir}. Run with --mode prepare first."
            )
        seg_df = pd.read_csv(seg_csv)
        cls_df = pd.read_csv(cls_csv)
        print(f"Loaded {len(seg_df)} scans and {len(cls_df)} nodules from {processed_dir}.")

    if args.mode == "prepare":
        return

    train_pids, val_pids, test_pids = load_or_create_splits(
        seg_df=seg_df,
        cls_df=cls_df,
        processed_dir=processed_dir,
        train_ratio=float(split_cfg["train_split"]),
        val_ratio=float(split_cfg["val_split"]),
        test_ratio=float(split_cfg["test_split"]),
        seed=seed,
        resplit=args.resplit,
    )

    if args.mode in ("all", "seg"):
        train_segmentation(
            seg_df=seg_df,
            out_dir=args.out_dir,
            target_spacing=tuple(prep_cfg["target_spacing"]),
            hu_min=prep_cfg["hu_min"],
            hu_max=prep_cfg["hu_max"],
            patch_size=tuple(seg_cfg["patch_size"]),
            batch_size=seg_cfg["batch_size"],
            num_workers=int(seg_cfg.get("num_workers", 2)),
            epochs=epochs_seg,
            lr=seg_cfg["lr"],
            weight_decay=seg_cfg["weight_decay"],
            val_interval=seg_cfg["val_interval"],
            patience=int(seg_cfg.get("patience", 10)),
            loss_type=str(seg_cfg.get("loss_type", "dice_focal")),
            use_lung_mask=bool(seg_cfg.get("use_lung_mask", True)),
            lung_hu_threshold=float(seg_cfg.get("lung_hu_threshold", -320.0)),
            num_samples=int(seg_cfg.get("num_samples", 4)),
            pos_weight=int(seg_cfg.get("pos_weight", 3)),
            neg_weight=int(seg_cfg.get("neg_weight", 1)),
            train_pids=train_pids,
            val_pids=val_pids,
            test_pids=test_pids,
            cache_dir=cache_dir,
            resume=args.resume,
            plot_dir=args.plot_dir,
        )

    if args.mode in ("all", "cls"):
        train_classification(
            cls_df=cls_df,
            processed_dir=processed_dir,
            out_dir=args.out_dir,
            train_pids=train_pids,
            val_pids=val_pids,
            test_pids=test_pids,
            roi_size=cls_cfg["roi_size"],
            target_spacing=tuple(prep_cfg["target_spacing"]),
            jitter_voxels=int(cls_cfg.get("jitter_voxels", 3)),
            hu_min=prep_cfg["hu_min"],
            hu_max=prep_cfg["hu_max"],
            batch_size=cls_cfg["batch_size"],
            num_workers=int(cls_cfg.get("num_workers", 2)),
            epochs=epochs_cls,
            lr=cls_cfg["lr"],
            weight_decay=cls_cfg["weight_decay"],
            label_smoothing=float(cls_cfg.get("label_smoothing", 0.05)),
            patience=int(cls_cfg.get("patience", 12)),
            resume=args.resume,
            plot_dir=args.plot_dir,
        )


if __name__ == "__main__":
    main()

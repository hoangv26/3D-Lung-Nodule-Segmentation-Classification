"""End-to-end CLI pipeline: Download LIDC-IDRI -> Preprocess -> Train 3D U-Net -> Train 3D DenseNet-121."""

import argparse
import os
import sys
import yaml

# Ensure repository root is on sys.path when invoked as `python scripts/run_pipeline.py`
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.preprocessing.lidc_downloader import download_lidc_subset
from src.preprocessing.prepare_dataset import prepare_nifti_dataset
from src.training.train_cls import train_classification
from src.training.train_seg import train_segmentation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D Lung Nodule Segmentation & Classification Pipeline")
    parser.add_argument("--config", type=str, default=os.path.join(REPO_ROOT, "configs", "default.yaml"))
    parser.add_argument("--num-scans", type=int, default=None, help="Override number of LIDC-IDRI scans to download")
    parser.add_argument("--start-idx", type=int, default=0, help="Start index in TCIA CT series list")
    parser.add_argument("--epochs-seg", type=int, default=None, help="Override segmentation epochs")
    parser.add_argument("--epochs-cls", type=int, default=None, help="Override classification epochs")
    parser.add_argument("--raw-dir", type=str, default=None, help="Directory for raw DICOM/XML downloads")
    parser.add_argument("--processed-dir", type=str, default=None, help="Directory for processed NIfTI/CSV outputs")
    parser.add_argument("--out-dir", type=str, default="checkpoints", help="Directory to save model checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    seg_cfg = cfg["segmentation"]
    cls_cfg = cfg["classification"]

    num_scans = args.num_scans if args.num_scans is not None else data_cfg["num_scans"]
    raw_dir = args.raw_dir or data_cfg["raw_dir"]
    processed_dir = args.processed_dir or data_cfg["processed_dir"]
    epochs_seg = args.epochs_seg if args.epochs_seg is not None else seg_cfg["epochs"]
    epochs_cls = args.epochs_cls if args.epochs_cls is not None else cls_cfg["epochs"]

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
    )
    print(f"Prepared {len(seg_df)} scans for segmentation and {len(cls_df)} nodules for classification.")

    train_pids, val_pids = train_segmentation(
        seg_df=seg_df,
        out_dir=args.out_dir,
        target_spacing=tuple(prep_cfg["target_spacing"]),
        hu_min=prep_cfg["hu_min"],
        hu_max=prep_cfg["hu_max"],
        patch_size=tuple(seg_cfg["patch_size"]),
        batch_size=seg_cfg["batch_size"],
        epochs=epochs_seg,
        lr=seg_cfg["lr"],
        weight_decay=seg_cfg["weight_decay"],
        val_interval=seg_cfg["val_interval"],
        train_split=seg_cfg["train_split"],
    )

    train_classification(
        cls_df=cls_df,
        processed_dir=processed_dir,
        out_dir=args.out_dir,
        train_pids=train_pids,
        val_pids=val_pids,
        roi_size=cls_cfg["roi_size"],
        hu_min=prep_cfg["hu_min"],
        hu_max=prep_cfg["hu_max"],
        batch_size=cls_cfg["batch_size"],
        epochs=epochs_cls,
        lr=cls_cfg["lr"],
        weight_decay=cls_cfg["weight_decay"],
    )


if __name__ == "__main__":
    main()

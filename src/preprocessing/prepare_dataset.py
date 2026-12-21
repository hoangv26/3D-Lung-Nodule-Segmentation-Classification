"""Convert raw LIDC-IDRI DICOM volumes and XML annotations into NIfTI + CSV metadata."""

import os
import shutil
from typing import List, Optional, Tuple
import nibabel as nib
import numpy as np
import pandas as pd

from src.preprocessing.lidc_downloader import patch_pylidc_compat


def _cleanup_scan_raw_files(raw_dir: str, scan) -> None:
    """Remove raw DICOM directory and patient symlink tree for a processed scan."""
    series_dir = os.path.join(raw_dir, scan.series_instance_uid)
    patient_dir = os.path.join(raw_dir, scan.patient_id)
    if os.path.isdir(series_dir):
        shutil.rmtree(series_dir, ignore_errors=True)
    if os.path.isdir(patient_dir):
        shutil.rmtree(patient_dir, ignore_errors=True)


def prepare_nifti_dataset(
    scans: list,
    processed_dir: str,
    consensus_level: float = 0.5,
    benign_max: float = 2.5,
    malignant_min: float = 3.5,
    raw_dir: Optional[str] = None,
    delete_raw: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Export 3D CT volumes, consensus nodule masks, and nodule classification metadata.

    Supports incremental batching: if seg_metadata.csv / cls_metadata.csv already exist
    in processed_dir, existing patients are preserved and skipped.
    """
    patch_pylidc_compat()
    from pylidc.utils import consensus

    os.makedirs(processed_dir, exist_ok=True)
    seg_csv_path = os.path.join(processed_dir, "seg_metadata.csv")
    cls_csv_path = os.path.join(processed_dir, "cls_metadata.csv")

    seg_records: List[dict] = []
    cls_records: List[dict] = []
    existing_pids = set()

    if os.path.exists(seg_csv_path):
        old_seg = pd.read_csv(seg_csv_path)
        seg_records = old_seg.to_dict(orient="records")
        existing_pids = set(old_seg["patient_id"].astype(str).tolist())
    if os.path.exists(cls_csv_path):
        old_cls = pd.read_csv(cls_csv_path)
        cls_records = old_cls.to_dict(orient="records")

    new_count = 0
    for scan in scans:
        pid = str(scan.patient_id)
        if pid in existing_pids:
            print(f"[Prepare] Skipping already processed patient {pid}")
            if delete_raw and raw_dir:
                _cleanup_scan_raw_files(raw_dir, scan)
            continue

        nods = scan.cluster_annotations()
        if len(nods) == 0:
            if delete_raw and raw_dir:
                _cleanup_scan_raw_files(raw_dir, scan)
            continue

        vol = scan.to_volume().astype(np.float32)
        full_mask = np.zeros(vol.shape, dtype=np.uint8)
        sx = float(scan.pixel_spacing)
        sy = float(scan.pixel_spacing)
        sz = float(scan.slice_thickness)

        for n_idx, cluster in enumerate(nods):
            cmask, cbbox, _ = consensus(cluster, clevel=consensus_level)
            full_mask[cbbox] = np.maximum(full_mask[cbbox], cmask.astype(np.uint8))

            avg_mal = float(np.mean([ann.malignancy for ann in cluster]))
            if avg_mal <= benign_max:
                label = 0
            elif avg_mal >= malignant_min:
                label = 1
            else:
                label = -1

            cx = (cbbox[0].start + cbbox[0].stop) // 2
            cy = (cbbox[1].start + cbbox[1].stop) // 2
            cz = (cbbox[2].start + cbbox[2].stop) // 2

            cls_records.append({
                "patient_id": pid,
                "nodule_idx": n_idx,
                "cx": cx,
                "cy": cy,
                "cz": cz,
                "spacing_x": sx,
                "spacing_y": sy,
                "spacing_z": sz,
                "avg_malignancy": avg_mal,
                "label": label,
            })

        affine = np.diag([sx, sy, sz, 1.0])
        vol_path = os.path.join(processed_dir, f"{pid}_vol.nii.gz")
        mask_path = os.path.join(processed_dir, f"{pid}_mask.nii.gz")

        nib.save(nib.Nifti1Image(vol, affine), vol_path)
        nib.save(nib.Nifti1Image(full_mask, affine), mask_path)

        seg_records.append({
            "patient_id": pid,
            "image": vol_path,
            "label": mask_path,
        })
        existing_pids.add(pid)
        new_count += 1

        if delete_raw and raw_dir:
            _cleanup_scan_raw_files(raw_dir, scan)

    seg_df = pd.DataFrame(seg_records)
    cls_df = pd.DataFrame(cls_records)
    seg_df.to_csv(seg_csv_path, index=False)
    cls_df.to_csv(cls_csv_path, index=False)
    print(f"[Prepare] Added {new_count} new scans (total: {len(seg_df)} scans, {len(cls_df)} nodules).")
    return seg_df, cls_df

"""Convert raw LIDC-IDRI DICOM volumes and XML annotations into NIfTI + CSV metadata."""

import os
from typing import List, Tuple
import nibabel as nib
import numpy as np
import pandas as pd

from src.preprocessing.lidc_downloader import patch_pylidc_compat


def prepare_nifti_dataset(
    scans: list,
    processed_dir: str,
    consensus_level: float = 0.5,
    benign_max: float = 2.5,
    malignant_min: float = 3.5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Export 3D CT volumes, consensus nodule masks, and nodule classification metadata."""
    patch_pylidc_compat()
    from pylidc.utils import consensus

    os.makedirs(processed_dir, exist_ok=True)
    seg_records: List[dict] = []
    cls_records: List[dict] = []

    for scan in scans:
        nods = scan.cluster_annotations()
        if len(nods) == 0:
            continue

        vol = scan.to_volume().astype(np.float32)
        full_mask = np.zeros(vol.shape, dtype=np.uint8)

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
                "patient_id": scan.patient_id,
                "nodule_idx": n_idx,
                "cx": cx,
                "cy": cy,
                "cz": cz,
                "avg_malignancy": avg_mal,
                "label": label,
            })

        affine = np.diag([
            float(scan.pixel_spacing),
            float(scan.pixel_spacing),
            float(scan.slice_thickness),
            1.0,
        ])
        vol_path = os.path.join(processed_dir, f"{scan.patient_id}_vol.nii.gz")
        mask_path = os.path.join(processed_dir, f"{scan.patient_id}_mask.nii.gz")

        nib.save(nib.Nifti1Image(vol, affine), vol_path)
        nib.save(nib.Nifti1Image(full_mask, affine), mask_path)

        seg_records.append({
            "patient_id": scan.patient_id,
            "image": vol_path,
            "label": mask_path,
        })

    seg_df = pd.DataFrame(seg_records)
    cls_df = pd.DataFrame(cls_records)
    seg_df.to_csv(os.path.join(processed_dir, "seg_metadata.csv"), index=False)
    cls_df.to_csv(os.path.join(processed_dir, "cls_metadata.csv"), index=False)
    return seg_df, cls_df

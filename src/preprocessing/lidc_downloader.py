"""Download LIDC-IDRI CT series via TCIA and configure pylidc compatibility."""

import configparser
import os
import numpy as np


def patch_pylidc_compat() -> None:
    """Apply Python 3.12+ and NumPy 2.x compatibility patches before importing pylidc."""
    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser

    for attr, val in [("int", int), ("float", float), ("bool", bool)]:
        if not hasattr(np, attr):
            setattr(np, attr, val)


def configure_pylidcrc(raw_dir: str) -> None:
    """Write ~/.pylidcrc pointing to raw_dir so pylidc locates DICOM/XML files."""
    config_path = os.path.expanduser("~/.pylidcrc")
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(f"[dicom]\npath = {os.path.abspath(raw_dir)}\nwarn = True\n")


def download_lidc_subset(
    raw_dir: str,
    num_scans: int = 20,
    start_idx: int = 0,
    collection: str = "LIDC-IDRI",
    modality: str = "CT",
):
    """Download a batch of CT series from TCIA and return matching pylidc Scan objects."""
    from tcia_utils import nbia

    os.makedirs(raw_dir, exist_ok=True)
    configure_pylidcrc(raw_dir)

    series_data = nbia.getSeries(collection=collection, modality=modality)
    end_idx = min(start_idx + num_scans, len(series_data))
    batch = series_data[start_idx:end_idx]
    print(f"Downloading {len(batch)} CT series ({start_idx}:{end_idx} of {len(series_data)}) to {raw_dir}...")
    nbia.downloadSeries(batch, path=raw_dir)

    patch_pylidc_compat()
    import pylidc as pl

    downloaded_uids = [
        d
        for d in os.listdir(raw_dir)
        if os.path.isdir(os.path.join(raw_dir, d)) and not d.startswith("LIDC-IDRI-")
    ]
    scans = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid.in_(downloaded_uids)).all()

    # Create symlinks matching pylidc's expected <PatientID>/<StudyUID>/<SeriesUID> hierarchy
    for scan in scans:
        src = os.path.abspath(os.path.join(raw_dir, scan.series_instance_uid))
        dst = os.path.abspath(
            os.path.join(raw_dir, scan.patient_id, scan.study_instance_uid, scan.series_instance_uid)
        )
        if os.path.exists(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst)

    print(f"Matched {len(scans)} downloaded scans with pylidc annotations.")
    return scans

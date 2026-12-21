"""Deterministic, leak-free patient-level Train / Val / Test split."""

from typing import List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


def _patient_strata(seg_df: pd.DataFrame, cls_df: pd.DataFrame) -> List[int]:
    """Assign each patient a binary stratification tag (1 if any malignant nodule, else 0)."""
    mal_pids = set()
    if cls_df is not None and len(cls_df) > 0 and "label" in cls_df.columns:
        mal_pids = set(cls_df.loc[cls_df["label"] == 1, "patient_id"].astype(str).tolist())
    return [1 if str(pid) in mal_pids else 0 for pid in seg_df["patient_id"].astype(str)]


def split_patients(
    seg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Split patient IDs into train / val / test sets without data leakage.

    Falls back gracefully on very small subsets where stratification is infeasible.
    """
    pids = seg_df["patient_id"].astype(str).drop_duplicates().tolist()
    n = len(pids)
    if n < 2:
        raise ValueError("Need at least 2 scans to create train/val splits.")

    total = train_ratio + val_ratio + test_ratio
    train_ratio, val_ratio, test_ratio = train_ratio / total, val_ratio / total, test_ratio / total

    pid_df = pd.DataFrame({"patient_id": pids})
    strata = _patient_strata(pid_df, cls_df)
    can_stratify = min(strata.count(0), strata.count(1)) >= 2

    if n < 6 or test_ratio <= 0.0:
        # Small dataset: use train/val only so val has meaningful samples
        val_size = max(1, int(round(n * (val_ratio + test_ratio))))
        val_size = min(val_size, n - 1)
        tr_pids, va_pids = train_test_split(
            pids,
            test_size=val_size,
            random_state=seed,
            shuffle=True,
            stratify=strata if can_stratify and val_size >= 2 else None,
        )
        return list(tr_pids), list(va_pids), []

    holdout_ratio = val_ratio + test_ratio
    tr_pids, holdout_pids, tr_s, ho_s = train_test_split(
        pids,
        strata,
        test_size=holdout_ratio,
        random_state=seed,
        shuffle=True,
        stratify=strata if can_stratify else None,
    )

    rel_test = test_ratio / holdout_ratio
    can_stratify_ho = len(holdout_pids) >= 4 and min(ho_s.count(0), ho_s.count(1)) >= 2
    va_pids, te_pids = train_test_split(
        holdout_pids,
        test_size=rel_test,
        random_state=seed,
        shuffle=True,
        stratify=ho_s if can_stratify_ho else None,
    )
    return list(tr_pids), list(va_pids), list(te_pids)

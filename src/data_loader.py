from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import pandas as pd
from datasets import load_dataset

DATASET_NAME = "shmuhammad/AfriSenti-twitter-sentiment"
DATASET_CONFIG = "amh"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Fallback mapping documented for AfriSenti when ClassLabel metadata is unavailable.
DEFAULT_LABEL_MAP: Dict[int, str] = {
    0: "positive",
    1: "negative",
    2: "neutral",
}

SPLIT_ALIASES: Dict[str, str] = {
    "train": "train",
    "validation": "val",
    "val": "val",
    "dev": "val",
    "test": "test",
}


def _configure_windows_utf8_stdout() -> None:
    """Ensure UTF-8 output on Windows consoles when printing Ge'ez script."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _resolve_label_map(dataset_split) -> Dict[int, str]:
    """Extract integer-to-name label mapping from a Hugging Face dataset split."""
    label_feature = dataset_split.features.get("label") if hasattr(dataset_split, "features") else None
    if label_feature is not None and hasattr(label_feature, "names") and label_feature.names:
        return {idx: str(name) for idx, name in enumerate(label_feature.names)}
    return dict(DEFAULT_LABEL_MAP)


def _print_split_summary(splits: Dict[str, pd.DataFrame]) -> None:
    """Print row counts and per-label counts for each dataset split."""
    _configure_windows_utf8_stdout()
    print("=== AfriSenti Amharic (amh) Split Summary ===")
    total_rows = 0
    for split_name, df in splits.items():
        total_rows += len(df)
        print(f"\nSplit: {split_name} | Rows: {len(df)}")
        if "label_name" in df.columns:
            counts = df["label_name"].value_counts(dropna=False)
        elif "label" in df.columns:
            counts = df["label"].value_counts(dropna=False)
        else:
            print("  (No label column found)")
            continue

        for label_val, count in counts.items():
            pct = (count / len(df) * 100.0) if len(df) > 0 else 0.0
            print(f"  - {label_val}: {count} ({pct:.1f}%)")
    print(f"\nTotal rows across splits: {total_rows}")


def load_afrisenti_amh(
    output_dir: str | Path | None = None,
    force_download: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Load Amharic AfriSenti splits (train/val/test), save to CSV, and print summary.

    Args:
        output_dir: Directory where ``train.csv``, ``val.csv``, and ``test.csv``
            are saved. Defaults to ``<project_root>/data/processed``.
        force_download: If True, re-download from Hugging Face even if processed
            CSV files already exist on disk.

    Returns:
        Dictionary mapping ``"train"``, ``"val"``, and ``"test"`` to DataFrames.
    """
    processed_dir = Path(output_dir) if output_dir is not None else DEFAULT_PROCESSED_DIR
    processed_dir.mkdir(parents=True, exist_ok=True)

    expected_splits = ("train", "val", "test")
    cached_paths = {split: processed_dir / f"{split}.csv" for split in expected_splits}

    if not force_download and all(path.exists() for path in cached_paths.values()):
        splits = {
            split: pd.read_csv(path, encoding="utf-8")
            for split, path in cached_paths.items()
        }
        print(f"Loaded processed CSV splits from: {processed_dir}")
        _print_split_summary(splits)
        return splits

    print(f"Downloading '{DATASET_NAME}' (config='{DATASET_CONFIG}') from Hugging Face...")
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, trust_remote_code=True)

    splits: Dict[str, pd.DataFrame] = {}
    for raw_split_name, hf_split in dataset.items():
        canonical_name = SPLIT_ALIASES.get(raw_split_name, raw_split_name)
        df = hf_split.to_pandas()

        label_map = _resolve_label_map(hf_split)
        if "label" in df.columns:
            # Handle either integer class IDs or pre-mapped string labels cleanly.
            if pd.api.types.is_numeric_dtype(df["label"]):
                df["label_name"] = df["label"].map(label_map).fillna(df["label"].astype(str))
            else:
                df["label_name"] = df["label"].astype(str)

        out_path = processed_dir / f"{canonical_name}.csv"
        df.to_csv(out_path, index=False, encoding="utf-8")
        splits[canonical_name] = df
        print(f"Saved {canonical_name} split to: {out_path}")

    _print_split_summary(splits)
    return splits


if __name__ == "__main__":
    load_afrisenti_amh()

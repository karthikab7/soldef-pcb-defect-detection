"""Canonical dataset locations.

Every phase resolves paths through here so the 1.2 GB raw dataset exists
once on disk. data/raw/SolDef_AI is a symlink into the extracted archive.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

RAW_ROOT = REPO_ROOT / "data" / "raw" / "SolDef_AI"
LABELED_DIR = RAW_ROOT / "Labeled"
DATASET_DIR = RAW_ROOT / "Dataset"

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

REGISTRY = REPO_ROOT / "EXPERIMENT_REGISTRY.csv"


def require_raw() -> None:
    if not LABELED_DIR.is_dir():
        raise FileNotFoundError(
            f"{LABELED_DIR} missing. See data/README.md for how to obtain the dataset."
        )

"""Data ingestion, preparation, and leakage-free split generation."""

from majo.data.download import download_dataset, download_file
from majo.data.prepare import PROCESSED_COLUMNS, load_prepared_dataset, prepare_dataset
from majo.data.splits import (
    build_lofo_strict_folds,
    build_lofo_tutor_family_folds,
    build_unseen_conversation_folds,
    create_splits,
    iter_inner_cv_indices,
    load_splits,
    save_splits,
)

__all__ = [
    "PROCESSED_COLUMNS",
    "build_lofo_strict_folds",
    "build_lofo_tutor_family_folds",
    "build_unseen_conversation_folds",
    "create_splits",
    "download_dataset",
    "download_file",
    "iter_inner_cv_indices",
    "load_prepared_dataset",
    "load_splits",
    "prepare_dataset",
    "save_splits",
]

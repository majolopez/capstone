"""Leakage-free conversation-grouped and LOFO tutor-family split generation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from majo.config import ExperimentConfig, load_config
from majo.data.prepare import load_prepared_dataset
from majo.methods.base import LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME, UNSEEN_REGIME

logger = logging.getLogger(__name__)


def _can_stratify_groups(y: pd.Series, groups: pd.Series, n_splits: int) -> bool:
    """Return True if every class in `y` spans at least `n_splits` distinct groups."""
    group_counts = (
        pd.DataFrame({"y": y.astype(str), "g": groups.astype(str)})
        .groupby("y")["g"]
        .nunique()
    )
    return len(group_counts) >= 2 and bool((group_counts >= n_splits).all())


def build_unseen_conversation_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build k folds grouped strictly by `conversation_id` (zero conversation leakage)."""
    unique_convs = df["conversation_id"].nunique()
    if unique_convs < n_splits:
        raise ValueError(
            f"Cannot build {n_splits} conversation folds from only {unique_convs} unique conversations."
        )

    groups = df["conversation_id"].astype(str)
    composite_target = (
        df["revealing_answer"].astype(str) + "__" + df["providing_guidance"].astype(str)
    )

    if _can_stratify_groups(composite_target, groups, n_splits):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(df, composite_target, groups=groups)
    elif _can_stratify_groups(df["providing_guidance"], groups, n_splits):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(df, df["providing_guidance"].astype(str), groups=groups)
    else:
        # Deterministic conversation-level shuffle prior to GroupKFold fallback
        rng = np.random.default_rng(seed)
        conv_ids = np.array(sorted(groups.unique()))
        rng.shuffle(conv_ids)
        conv_rank = {cid: idx for idx, cid in enumerate(conv_ids)}
        ordered_idx = np.argsort([conv_rank[c] for c in groups])
        gkf = GroupKFold(n_splits=n_splits)
        split_iter = (
            (ordered_idx[tr], ordered_idx[te])
            for tr, te in gkf.split(ordered_idx, groups=groups.iloc[ordered_idx])
        )

    folds: list[dict[str, Any]] = []
    seen_test_rows: set[str] = set()
    seen_test_convs: set[str] = set()

    for fold_idx, (train_idx, test_idx) in enumerate(split_iter):
        train_slice = df.iloc[train_idx]
        test_slice = df.iloc[test_idx]

        train_row_ids = sorted(train_slice["row_id"].astype(str).tolist())
        test_row_ids = sorted(test_slice["row_id"].astype(str).tolist())
        train_convs = sorted(train_slice["conversation_id"].astype(str).unique().tolist())
        test_convs = sorted(test_slice["conversation_id"].astype(str).unique().tolist())

        # Strict leakage assertions
        assert set(train_convs).isdisjoint(test_convs), (
            f"Conversation leakage in conv_fold_{fold_idx}!"
        )
        assert set(train_row_ids).isdisjoint(test_row_ids), (
            f"Row leakage in conv_fold_{fold_idx}!"
        )

        seen_test_rows.update(test_row_ids)
        seen_test_convs.update(test_convs)

        folds.append(
            {
                "fold_id": f"conv_fold_{fold_idx}",
                "train_row_ids": train_row_ids,
                "test_row_ids": test_row_ids,
                "train_conversations": train_convs,
                "test_conversations": test_convs,
            }
        )

    all_rows = set(df["row_id"].astype(str))
    all_convs = set(df["conversation_id"].astype(str))
    assert seen_test_rows == all_rows, "Unseen conversation folds must partition all row_ids."
    assert seen_test_convs == all_convs, "Unseen conversation folds must partition all conversations."

    return folds


def build_lofo_tutor_family_folds(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build Leave-One-Family-Out (LOFO) folds holding out one tutor family per fold."""
    families = sorted(df["tutor_family"].astype(str).unique().tolist())
    if len(families) < 2:
        raise ValueError(f"Need at least 2 tutor families for LOFO splits, found {families}.")

    folds: list[dict[str, Any]] = []
    seen_test_rows: set[str] = set()

    for family in families:
        test_mask = df["tutor_family"].astype(str) == family
        train_slice = df.loc[~test_mask]
        test_slice = df.loc[test_mask]

        train_row_ids = sorted(train_slice["row_id"].astype(str).tolist())
        test_row_ids = sorted(test_slice["row_id"].astype(str).tolist())
        train_families = sorted(train_slice["tutor_family"].astype(str).unique().tolist())
        test_tutors = sorted(test_slice["tutor_id"].astype(str).unique().tolist())

        assert family not in train_families, f"Held-out family {family!r} leaked into train_families!"
        assert set(train_row_ids).isdisjoint(test_row_ids), f"Row leakage in lofo_{family}!"

        seen_test_rows.update(test_row_ids)

        folds.append(
            {
                "fold_id": f"lofo_{family}",
                "held_out_family": family,
                "train_row_ids": train_row_ids,
                "test_row_ids": test_row_ids,
                "train_families": train_families,
                "test_tutors": test_tutors,
            }
        )

    all_rows = set(df["row_id"].astype(str))
    assert seen_test_rows == all_rows, "LOFO folds must partition all row_ids."

    return folds


def build_lofo_strict_folds(
    df: pd.DataFrame,
    unseen_folds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build family x conversation outer splits with no shared conversation or tutor family.

    For each held-out family F and each conversation fold k of `unseen_folds`:
    test = rows of family F in the conversations of fold k;
    train = rows of every other family in the conversations outside fold k.
    Test sets across all (F, k) pairs partition the dataset, so every row is predicted once.
    """
    families = sorted(df["tutor_family"].astype(str).unique().tolist())
    if len(families) < 2:
        raise ValueError(f"Need at least 2 tutor families for LOFO splits, found {families}.")

    row_ids = df["row_id"].astype(str)
    conv_ids = df["conversation_id"].astype(str)
    fam_ids = df["tutor_family"].astype(str)

    folds: list[dict[str, Any]] = []
    seen_test_rows: list[str] = []

    for family in families:
        is_family = fam_ids == family
        for conv_fold_idx, conv_fold in enumerate(unseen_folds):
            test_convs = set(conv_fold["test_conversations"])
            in_test_convs = conv_ids.isin(test_convs)

            test_slice = df.loc[is_family & in_test_convs]
            train_slice = df.loc[~is_family & ~in_test_convs]
            if test_slice.empty or train_slice.empty:
                raise ValueError(
                    f"Empty lofo_strict split for family={family!r}, conv_fold={conv_fold_idx}."
                )

            train_row_ids = sorted(row_ids.loc[train_slice.index].tolist())
            test_row_ids = sorted(row_ids.loc[test_slice.index].tolist())
            train_convs = sorted(conv_ids.loc[train_slice.index].unique().tolist())
            test_split_convs = sorted(conv_ids.loc[test_slice.index].unique().tolist())
            train_families = sorted(fam_ids.loc[train_slice.index].unique().tolist())
            test_tutors = sorted(test_slice["tutor_id"].astype(str).unique().tolist())

            assert set(train_convs).isdisjoint(test_split_convs), (
                f"Conversation leakage in lofo_strict_{family}_conv{conv_fold_idx}!"
            )
            assert family not in train_families, (
                f"Held-out family {family!r} leaked into lofo_strict train_families!"
            )
            assert set(train_row_ids).isdisjoint(test_row_ids), (
                f"Row leakage in lofo_strict_{family}_conv{conv_fold_idx}!"
            )

            seen_test_rows.extend(test_row_ids)
            folds.append(
                {
                    "fold_id": f"lofo_strict_{family}_conv{conv_fold_idx}",
                    "held_out_family": family,
                    "conv_fold_id": str(conv_fold["fold_id"]),
                    "train_row_ids": train_row_ids,
                    "test_row_ids": test_row_ids,
                    "train_families": train_families,
                    "train_conversations": train_convs,
                    "test_conversations": test_split_convs,
                    "test_tutors": test_tutors,
                }
            )

    assert len(seen_test_rows) == len(set(seen_test_rows)), (
        "lofo_strict test sets must not overlap."
    )
    assert set(seen_test_rows) == set(row_ids), "lofo_strict folds must partition all row_ids."

    return folds


def iter_inner_cv_indices(
    train_df: pd.DataFrame,
    target_col: str,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return positional `(train_idx, val_idx)` pairs grouped strictly by `conversation_id`.

    Indices are positional (`0 .. len(train_df) - 1`) for direct use with `train_df.iloc[idx]`
    or aligned feature matrices `X[idx]`, and operate strictly inside `train_df` so held-out
    test conversations or LOFO tutor families never enter inner cross-validation.
    """
    if train_df.empty:
        raise ValueError("train_df must not be empty for inner CV.")
    if "conversation_id" not in train_df.columns:
        raise ValueError("train_df must contain a 'conversation_id' column.")
    if target_col not in train_df.columns:
        raise ValueError(f"target_col={target_col!r} not found in train_df.")

    groups = train_df["conversation_id"].astype(str).reset_index(drop=True)
    y = train_df[target_col].astype(str).reset_index(drop=True)
    n_unique_groups = int(groups.nunique())

    if n_unique_groups < 2:
        raise ValueError(
            f"Need at least 2 unique conversations in train_df for inner CV, found {n_unique_groups}."
        )

    effective_splits = min(n_splits, n_unique_groups)
    n_samples = len(train_df)
    dummy_x = np.arange(n_samples)

    if _can_stratify_groups(y, groups, effective_splits):
        splitter = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
        raw_splits = list(splitter.split(dummy_x, y, groups=groups))
    else:
        rng = np.random.default_rng(seed)
        unique_g = np.array(sorted(groups.unique()))
        rng.shuffle(unique_g)
        rank = {g: i for i, g in enumerate(unique_g)}
        order = np.argsort([rank[g] for g in groups])
        gkf = GroupKFold(n_splits=effective_splits)
        raw_splits = [
            (np.sort(order[tr]), np.sort(order[va]))
            for tr, va in gkf.split(order, groups=groups.iloc[order])
        ]

    # Verify zero conversation leakage in every inner split
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in raw_splits:
        tr_convs = set(groups.iloc[tr_idx].tolist())
        va_convs = set(groups.iloc[va_idx].tolist())
        assert tr_convs.isdisjoint(va_convs), "Conversation leakage detected in inner CV!"
        result.append((np.asarray(tr_idx, dtype=int), np.asarray(va_idx, dtype=int)))

    return result


def save_splits(splits: dict[str, Any], path: str | Path) -> Path:
    """Persist splits dictionary to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(splits, fh, indent=2, sort_keys=False)
    return out_path


def load_splits(path: str | Path) -> dict[str, Any]:
    """Load splits JSON file and verify top-level regimes exist."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Splits file not found: {in_path}")
    with in_path.open("r", encoding="utf-8") as fh:
        splits = json.load(fh)
    for required_key in (UNSEEN_REGIME, LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME):
        if required_key not in splits:
            raise ValueError(f"Splits file {in_path} missing required regime {required_key!r}.")
    return splits


def create_splits(
    config: ExperimentConfig,
    df: pd.DataFrame | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate all evaluation regimes and save to `data/processed/splits.json`."""
    dataset = df if df is not None else load_prepared_dataset(config.processed_dataset_path)
    out_path = Path(output_path) if output_path is not None else config.splits_path

    unseen_folds = build_unseen_conversation_folds(
        dataset,
        n_splits=config.n_conv_folds,
        seed=config.seed,
    )
    lofo_folds = build_lofo_tutor_family_folds(dataset)
    strict_folds = build_lofo_strict_folds(dataset, unseen_folds)

    splits: dict[str, Any] = {
        "metadata": {
            "seed": config.seed,
            "n_rows": int(len(dataset)),
            "n_conversations": int(dataset["conversation_id"].nunique()),
            "n_conv_folds": len(unseen_folds),
            "n_lofo_folds": len(lofo_folds),
            "n_lofo_strict_folds": len(strict_folds),
            "tutor_families": sorted(dataset["tutor_family"].astype(str).unique().tolist()),
        },
        UNSEEN_REGIME: unseen_folds,
        LOFO_OVERLAP_REGIME: lofo_folds,
        LOFO_STRICT_REGIME: strict_folds,
    }

    save_splits(splits, out_path)
    logger.info(
        "Saved splits (%d conversation folds, %d LOFO folds, %d strict LOFO folds) -> %s",
        len(unseen_folds),
        len(lofo_folds),
        len(strict_folds),
        out_path,
    )
    return splits


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate leakage-free conversation and LOFO tutor-family splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Optional override path for splits JSON.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    config = load_config(args.config)
    splits = create_splits(config, output_path=args.output_path)
    meta = splits["metadata"]
    print(
        f"Created splits: {meta['n_conv_folds']} unseen_conversations folds, "
        f"{meta['n_lofo_folds']} lofo_with_conversation_overlap folds and "
        f"{meta['n_lofo_strict_folds']} lofo_strict folds across {meta['n_rows']} rows."
    )


if __name__ == "__main__":
    main()

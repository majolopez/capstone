#!/usr/bin/env python3
"""Single-command pipeline orchestrator for local GPU and Hugging Face Jobs runs.

Executes the full MRBench evaluation pipeline in sequence with stage-level
checkpointing and optional Hub checkpoint sync:
    download -> prepare -> splits -> tfidf -> embeddings -> llm_judge
    -> evaluate -> figures -> report [-> optional HF Hub dataset upload]

With local GPU backends (`--embedding-backend local` and
`--judge-backend local_vllm|local_transformers`) and public ungated models,
no `HF_TOKEN` is required unless `--push-dataset-repo` is supplied.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from majo.config import ExperimentConfig, load_config
from majo.data.download import download_dataset
from majo.data.prepare import load_prepared_dataset, prepare_dataset
from majo.data.splits import create_splits, load_splits
from majo.evaluation.metrics import run_evaluation
from majo.methods.base import prediction_path
from majo.methods.embeddings import run_embeddings
from majo.methods.llm_judge import compute_prompt_hash, load_rubric, run_llm_judge
from majo.methods.tfidf import run_tfidf
from majo.reporting.figures import generate_figures
from majo.reporting.report import generate_report

logger = logging.getLogger("majo.hf_job")

LOCAL_JUDGE_BACKENDS = ("local_vllm", "local_transformers")
ALL_JUDGE_BACKENDS = ("hf_inference", "local_vllm", "local_transformers")
ALL_EMBEDDING_BACKENDS = ("hf_inference", "local")

PIPELINE_STAGES: tuple[str, ...] = (
    "download",
    "prepare",
    "splits",
    "tfidf",
    "embeddings",
    "llm_judge",
    "evaluate",
    "figures",
    "report",
)

SYNC_AFTER_STAGES: frozenset[str] = frozenset({"embeddings", "llm_judge", "report"})

EXPECTED_FIGURES: tuple[str, ...] = (
    "macro_f1_comparison.png",
    "lofo_family_heatmap.png",
    "confusion_matrices.png",
    "calibration_reliability.png",
    "cooccurrence_errors.png",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _banner(title: str) -> None:
    line = "=" * 72
    logger.info("\n%s\n%s\n%s", line, title, line)


def _run_stage(name: str, fn: Callable[[], Any]) -> tuple[Any, float]:
    _banner(f"[STAGE] {name}")
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    logger.info("[DONE] %s completed in %.2fs", name, elapsed)
    return result, elapsed


def checkpoint_manifest_path(config: ExperimentConfig) -> Path:
    """Return path to the persistent stage checkpoint manifest."""
    return config.paths.cache_dir / "pipeline_checkpoint.json"


def build_run_signature(plan: dict[str, Any]) -> dict[str, Any]:
    """Build the canonical top-level run signature stored in the checkpoint manifest."""
    return {
        "input_mode": plan["input_mode"],
        "embedding_backend": plan["embedding_backend"],
        "judge_backend": plan["judge_backend"],
        "judge_model": plan["judge_model"],
        "limit": plan["limit"],
    }


def build_stage_signature(config: ExperimentConfig, plan: dict[str, Any], stage: str) -> dict[str, Any]:
    """Return the configuration slice that determines whether `stage` remains valid.

    Scoping signatures per stage ensures changing e.g. `judge_model` invalidates
    `llm_judge`, `evaluate`, `figures`, and `report` while preserving earlier stages
    (`download`, `prepare`, `splits`, `tfidf`, `embeddings`), whereas changing
    `input_mode` invalidates all modeling and downstream evaluation stages.
    """
    if stage in ("download", "prepare"):
        return {}
    if stage == "splits":
        return {
            "seed": config.seed,
            "n_conv_folds": config.n_conv_folds,
            "regimes": list(config.regimes),
        }
    if stage == "tfidf":
        return {
            "input_mode": plan["input_mode"],
            "seed": config.seed,
            "regimes": list(config.regimes),
        }
    if stage == "embeddings":
        return {
            "input_mode": plan["input_mode"],
            "embedding_backend": plan["embedding_backend"],
            "embedding_model": plan["embedding_model"],
            "limit": plan["limit"],
            "seed": config.seed,
            "regimes": list(config.regimes),
        }
    if stage == "llm_judge":
        return {
            "input_mode": plan["input_mode"],
            "judge_backend": plan["judge_backend"],
            "judge_model": plan["judge_model"],
            "limit": plan["limit"],
            "regimes": list(config.regimes),
        }
    # evaluate, figures, report depend on the complete run signature
    return {
        **build_run_signature(plan),
        "embedding_model": plan["embedding_model"],
        "seed": config.seed,
        "n_bootstrap": config.n_bootstrap,
        "regimes": list(config.regimes),
    }


def expected_stage_outputs(config: ExperimentConfig, stage: str) -> list[Path]:
    """Return required output artifacts that must exist on disk to skip `stage`."""
    if stage == "download":
        return [config.raw_dataset_path]
    if stage == "prepare":
        return [config.processed_dataset_path]
    if stage == "splits":
        return [config.splits_path]
    if stage in ("tfidf", "embeddings", "llm_judge"):
        return [
            prediction_path(config.paths.predictions_dir, stage, regime, task)
            for regime in config.regimes
            for task in config.tasks
        ]
    if stage == "evaluate":
        return [config.paths.evaluation_dir / "overall_metrics.csv"]
    if stage == "figures":
        return [config.paths.figures_dir / name for name in EXPECTED_FIGURES]
    if stage == "report":
        return [config.paths.report_path]
    return []


def stage_outputs_exist(config: ExperimentConfig, stage: str) -> bool:
    """Return True if all expected output artifacts for `stage` exist and are non-empty."""
    paths = expected_stage_outputs(config, stage)
    if not paths:
        return True
    return all(p.exists() and p.is_file() and p.stat().st_size > 0 for p in paths)


def load_checkpoint_manifest(path: Path) -> dict[str, Any]:
    """Load existing checkpoint manifest, or return a fresh empty manifest."""
    if not path.exists():
        return {"version": 1, "updated_at": None, "run_signature": {}, "stages": {}}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("stages"), dict):
            raise ValueError("Invalid checkpoint manifest structure.")
        return data
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable checkpoint manifest %s (%s); starting fresh.", path, exc)
        return {"version": 1, "updated_at": None, "run_signature": {}, "stages": {}}


def save_checkpoint_manifest(manifest: dict[str, Any], path: Path) -> Path:
    """Atomically write checkpoint manifest to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = _utc_now_iso()
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
    tmp_path.replace(path)
    return path


def clear_checkpoints_from(manifest: dict[str, Any], from_stage: str) -> list[str]:
    """Remove checkpoints for `from_stage` and every subsequent pipeline stage."""
    if from_stage not in PIPELINE_STAGES:
        raise ValueError(f"Unknown from_stage={from_stage!r}. Expected one of {PIPELINE_STAGES}.")
    start_idx = PIPELINE_STAGES.index(from_stage)
    cleared: list[str] = []
    stages_map = manifest.setdefault("stages", {})
    for stage in PIPELINE_STAGES[start_idx:]:
        if stage in stages_map:
            del stages_map[stage]
            cleared.append(stage)
    return cleared


def should_skip_stage(
    config: ExperimentConfig,
    manifest: dict[str, Any],
    plan: dict[str, Any],
    stage: str,
) -> tuple[bool, str]:
    """Determine whether `stage` can be skipped using the checkpoint manifest."""
    entry = manifest.get("stages", {}).get(stage)
    if not isinstance(entry, dict) or entry.get("status") != "completed":
        return False, "not completed in checkpoint"

    expected_sig = build_stage_signature(config, plan, stage)
    recorded_sig = entry.get("stage_signature")
    if recorded_sig != expected_sig:
        return False, "run signature changed"

    if not stage_outputs_exist(config, stage):
        return False, "expected output artifact missing on disk"

    return True, "checkpoint valid and outputs present"


def resolve_runtime_plan(
    config: ExperimentConfig,
    *,
    embedding_backend: str | None = None,
    judge_backend: str | None = None,
    judge_model: str | None = None,
    input_mode: str | None = None,
    limit: int | None = None,
    concurrency: int | None = None,
    push_dataset_repo: str | None = None,
    resume: bool = True,
    force: bool = False,
    from_stage: str | None = None,
    sync_checkpoints: bool | None = None,
) -> dict[str, Any]:
    """Resolve effective backends, models, checkpoint policy, and token requirements."""
    eff_embedding_backend = embedding_backend or config.embedding_backend
    if eff_embedding_backend not in ALL_EMBEDDING_BACKENDS:
        raise ValueError(
            f"Invalid embedding_backend={eff_embedding_backend!r}. "
            f"Expected one of {ALL_EMBEDDING_BACKENDS}."
        )

    eff_judge_backend = judge_backend or config.judge_backend
    if eff_judge_backend not in ALL_JUDGE_BACKENDS:
        raise ValueError(
            f"Invalid judge_backend={eff_judge_backend!r}. Expected one of {ALL_JUDGE_BACKENDS}."
        )

    if from_stage is not None and from_stage not in PIPELINE_STAGES:
        raise ValueError(
            f"Invalid from_stage={from_stage!r}. Expected one of {PIPELINE_STAGES}."
        )

    if judge_model:
        eff_judge_model = judge_model
    elif eff_judge_backend in LOCAL_JUDGE_BACKENDS:
        eff_judge_model = config.local_judge_model
    else:
        eff_judge_model = config.hf_judge_model

    eff_input_mode = input_mode or config.input_mode
    if eff_input_mode not in ("with_context", "response_only"):
        raise ValueError(
            f"Invalid input_mode={eff_input_mode!r}. Expected 'with_context' or 'response_only'."
        )

    eff_concurrency = (
        int(concurrency)
        if concurrency is not None
        else (1 if eff_judge_backend in LOCAL_JUDGE_BACKENDS else config.judge_concurrency)
    )

    eff_resume = False if force else bool(resume)
    eff_sync_checkpoints = (
        bool(push_dataset_repo) if sync_checkpoints is None else bool(sync_checkpoints and push_dataset_repo)
    )

    needs_hf_token = (
        eff_embedding_backend == "hf_inference"
        or eff_judge_backend == "hf_inference"
        or bool(push_dataset_repo)
    )

    stages = list(PIPELINE_STAGES)
    if push_dataset_repo:
        stages.append("push_dataset_repo")

    return {
        "embedding_backend": eff_embedding_backend,
        "embedding_model": config.hf_embedding_model,
        "judge_backend": eff_judge_backend,
        "judge_model": eff_judge_model,
        "input_mode": eff_input_mode,
        "limit": limit,
        "concurrency": eff_concurrency,
        "push_dataset_repo": push_dataset_repo,
        "resume": eff_resume,
        "force": bool(force),
        "from_stage": from_stage,
        "sync_checkpoints": eff_sync_checkpoints,
        "requires_hf_token": needs_hf_token,
        "stages": stages,
    }


def _get_hf_api(api: Any | None = None, *, required: bool = True) -> Any | None:
    if api is not None:
        return api
    token = os.getenv("HF_TOKEN")
    if not token:
        if required:
            raise RuntimeError(
                "HF_TOKEN environment variable is required to access/upload results via "
                "--push-dataset-repo."
            )
        return None
    from huggingface_hub import HfApi

    return HfApi(token=token)


def _is_not_found_error(exc: Exception) -> bool:
    name = type(exc).__name__
    if name in ("RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError"):
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 404:
        return True
    msg = str(exc).lower()
    return "404" in msg or "repository not found" in msg or "not found" in msg


def pull_checkpoints_from_hub(
    config: ExperimentConfig,
    repo_id: str,
    api: Any | None = None,
) -> dict[str, Any]:
    """Pull existing `outputs/cache/` and `outputs/predictions/` from a Hub dataset repo.

    Gracefully returns `pulled=False` when the repo is missing (404), empty, or `HF_TOKEN`
    is absent so fresh HF Jobs never fail at startup.
    """
    manifest_file = checkpoint_manifest_path(config)
    if manifest_file.exists():
        return {"pulled": False, "reason": "local_checkpoint_exists", "repo_id": repo_id}

    client = _get_hf_api(api=api, required=False)
    if client is None:
        logger.info("Skipping checkpoint pull from %s: HF_TOKEN not set.", repo_id)
        return {"pulled": False, "reason": "missing_hf_token", "repo_id": repo_id}

    workspace_root = config.paths.cache_dir.parent.parent
    workspace_root.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Attempting to pull prior checkpoints/caches from dataset repo %s into %s",
        repo_id,
        workspace_root,
    )
    try:
        client.snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=["outputs/cache/**", "outputs/predictions/**"],
            local_dir=str(workspace_root),
        )
    except Exception as exc:
        if _is_not_found_error(exc):
            logger.info("No prior checkpoint repo found at %s (404/empty); starting fresh.", repo_id)
            return {"pulled": False, "reason": "not_found", "repo_id": repo_id}
        raise

    return {
        "pulled": True,
        "repo_id": repo_id,
        "manifest_found": manifest_file.exists(),
    }


def sync_checkpoints_to_hub(
    config: ExperimentConfig,
    repo_id: str,
    stage_name: str,
    api: Any | None = None,
) -> dict[str, Any]:
    """Sync `outputs/cache/` and `outputs/predictions/` to a Hub dataset repo mid-pipeline."""
    client = _get_hf_api(api=api, required=True)
    client.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)

    synced: list[str] = []
    for folder, repo_subdir in (
        (config.paths.cache_dir, "outputs/cache"),
        (config.paths.predictions_dir, "outputs/predictions"),
    ):
        if folder.exists():
            client.upload_folder(
                folder_path=str(folder),
                path_in_repo=repo_subdir,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Checkpoint sync after stage: {stage_name}",
            )
            synced.append(repo_subdir)

    logger.info("Synced checkpoints (%s) to %s after stage '%s'.", synced, repo_id, stage_name)
    return {"repo_id": repo_id, "stage": stage_name, "synced_paths": synced}


def upload_results_to_hub(
    config: ExperimentConfig,
    repo_id: str,
    api: Any | None = None,
) -> dict[str, Any]:
    """Upload `outputs/` and `reports/` artifacts to a Hugging Face Dataset repo."""
    client = _get_hf_api(api=api, required=True)
    client.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)

    uploaded: list[str] = []
    outputs_root = config.paths.predictions_dir.parent
    reports_root = config.paths.report_path.parent

    if outputs_root.exists():
        client.upload_folder(
            folder_path=str(outputs_root),
            path_in_repo="outputs",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload majo evaluation outputs",
        )
        uploaded.append(str(outputs_root))

    if reports_root.exists():
        client.upload_folder(
            folder_path=str(reports_root),
            path_in_repo="reports",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload majo evaluation reports",
        )
        uploaded.append(str(reports_root))

    return {"repo_id": repo_id, "uploaded_folders": uploaded}


def _invoke_llm_judge(
    judge_fn: Callable[..., Any],
    *,
    config: ExperimentConfig,
    df: Any,
    splits: Any,
    limit: int | None,
    dry_run: bool,
    concurrency: int,
    model: str,
    backend: str,
    input_mode: str,
) -> Any:
    """Call `run_llm_judge`, forwarding `backend` when supported by its signature."""
    kwargs: dict[str, Any] = {
        "df": df,
        "splits": splits,
        "limit": limit,
        "dry_run": dry_run,
        "concurrency": concurrency,
        "model": model,
        "input_mode": input_mode,
    }
    params = inspect.signature(judge_fn).parameters
    if "backend" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        kwargs["backend"] = backend
    return judge_fn(config, **kwargs)


def run_pipeline(
    config: ExperimentConfig,
    *,
    embedding_backend: str | None = None,
    judge_backend: str | None = None,
    judge_model: str | None = None,
    input_mode: str | None = None,
    limit: int | None = None,
    concurrency: int | None = None,
    dry_run: bool = False,
    push_dataset_repo: str | None = None,
    resume: bool = True,
    force: bool = False,
    from_stage: str | None = None,
    sync_checkpoints: bool | None = None,
    stage_hooks: dict[str, Callable[..., Any]] | None = None,
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """Run (or dry-run) the end-to-end MRBench pipeline with stage-level checkpointing."""
    plan = resolve_runtime_plan(
        config,
        embedding_backend=embedding_backend,
        judge_backend=judge_backend,
        judge_model=judge_model,
        input_mode=input_mode,
        limit=limit,
        concurrency=concurrency,
        push_dataset_repo=push_dataset_repo,
        resume=resume,
        force=force,
        from_stage=from_stage,
        sync_checkpoints=sync_checkpoints,
    )

    hooks = stage_hooks or {}
    download_fn = hooks.get("download", download_dataset)
    prepare_fn = hooks.get("prepare", prepare_dataset)
    splits_fn = hooks.get("splits", create_splits)
    tfidf_fn = hooks.get("tfidf", run_tfidf)
    embeddings_fn = hooks.get("embeddings", run_embeddings)
    judge_fn = hooks.get("llm_judge", run_llm_judge)
    eval_fn = hooks.get("evaluate", run_evaluation)
    figures_fn = hooks.get("figures", generate_figures)
    report_fn = hooks.get("report", generate_report)
    upload_fn = hooks.get(
        "push_dataset_repo",
        lambda cfg, repo_id: upload_results_to_hub(cfg, repo_id, api=hf_api),
    )
    pull_fn = hooks.get(
        "pull_checkpoints",
        lambda cfg, repo_id: pull_checkpoints_from_hub(cfg, repo_id, api=hf_api),
    )
    sync_fn = hooks.get(
        "sync_checkpoints",
        lambda cfg, repo_id, stage_name: sync_checkpoints_to_hub(
            cfg, repo_id, stage_name, api=hf_api
        ),
    )

    _banner("MAJO PIPELINE EXECUTION PLAN")
    logger.info("Embedding backend : %s (%s)", plan["embedding_backend"], plan["embedding_model"])
    logger.info("Judge backend     : %s (%s)", plan["judge_backend"], plan["judge_model"])
    logger.info("Input mode        : %s", plan["input_mode"])
    logger.info("Row limit         : %s", plan["limit"] if plan["limit"] is not None else "all")
    logger.info("Judge concurrency : %d", plan["concurrency"])
    logger.info("Resume / Force    : resume=%s, force=%s, from_stage=%s", plan["resume"], plan["force"], plan["from_stage"])
    logger.info("Sync checkpoints  : %s", plan["sync_checkpoints"])
    logger.info("HF_TOKEN required : %s", plan["requires_hf_token"])
    logger.info("Push dataset repo : %s", plan["push_dataset_repo"] or "disabled")
    logger.info("Stages            : %s", " -> ".join(plan["stages"]))

    if dry_run:
        dry_summary: dict[str, Any] = {"dry_run": True, "plan": plan}
        if config.processed_dataset_path.exists() and config.splits_path.exists():
            logger.info("Prepared dataset found; invoking llm_judge dry-run (0 network/API calls).")
            dry_summary["llm_judge_dry_run"] = _invoke_llm_judge(
                judge_fn,
                config=config,
                df=None,
                splits=None,
                limit=plan["limit"],
                dry_run=True,
                concurrency=plan["concurrency"],
                model=plan["judge_model"],
                backend=plan["judge_backend"],
                input_mode=plan["input_mode"],
            )
        else:
            rubric_path = config.paths.prompt_path
            if rubric_path.exists():
                rubric = load_rubric(rubric_path)
                prompt_hash = compute_prompt_hash(rubric, input_mode=plan["input_mode"])
                dry_summary["rubric_version"] = rubric["version"]
                dry_summary["prompt_hash"] = prompt_hash
                logger.info(
                    "Rubric validated (version=%s, prompt_hash=%s). "
                    "Prepared dataset not yet present; skipping data download in --dry-run.",
                    rubric["version"],
                    prompt_hash,
                )
            else:
                logger.info(
                    "Dry-run plan printed (0 network/API calls; rubric path %s not present).",
                    rubric_path,
                )
        return dry_summary

    total_t0 = time.perf_counter()
    timings: dict[str, float] = {}
    skipped_stages: list[str] = []
    executed_stages: list[str] = []
    checkpoint_syncs: list[dict[str, Any]] = []
    pull_result: dict[str, Any] | None = None

    config.ensure_dirs()

    # Pull prior checkpoints/caches from Hub if resuming on a fresh container
    if plan["resume"] and plan["sync_checkpoints"] and plan["push_dataset_repo"]:
        pull_result = pull_fn(config, plan["push_dataset_repo"])

    manifest_path = checkpoint_manifest_path(config)
    if plan["force"] or not plan["resume"]:
        manifest: dict[str, Any] = {
            "version": 1,
            "updated_at": None,
            "run_signature": build_run_signature(plan),
            "stages": {},
        }
        save_checkpoint_manifest(manifest, manifest_path)
    else:
        manifest = load_checkpoint_manifest(manifest_path)
        manifest["run_signature"] = build_run_signature(plan)
        if plan["from_stage"] is not None:
            cleared = clear_checkpoints_from(manifest, plan["from_stage"])
            logger.info("Cleared checkpoints from '%s' onward: %s", plan["from_stage"], cleared)
        save_checkpoint_manifest(manifest, manifest_path)

    df: Any = None
    splits: Any = None
    report_path: Any = config.paths.report_path

    def _ensure_df() -> Any:
        nonlocal df
        if df is None:
            df = load_prepared_dataset(config.processed_dataset_path)
        return df

    def _ensure_splits() -> Any:
        nonlocal splits
        if splits is None:
            splits = load_splits(config.splits_path)
        return splits

    def _execute_stage(stage: str, runner: Callable[[], Any]) -> Any:
        if plan["resume"]:
            can_skip, reason = should_skip_stage(config, manifest, plan, stage)
            if can_skip:
                logger.info("[SKIP] Stage '%s' skipped (%s).", stage, reason)
                skipped_stages.append(stage)
                return None

        stage_sig = build_stage_signature(config, plan, stage)
        try:
            value, elapsed = _run_stage(stage, runner)
        except Exception as exc:
            manifest.setdefault("stages", {})[stage] = {
                "status": "failed",
                "timestamp": _utc_now_iso(),
                "error": str(exc),
                "stage_signature": stage_sig,
            }
            save_checkpoint_manifest(manifest, manifest_path)
            raise

        timings[stage] = elapsed
        executed_stages.append(stage)
        manifest.setdefault("stages", {})[stage] = {
            "status": "completed",
            "timestamp": _utc_now_iso(),
            "elapsed_seconds": round(elapsed, 4),
            "stage_signature": stage_sig,
        }
        save_checkpoint_manifest(manifest, manifest_path)

        if (
            stage in SYNC_AFTER_STAGES
            and plan["sync_checkpoints"]
            and plan["push_dataset_repo"]
        ):
            sync_res = sync_fn(config, plan["push_dataset_repo"], stage)
            checkpoint_syncs.append(sync_res)

        return value

    _execute_stage("download", lambda: download_fn(config, force=False, include_rubric=True))

    prep_out = _execute_stage("prepare", lambda: prepare_fn(config))
    if prep_out is not None:
        df = prep_out

    splits_out = _execute_stage("splits", lambda: splits_fn(config, df=_ensure_df()))
    if splits_out is not None:
        splits = splits_out

    _execute_stage(
        "tfidf",
        lambda: tfidf_fn(config, df=_ensure_df(), splits=_ensure_splits(), input_mode=plan["input_mode"]),
    )
    _execute_stage(
        "embeddings",
        lambda: embeddings_fn(
            config,
            df=_ensure_df(),
            splits=_ensure_splits(),
            input_mode=plan["input_mode"],
            backend=plan["embedding_backend"],
            limit=plan["limit"],
        ),
    )
    _execute_stage(
        "llm_judge",
        lambda: _invoke_llm_judge(
            judge_fn,
            config=config,
            df=_ensure_df(),
            splits=_ensure_splits(),
            limit=plan["limit"],
            dry_run=False,
            concurrency=plan["concurrency"],
            model=plan["judge_model"],
            backend=plan["judge_backend"],
            input_mode=plan["input_mode"],
        ),
    )

    _execute_stage("evaluate", lambda: eval_fn(config))
    _execute_stage("figures", lambda: figures_fn(config))

    rep_out = _execute_stage("report", lambda: report_fn(config))
    if rep_out is not None:
        report_path = rep_out

    upload_result = None
    if plan["push_dataset_repo"]:
        upload_result, timings["push_dataset_repo"] = _run_stage(
            "push_dataset_repo",
            lambda: upload_fn(config, plan["push_dataset_repo"]),
        )
        executed_stages.append("push_dataset_repo")

    total_elapsed = time.perf_counter() - total_t0
    _banner(
        f"PIPELINE COMPLETE in {total_elapsed:.2f}s "
        f"(executed={len(executed_stages)}, skipped={len(skipped_stages)}, report={report_path})"
    )

    return {
        "dry_run": False,
        "plan": plan,
        "timings": timings,
        "executed_stages": executed_stages,
        "skipped_stages": skipped_stages,
        "checkpoint_path": str(manifest_path),
        "pull_result": pull_result,
        "checkpoint_syncs": checkpoint_syncs,
        "total_seconds": total_elapsed,
        "report_path": str(report_path),
        "upload_result": upload_result,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the complete MRBench evaluation pipeline with stage-level checkpointing "
            "(local GPU or HF Inference Providers)."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=ALL_EMBEDDING_BACKENDS,
        default=None,
        help="Override embedding backend ('local' for GPU/CPU sentence-transformers or 'hf_inference').",
    )
    parser.add_argument(
        "--judge-backend",
        choices=ALL_JUDGE_BACKENDS,
        default=None,
        help="Override LLM judge backend ('local_vllm', 'local_transformers', or 'hf_inference').",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Override LLM judge model ID (defaults to local_judge_model for local backends).",
    )
    parser.add_argument(
        "--input-mode",
        choices=("with_context", "response_only"),
        default=None,
        help="Override input representation mode.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for embeddings and LLM judge sanity checks.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Optional concurrency override for LLM judge.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip stages already completed in outputs/cache/pipeline_checkpoint.json (default: True).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing stage checkpoints and re-run all pipeline stages from scratch.",
    )
    parser.add_argument(
        "--from-stage",
        choices=PIPELINE_STAGES,
        default=None,
        help="Clear checkpoints from this stage onward and re-run starting here.",
    )
    parser.add_argument(
        "--sync-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Pull/sync outputs/cache and outputs/predictions with --push-dataset-repo "
            "(default: True when --push-dataset-repo is set)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan and validate rubric/prompt with zero network or API calls.",
    )
    parser.add_argument(
        "--push-dataset-repo",
        type=str,
        default=None,
        help="Optional HF Dataset repo (org/repo) to upload outputs/ and reports/ using HF_TOKEN.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    config = load_config(args.config)
    run_pipeline(
        config,
        embedding_backend=args.embedding_backend,
        judge_backend=args.judge_backend,
        judge_model=args.judge_model,
        input_mode=args.input_mode,
        limit=args.limit,
        concurrency=args.concurrency,
        dry_run=args.dry_run,
        push_dataset_repo=args.push_dataset_repo,
        resume=args.resume,
        force=args.force,
        from_stage=args.from_stage,
        sync_checkpoints=args.sync_checkpoints,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

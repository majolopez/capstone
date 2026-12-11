"""Offline unit tests for scripts/run_hf_job.py CLI, checkpointing, resume, and Hub sync."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from majo.config import ExperimentConfig
from majo.methods.base import prediction_path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_hf_job.py"


def _load_run_hf_job_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_hf_job_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_dummy_stage_outputs(config: ExperimentConfig, stage: str) -> None:
    """Create non-empty dummy output artifacts matching what `stage` produces on disk."""
    mod = _load_run_hf_job_module()
    for path in mod.expected_stage_outputs(config, stage):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"dummy-{stage}\n", encoding="utf-8")


def _make_materializing_hooks(
    config: ExperimentConfig,
    prepared_df: Any,
    prepared_splits: dict[str, Any],
    executed: list[str],
    *,
    fail_on: set[str] | None = None,
    captured: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build mocked stage hooks that materialize expected output files on disk."""
    fail_stages = fail_on or set()
    cap = captured if captured is not None else {}

    def _make(stage: str, ret: Any = None):
        def _hook(*args: Any, **kwargs: Any) -> Any:
            executed.append(stage)
            cap[stage] = kwargs
            if stage in fail_stages:
                raise RuntimeError(f"Simulated crash in stage '{stage}'")
            if stage == "prepare":
                return prepared_df
            if stage == "splits":
                return prepared_splits
            _write_dummy_stage_outputs(config, stage)
            return ret

        return _hook

    return {
        "download": _make("download", {}),
        "prepare": _make("prepare", prepared_df),
        "splits": _make("splits", prepared_splits),
        "tfidf": _make("tfidf", {}),
        "embeddings": _make("embeddings", {}),
        "llm_judge": _make("llm_judge", {}),
        "evaluate": _make("evaluate", {}),
        "figures": _make("figures", {}),
        "report": _make("report", config.paths.report_path),
    }


def test_parse_args_defaults_and_overrides() -> None:
    mod = _load_run_hf_job_module()
    default_args = mod.parse_args([])
    assert default_args.config == "configs/experiment.yaml"
    assert default_args.embedding_backend is None
    assert default_args.judge_backend is None
    assert default_args.judge_model is None
    assert default_args.input_mode is None
    assert default_args.limit is None
    assert default_args.resume is True
    assert default_args.force is False
    assert default_args.from_stage is None
    assert default_args.sync_checkpoints is None
    assert default_args.dry_run is False
    assert default_args.push_dataset_repo is None

    custom_args = mod.parse_args(
        [
            "--config",
            "custom.yaml",
            "--embedding-backend",
            "local",
            "--judge-backend",
            "local_vllm",
            "--judge-model",
            "Qwen/Qwen3-32B",
            "--input-mode",
            "response_only",
            "--limit",
            "25",
            "--concurrency",
            "2",
            "--no-resume",
            "--force",
            "--from-stage",
            "evaluate",
            "--no-sync-checkpoints",
            "--dry-run",
            "--push-dataset-repo",
            "org/majo-results",
        ]
    )
    assert custom_args.config == "custom.yaml"
    assert custom_args.embedding_backend == "local"
    assert custom_args.judge_backend == "local_vllm"
    assert custom_args.judge_model == "Qwen/Qwen3-32B"
    assert custom_args.input_mode == "response_only"
    assert custom_args.limit == 25
    assert custom_args.concurrency == 2
    assert custom_args.resume is False
    assert custom_args.force is True
    assert custom_args.from_stage == "evaluate"
    assert custom_args.sync_checkpoints is False
    assert custom_args.dry_run is True
    assert custom_args.push_dataset_repo == "org/majo-results"


def test_resolve_runtime_plan_token_checkpoint_and_model_defaults(
    tmp_config: ExperimentConfig,
) -> None:
    mod = _load_run_hf_job_module()

    # Local GPU backends require NO HF_TOKEN and default to local_judge_model (Qwen/Qwen3-8B)
    gpu_plan = mod.resolve_runtime_plan(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
    )
    assert gpu_plan["embedding_backend"] == "local"
    assert gpu_plan["judge_backend"] == "local_vllm"
    assert gpu_plan["judge_model"] == "Qwen/Qwen3-8B"
    assert gpu_plan["requires_hf_token"] is False
    assert gpu_plan["resume"] is True
    assert gpu_plan["sync_checkpoints"] is False
    assert "push_dataset_repo" not in gpu_plan["stages"]

    # Adding push_dataset_repo enables upload + defaults sync_checkpoints=True
    gpu_push_plan = mod.resolve_runtime_plan(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_transformers",
        judge_model="Qwen/Qwen3-32B",
        push_dataset_repo="my-org/majo-out",
    )
    assert gpu_push_plan["judge_model"] == "Qwen/Qwen3-32B"
    assert gpu_push_plan["requires_hf_token"] is True
    assert gpu_push_plan["sync_checkpoints"] is True
    assert gpu_push_plan["stages"][-1] == "push_dataset_repo"

    # --force disables resume even when resume=True
    forced_plan = mod.resolve_runtime_plan(tmp_config, resume=True, force=True)
    assert forced_plan["resume"] is False
    assert forced_plan["force"] is True

    # Default HF Inference mode uses hf_judge_model (Qwen3-235B) and requires HF_TOKEN
    inf_plan = mod.resolve_runtime_plan(tmp_config)
    assert inf_plan["embedding_backend"] == "hf_inference"
    assert inf_plan["judge_backend"] == "hf_inference"
    assert inf_plan["judge_model"] == "Qwen/Qwen3-235B-A22B-Instruct-2507"
    assert inf_plan["requires_hf_token"] is True


def test_dry_run_makes_zero_stage_calls_when_unprepared(tmp_config: ExperimentConfig) -> None:
    mod = _load_run_hf_job_module()
    called: list[str] = []

    def _boom(name: str):
        def _inner(*args: Any, **kwargs: Any) -> None:
            called.append(name)
            raise AssertionError(f"Stage {name} must not execute during dry-run")

        return _inner

    hooks = {
        stage: _boom(stage)
        for stage in (
            "download",
            "prepare",
            "splits",
            "tfidf",
            "embeddings",
            "llm_judge",
            "evaluate",
            "figures",
            "report",
            "push_dataset_repo",
        )
    }

    result = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        dry_run=True,
        stage_hooks=hooks,
    )
    assert result["dry_run"] is True
    assert result["plan"]["requires_hf_token"] is False
    assert "prompt_hash" in result
    assert called == []


def test_dry_run_invokes_llm_judge_dry_run_when_prepared(
    tmp_config: ExperimentConfig,
    prepared_df: Any,
    prepared_splits: dict[str, Any],
) -> None:
    mod = _load_run_hf_job_module()
    judge_calls: list[dict[str, Any]] = []

    def fake_judge(config: ExperimentConfig, **kwargs: Any) -> dict[str, Any]:
        judge_calls.append(kwargs)
        return {"dry_run": True, "estimated_calls": len(prepared_df)}

    result = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        limit=10,
        dry_run=True,
        stage_hooks={"llm_judge": fake_judge},
    )
    assert result["dry_run"] is True
    assert len(judge_calls) == 1
    assert judge_calls[0]["dry_run"] is True
    assert judge_calls[0]["limit"] == 10
    assert judge_calls[0]["model"] == "Qwen/Qwen3-8B"
    assert judge_calls[0]["backend"] == "local_vllm"


def test_interrupted_pipeline_resumes_without_rerunning_completed_stages(
    tmp_config: ExperimentConfig,
    prepared_df: Any,
    prepared_splits: dict[str, Any],
) -> None:
    mod = _load_run_hf_job_module()

    # Run 1: fail mid-pipeline at `figures`
    run1_exec: list[str] = []
    hooks_run1 = _make_materializing_hooks(
        tmp_config, prepared_df, prepared_splits, run1_exec, fail_on={"figures"}
    )
    with pytest.raises(RuntimeError, match="Simulated crash in stage 'figures'"):
        mod.run_pipeline(
            tmp_config,
            embedding_backend="local",
            judge_backend="local_vllm",
            resume=True,
            stage_hooks=hooks_run1,
        )

    assert run1_exec == [
        "download",
        "prepare",
        "splits",
        "tfidf",
        "embeddings",
        "llm_judge",
        "evaluate",
        "figures",
    ]
    manifest_file = mod.checkpoint_manifest_path(tmp_config)
    assert manifest_file.exists()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["stages"]["evaluate"]["status"] == "completed"
    assert manifest["stages"]["figures"]["status"] == "failed"

    # Run 2: resume cleanly -> skips all 7 completed stages, runs only figures + report
    run2_exec: list[str] = []
    hooks_run2 = _make_materializing_hooks(tmp_config, prepared_df, prepared_splits, run2_exec)
    res2 = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        resume=True,
        stage_hooks=hooks_run2,
    )
    assert run2_exec == ["figures", "report"]
    assert res2["executed_stages"] == ["figures", "report"]
    assert res2["skipped_stages"] == [
        "download",
        "prepare",
        "splits",
        "tfidf",
        "embeddings",
        "llm_judge",
        "evaluate",
    ]

    # Run 3: missing prediction file forces that stage to re-run even though marked completed
    tfidf_pred = prediction_path(
        tmp_config.paths.predictions_dir, "tfidf", "unseen_conversations", "revealing_answer"
    )
    tfidf_pred.unlink()
    run3_exec: list[str] = []
    hooks_run3 = _make_materializing_hooks(tmp_config, prepared_df, prepared_splits, run3_exec)
    res3 = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        resume=True,
        stage_hooks=hooks_run3,
    )
    assert run3_exec == ["tfidf"]
    assert "prepare" in res3["skipped_stages"]
    assert "splits" in res3["skipped_stages"]


def test_from_stage_and_force_rerun_behavior(
    tmp_config: ExperimentConfig,
    prepared_df: Any,
    prepared_splits: dict[str, Any],
) -> None:
    mod = _load_run_hf_job_module()

    # Complete full pipeline once
    first_exec: list[str] = []
    mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, first_exec),
    )
    assert len(first_exec) == 9

    # --from-stage evaluate skips download..llm_judge and re-runs evaluate, figures, report
    from_exec: list[str] = []
    res_from = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        from_stage="evaluate",
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, from_exec),
    )
    assert from_exec == ["evaluate", "figures", "report"]
    assert res_from["skipped_stages"] == [
        "download",
        "prepare",
        "splits",
        "tfidf",
        "embeddings",
        "llm_judge",
    ]

    # --force re-runs all 9 stages from scratch
    force_exec: list[str] = []
    res_force = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        force=True,
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, force_exec),
    )
    assert force_exec == list(mod.PIPELINE_STAGES)
    assert res_force["skipped_stages"] == []


def test_signature_change_invalidates_affected_checkpoints(
    tmp_config: ExperimentConfig,
    prepared_df: Any,
    prepared_splits: dict[str, Any],
) -> None:
    mod = _load_run_hf_job_module()

    # Initial complete run with Qwen/Qwen3-8B & with_context
    init_exec: list[str] = []
    mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        judge_model="Qwen/Qwen3-8B",
        input_mode="with_context",
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, init_exec),
    )
    assert len(init_exec) == 9

    # Changing judge_model invalidates llm_judge, evaluate, figures, report (reuses earlier stages)
    model_exec: list[str] = []
    res_model = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        judge_model="Qwen/Qwen3-32B",
        input_mode="with_context",
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, model_exec),
    )
    assert model_exec == ["llm_judge", "evaluate", "figures", "report"]
    assert res_model["skipped_stages"] == [
        "download",
        "prepare",
        "splits",
        "tfidf",
        "embeddings",
    ]

    # Changing input_mode invalidates tfidf, embeddings, llm_judge, evaluate, figures, report
    mode_exec: list[str] = []
    res_mode = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        judge_model="Qwen/Qwen3-32B",
        input_mode="response_only",
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, mode_exec),
    )
    assert mode_exec == ["tfidf", "embeddings", "llm_judge", "evaluate", "figures", "report"]
    assert res_mode["skipped_stages"] == ["download", "prepare", "splits"]


def test_adding_a_regime_invalidates_split_training_and_evaluation_stages(
    tmp_config: ExperimentConfig,
) -> None:
    mod = _load_run_hf_job_module()
    plan = mod.resolve_runtime_plan(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        judge_model="Qwen/Qwen3-8B",
        input_mode="with_context",
    )
    stages = ("splits", "tfidf", "embeddings", "llm_judge", "evaluate", "figures", "report")
    before = {s: mod.build_stage_signature(tmp_config, plan, s) for s in stages}
    for stage in stages:
        assert before[stage]["regimes"] == list(tmp_config.regimes)

    fewer = tmp_config.model_copy(update={"regimes": tmp_config.regimes[:-1]})
    for stage in stages:
        assert mod.build_stage_signature(fewer, plan, stage) != before[stage]


def test_mocked_hub_checkpoint_pull_and_midrun_sync(
    tmp_config: ExperimentConfig,
    prepared_df: Any,
    prepared_splits: dict[str, Any],
) -> None:
    mod = _load_run_hf_job_module()

    class FakeHfApi:
        def __init__(self, *, missing_repo_on_pull: bool = False) -> None:
            self.missing_repo_on_pull = missing_repo_on_pull
            self.snapshot_calls: list[dict[str, Any]] = []
            self.created: list[tuple[str, str, bool]] = []
            self.uploads: list[dict[str, Any]] = []

        def snapshot_download(self, **kwargs: Any) -> str:
            self.snapshot_calls.append(kwargs)
            if self.missing_repo_on_pull:
                raise RuntimeError("404 Repository Not Found")
            # Simulate pulling prior manifest + outputs for download..embeddings from Hub
            local_dir = Path(kwargs["local_dir"])
            manifest_path = local_dir / "outputs" / "cache" / "pipeline_checkpoint.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            plan = mod.resolve_runtime_plan(
                tmp_config,
                embedding_backend="local",
                judge_backend="local_vllm",
                judge_model="Qwen/Qwen3-8B",
                push_dataset_repo="test-org/majo-results",
            )
            stages: dict[str, Any] = {}
            for stage in ("download", "prepare", "splits", "tfidf", "embeddings"):
                if stage not in ("prepare", "splits"):
                    _write_dummy_stage_outputs(tmp_config, stage)
                stages[stage] = {
                    "status": "completed",
                    "timestamp": "2026-12-10T00:00:00+00:00",
                    "elapsed_seconds": 0.1,
                    "stage_signature": mod.build_stage_signature(tmp_config, plan, stage),
                }
            manifest_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "updated_at": "2026-12-10T00:00:00+00:00",
                        "run_signature": mod.build_run_signature(plan),
                        "stages": stages,
                    }
                ),
                encoding="utf-8",
            )
            return str(local_dir)

        def create_repo(self, repo_id: str, repo_type: str, exist_ok: bool = True) -> None:
            self.created.append((repo_id, repo_type, exist_ok))

        def upload_folder(self, **kwargs: Any) -> None:
            self.uploads.append(kwargs)

    # Case 1: 404 repo on startup pull is ignored gracefully, and mid-run syncs fire after
    # embeddings, llm_judge, and report + final push_dataset_repo
    api_fresh = FakeHfApi(missing_repo_on_pull=True)
    exec_fresh: list[str] = []
    res_fresh = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        judge_model="Qwen/Qwen3-8B",
        push_dataset_repo="test-org/majo-results",
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, exec_fresh),
        hf_api=api_fresh,
    )
    assert res_fresh["pull_result"]["pulled"] is False
    assert res_fresh["pull_result"]["reason"] == "not_found"
    assert [s["stage"] for s in res_fresh["checkpoint_syncs"]] == [
        "embeddings",
        "llm_judge",
        "report",
    ]
    final_uploads = [u["path_in_repo"] for u in api_fresh.uploads]
    assert "outputs/cache" in final_uploads
    assert "outputs/predictions" in final_uploads
    assert "outputs" in final_uploads
    assert "reports" in final_uploads

    # Case 2: Remove local checkpoint to simulate restarted container; pull restores download..embeddings
    mod.checkpoint_manifest_path(tmp_config).unlink()
    api_resume = FakeHfApi(missing_repo_on_pull=False)
    exec_resume: list[str] = []
    res_resume = mod.run_pipeline(
        tmp_config,
        embedding_backend="local",
        judge_backend="local_vllm",
        judge_model="Qwen/Qwen3-8B",
        push_dataset_repo="test-org/majo-results",
        stage_hooks=_make_materializing_hooks(tmp_config, prepared_df, prepared_splits, exec_resume),
        hf_api=api_resume,
    )
    assert res_resume["pull_result"]["pulled"] is True
    assert res_resume["pull_result"]["manifest_found"] is True
    assert exec_resume == ["llm_judge", "evaluate", "figures", "report"]
    assert res_resume["skipped_stages"] == [
        "download",
        "prepare",
        "splits",
        "tfidf",
        "embeddings",
    ]
    assert [s["stage"] for s in res_resume["checkpoint_syncs"]] == ["llm_judge", "report"]


def test_upload_requires_hf_token_when_no_api_injected(
    tmp_config: ExperimentConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_run_hf_job_module()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        mod.upload_results_to_hub(tmp_config, "org/repo")

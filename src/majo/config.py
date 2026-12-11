"""Experiment configuration schema and loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

DEFAULT_TUTOR_FAMILY_MAP: dict[str, str] = {
    "GPT4": "openai",
    "Sonnet": "anthropic",
    "Gemini": "google",
    "Mistral": "mistral",
    "Phi3": "microsoft",
    "Llama318B": "meta",
    "Llama31405B": "meta",
}

DEFAULT_EXCLUDED_TUTORS: list[str] = ["Expert", "Novice"]


class DatasetConfig(BaseModel):
    """MRBench dataset source and tutor-to-family mapping configuration."""

    mrbench_url: str = (
        "https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/"
        "main/MRBench/MRBench_V1.json"
    )
    rubric_pdf_url: str = (
        "https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/"
        "main/Human_Annotation_Guidelines_Resources/"
        "Pedagogical_Ability_Assessment_Human_Evaluation_Guideline.pdf"
    )
    raw_filename: str = "MRBench_V1.json"
    rubric_pdf_filename: str = "Pedagogical_Ability_Assessment_Human_Evaluation_Guideline.pdf"
    tutor_family_map: dict[str, str] = Field(
        default_factory=lambda: dict(DEFAULT_TUTOR_FAMILY_MAP)
    )
    excluded_tutors: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDED_TUTORS))

    @field_validator("tutor_family_map")
    @classmethod
    def _validate_family_map(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("tutor_family_map must not be empty.")
        return value


class HFConfig(BaseModel):
    """Hugging Face Inference API and model settings."""

    hf_embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_backend: Literal["hf_inference", "local"] = "hf_inference"
    embedding_batch_size: int = Field(default=32, ge=1)
    hf_judge_model: str = "Qwen/Qwen3-235B-A22B-Instruct-2507"
    judge_backend: Literal["hf_inference", "local_vllm", "local_transformers"] = "hf_inference"
    local_judge_model: str = "Qwen/Qwen3-8B"
    hf_provider: str = "auto"
    judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    judge_max_tokens: int = Field(default=512, ge=32)
    judge_concurrency: int = Field(default=4, ge=1)
    max_retries: int = Field(default=4, ge=0)
    retry_base_delay: float = Field(default=1.5, ge=0.0)
    timeout_seconds: float = Field(default=120.0, gt=0.0)


class PathsConfig(BaseModel):
    """Workspace artifact paths."""

    data_raw: Path = Path("data/raw")
    data_processed: Path = Path("data/processed")
    cache_dir: Path = Path("outputs/cache")
    predictions_dir: Path = Path("outputs/predictions")
    evaluation_dir: Path = Path("outputs/evaluation")
    figures_dir: Path = Path("outputs/figures")
    report_path: Path = Path("reports/evaluation_report.md")
    prompt_path: Path = Path("prompts/mrbench_rubric.yaml")

    @property
    def processed_dataset_path(self) -> Path:
        return self.data_processed / "mrbench_v1.parquet"

    @property
    def splits_path(self) -> Path:
        return self.data_processed / "splits.json"


class ExperimentConfig(BaseModel):
    """Top-level reproducible experiment configuration."""

    seed: int = 42
    n_conv_folds: int = Field(default=5, ge=2)
    n_inner_folds: int = Field(default=5, ge=2)
    n_bootstrap: int = Field(default=1000, ge=10)
    input_mode: Literal["with_context", "response_only"] = "with_context"
    tasks: list[str] = Field(default_factory=lambda: ["revealing_answer", "providing_guidance"])
    regimes: list[str] = Field(
        default_factory=lambda: [
            "unseen_conversations",
            "lofo_with_conversation_overlap",
            "lofo_strict",
        ]
    )
    methods: list[str] = Field(default_factory=lambda: ["tfidf", "embeddings", "llm_judge"])
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    hf: HFConfig = Field(default_factory=HFConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    # Convenience properties for direct access to common paths and HF settings
    @property
    def raw_dataset_path(self) -> Path:
        return self.paths.data_raw / self.dataset.raw_filename

    @property
    def rubric_pdf_path(self) -> Path:
        return self.paths.data_raw / self.dataset.rubric_pdf_filename

    @property
    def processed_dataset_path(self) -> Path:
        return self.paths.data_processed / "mrbench_v1.parquet"

    @property
    def splits_path(self) -> Path:
        return self.paths.data_processed / "splits.json"

    @property
    def tutor_family_map(self) -> dict[str, str]:
        return self.dataset.tutor_family_map

    @property
    def excluded_tutors(self) -> list[str]:
        return self.dataset.excluded_tutors

    @property
    def hf_embedding_model(self) -> str:
        return self.hf.hf_embedding_model

    @property
    def embedding_backend(self) -> Literal["hf_inference", "local"]:
        return self.hf.embedding_backend

    @property
    def hf_judge_model(self) -> str:
        return self.hf.hf_judge_model

    @property
    def judge_backend(self) -> Literal["hf_inference", "local_vllm", "local_transformers"]:
        return self.hf.judge_backend

    @property
    def local_judge_model(self) -> str:
        return self.hf.local_judge_model

    @property
    def hf_provider(self) -> str:
        return self.hf.hf_provider

    @property
    def judge_temperature(self) -> float:
        return self.hf.judge_temperature

    @property
    def judge_max_tokens(self) -> int:
        return self.hf.judge_max_tokens

    @property
    def judge_concurrency(self) -> int:
        return self.hf.judge_concurrency

    def ensure_dirs(self) -> None:
        """Create all configured output and data directories if missing."""
        for directory in (
            self.paths.data_raw,
            self.paths.data_processed,
            self.paths.cache_dir,
            self.paths.predictions_dir,
            self.paths.evaluation_dir,
            self.paths.figures_dir,
            self.paths.report_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path = "configs/experiment.yaml") -> ExperimentConfig:
    """Load `ExperimentConfig` from YAML and populate `.env` variables if present."""
    load_dotenv(override=False)
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw_data = yaml.safe_load(fh) or {}

    hf_section = raw_data.setdefault("hf", {})
    if os.getenv("MAJO_HF_PROVIDER"):
        hf_section["hf_provider"] = os.environ["MAJO_HF_PROVIDER"]
    if os.getenv("MAJO_EMBEDDING_MODEL"):
        hf_section["hf_embedding_model"] = os.environ["MAJO_EMBEDDING_MODEL"]
    if os.getenv("MAJO_JUDGE_MODEL"):
        hf_section["hf_judge_model"] = os.environ["MAJO_JUDGE_MODEL"]
    if os.getenv("MAJO_JUDGE_BACKEND"):
        hf_section["judge_backend"] = os.environ["MAJO_JUDGE_BACKEND"]
    if os.getenv("MAJO_LOCAL_JUDGE_MODEL"):
        hf_section["local_judge_model"] = os.environ["MAJO_LOCAL_JUDGE_MODEL"]

    return ExperimentConfig.model_validate(raw_data)

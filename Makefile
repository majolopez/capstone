.DEFAULT_GOAL := help

VENV ?= .venv
PYTHON := $(VENV)/bin/python
PYTEST := $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff
HF := $(if $(wildcard $(VENV)/bin/hf),$(VENV)/bin/hf,hf)
CONFIG ?= configs/experiment.yaml

# Optional runtime overrides: e.g. `make run-llm LIMIT=20` or `make run-tfidf INPUT_MODE=response_only`
INPUT_MODE ?=
LIMIT ?=
BACKEND ?=
CONCURRENCY ?=

# Hugging Face Jobs & GPU pipeline defaults (override via CLI, e.g. `make hf-job HF_FLAVOR=a100-large JUDGE_MODEL=Qwen/Qwen3-32B`)
HF_FLAVOR ?= l4x1
HF_TIMEOUT ?= 2h
HF_IMAGE ?= pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
HF_INFERENCE_IMAGE ?= python:3.12-slim
HF_REPO_URL ?=
HF_DATASET_REPO ?=
JUDGE_BACKEND ?= local_vllm
EMBEDDING_BACKEND ?= local
JUDGE_MODEL ?= Qwen/Qwen3-14B
HF_DRY_RUN ?= 0
RESUME ?= 1
FROM_STAGE ?=
FORCE ?= 0

INPUT_MODE_FLAG := $(if $(INPUT_MODE),--input-mode $(INPUT_MODE),)
LIMIT_FLAG := $(if $(LIMIT),--limit $(LIMIT),)
BACKEND_FLAG := $(if $(BACKEND),--backend $(BACKEND),)
CONCURRENCY_FLAG := $(if $(CONCURRENCY),--concurrency $(CONCURRENCY),)
RESUME_FLAG := $(if $(filter 0 false no,$(RESUME)),--no-resume,--resume)
FROM_STAGE_FLAG := $(if $(FROM_STAGE),--from-stage $(FROM_STAGE),)
FORCE_FLAG := $(if $(filter 1 true yes,$(FORCE)),--force,)
CHECKPOINT_FLAGS := $(RESUME_FLAG) $(FROM_STAGE_FLAG) $(FORCE_FLAG)

# Forward JUDGE_BACKEND / JUDGE_MODEL to `make run-llm` / `hf-job-inference` only when explicitly overridden by caller
LLM_JUDGE_BACKEND_FLAG := $(if $(filter command line environment,$(origin JUDGE_BACKEND)),--backend $(JUDGE_BACKEND),)
LLM_JUDGE_MODEL_FLAG := $(if $(filter command line environment,$(origin JUDGE_MODEL)),--model $(JUDGE_MODEL),)
HF_INF_JUDGE_MODEL_FLAG := $(if $(filter command line environment,$(origin JUDGE_MODEL)),--judge-model $(JUDGE_MODEL),)

HF_JOB_DRY_FLAG := $(if $(filter 1 true yes,$(HF_DRY_RUN)),--dry-run,)
HF_JOB_SECRET_FLAG := $(if $(HF_DATASET_REPO),-s HF_TOKEN,)
HF_JOB_PUSH_FLAG := $(if $(HF_DATASET_REPO),--push-dataset-repo $(HF_DATASET_REPO),)
HF_EFFECTIVE_REPO := $(if $(HF_REPO_URL),$(HF_REPO_URL),https://github.com/<your-org>/project-majo.git)

HF_GPU_INNER_CMD = ((command -v git >/dev/null 2>&1 && command -v gcc >/dev/null 2>&1) || (apt-get update -qq && apt-get install -y -qq git build-essential)) && \
	git clone --depth 1 $(HF_EFFECTIVE_REPO) /tmp/majo && \
	cd /tmp/majo && \
	pip install --no-cache-dir -e '.[gpu]' && \
	python scripts/run_hf_job.py --config $(CONFIG) \
		--embedding-backend $(EMBEDDING_BACKEND) \
		--judge-backend $(JUDGE_BACKEND) \
		--judge-model $(JUDGE_MODEL) \
		$(CHECKPOINT_FLAGS) $(INPUT_MODE_FLAG) $(LIMIT_FLAG) $(CONCURRENCY_FLAG) $(HF_JOB_PUSH_FLAG)

HF_INF_INNER_CMD = (command -v git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git)) && \
	git clone --depth 1 $(HF_EFFECTIVE_REPO) /tmp/majo && \
	cd /tmp/majo && \
	pip install --no-cache-dir -e '.' && \
	python scripts/run_hf_job.py --config $(CONFIG) \
		--embedding-backend hf_inference \
		--judge-backend hf_inference \
		$(CHECKPOINT_FLAGS) $(HF_INF_JUDGE_MODEL_FLAG) $(INPUT_MODE_FLAG) $(LIMIT_FLAG) $(CONCURRENCY_FLAG) $(HF_JOB_PUSH_FLAG)

.PHONY: help setup fetch prepare splits data \
        run-tfidf run-embeddings run-llm run-llm-dry \
        run-gpu hf-job hf-job-dry hf-job-inference \
        evaluate figures report all smoke test lint clean clean-cache

help: ## Show available make targets and usage
	@echo "majo — Reproducible AI Math Tutor Classification Evaluation on MRBench"
	@echo ""
	@echo "Usage: make <target> [CONFIG=configs/experiment.yaml] [INPUT_MODE=with_context|response_only] [LIMIT=N]"
	@echo "HF Jobs vars: HF_FLAVOR=$(HF_FLAVOR) HF_TIMEOUT=$(HF_TIMEOUT) JUDGE_BACKEND=$(JUDGE_BACKEND) JUDGE_MODEL=$(JUDGE_MODEL) RESUME=$(RESUME) [FROM_STAGE=...] [FORCE=1] HF_REPO_URL=<git-url> [HF_DATASET_REPO=org/repo]"
	@echo ""
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Create .venv and install majo with dev dependencies
	@if command -v uv >/dev/null 2>&1; then \
		uv venv $(VENV); \
		uv pip install --python $(PYTHON) -e ".[dev]"; \
	else \
		python3 -m venv $(VENV); \
		$(PYTHON) -m pip install --upgrade pip; \
		$(PYTHON) -m pip install -e ".[dev]"; \
	fi

fetch: ## Download MRBench_V1.json and official human annotation rubric PDF
	$(PYTHON) -m majo.data.download --config $(CONFIG)

prepare: ## Prepare data/processed/mrbench_v1.parquet (7 AI tutors across 6 families)
	$(PYTHON) -m majo.data.prepare --config $(CONFIG)

splits: ## Generate leakage-free unseen_conversations and LOFO splits.json
	$(PYTHON) -m majo.data.splits --config $(CONFIG)

data: fetch prepare splits ## Run full data pipeline (fetch -> prepare -> splits)

run-tfidf: ## Run Method 1: TF-IDF + Logistic Regression (supports INPUT_MODE=...)
	$(PYTHON) -m majo.methods.tfidf --config $(CONFIG) $(INPUT_MODE_FLAG)

run-embeddings: ## Run Method 2: Frozen HF Embeddings + Logistic Regression (supports INPUT_MODE=..., BACKEND=..., LIMIT=...)
	$(PYTHON) -m majo.methods.embeddings --config $(CONFIG) $(INPUT_MODE_FLAG) $(BACKEND_FLAG) $(LIMIT_FLAG)

run-llm: ## Run Method 3: LLM-as-a-Judge (supports LIMIT=..., CONCURRENCY=..., JUDGE_BACKEND=..., JUDGE_MODEL=...)
	$(PYTHON) -m majo.methods.llm_judge --config $(CONFIG) $(LIMIT_FLAG) $(CONCURRENCY_FLAG) $(LLM_JUDGE_BACKEND_FLAG) $(LLM_JUDGE_MODEL_FLAG)

run-llm-dry: ## Validate rubric prompt & estimate calls/tokens with 0 HF API calls
	$(PYTHON) -m majo.methods.llm_judge --config $(CONFIG) --dry-run $(LIMIT_FLAG) $(LLM_JUDGE_BACKEND_FLAG) $(LLM_JUDGE_MODEL_FLAG)

run-gpu: ## Run full pipeline locally on GPU (supports RESUME=1, FROM_STAGE=..., FORCE=1; no HF_TOKEN needed)
	$(PYTHON) scripts/run_hf_job.py --config $(CONFIG) \
		--embedding-backend $(EMBEDDING_BACKEND) \
		--judge-backend $(JUDGE_BACKEND) \
		--judge-model $(JUDGE_MODEL) \
		$(CHECKPOINT_FLAGS) $(INPUT_MODE_FLAG) $(LIMIT_FLAG) $(CONCURRENCY_FLAG) $(HF_JOB_PUSH_FLAG)

hf-job-dry: ## Print the exact `hf jobs run` GPU command without submitting (offline-safe)
	@echo "$(HF) jobs run --name majo-mrbench-gpu --flavor $(HF_FLAVOR) --timeout $(HF_TIMEOUT) $(HF_JOB_SECRET_FLAG) $(HF_IMAGE) bash -lc \"$(HF_GPU_INNER_CMD)\""
	@if [ -z "$(HF_REPO_URL)" ]; then \
		echo ""; \
		echo "Note: Set HF_REPO_URL=https://github.com/<your-org>/project-majo.git before running 'make hf-job'."; \
	fi

hf-job: ## Submit full GPU-native pipeline to Hugging Face Jobs (no HF_TOKEN needed unless HF_DATASET_REPO is set)
	@if [ -z "$(HF_REPO_URL)" ]; then \
		echo "Error: HF_REPO_URL is required to clone the repository inside the HF Job container." >&2; \
		echo "Example: make hf-job HF_REPO_URL=https://github.com/<user>/project-majo.git HF_FLAVOR=$(HF_FLAVOR) [HF_DATASET_REPO=<org>/<repo>]" >&2; \
		echo "Tip: Run 'make hf-job-dry' to inspect the exact command first." >&2; \
		exit 1; \
	fi
	$(HF) jobs run --name majo-mrbench-gpu --flavor $(HF_FLAVOR) --timeout $(HF_TIMEOUT) $(HF_JOB_DRY_FLAG) $(HF_JOB_SECRET_FLAG) $(HF_IMAGE) bash -lc "$(HF_GPU_INNER_CMD)"

hf-job-inference: ## Submit cheap CPU Hugging Face Job using HF Inference Providers (passes -s HF_TOKEN)
	@if [ -z "$(HF_REPO_URL)" ]; then \
		echo "Error: HF_REPO_URL is required to clone the repository inside the HF Job container." >&2; \
		echo "Example: make hf-job-inference HF_REPO_URL=https://github.com/<user>/project-majo.git [HF_DATASET_REPO=<org>/<repo>]" >&2; \
		exit 1; \
	fi
	$(HF) jobs run --name majo-mrbench-inference --flavor cpu-basic --timeout $(HF_TIMEOUT) $(HF_JOB_DRY_FLAG) -s HF_TOKEN $(HF_INFERENCE_IMAGE) bash -lc "$(HF_INF_INNER_CMD)"

evaluate: ## Compute metrics, clustered bootstrap CIs, paired tests, and error analysis
	$(PYTHON) -m majo.evaluation.metrics --config $(CONFIG)

figures: ## Generate publication-quality PNG figures in outputs/figures/
	$(PYTHON) -m majo.reporting.figures --config $(CONFIG)

report: ## Generate English Markdown evaluation report in reports/evaluation_report.md
	$(PYTHON) -m majo.reporting.report --config $(CONFIG)

all: data run-tfidf run-embeddings run-llm evaluate figures report ## Run the entire end-to-end experiment pipeline

smoke: ## Run fast offline end-to-end smoke test with mocked HF Inference clients
	$(PYTHON) scripts/run_smoke.py

test: ## Run unit and integration test suite via pytest
	$(PYTEST)

lint: ## Run ruff linter across src/, tests/, and scripts/
	$(RUFF) check src tests scripts

clean: ## Remove generated processed data, predictions, evaluation, and figures (preserves raw data & HF caches)
	rm -rf data/processed/mrbench_v1.parquet data/processed/splits.json
	rm -rf outputs/predictions outputs/evaluation outputs/figures

clean-cache: ## Remove disk caches under outputs/cache (HF embeddings & LLM judge caches)
	rm -rf outputs/cache

.DEFAULT_GOAL := help

VENV ?= .venv
PYTHON := $(VENV)/bin/python
PYTEST := $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff
CONFIG ?= configs/experiment.yaml

# Optional runtime overrides: e.g. `make run-llm LIMIT=20` or `make run-tfidf INPUT_MODE=response_only`
INPUT_MODE ?=
LIMIT ?=
BACKEND ?=
CONCURRENCY ?=

INPUT_MODE_FLAG := $(if $(INPUT_MODE),--input-mode $(INPUT_MODE),)
LIMIT_FLAG := $(if $(LIMIT),--limit $(LIMIT),)
BACKEND_FLAG := $(if $(BACKEND),--backend $(BACKEND),)
CONCURRENCY_FLAG := $(if $(CONCURRENCY),--concurrency $(CONCURRENCY),)

.PHONY: help setup fetch prepare splits data \
        run-tfidf run-embeddings run-llm run-llm-dry \
        evaluate figures report all smoke test lint clean clean-cache

help: ## Show available make targets and usage
	@echo "majo — Reproducible AI Math Tutor Classification Evaluation on MRBench"
	@echo ""
	@echo "Usage: make <target> [CONFIG=configs/experiment.yaml] [INPUT_MODE=with_context|response_only] [LIMIT=N]"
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

run-llm: ## Run Method 3: LLM-as-a-Judge via HF Inference API (supports LIMIT=..., CONCURRENCY=...)
	$(PYTHON) -m majo.methods.llm_judge --config $(CONFIG) $(LIMIT_FLAG) $(CONCURRENCY_FLAG)

run-llm-dry: ## Validate rubric prompt & estimate calls/tokens with 0 HF API calls
	$(PYTHON) -m majo.methods.llm_judge --config $(CONFIG) --dry-run $(LIMIT_FLAG)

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

clean-cache: ## Remove disk caches under outputs/cache (HF embeddings & LLM judge responses)
	rm -rf outputs/cache

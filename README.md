# majo: Automated Classification of AI Math Tutor Responses on MRBench

Reproducible benchmark and methodological evaluation comparing three classification approaches for identifying **answer revelation** and **pedagogical guidance** in AI math tutor responses on **MRBench**, with a specific focus on agreement with human rubric annotations, generalization to unseen conversations, and generalization to held-out tutor model families.

---

## Study Overview

AI math tutors can provide hints, scaffold problem-solving steps, or give away the final solution directly. Studying these behaviors at scale requires reliable automated evaluators—yet a classifier that performs well on seen tutors can degrade substantially when exposed to different response styles or new model families.

This repository implements a reproducible comparison on **MRBench V1** (Maurya et al., *Unifying AI Tutor Evaluation*), an English mathematics tutoring corpus containing 192 multi-turn dialogues (from MathDial and Bridge, including simulated student interventions) and **1,344 usable AI tutor responses** across **7 AI tutors grouped into 6 model families** (`Expert` and `Novice` human baselines are excluded):

| AI Tutor (`tutor_id`) | Tutor Family (`tutor_family`) |
| --- | --- |
| `GPT4` | `openai` |
| `Sonnet` | `anthropic` |
| `Gemini` | `google` |
| `Mistral` | `mistral` |
| `Phi3` | `microsoft` |
| `Llama318B`, `Llama31405B` | `meta` |

### Evaluated Pedagogical Dimensions

Two **independent** dimensions from the official MRBench rubric are evaluated separately:

1. **Revealing of the Answer (`revealing_answer`)** — Binary (`No`, `Yes`), collapsed from raw annotations (`No`, `Yes (and the answer is correct)`, `Yes (but the answer is incorrect)`). The raw subtype (`revealing_answer_raw`) is preserved for fine-grained diagnostic error analysis.
2. **Providing Guidance (`providing_guidance`)** — 3-class ordinal (`No`, `To some extent`, `Yes`).

A response may **both** provide pedagogical guidance and reveal the final answer simultaneously; both dimensions are modeled and analyzed independently, including explicit co-occurrence error analysis.

### Compared Classification Methods

1. **TF-IDF + Logistic Regression (`tfidf`)**: Lexical n-gram baseline with inner conversation-grouped cross-validation for hyperparameter tuning (`ngram_range`, `C`, `class_weight`, `min_df`).
2. **Frozen Semantic Embeddings + Logistic Regression (`embeddings`)**: Pretrained dense text representations (`BAAI/bge-large-en-v1.5`, strictly frozen—no fine-tuning) fetched via the Hugging Face Inference API (or optional local `sentence-transformers`), cached deterministically on disk, followed by `StandardScaler` + `LogisticRegression` tuned via inner conversation-grouped CV.
3. **LLM-as-a-Judge with Fixed Rubric (`llm_judge`)**: Zero-shot structured rubric evaluation supporting both Hugging Face Inference Providers (`Qwen/Qwen3-235B-A22B-Instruct-2507`) and local GPU backends (`local_vllm` / `local_transformers`, defaulting to `Qwen/Qwen3-8B`), intentionally chosen **outside all 7 MRBench tutor families** to reduce self-preference bias, with a versioned YAML prompt (`prompts/mrbench_rubric.yaml`), strict JSON validation, `<think>` stripping, retry logic, and resumable JSONL disk caching.

---

## Methodological Guarantees

- **Zero conversation leakage (`unseen_conversations`)**: 5-fold cross-validation grouped strictly by `conversation_id`. All 7 tutor responses belonging to a conversation are assigned together to either train or test.
- **LOFO with conversation overlap (`lofo_with_conversation_overlap`)**: 6 folds, each holding out an entire tutor family (e.g., both `Llama318B` and `Llama31405B` are held out together under `meta`). The held-out family is excluded from training, vectorization/feature scaling, and inner-CV tuning, **but every conversation contains responses from all tutors, so 100% of test conversations also appear in training**. With `input_mode=with_context` this leaks conversation context and inflates scores; the regime is kept only to quantify that leakage.
- **Strict LOFO (`lofo_strict`)**: 6 families x 5 conversation folds = 30 outer splits, reusing the `unseen_conversations` folds (same seed and conversation assignment). For family F and conversation fold k, test = family-F rows in fold-k conversations and train = other families' rows in the remaining conversations, so train and test share neither conversations nor tutor families. Each response is predicted exactly once. Hyperparameter search, TF-IDF vocabulary, and scaling use only the training rows of each outer split. It trains on fewer rows (~900 vs ~1,100), so part of any drop may come from less training data. The zero-shot LLM judge has no training, so its predictions are identical across regimes.
- **Conversation-clustered uncertainty quantification**: All 95% bootstrap confidence intervals and paired method significance tests resample **`conversation_id` clusters** with replacement rather than individual rows, accounting for within-conversation correlation across the 7 tutors.
- **Outside-family LLM judge**: The default judges (`Qwen/Qwen3-235B-A22B-Instruct-2507` for HF Inference Providers and `Qwen/Qwen3-8B` for local GPU runs, Qwen/Alibaba family) do not overlap with any of the 6 MRBench AI tutor families.
- **Interpretive boundaries & limitations**:
  - This study evaluates automated classification reliability as a measurement instrument; it does **not** build a tutoring application or claim effects on student learning gains.
  - Revealing an answer is **not** automatically interpreted as pedagogically harmful.
  - MRBench contains English math dialogues with simulated student contexts; applying these evaluators to Spanish or other educational settings requires dedicated domain and language validation.

---

## Quick Start & Offline Verification

### 1. Environment Setup (Python 3.10+)

```bash
make setup
```

### 2. Offline Unit Tests & End-to-End Smoke Test (No HF Token Required)

Verify the entire pipeline (`prepare -> splits -> tfidf -> embeddings -> llm_judge -> metrics/uncertainty/error_analysis -> figures -> report`) offline using synthetic MRBench data and mocked Hugging Face Inference clients:

```bash
make test
make smoke
make lint
```

---

## Running Live Experiments with Hugging Face Inference API

### 1. Configure `HF_TOKEN`

Copy `.env.example` to `.env` and add a valid Hugging Face API token:

```bash
cp .env.example .env
# Edit .env and set HF_TOKEN=hf_...
```

Default models and provider settings live in [configs/experiment.yaml](configs/experiment.yaml) (`hf_provider: "auto"`, `hf_embedding_model: "BAAI/bge-large-en-v1.5"`, `hf_judge_model: "Qwen/Qwen3-235B-A22B-Instruct-2507"`, `local_judge_model: "Qwen/Qwen3-8B"`). You can also override `MAJO_HF_PROVIDER`, `MAJO_EMBEDDING_MODEL`, `MAJO_JUDGE_MODEL`, `MAJO_JUDGE_BACKEND`, or `MAJO_LOCAL_JUDGE_MODEL` in `.env`.

### 2. Download & Prepare MRBench V1

```bash
make data
```

This runs `fetch -> prepare -> splits`, creating:
- `data/raw/MRBench_V1.json` and `data/raw/Pedagogical_Ability_Assessment_Human_Evaluation_Guideline.pdf`
- `data/processed/mrbench_v1.parquet` (1,344 AI tutor rows)
- `data/processed/splits.json` (5 `unseen_conversations` folds + 6 `lofo_with_conversation_overlap` folds + 30 `lofo_strict` outer splits)

### 3. Dry-Run & Partial Sanity Checks Before Full Inference

Inspect the rendered rubric prompt, prompt hash, and call/token estimate with zero API calls:

```bash
make run-llm-dry
```

Test a small live subset (cached automatically on disk so subsequent full runs reuse completed rows):

```bash
make run-embeddings LIMIT=20
make run-llm LIMIT=20
```

### 4. Full Benchmark Run

```bash
make run-tfidf
make run-embeddings
make run-llm
make evaluate
make figures
make report
```

Or run every step end-to-end:

```bash
make all
```

To compare `response_only` against the default `with_context` input mode for supervised models:

```bash
make run-tfidf INPUT_MODE=response_only
make run-embeddings INPUT_MODE=response_only
```

---

## Running Everything on Hugging Face Jobs

You can run the entire benchmark end-to-end (`download -> prepare -> splits -> tfidf -> embeddings -> llm_judge -> evaluate -> figures -> report`) with a single command using [scripts/run_hf_job.py](scripts/run_hf_job.py) and the `Makefile` shortcuts—either **GPU-native** (vLLM + local `sentence-transformers`) or via **HF Inference Providers** on a cheap CPU job.

### 1. Preview the Exact HF Job Command Offline

```bash
make hf-job-dry
```

### 2. Submit a GPU-Native Hugging Face Job (No `HF_TOKEN` Needed for Public Models)

Because `BAAI/bge-large-en-v1.5` and `Qwen/Qwen3-8B` are public ungated models, a GPU-native HF Job requires **no `HF_TOKEN` secret inside the job** (you only need local `hf auth login` to submit the job itself, and `-s HF_TOKEN` is only passed if you also upload artifacts with `HF_DATASET_REPO=...`):

```bash
# Default: l4x1 (24GB VRAM) + Qwen/Qwen3-8B via vLLM + local BGE embeddings
make hf-job HF_REPO_URL=https://github.com/<your-org>/project-majo.git

# Larger model on A100 (80GB VRAM) + automatic upload of outputs/ and reports/ to a Hub Dataset repo
make hf-job \
  HF_REPO_URL=https://github.com/<your-org>/project-majo.git \
  HF_FLAVOR=a100-large \
  JUDGE_MODEL=Qwen/Qwen3-32B \
  HF_DATASET_REPO=<your-org>/majo-mrbench-results
```

| Hardware Flavor | VRAM | Recommended Judge Model | Notes |
| --- | --- | --- | --- |
| `l4x1` (default) / `a10g-small` | 24 GB | `Qwen/Qwen3-8B` | Cost-effective default for full 1,344-row benchmark |
| `a100-large` | 80 GB | `Qwen/Qwen3-32B` | Higher capacity judge with fast vLLM throughput |
| `cpu-basic` (`make hf-job-inference`) | CPU | `Qwen/Qwen3-235B-A22B-Instruct-2507` | Calls HF Inference Providers remotely (requires `HF_TOKEN`) |

### 3. Submit a Lightweight CPU Job Using HF Inference Providers

```bash
make hf-job-inference \
  HF_REPO_URL=https://github.com/<your-org>/project-majo.git \
  HF_DATASET_REPO=<your-org>/majo-mrbench-results
```

This runs on `cpu-basic`, passes `-s HF_TOKEN` from your environment, and evaluates using `hf_inference` for both embeddings and `Qwen/Qwen3-235B-A22B-Instruct-2507`.

### 4. Run Directly on a Local GPU Machine

```bash
pip install -e ".[gpu]"
make run-gpu                       # defaults: local embeddings + local_vllm + Qwen/Qwen3-8B (no HF_TOKEN needed)
make run-gpu JUDGE_BACKEND=local_transformers LIMIT=20
```

### 5. Stage Checkpointing & Crash Recovery

`scripts/run_hf_job.py` writes an atomic stage manifest to `outputs/cache/pipeline_checkpoint.json` recording each stage's status, timestamp, duration, and configuration signature (`input_mode`, `embedding_backend`, `judge_backend`, `judge_model`, `limit`).

- **Automatic resume (`--resume`, enabled by default)**: On re-run after an interruption (e.g., OOM, timeout, or preemption), completed stages whose signature still matches and whose output artifacts exist on disk are skipped automatically (and `embeddings` / `llm_judge` also resume row-by-row from their disk caches).
- **Partial or full re-run**:
  - `make run-gpu FROM_STAGE=evaluate` (clears checkpoints from `evaluate` onward and re-runs `evaluate -> figures -> report`).
  - `make run-gpu FORCE=1` or `RESUME=0` (ignores checkpoints and re-runs every stage from scratch).
  - Changing `JUDGE_MODEL` invalidates `llm_judge`, `evaluate`, `figures`, and `report` while reusing `download`, `prepare`, `splits`, `tfidf`, and `embeddings`; changing `INPUT_MODE` invalidates all modeling and evaluation stages.
- **Ephemeral HF Job recovery (`--push-dataset-repo` + `--sync-checkpoints`)**: When `HF_DATASET_REPO=<org>/<repo>` is set, `--sync-checkpoints` is enabled by default—pulling any prior `outputs/cache/` and `outputs/predictions/` from the Hub dataset repo at startup and syncing checkpoints back after expensive stages (`embeddings`, `llm_judge`, and `report`) so a restarted HF Job picks up right where it left off. Pass `--no-sync-checkpoints` to disable mid-run syncing.

### When Is `HF_TOKEN` Required?

- **Not required**: `make test`, `make smoke`, `make run-tfidf`, `make hf-job-dry`, and GPU-native runs (`make run-gpu` / `make hf-job` without `HF_DATASET_REPO`) using public ungated models (`BAAI/bge-large-en-v1.5`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-32B`).
- **Required**: `hf_inference` mode (`make run-embeddings`, `make run-llm`, `make hf-job-inference`), pushing artifacts with `HF_DATASET_REPO=<org>/<repo>` (`--push-dataset-repo`), or accessing gated/private Hub models.

---

## Makefile Shortcuts

| Target | Description |
| --- | --- |
| `make help` | List all targets and optional variables (`CONFIG`, `INPUT_MODE`, `LIMIT`, `HF_FLAVOR`, `JUDGE_BACKEND`, `JUDGE_MODEL`) |
| `make setup` | Create `.venv` and install `majo` in editable mode with dev dependencies |
| `make fetch` | Download `MRBench_V1.json` and the official rubric PDF into `data/raw/` |
| `make prepare` | Build `data/processed/mrbench_v1.parquet` |
| `make splits` | Build `data/processed/splits.json` |
| `make data` | Run `fetch`, `prepare`, and `splits` |
| `make run-tfidf` | Train and evaluate TF-IDF + Logistic Regression across all regimes & tasks |
| `make run-embeddings` | Extract cached frozen embeddings + Logistic Regression across all regimes & tasks |
| `make run-llm-dry` | Dry-run LLM judge prompt validation and cost/call estimation (0 API calls) |
| `make run-llm` | Run resumable LLM-as-a-Judge inference (supports `JUDGE_BACKEND=`, `JUDGE_MODEL=`, `LIMIT=`, `CONCURRENCY=`) |
| `make run-gpu` | Run the full pipeline locally on GPU (`local` embeddings + `local_vllm`, no `HF_TOKEN` needed) |
| `make hf-job-dry` | Print the exact `hf jobs run` GPU command without submitting (offline-safe) |
| `make hf-job` | Submit the full GPU-native pipeline to Hugging Face Jobs (`HF_FLAVOR=l4x1` default) |
| `make hf-job-inference` | Submit a `cpu-basic` Hugging Face Job using HF Inference Providers (`-s HF_TOKEN`) |
| `make evaluate` | Compute metrics, conversation-clustered bootstrap CIs, paired tests, and error analysis |
| `make figures` | Generate publication-quality PNG plots in `outputs/figures/` |
| `make report` | Generate `reports/evaluation_report.md` from evaluation tables and figures |
| `make all` | Run the full end-to-end pipeline |
| `make smoke` | Fast offline end-to-end smoke test with mocked HF clients |
| `make test` | Run `pytest` unit/integration tests |
| `make lint` | Run `ruff check` |
| `make clean` | Clean processed data, predictions, evaluation, and figures (preserves raw data & HF caches) |
| `make clean-cache` | Remove `outputs/cache` (embeddings and LLM judge caches) |

---

## Repository Structure

```text
├── configs/experiment.yaml          # Reproducible experiment configuration
├── prompts/mrbench_rubric.yaml      # Versioned fixed-rubric prompt for LLM judge
├── scripts/run_smoke.py             # Offline end-to-end smoke test
├── src/majo/
│   ├── config.py                    # Pydantic ExperimentConfig & load_config()
│   ├── data/
│   │   ├── download.py              # MRBench V1 & rubric PDF fetcher
│   │   ├── prepare.py               # Parquet preparation & label normalization
│   │   └── splits.py                # Conversation-grouped, LOFO, & inner CV splits
│   ├── methods/
│   │   ├── base.py                  # Shared prediction schema & validation helpers
│   │   ├── tfidf.py                 # Method 1: TF-IDF + Logistic Regression
│   │   ├── embeddings.py            # Method 2: Frozen HF Embeddings + Logistic Regression
│   │   └── llm_judge.py             # Method 3: Fixed-Rubric LLM-as-a-Judge via HF API
│   ├── evaluation/
│   │   ├── metrics.py               # Per-class, Macro-F1, kappa, QWK, calibration
│   │   ├── uncertainty.py           # Conversation-clustered & paired bootstrap
│   │   └── error_analysis.py        # Family, raw subtype, & co-occurrence error analysis
│   └── reporting/
│       ├── figures.py               # Publication-quality matplotlib/seaborn figures
│       └── report.py                # English Markdown report generator
└── tests/                           # Offline pytest suite with synthetic MRBench fixtures
```

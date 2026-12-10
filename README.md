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
3. **LLM-as-a-Judge with Fixed Rubric (`llm_judge`)**: Zero-shot structured rubric evaluation via the Hugging Face Inference API using `Qwen/Qwen2.5-72B-Instruct`, intentionally chosen **outside all 7 MRBench tutor families** to reduce self-preference bias, with a versioned YAML prompt (`prompts/mrbench_rubric.yaml`), strict JSON validation, retry logic, and resumable JSONL disk caching.

---

## Methodological Guarantees

- **Zero conversation leakage (`unseen_conversations`)**: 5-fold cross-validation grouped strictly by `conversation_id`. All 7 tutor responses belonging to a conversation are assigned together to either train or test.
- **Strict Leave-One-Family-Out (`lofo_tutor_families`)**: 6 folds, each holding out an entire tutor family (e.g., both `Llama318B` and `Llama31405B` are held out together under `meta`). For supervised methods, the held-out family is excluded from training, vectorization/feature scaling, **and** inner cross-validation hyperparameter tuning.
- **Conversation-clustered uncertainty quantification**: All 95% bootstrap confidence intervals and paired method significance tests resample **`conversation_id` clusters** with replacement rather than individual rows, accounting for within-conversation correlation across the 7 tutors.
- **Outside-family LLM judge**: The default judge (`Qwen/Qwen2.5-72B-Instruct`, Qwen/Alibaba family) does not overlap with any of the 6 MRBench AI tutor families.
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

Default models and provider settings live in [configs/experiment.yaml](configs/experiment.yaml) (`hf_provider: "auto"`, `hf_embedding_model: "BAAI/bge-large-en-v1.5"`, `hf_judge_model: "Qwen/Qwen2.5-72B-Instruct"`). You can also override `MAJO_HF_PROVIDER`, `MAJO_EMBEDDING_MODEL`, or `MAJO_JUDGE_MODEL` in `.env`.

### 2. Download & Prepare MRBench V1

```bash
make data
```

This runs `fetch -> prepare -> splits`, creating:
- `data/raw/MRBench_V1.json` and `data/raw/Pedagogical_Ability_Assessment_Human_Evaluation_Guideline.pdf`
- `data/processed/mrbench_v1.parquet` (1,344 AI tutor rows)
- `data/processed/splits.json` (5 `unseen_conversations` folds + 6 `lofo_tutor_families` folds)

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

## Makefile Shortcuts

| Target | Description |
| --- | --- |
| `make help` | List all targets and optional variables (`CONFIG`, `INPUT_MODE`, `LIMIT`, `BACKEND`, `CONCURRENCY`) |
| `make setup` | Create `.venv` and install `majo` in editable mode with dev dependencies |
| `make fetch` | Download `MRBench_V1.json` and the official rubric PDF into `data/raw/` |
| `make prepare` | Build `data/processed/mrbench_v1.parquet` |
| `make splits` | Build `data/processed/splits.json` |
| `make data` | Run `fetch`, `prepare`, and `splits` |
| `make run-tfidf` | Train and evaluate TF-IDF + Logistic Regression across both regimes & tasks |
| `make run-embeddings` | Extract cached frozen embeddings + Logistic Regression across both regimes & tasks |
| `make run-llm-dry` | Dry-run LLM judge prompt validation and cost/call estimation (0 API calls) |
| `make run-llm` | Run resumable LLM-as-a-Judge inference and project onto both evaluation regimes |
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

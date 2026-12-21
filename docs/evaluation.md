# Evaluation Methodology & Results

Release status: **`2.0.0-rc1`** (live generation evaluation and blind human claim-entailment calibration are `not_run`).

## Corpus & Split Semantics

| Dataset | Corpus Mode | Docs | Cases | Splits | Intended Use |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `evaluation/datasets/smoke_v1` | `shared_corpus` | 4 | 6 | `smoke: 6` | CI and pipeline sanity only |
| `evaluation/datasets/benchmark_v2` (v2.1.0) | `shared_corpus` | 76 | 156 | `validation: 79`, `test: 77` | Regression history across shared corpus (NOT real-world data) |
| `evaluation/datasets/benchmark_v3` (v3.2.0) | `split_specific` (`documents_manifest.json`) | 56 (28 val / 28 test) | 174 (+18 conv, +8 iso) | `validation: 87`, `test: 87` | Disjoint split corpora with 10 binary PDF/PNG OCR fixtures, visual-chart abstention, explicit static/historical/temporal schema, conversation, and tenant-isolation suites |

`evaluation/runners/retrieval_runner.py` and `generation_runner.py` enforce `corpus_mode: split_specific` by indexing **only** documents assigned to the requested split and recording `indexed_documents` in every JSON artifact. `test_split_specific_corpus_excludes_test_docs_from_validation` verifies disjoint split selection.

## Provenance Hashes (Commit `da32fcf`)

- `code_tree_hash`: `b5499b112eb36f04` (LF-normalized SHA-256 over `src/`, `scripts/`, `evaluation/{metrics.py,report.py,datasets/validate.py,runners/}`, `pyproject.toml`, `uv.lock`).
- `release_tree_hash`: `3939703975ec2a67` (extends `code_tree_hash` with `Dockerfile`, `.github/workflows/ci.yml`, `.env.example`).
- `config_hash`: `f35c09732e790458`.
- Dataset hashes: `smoke_v1` `7fa456e4718b0e42`, `benchmark_v2` `eab4d6196f431624`, `benchmark_v3` `3e54d6f388bdfce3`.

## Generated Results (`da32fcf`, Windows-10 / Python 3.11.9 / 12 CPUs, `concurrency=1`, `3` trials after warmup)

| Dataset & Split | Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmark_v2` val (`76` docs / `104` chunks) | `hybrid` | 0.8864 | 1.0000 | 0.9659 | 0.9746 | 0.4615 | 15.77 / 20.55 / 22.03 | 0.21 |
| `benchmark_v2` val (`76` docs / `104` chunks) | `hybrid_rerank` | 0.9091 | 1.0000 | 0.9773 | 0.9842 | 0.4615 | 19.68 / 32.55 / 36.56 | 1.40 |
| `benchmark_v2` test (`76` docs / `104` chunks) | `hybrid` | 0.8846 | 1.0000 | 0.9769 | 0.9805 | 0.5000 | 15.98 / 20.16 / 23.53 | 0.75 |
| `benchmark_v3` val (`28` docs / `76` chunks) | `hybrid` | 0.9400 | 1.0000 | 0.9900 | 0.9910 | 0.4706 | 14.43 / 18.51 / 20.02 | 0.08 |
| `benchmark_v3` val (`28` docs / `76` chunks) | `hybrid_rerank` | 0.9400 | 1.0000 | 0.9900 | 0.9926 | 0.4706 | 19.54 / 36.23 / 51.17 | 3.30 |
| `benchmark_v3` test (`28` docs / `76` chunks) | `hybrid` | 0.8922 | 0.9608 | 0.9412 | 0.9439 | 0.4211 | 15.43 / 24.18 / 27.03 | 1.96 |

- **`smoke_v1` (`7fa456e4718b0e42`, `4` docs / `6` cases / `4` chunks):** `hybrid` Recall@5 `1.0000`, MRR `1.0000`, Abstention F1 `1.0000`, p50/p95/p99 `13.36/16.78/17.10 ms`.
- **Effect of enforcing `split_specific` corpora & separating web-only temporal questions on `benchmark_v3`:**
  - Val `hybrid` moved from `0.8596/0.9474/0.9181` (shared `50` docs, web-only queries penalized) -> **`0.9400/1.0000/0.9900`** (`25` val docs, `7` web-only queries excluded from local retrieval), Abstention F1 `0.2500` -> `0.4706`.
  - Test `hybrid` moved from `0.8333/0.9474/0.9035` -> **`0.8922/0.9608/0.9412`** (`25` test docs, `6` web-only queries excluded), Abstention F1 `0.3333` -> `0.4211`.
  - Note: all paired ablations (`hybrid` vs `bm25`, `hybrid` vs `dense`, `hybrid_rerank` vs `hybrid`) still have 95% CIs overlapping zero -> reranker remains disabled by default.
  - Note on `benchmark_v2` temporal routing line: legacy `benchmark_v2` tags corpus-scoped historical items as `category="temporal"` without the new `requires_web` field, so `temporal_routing` is informative only on `benchmark_v3` (val `0.9000`, test `1.0000`).
- **Conversation Runner (`deterministic_fake_rewrite_retrieval_only`, `llm_called=False`):**
  - Val (`n=9`): topic hit `0.8889` (`8/9`; 1 `ellipsis` case abstained), carry-over violations `0`, poison violations `0`.
  - Test (`n=9`): topic hit `1.0000` (`9/9`), carry-over violations `0`, poison violations `0`.
- **Tenant Isolation Runner (`fastapi_api_key_http_and_ui_session_sync`):** val `4/4` (`0` leaks), test `4/4` (`0` leaks).
- **Binary OCR & Visual Chart (`benchmark_v3`):** Windows host reports `ocr_not_run` (`2` pending binary docs per split because Tesseract is absent); `ocr_noisy_markdown` (`16` cases) is reported separately and never presented as binary OCR evidence. Visual chart abstention (`VISUAL_CONTENT_NOT_ANALYZED` + 0 chunks): val `1/1`, test `1/1`. Real Tesseract OCR evaluation executes on Linux GitHub Actions CI (`release-evidence` artifact).
- **Web Verification Fixtures (`mocked_search_and_http_boundary_no_oracle_ids`):** `benchmark_v3` temporal accuracy `1.0000`, conflict precision/recall/F1 `1.0000`/`0.8000`/`0.8889`, date coverage `0.5556`, authoritative rate `0.4444`.
- **Generation Quality:** `not_run` (no LLM credentials or Ollama instance available).
- **Human Claim-Entailment Calibration:** `not_run` (`0/105` human-labelled rows across `evaluation/calibration/annotator_a_blind.jsonl` and `annotator_b_blind.jsonl`).

## Abstention Trade-Off Analysis (`benchmark_v3` Validation Only)

Conservative default (`min_dense=0.58, min_bm25=5.0`) was preserved rather than raising thresholds to inflate retrieval F1 at the cost of answerable recall (raising to `min_dense=0.70, min_bm25=9.0` previously lost `7` answerable validation queries, ~12% recall loss, while still missing adjacent entity-sharing unanswerables like `RPB-204 molar mass`). Generation-stage abstention remains `not_run` pending live LLM evaluation.

## Reproducing

```powershell
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/smoke_v1 --split smoke --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split validation --with-reranker --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split test --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v3 --split validation --with-reranker --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v3 --split test --latency-trials 3
uv run python -m evaluation.report --check-readme
```

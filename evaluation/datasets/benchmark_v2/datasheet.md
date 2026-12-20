# Dataset Datasheet: `benchmark_v2`

- **Name / Version:** `benchmark_v2` / `2.0.0`
- **Type:** `synthetic_engineering_benchmark` (NOT an independently curated real-world corpus)
- **Exact Counts (verified by `evaluation/datasets/validate.py`):**
  - Documents: `63` (59 migrated synthetic technical Markdown docs + 4 diagnostic docs covering tables, simulated OCR noise, prompt injection, and exact advisories)
  - Cases: `129` (`validation`: `66`, `test`: `63`)
  - Categories: `comparison` (15), `entity-specific` (15), `factual` (20), `keyword-heavy` (20), `multi-hop` (15), `semantic` (20), `temporal` (15), `unanswerable` (4), `ambiguous` (1), `table` (1), `ocr_degraded` (1), `security_injection` (1), `exact_identifier` (1)
- **Split Method:** Union-find connected-component grouping over co-referenced `relevant_sources` and `doc_kr_*` documents. Zero document overlap and zero near-duplicate query leakage (4-shingle Jaccard >= 0.85) between `validation` and `test`.
- **Label Method:** Migrated synthetic document/entity ground truth plus manually authored diagnostic cases. Chunk-level checks verify retrieved top-5 chunks contain expected evidence substrings within expected documents.
- **Known Biases & Limitations:**
  - Short synthetic documents inflate Recall@5 near `1.0`, making paired ablation CIs overlap zero.
  - Small sample counts for `unanswerable` (3 val / 2 test), `table` (1), `ocr_degraded` (1), `security_injection` (1), and `exact_identifier` (1).
  - Web fixtures (`web_fixtures.json`) are compact mocked pages (3 pages, 8 temporal cases, 5 conflict cases).
- **Intended Use:** Pipeline verification, threshold calibration (validation split only), leakage-free regression testing, and ablation scaffolding. Do not cite as proof of real-world production accuracy.

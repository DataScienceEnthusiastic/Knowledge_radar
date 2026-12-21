# Dataset Datasheet: `benchmark_v2`

- **Name / Version:** `benchmark_v2` / `2.1.0`
- **Type:** `synthetic_engineering_benchmark` (NOT an independently curated real-world corpus)
- **Dataset Hash:** Computed dynamically by `evaluation/datasets/validate.py` (`compute_dataset_hash`, LF-normalized for text files) and recorded in generated `evaluation/results/*.json` reports and `README.md` (not self-embedded here to avoid circular hashing).
- **Exact Counts (verified by `evaluation/datasets/validate.py`):**
  - Documents: `76` (59 migrated synthetic technical Markdown docs + 17 diagnostic docs covering tables, simulated OCR noise, exact identifiers, long late-evidence docs, and multi-surface prompt injections)
  - Cases: `156` (`validation`: `79`, `test`: `77`)
  - Categories: `ambiguous` (6), `comparison` (15), `entity-specific` (15), `exact_identifier` (3), `factual` (20), `keyword-heavy` (20), `long_doc_late_evidence` (2), `multi-hop` (15), `ocr_degraded` (3), `security_injection` (6), `semantic` (20), `table` (3), `temporal` (15), `unanswerable` (13)
- **Web Fixtures (`web_fixtures.json`):** 5 mocked pages (including a long page with late evidence, a modified-date-only page, and a cross-domain canonical spoof page), 13 temporal/static/historical classification cases (including all D1 cases), and 7 conflict/non-conflict claim pairs.
- **Split Method:** Connected-component source-family split with zero document overlap and zero near-duplicate query leakage (4-shingle Jaccard >= 0.85) between `validation` and `test`.
- **Label Method:** Migrated synthetic document/entity ground truth plus manually authored diagnostic cases. Chunk-level checks verify retrieved top-5 chunks contain expected evidence substrings inside expected documents.
- **Known Biases & Limitations:**
  - Short synthetic documents still inflate Recall@5 near `1.0`, so paired ablation CIs often overlap zero.
  - Real scanned binary PDFs, real PNG images with Tesseract OCR noise, and independently curated external corpora are not yet included in this dataset.
  - `long_doc_late_evidence` has 2 cases (1 val / 1 test); `table`, `ocr_degraded`, and `exact_identifier` have 3 cases each — small sample sizes limit statistical power.
  - Web fixtures are mocked at the search/HTTP boundary, not live internet pages.
  - No human-labelled claim-entailment calibration set exists yet.
- **Intended Use:** Pipeline verification, validation-only threshold calibration, leakage-free regression testing, and ablation scaffolding. Do not cite as proof of real-world production accuracy.

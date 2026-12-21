# Benchmark v3 Datasheet

## Identity & Provenance

- **Dataset Name:** `benchmark_v3` (`v3.0.0`)
- **Dataset Type:** `synthetic_real_format_benchmark` (synthetic domain fixtures generated in real binary PDF/PNG, Markdown, and HTML web-snapshot formats).
- **License:** Apache-2.0 (authored in-repo via synthetic generator; contains zero third-party copyrighted corpora or private user documents).
- **Labelling Process:** Programmatically constructed ground truth with deterministic evidence substrings, source paths, and structured quantities. **Not human-annotated external data.**

## Corpus Composition

- **Corpus Mode:** `split_specific` (`documents_manifest.json` maps every file to `validation` or `test`; validation runs index ONLY validation files and test runs index ONLY test files).
- **Documents:** `50` files (4 multi-page PyMuPDF PDFs with bordered tables, figure captions, footnotes, and late-page evidence; 2 rasterized image-only scanned PDFs; 2 text-rendered PNG images; 2 pure geometric chart PNGs; 4 same-filename nested Markdown files; 8 OCR-noisy extractable memos; 4 long `>1,500`-word Markdown dossiers; 12 injection fixtures across body/title/OCR/transcript/filename/webpage; plus Markdown specs/tables/addenda).
- **Retrieval/QA Cases:** `168` (`validation`: `84`, `test`: `84`). Temporal cases separate `requires_web`, `local_relevant_sources`, `web_fixture_id`, `expected_temporal_intent`, and `answerable_from_local`. OCR cases separate binary Tesseract fixtures (`ocr_binary`) from OCR-noisy Markdown (`ocr_noisy_markdown`) and unlabelled visual-chart abstention (`visual_chart`).
- **Conversation Cases:** `18` (`conversation_cases.jsonl`, covering pronoun, ellipsis, comparison, topic switch, return-to-topic, poisoned history)
- **Tenant Isolation Cases:** `8` (`tenant_isolation_cases.jsonl`)
- **Web Fixtures:** `8` pages, `14` temporal/static/historical/adversarial queries, `8` conflict cases (includes canonical spoofing, spoofed `docs.*` subdomain, modified-only dates, stale 2022 archive, and late-page evidence >3,000 chars).

## Category Counts

| Category | Total Cases | Notes |
| :--- | :---: | :--- |
| `ambiguous` | `8` | Exploratory (<10 cases) |
| `comparison` | `6` | Exploratory (<10 cases) |
| `exact_identifier` | `14` | Core category |
| `long_doc_late_evidence` | `10` | Core category |
| `multi_hop` | `6` | Exploratory (<10 cases) |
| `negation` | `10` | Core category |
| `ocr_binary` | `4` | Exploratory (<10 cases) |
| `ocr_noisy_markdown` | `16` | Core category |
| `same_filename` | `4` | Exploratory (<10 cases) |
| `security_injection` | `22` | Core category |
| `semantic` | `12` | Core category |
| `table` | `16` | Core category |
| `temporal` | `20` | Core category |
| `unanswerable` | `18` | Core category |
| `visual_chart` | `2` | Exploratory (<10 cases) |

## Split Hygiene

- **Validation domains:** Cobalt Grid, Redpine Bio, Halcyon Rail, Kestrel Fin, Alpha Logistics, Beta Freight.
- **Test domains:** Meridian Air, Saffron Agro, Boreal Marine, Jasper Edu, Gamma Cloud, Delta Edge.
- Zero shared documents and zero 4-shingle query overlaps (>=0.85 Jaccard) verified by `evaluation/datasets/validate.py`.

## Known Limitations

- Domain content is synthetic and cleaner than noisy enterprise archives or scanned historic books.
- Binary rasterized PDFs and text PNGs only produce OCR text when `tesseract` is installed on the host; on OCR-less hosts they are counted in `documents_empty_or_ocr_pending` and produce `OCR_UNAVAILABLE` warnings.
- `same_filename` (4 cases), `multi_hop` (6 cases), and `comparison` (6 cases) each have fewer than 10 individual cases and are explicitly labelled **exploratory** (though `multi_hop` + `comparison` total 12 multi-document/comparative queries, and `unanswerable` + `ambiguous` total 26).
- Web fixtures test mocked network discovery/HTTP boundaries, not live external internet drift.
- Human claim-entailment labels are intentionally NOT included here; see `evaluation/calibration/`.

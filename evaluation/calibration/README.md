# Claim-Entailment Human Calibration Guide

> **Current Status: `not_run` (no human labels exist yet).**
> `unlabelled_candidates.jsonl` contains **unlabelled** candidate pairs (`"human_label": null`). Do **not** fill them using an LLM and present them as human labels.

## Label Definitions

Assign exactly one primary label to each `(claim, evidence_text)` pair:

1. `supported`: Every material fact, entity, number, unit, date, and polarity in `claim` is directly entailed by `evidence_text`.
2. `unsupported`: `claim` asserts a fact not entailed by `evidence_text`, without directly negating it.
3. `contradicted`: `claim` conflicts directly with `evidence_text` on an entity, attribute, or outcome.
4. `insufficient_evidence`: `evidence_text` is empty, truncated, or too vague to judge `claim`.
5. `citation_irrelevant`: The cited passage discusses a different entity/topic than `claim`.
6. `numeric_date_unit_mismatch`: A number, currency, unit (`mg` vs `g`, `ms` vs `s`), percentage, or date differs from `evidence_text`.
7. `negation_mismatch`: Polarity is flipped (e.g., `"approved"` vs `"not approved"`).

## Multi-Annotator Protocol

- Copy `unlabelled_candidates.jsonl` to `human_labelled_v1.jsonl` (keep `unlabelled_candidates.jsonl` untouched).
- Annotator 1 fills `human_label` and `annotator_id`.
- Annotator 2 independently fills `second_human_label` and `second_annotator_id` without seeing Annotator 1's labels.
- Run the calibration evaluator (requires a live LLM verifier or configured provider):

```powershell
uv run python -c "from pathlib import Path; from evaluation.runners.calibration_runner import run_calibration_evaluation; print(run_calibration_evaluation(Path('evaluation/calibration/human_labelled_v1.jsonl')))"
```

When comparing verifiers, evaluate: (a) no verifier (`not_verified` baseline), (b) same-model verifier (`LLMClaimVerifier`), and (c) an independent verifier model. Report precision/recall/F1 for unsupported/contradicted detection, full confusion matrix, Cohen's kappa (when two annotators exist), and disagreement examples.

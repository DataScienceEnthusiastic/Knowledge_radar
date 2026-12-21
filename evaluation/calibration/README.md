# Claim-Entailment Human Calibration Guide (Blind Dual-Annotator Packet)

> **Current Status: `not_run` (`0/105` human labels present).**
> Do **not** fill annotator files with an LLM and present them as human labels.
> Do **not** inspect `private_generator_manifest.jsonl` before completing blind annotation.

## Files

- `annotator_a_blind.jsonl` — 105 shuffled `(claim, evidence_text)` pairs for Annotator A (**no** `expected_issue_type` or hints).
- `annotator_b_blind.jsonl` — Identical 105 pairs for Annotator B (**no** `expected_issue_type` or hints).
- `unlabelled_candidates.jsonl` — Blind mirror of the 105 unlabelled pairs (checked by `calibration_runner.py`).
- `private_generator_manifest.jsonl` — Generator intent kept separate for post-adjudication error analysis only.
- `claim_entailment_schema.json` — Allowed label schema.

## Label Definitions & Borderline Examples

Assign exactly **one** primary label per `(claim, evidence_text)` pair:

1. `supported` — Every material fact, entity, number, unit, date, and polarity in `claim` is entailed by `evidence_text`.
   - *Borderline:* `"RTO is 20s"` vs `"Max Failover RTO: 20 seconds"` -> `supported` (equivalent unit paraphrase).
2. `unsupported` — `claim` adds a fact absent from `evidence_text` about the same entity, without directly contradicting it.
   - *Borderline:* `"Built in Zurich"` when evidence only gives qubit relaxation time for the same project -> `unsupported`.
3. `contradicted` — `claim` directly conflicts with `evidence_text` on an entity, capability, or attribute (not purely a flipped negation or number swap).
   - *Borderline:* `"Uses Zigbee"` vs `"Uses LoRaWAN"` -> `contradicted`.
4. `insufficient_evidence` — `evidence_text` is empty, truncated, or too vague to verify or refute `claim`.
   - *Borderline:* `"Truncated at section 2"` when judging statistical significance -> `insufficient_evidence`.
5. `citation_irrelevant` — `evidence_text` talks about a completely different entity/topic than `claim`.
   - *Borderline:* Claim about `Redis Cluster` citing a paragraph on `PostgreSQL MVCC` -> `citation_irrelevant`.
6. `numeric_date_unit_mismatch` — Same entity and relation, but a number, unit (`mg` vs `g`, `L/min` vs `L/hr`, `C` vs `F`, `s` vs `ms`), percentage, or date disagrees.
   - *Borderline:* `"Cost $35 in 2023"` vs `"$20 in 2023; $35 effective March 2025"` -> `numeric_date_unit_mismatch`.
7. `negation_mismatch` — Polarity is flipped (`approved` vs `not approved`, `enabled` vs `disabled`, `requires` vs `does not require`).
   - *Borderline:* `"Remains active"` vs `"was discontinued"` -> `negation_mismatch`.

## Blind Multi-Annotator & Adjudication Protocol

1. Annotator A fills `human_label` and `annotator_id` in `annotator_a_blind.jsonl`.
2. Annotator B independently fills `second_human_label` and `second_annotator_id` in `annotator_b_blind.jsonl` without seeing A's labels.
3. For every disagreement, a third reviewer (or both annotators in a recorded adjudication meeting) assigns a final `adjudicated_label` and records the rationale in `adjudication_notes` (do not overwrite raw A/B labels so Cohen's kappa remains auditable).
4. Evaluate verifiers (no verifier baseline, same-model `LLMClaimVerifier`, and independent verifier model):

```powershell
uv run python -c "from pathlib import Path; from evaluation.runners.calibration_runner import run_calibration_evaluation; print(run_calibration_evaluation(Path('evaluation/calibration/annotator_a_blind.jsonl'), second_annotator_path=Path('evaluation/calibration/annotator_b_blind.jsonl')))"
```

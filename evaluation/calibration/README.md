# Claim-Entailment Human Calibration Guide (Blind Dual-Annotator Packet)

> **Current Status: `not_run` (`0/105` human labels present).**
> Do **not** fill annotator files with an LLM and present them as human labels.
> `private_generator_manifest.jsonl` is **not stored in this repository**; it is held outside the repository with only its LF-normalized SHA-256 commitment recorded in [`commitment.json`](commitment.json).

## Blindness & Anti-Leakage Rules

Before locking human label hashes, annotators **MUST NOT**:
1. Access the escrowed generator-intent manifest (only its SHA-256 commitment is committed in `commitment.json`).
2. View the other annotator's labels.
3. View any automated claim-verifier or LLM output on these 105 pairs.

## Files

- `annotator_a_blind.jsonl` — 105 shuffled `(claim, evidence_text)` pairs for Annotator A (**no** `expected_issue_type` or hints).
- `annotator_b_blind.jsonl` — Identical 105 pairs for Annotator B (**no** `expected_issue_type` or hints).
- `unlabelled_candidates.jsonl` — Blind mirror of the 105 unlabelled pairs.
- `commitment.json` — LF-normalized SHA-256 commitments for the escrowed generator manifest and blind annotator inputs.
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

## Locking, Adjudication & Evaluation Workflow

1. Verify input integrity before annotation: `verify_blind_packet_integrity(Path("evaluation/calibration"))`.
2. Annotator A fills `human_label` and `annotator_id` in `annotator_a_blind.jsonl`; Annotator B independently fills `second_human_label` and `second_annotator_id` in `annotator_b_blind.jsonl`.
3. **Lock hashes before unblinding:** record the SHA-256 of both completed annotator files in `label_lock.json` (`locked_at_utc`, `annotator_a_sha256_lf`, `annotator_b_sha256_lf`) and commit that lock file *before* comparing labels or running verifiers.
4. **Adjudication:** for every disagreement, record `adjudicated_label` and `adjudication_notes` in `adjudicated_v1.jsonl` while preserving raw A/B labels untouched so Cohen's kappa remains auditable.
5. **Unblind & evaluate:** only after `label_lock.json` is committed, verify the escrowed generator manifest matches `private_generator_manifest_sha256_lf` and evaluate (a) no verifier, (b) same-model `LLMClaimVerifier`, and (c) an independent verifier model:

```powershell
uv run python -c "from pathlib import Path; from evaluation.runners.calibration_runner import run_calibration_evaluation; print(run_calibration_evaluation(Path('evaluation/calibration/annotator_a_blind.jsonl'), second_annotator_path=Path('evaluation/calibration/annotator_b_blind.jsonl')))"
```

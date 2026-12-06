# WANAS ? Fictional Memory V2.2 Compatibility Review

**Owner:** Zeinab
**Status:** Experimental validation completed; team approval pending

## 1. Dataset compatibility

- 20 known persons, 120 unique facts, 6 facts per person.
- Person IDs, Fact IDs, ownership, fact types and display tiers preserved.
- 39 text changes: 20 conversation starters and 19 shared memories.
- All 120 records retain `revised_pending_team_approval`.
- V2.1 baseline remains unchanged.

## 2. Frozen E5 replay

- Model: `intfloat/multilingual-e5-small`
- Configuration: `zinab-e5-question-only-typeguard-exploratory-v1`
- Frozen acceptance threshold: `0.8824205`
- Fact-type guard: `fact_type_guard_step15.allowed_fact_types`
- Same synthetic question splits and fixed threshold for both versions.

| Split | Version | Correct accepted | Wrong accepted | Recall@3 | MRR@5 | Unsupported answers |
|---|---|---:|---:|---:|---:|---:|
| validation | V21 | 4/20 | 0 | 0.90 | 0.90 | 0 |
| validation | V22 | 5/20 | 0 | 0.95 | 0.91 | 0 |
| test | V21 | 3/20 | 0 | 1.00 | 0.95 | 0 |
| test | V22 | 4/20 | 0 | 1.00 | 0.95 | 0 |

- Ranking or selection changed on 65 cases across all splits.
- A ranking change does not necessarily indicate an incorrect answer.

## 2B. BM25 fixed-threshold replay

The BM25 replay compared V2.1 and V2.2 using the previously selected
acceptance threshold on the previously inspected synthetic questions.

| Test metric | V2.1 | V2.2 |
|---|---:|---:|
| Correct accepted / 20 | 12 | 13 |
| Recall@3 | 0.90 | 0.90 |
| MRR@5 | 0.7975 | 0.8100 |
| Unsupported answers / 16 | 4 | 4 |
| Wrong accepted facts | 3 | 2 |

Validation correct accepted: 16/20 for both versions.
Validation Recall@3: 0.95 for both versions.

These are previously obtained exploratory replay results.
They do not demonstrate independent generalization.
The detailed BM25 replay evidence should be included in the
final handoff if available.

## 3. Safety checks

- Existing synthetic regression suites: 8/8 passed after installing jsonschema.
- V2.2 integrity audit: PASS, zero detected structural/ownership errors.
- V2.2 runtime safety check: PASS (20 persons x 6 facts in demo mode).
- Cross-person ownership, production synthetic-data blocking,
  production identity blocking, unknown identity and low confidence: PASS.
- These runtime findings were obtained from a temporary local test,
  not an independent production deployment.

## 4. Approval and limitations

- V2.2 is NOT approved for production.
- All records remain pending team approval.
- Existing evaluation questions have been inspected previously.
- The reported improvement is not proof of generalization.
- No actual face-recognition/STT end-to-end evaluation is established here.
- Checked Ahmed face validation table and selected configuration remain
  outstanding unless separately verified.

## 5. Evidence

- `Zenab/data_versions/WANAS_Fictional_Relationships_V2.2.xlsx`
- `Zenab/experiments/evaluate_v22_frozen_e5.py`
- `Zenab/experiments/results/v22_frozen_e5_replay/comparison_report.json`
- `Zenab/experiments/results/v22_frozen_e5_replay/case_comparison.csv`
- `Zenab/experiments/results/v22_frozen_e5_replay/v21_predictions.jsonl`
- `Zenab/experiments/results/v22_frozen_e5_replay/v22_predictions.jsonl`

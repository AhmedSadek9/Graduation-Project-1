
# WANAS Medication Field Extraction: Rule-Based Evaluation Report

## 1. Experiment Overview

**Objective:** Develop and evaluate a rule-based medication field extractor for the WANAS bilingual medication voice-command dataset.

The extractor identifies four important fields from medication-related utterances:

1. Medicine span.
2. Time expression.
3. Postponement duration.
4. Negation presence and span.

The objective was to extract these fields accurately while preserving the original dataset and saving detailed evaluation results for further analysis.

## 2. Dataset Description

The experiment used the WANAS bilingual medication voice-command dataset.

| Property | Value |
|---|---:|
| Dataset size | 240 utterances |
| English utterances | 120 |
| Egyptian Arabic utterances | 120 |
| Total intents | 6 |
| Languages | English and Egyptian Arabic |

The dataset includes the following medication-related intents:

- CONFIRMATION
- DENIAL
- DELAY
- UNCERTAINTY
- PRIOR_DOSE
- SCHEDULE_QUESTION

The dataset contains reference annotations for medicine spans, time expressions, postponement durations, and negation.

## 3. Extraction Method

A rule-based extraction approach was implemented using predefined lexical patterns and extraction functions.

The extraction pipeline consists of four components.

### 3.1 Medicine Extraction

The medicine extraction component identifies medication names and relevant medicine expressions in English and Egyptian Arabic.

Output fields:

- `medicine`
- `medicine_span`

### 3.2 Time Expression Extraction

The time extraction component identifies temporal expressions associated with medication events.

Examples include:

- `just now`
- `امبارح بالليل`
- `امبارح العصر`
- `in the morning or at night`
- `before breakfast tomorrow`
- `الصبح ولا بالليل`

Output field:

- `time_expression`

### 3.3 Postponement Duration Extraction

The duration extraction component identifies how long a medication reminder should be postponed.

Examples include:

- `half an hour`
- `10 minutes`
- `ربع ساعة`

Output fields:

- `postponement_duration_minutes`
- `duration_span`

The extracted duration is represented numerically in minutes.

### 3.4 Negation Extraction

The negation component identifies whether an utterance expresses negation and extracts the relevant negation phrase when present.

Output fields:

- `negation_present`
- `negation_span`

The extraction pipeline combines the four components through the `extract_fields()` function.

## 4. Evaluation Method

The extractor's predictions were compared against the reference annotations in the dataset.

Evaluation was performed separately for each field.

The evaluation considered:

- Exact span matching for medicine, time, duration, and negation spans.
- Boolean correctness for negation presence.
- True positives (TP).
- False positives (FP).
- False negatives (FN).
- Precision.
- Recall.
- F1-score.
- Exact-match accuracy.

Records without reference annotations for a particular span field were excluded from that field's span evaluation. They were not automatically treated as incorrect predictions.

## 5. Evaluation Results

The final evaluation produced the following results.

| Field | Evaluated Records | Exact Matches | Exact-Match Accuracy | Errors |
|---|---:|---:|---:|---:|
| Medicine span | 194 | 194 | 100% | 0 |
| Time expression | 174 | 174 | 100% | 0 |
| Postponement duration | 40 | 40 | 100% | 0 |
| Negation presence | 240 | 240 | 100% | 0 |
| Negation span | 40 | 40 | 100% | 0 |

### 5.1 Medicine Span

- Evaluated annotated records: 194.
- Exact matches: 194.
- Exact-match accuracy: 100%.
- Errors: 0.
- Records skipped because the reference span was missing: 46.

### 5.2 Time Expression

- Evaluated annotated records: 174.
- Exact matches: 174.
- Exact-match accuracy: 100%.
- Errors: 0.
- Records skipped because the reference expression was missing: 66.

### 5.3 Postponement Duration

- Evaluated annotated records: 40.
- Exact matches: 40.
- Exact-match accuracy: 100%.
- Errors: 0.
- Records skipped because the reference duration was missing: 200.

### 5.4 Negation

**Negation presence:**

- Evaluated records: 240.
- Exact matches: 240.
- Exact-match accuracy: 100%.
- Errors: 0.

**Negation span:**

- Evaluated annotated records: 40.
- Exact matches: 40.
- Exact-match accuracy: 100%.
- Errors: 0.
- Records skipped because the reference negation span was missing: 200.

**Important clarification:** The 100% results apply to the records with reference annotations for each span field, and to all 240 records for negation presence. Missing span annotations were skipped rather than counted as correct or incorrect.

## 6. Special Test: Half-Hour Reminder

A dedicated test was performed to verify the handling of postponement requests without an explicitly specified medicine.

**Input utterance:**

`Remind me in half an hour.`

**Expected output:**

```json
{
  "medicine": null,
  "medicine_span": null,
  "time_expression": "half an hour",
  "postponement_duration_minutes": 30,
  "duration_span": "half an hour",
  "negation_present": false,
  "negation_span": null
}
```

**Actual output:** Matched the expected output exactly.

**Result: PASSED**

This confirms that the extractor can identify a 30-minute postponement while leaving the medicine unspecified.

## 7. Runtime Performance

The final extraction and evaluation run reported:

| Measurement | Result |
|---|---:|
| Total records | 240 |
| Total runtime | 0.118619 seconds |
| Average runtime per utterance | 0.494245 milliseconds |

The extraction pipeline processed the dataset quickly, with an average processing time of less than one millisecond per utterance in this run.

These timings describe the extraction and evaluation run in the tested local environment.

## 8. Error Analysis

The final evaluation reported zero errors across all evaluated fields.

The following diagnostic time expressions were also checked and matched their expected references:

| Utterance ID | Expected Time Expression |
|---|---|
| WANAS_NEW_182 | `امبارح بالليل` |
| WANAS_NEW_190 | `امبارح بالليل` |
| WANAS_NEW_200 | `امبارح العصر` |
| WANAS_NEW_216 | `in the morning or at night` |
| WANAS_NEW_219 | `before breakfast tomorrow` |
| WANAS_NEW_236 | `الصبح ولا بالليل` |

The diagnostic examples demonstrate coverage of both English and Egyptian Arabic temporal expressions, including multiword expressions.

## 9. Output Files and Data Preservation

The experiment saved its results in the following files:

**Evaluation results:**

`D:\WANAS_Voice_Dataset\data\medication_extraction_results.json`

This file contains the extraction predictions, evaluation results, runtime information, and half-hour reminder test.

**Field-level error report:**

`D:\WANAS_Voice_Dataset\data\medication_extraction_errors.csv`

This file stores field-level extraction errors. The final evaluation reported zero errors.

The original dataset was not modified.

## 10. Conclusion

The rule-based medication field extractor achieved 100% exact-match accuracy across all evaluated fields in the current 240-utterance WANAS dataset.

It successfully extracted:

- Medicine names and spans.
- Time expressions.
- Postponement durations in minutes.
- Negation presence and spans.

The dedicated half-hour reminder test also passed, confirming that the system can represent a 30-minute delay without requiring a medicine name.

The extractor processed all 240 utterances in approximately 0.119 seconds, with an average runtime of approximately 0.494 milliseconds per utterance.

These results support the use of the rule-based extractor as the current medication field extraction component in WANAS.

**Evaluation status:** Completed.

**Final result:** Zero errors across all evaluated fields. Original dataset preserved.

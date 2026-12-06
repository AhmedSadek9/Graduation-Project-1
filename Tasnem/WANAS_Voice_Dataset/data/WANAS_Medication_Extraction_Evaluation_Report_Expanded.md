# WANAS Medication Extraction Evaluation Report
**Date:** 4 December 2026

## Quantitative Results
| Field | System | Precision | Recall | F1-score | Exact-record accuracy |
|---|---|---:|---:|---:|---:|
| Medicine span | Rule-based | 92.86% | 100.00% | 96.30% | 93.75% |
| Medicine span | Lightweight ML | 80.95% | 87.18% | 83.95% | 77.08% |
| Time expression | Rule-based | 94.74% | 100.00% | 97.30% | 95.83% |
| Time expression | Lightweight ML | 63.04% | 80.56% | 70.73% | 70.83% |

## Executive Summary

This report compares a rule-based extractor with a lightweight machine-learning (ML) extractor for medicine-name and time-expression span extraction in the WANAS medication voice-command dataset.

The evaluation used a held-out test set of 48 utterances. The rule-based extractor achieved higher precision, recall, F1-score, and exact-record accuracy than the lightweight ML approach for both evaluated fields.

The main conclusion is that the rule-based extractor currently outperforms lightweight ML on both medicine-name extraction and time-expression extraction. The ML approach requires further improvement before it can be considered a better replacement.

## Dataset Description

Dataset: WANAS_medication_voice_commands_240_new.json

Total dataset size: 240 utterances.

Training set: 192 utterances.

Held-out test set: 48 utterances.

Split random seed: 42.

The test set contains 24 English utterances and 24 Egyptian Arabic utterances.

The test set is balanced across six intents, with eight examples per intent: CONFIRMATION, DENIAL, DELAY, UNCERTAINTY, PRIOR_DOSE, and SCHEDULE_QUESTION.

The dataset contains 240 scenario IDs for 240 utterances. The split audit found no scenario IDs crossing between training and test sets.

## Train/Test Separation Audit

The split audit checked record IDs, train/test overlap, exact duplicate groups, and scenario IDs.

Results: 240 dataset records; 192 training IDs; 48 test IDs; zero missing IDs; zero IDs outside the dataset; zero train/test ID overlap; zero exact duplicate groups crossing the split; and zero scenarios crossing the split.

The ML feature vectorizer was fitted using training features only. Test features were transformed using the already-fitted vectorizer. The test records were not used to fit the model.

## Methodology

Two approaches were compared: a rule-based extractor and a lightweight token-level ML extractor.

The ML approach used DictVectorizer and LogisticRegression. Separate models were trained for the evaluated extraction fields.

Token features included the current word, prefixes and suffixes, neighboring words, character n-grams, token length, digit information, and token position.

The ML model used class_weight='balanced', max_iter=1000, and random_state=42. Token labels used the BIO scheme: B, I, and O.

The rule-based results were loaded from the existing medication extraction evaluation results. Both approaches were evaluated against the same held-out test references.

## Quantitative Results

The following metrics were calculated on the 48-utterance test set. Precision, recall, and F1 are span-level metrics. Exact-record accuracy measures the proportion of records where the extracted span set exactly matched the reference.

## Error Analysis

The detailed field-level error records are saved in medication_test_error_analysis.csv.

The rule-based medicine extractor produced three false-positive medicine spans, mainly by treating generic words such as 'medicine', 'الدوا', or 'القرص' as specific medicine names when the reference contained no medicine span.

The rule-based time extractor produced two false positives by extracting routine descriptors such as 'evening' and 'daily' as time expressions.

The lightweight ML medicine extractor showed partial spans, missed medicine spans, and additional context words. Examples included extracting 'pill' instead of 'daily pill', missing 'دوا السكر', and adding words such as 'morning' or 'الصبح' beyond the reference span.

The lightweight ML time extractor showed extra words, incomplete spans, fragmented expressions, and false positives. For example, it sometimes added surrounding words to an otherwise correct expression or extracted routine descriptors when the reference contained no time span.

The error CSV contains field-level system errors. A row represents an error for one system and one field; the total row count should not be interpreted as the number of unique utterances.

## Interpretation

For medicine extraction, the rule-based approach achieved an F1-score of 96.30%, compared with 83.95% for lightweight ML.

For time-expression extraction, the rule-based approach achieved an F1-score of 97.30%, compared with 70.73% for lightweight ML.

The rule-based approach performed better on this dataset, including higher exact-record accuracy for both fields.

The results suggest that the current ML feature set and training data are not yet sufficient to outperform the existing rules, particularly for time expressions and Egyptian Arabic phrasing.

## Limitations

The evaluation uses a constructed 240-utterance dataset rather than spontaneous recordings from real users.

The test set is held out by scenario ID, but linguistic patterns and templates may still be similar across the dataset.

The current comparison evaluates medicine-name and time-expression spans only. It does not evaluate postponement-duration extraction or negation extraction.

Per-language performance metrics have not yet been calculated, so the overall results should not be interpreted as proving equal performance in English and Egyptian Arabic.

The results should not be treated as evidence of clinical safety or readiness for deployment without further testing.

## Recommendations and Next Steps

Keep the rule-based extractor as the current baseline for the two evaluated fields.

Review the saved field-level errors and improve rules that incorrectly extract generic medicine words or routine descriptors as spans.

Calculate separate English and Egyptian Arabic metrics to identify language-specific weaknesses.

Continue evaluating postponement duration and negation as separate extraction fields.

If the labeled span dataset grows, consider testing a stronger multilingual token-classification model using the same scenario-separated evaluation design.

Keep the test set fixed during development and avoid tuning against its labels.

## Reproducibility and Files

Dataset: data/WANAS_medication_voice_commands_240_new.json

Split manifest: data/medication_extractor_split.json

Error analysis: data/medication_test_error_analysis.csv

The report documents the comparison of the rule-based and lightweight ML extractors using the saved evaluation results.

## 11. Language-Specific Evaluation

The 48-record held-out test set contains 24 English (`en`) and 24 Egyptian Arabic (`ar-EG`) utterances.

| Field | Language | System | Precision | Recall | F1-score | Exact-record accuracy |
|---|---|---|---:|---:|---:|---:|
| medicine_span | en | Rule-based | 95.24% | 100.00% | 97.56% | 95.83% |
| medicine_span | en | Lightweight ML | 81.82% | 90.00% | 85.71% | 83.33% |
| medicine_span | ar-EG | Rule-based | 90.48% | 100.00% | 95.00% | 91.67% |
| medicine_span | ar-EG | Lightweight ML | 80.00% | 84.21% | 82.05% | 70.83% |
| time_expression | en | Rule-based | 90.48% | 100.00% | 95.00% | 91.67% |
| time_expression | en | Lightweight ML | 81.82% | 94.74% | 87.80% | 83.33% |
| time_expression | ar-EG | Rule-based | 100.00% | 100.00% | 100.00% | 100.00% |
| time_expression | ar-EG | Lightweight ML | 45.83% | 64.71% | 53.66% | 58.33% |


### Language-Specific Interpretation

For medicine-span extraction, rule-based F1 was 97.56% in English and 95.00% in Egyptian Arabic. Lightweight ML achieved 85.71% in English and 82.05% in Egyptian Arabic.

For time-expression extraction, rule-based F1 was 95.00% in English and 100.00% in Egyptian Arabic. Lightweight ML achieved 87.80% in English and 53.66% in Egyptian Arabic.

The largest language-specific weakness is lightweight ML time-expression extraction in Egyptian Arabic. Its lower precision and recall indicate difficulty identifying complete time spans without adding unrelated words or missing parts of expressions.

## 12. Additional Rule-Based Field Results

The original rule-based evaluation also included postponement duration and negation. These fields were not included in the lightweight ML comparison.

| Field | Evaluated records | Correct | Errors | Skipped missing reference | Exact-match accuracy |
|---|---:|---:|---:|---:|---:|
| postponement_duration_minutes | 40 | 40 | 0 | 200 | 100.00% |
| negation_present | 240 | 240 | 0 | 0 | 100.00% |
| negation_span | 40 | 40 | 0 | 200 | 100.00% |


### Interpretation and Limitations

The rule-based extractor achieved 40/40 correct postponement-duration evaluations, 240/240 correct negation-presence evaluations, and 40/40 correct negation-span evaluations.

Records skipped because a reference span or value was missing were not included in the corresponding span/value accuracy. No ML comparison is available for these three fields, so these results do not establish that rule-based extraction is better than ML for them.

The language-specific test contains 24 records per language. These results are useful for identifying weaknesses, but the sample is limited and should be expanded before drawing broad conclusions about language performance.

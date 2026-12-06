
# WANAS Medication Field Extraction: Lightweight ML Comparison

## 1. Experiment Overview

**Objective:** Evaluate whether a lightweight machine-learning model can improve medication entity and time-expression extraction compared with the existing rule-based baseline.

The experiment focused on two fields:

- `medicine_span`
- `time_expression`

The purpose was to determine whether lightweight ML provides a meaningful improvement before considering more complex token-classification fine-tuning.

## 2. Dataset and Experimental Setup

The experiment used the WANAS bilingual medication voice-command dataset.

| Property | Value |
|---|---:|
| Total utterances | 240 |
| Languages | English and Egyptian Arabic |
| English utterances | 120 |
| Egyptian Arabic utterances | 120 |
| Training records | 192 (80%) |
| Testing records | 48 (20%) |
| Random seed | 42 |

The dataset was split using stratification by language and intent to preserve their distributions across training and testing sets.

The test set contained 24 English and 24 Egyptian Arabic utterances, with 8 examples from each intent.

The original dataset and existing baseline files were not modified.

## 3. Methods

### 3.1 Rule-Based Baseline

The existing rule-based extractor uses predefined lexical patterns and extraction rules to identify medicine names and time expressions.

Its predictions were evaluated on the same 48 test records used for the ML experiment.

**Important limitation:** The rule-based extractor was developed and evaluated during the broader dataset-development process. Its rules may have been influenced by examples that subsequently appeared in the test split. Therefore, this comparison is an exploratory holdout comparison rather than a fully independent evaluation of both approaches.

### 3.2 Lightweight Machine Learning

A lightweight token-classification approach was implemented using:

- Regular-expression tokenization.
- Token-level features.
- Prefix and suffix features.
- Character n-gram features.
- BIO-style labels (Beginning, Inside, Outside).
- `DictVectorizer` for feature representation.
- `LogisticRegression` for token classification.

Separate models were trained for medicine spans and time expressions.

The models were trained using the 192 training records and evaluated using the 48 test records.

## 4. Evaluation Results

### 4.1 Medicine Span Extraction

| Metric | Rule-Based | Lightweight ML |
|---|---:|---:|
| True Positives | 39 | 34 |
| False Positives | 3 | 8 |
| False Negatives | 0 | 5 |
| Precision | 92.86% | 80.95% |
| Recall | 100.00% | 87.18% |
| F1-score | **96.30%** | 83.95% |
| Exact-record accuracy | **93.75%** | 77.08% |

The rule-based extractor achieved a higher F1-score and exact-record accuracy.

The ML model missed five reference spans and generated eight false-positive predictions.

### 4.2 Time Expression Extraction

| Metric | Rule-Based | Lightweight ML |
|---|---:|---:|
| True Positives | 36 | 29 |
| False Positives | 2 | 17 |
| False Negatives | 0 | 7 |
| Precision | 94.74% | 63.04% |
| Recall | 100.00% | 80.56% |
| F1-score | **97.30%** | 70.73% |
| Exact-record accuracy | **95.83%** | 70.83% |

The performance difference was larger for time-expression extraction.

The ML model generated considerably more false-positive spans and struggled to identify the exact boundaries of multiword expressions.

### 4.3 Runtime

| Measurement | Medicine Model | Time Model |
|---|---:|---:|
| Training time | 0.8545 seconds | 0.3878 seconds |
| Testing time | 0.0317 seconds | 0.0520 seconds |

**Combined runtime:**

- Total training time: 1.2423 seconds.
- Total testing time: 0.0838 seconds.

The lightweight models were computationally inexpensive. However, their faster execution did not compensate for their lower extraction accuracy.

## 5. Error Analysis

A separate audit examined disagreements between reference annotations, rule-based predictions, and ML predictions.

### 5.1 Medicine Extraction Errors

The main observed error categories were:

**Incomplete span extraction**

The model sometimes extracted only part of a medicine expression.

Example:

- Text: `My daily pill is already taken.`
- Reference: `daily pill`
- ML prediction: `pill`

**Missed Arabic medicine expressions**

The model missed expressions such as `دوا السكر` in several Arabic utterances.

**Extra predictions**

The model sometimes generated additional spans that were not part of the reference.

Example:

- Text: `الجرعة خلصت، أنا أخدت الحباية.`
- Reference: `الحباية`
- ML predictions: `الجرعة`, `الحباية`

### 5.2 Time Expression Errors

The main observed problems were:

**Fragmented multiword expressions**

Example:

- Text: `أخدت الحباية بدري الصبح.`
- Reference: `بدري الصبح`
- ML prediction: `بدري`, `الصبح`

**Overextended spans**

Example:

- Text: `ميعاد العلاج بالليل الساعة كام؟`
- Reference: `بالليل`
- ML prediction: `بالليل الساعة كام`

**Incorrect phrase boundaries**

Example:

- Text: `آخد القرص الصبح ولا بالليل؟`
- Reference: `الصبح ولا بالليل`
- ML predictions: `الصبح ولا`, `بالليل`

**Missed expressions**

The model also missed the reference expression `المعاد` in one schedule-question example.

These errors indicate that the model had difficulty learning exact span boundaries, particularly for Arabic expressions and multiword phrases.

## 6. Unannotated Test Records

The test set also contained records without reference annotations for the evaluated field.

| Field | Records without reference annotations | ML predictions on these records |
|---|---:|---:|
| Medicine | 9 | 3 |
| Time | 12 | 3 |

These predictions cannot automatically be classified as false positives because the corresponding reference annotations are missing.

They were therefore kept separate from the annotated-record disagreement analysis.

## 7. Why Token-Classifier Fine-Tuning Was Not Pursued

The dataset contains 240 utterances, with 192 available for training in this experiment.

Although the dataset has bilingual span annotations, the amount of labeled data is limited for training a more complex token-classification model.

The lightweight experiment also demonstrated difficulties with:

- Exact span boundaries.
- Multiword expressions.
- Arabic medicine terminology.
- Extra predictions.
- Missing reference spans.

Fine-tuning a larger token-classification model at this stage would introduce additional complexity without sufficient evidence that it would improve performance.

Therefore, token-classifier fine-tuning was not pursued in this experiment.

This is a data-sufficiency and experimental-priority decision, not proof that fine-tuning could never work.

## 8. Final Model Selection

The rule-based extractor was selected as the preferred approach for the current WANAS implementation.

Reasons:

1. It achieved higher F1-scores for both evaluated fields.
2. It achieved higher exact-record accuracy.
3. It produced fewer false-positive predictions.
4. It successfully extracted the annotated spans in the evaluated test records, with no false negatives.
5. It is simpler to maintain and does not require model training.

The lightweight ML approach remains a useful experimental baseline and provides evidence about the limitations of using a small dataset for token-level span extraction.

The results should be interpreted with the test-set and baseline-development limitation described earlier.

## 9. Conclusion

The experiment compared a rule-based extractor with a lightweight machine-learning approach for medicine-span and time-expression extraction in bilingual WANAS medication voice commands.

The rule-based approach achieved an F1-score of **96.30%** for medicine extraction and **97.30%** for time-expression extraction. The lightweight ML approach achieved **83.95%** and **70.73%**, respectively.

Although the ML models trained and tested quickly, they produced more incorrect predictions and struggled with exact phrase boundaries, particularly in Egyptian Arabic.

Based on these findings, the rule-based extractor remains the preferred implementation for the current project. Token-classifier fine-tuning was deferred because the available labeled dataset is too small to justify the additional complexity at this stage.

**Experiment status:** Lightweight ML comparison completed. Results saved to `medication_ml_comparison_results.json`. Original dataset and baseline files preserved.


import json
import re
import time
from pathlib import Path
from collections import Counter

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression


# ============================================================
# WANAS - RULE-BASED vs LIGHTWEIGHT ML COMPARISON
# Medicine and time-expression span extraction
# ============================================================

BASE_DIR = Path(r"D:\WANAS_Voice_Dataset")
DATA_DIR = BASE_DIR / "data"

DATA_FILE = DATA_DIR / "WANAS_medication_voice_commands_240_new.json"
BASELINE_FILE = DATA_DIR / "medication_extraction_results.json"
SPLIT_FILE = DATA_DIR / "medication_extractor_split.json"
OUTPUT_FILE = DATA_DIR / "medication_ml_comparison_results.json"

FIELDS = ["medicine_span", "time_expression"]


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

with open(DATA_FILE, encoding="utf-8") as f:
    records = json.load(f)["records"]

with open(BASELINE_FILE, encoding="utf-8") as f:
    baseline_data = json.load(f)

with open(SPLIT_FILE, encoding="utf-8") as f:
    split = json.load(f)

baseline_records = {
    r["utterance_id"]: r
    for r in baseline_data["records"]
}

train_ids = set(split["train_ids"])
test_ids = set(split["test_ids"])

train_records = [
    r for r in records
    if r["utterance_id"] in train_ids
]

test_records = [
    r for r in records
    if r["utterance_id"] in test_ids
]

assert len(train_records) == 192
assert len(test_records) == 48
assert train_ids.isdisjoint(test_ids)
assert len(baseline_records) == len(records)

print("=" * 65)
print("WANAS LIGHTWEIGHT ML COMPARISON")
print("=" * 65)
print("Training records:", len(train_records))
print("Testing records:", len(test_records))


# ------------------------------------------------------------
# 2. TOKENIZATION
# ------------------------------------------------------------

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text):
    return [
        (match.group(), match.start(), match.end())
        for match in TOKEN_PATTERN.finditer(text)
    ]


# ------------------------------------------------------------
# 3. TOKEN FEATURES
# ------------------------------------------------------------

def token_features(tokens, index):
    word, start, end = tokens[index]
    lower = word.lower()

    features = {
        "word": lower,
        "prefix1": lower[:1],
        "prefix2": lower[:2],
        "prefix3": lower[:3],
        "suffix1": lower[-1:],
        "suffix2": lower[-2:],
        "suffix3": lower[-3:],
        "is_digit": word.isdigit(),
        "length": min(len(word), 15),
        "position_start": index == 0,
        "position_end": index == len(tokens) - 1,
    }

    for offset in [-2, -1, 1, 2]:
        neighbor_index = index + offset

        if 0 <= neighbor_index < len(tokens):
            neighbor = tokens[neighbor_index][0].lower()
            features[f"word_{offset}"] = neighbor

    # Character n-grams help with Arabic and English variations.
    padded = f"^{lower}$"

    for n in [2, 3, 4]:
        for i in range(len(padded) - n + 1):
            gram = padded[i:i + n]
            features[f"char_{n}_{gram}"] = 1

    return features


def document_features(text):
    tokens = tokenize(text)

    return [
        token_features(tokens, i)
        for i in range(len(tokens))
    ]


# ------------------------------------------------------------
# 4. CONVERT REFERENCE SPANS TO BIO LABELS
# ------------------------------------------------------------

def make_token_labels(text, span):
    tokens = tokenize(text)
    labels = ["O"] * len(tokens)

    if not span:
        return tokens, labels

    start = text.find(span)

    if start == -1:
        raise ValueError(
            f"Reference span not found: {span} | Text: {text}"
        )

    end = start + len(span)

    overlapping_tokens = [
        i for i, (_, token_start, token_end) in enumerate(tokens)
        if token_start < end and token_end > start
    ]

    if not overlapping_tokens:
        raise ValueError(f"No tokens found for span: {span}")

    labels[overlapping_tokens[0]] = "B"

    for i in overlapping_tokens[1:]:
        labels[i] = "I"

    return tokens, labels


# ------------------------------------------------------------
# 5. TRAIN ONE MODEL PER FIELD
# ------------------------------------------------------------

def train_field_model(field):
    X_train = []
    y_train = []

    for record in train_records:
        text = record["text"]
        span = record.get(field)

        tokens, labels = make_token_labels(text, span)

        X_train.extend([
            token_features(tokens, i)
            for i in range(len(tokens))
        ])

        y_train.extend(labels)

    vectorizer = DictVectorizer(sparse=True)
    X_vectorized = vectorizer.fit_transform(X_train)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_vectorized, y_train)

    return vectorizer, model


# ------------------------------------------------------------
# 6. PREDICT SPANS
# ------------------------------------------------------------

def predict_spans(text, vectorizer, model):
    tokens = tokenize(text)

    if not tokens:
        return []

    features = [
        token_features(tokens, i)
        for i in range(len(tokens))
    ]

    X = vectorizer.transform(features)
    labels = model.predict(X)

    predicted_spans = []
    current_start = None
    current_end = None

    for i, label in enumerate(labels):
        word, start, end = tokens[i]

        if label == "B":
            if current_start is not None:
                predicted_spans.append(
                    text[current_start:current_end].strip()
                )

            current_start = start
            current_end = end

        elif label == "I":
            if current_start is None:
                current_start = start

            current_end = end

        else:
            if current_start is not None:
                predicted_spans.append(
                    text[current_start:current_end].strip()
                )

                current_start = None
                current_end = None

    if current_start is not None:
        predicted_spans.append(
            text[current_start:current_end].strip()
        )

    return [
        span for span in predicted_spans
        if span
    ]


# ------------------------------------------------------------
# 7. EXACT-SPAN EVALUATION
# ------------------------------------------------------------

def evaluate_predictions(gold_by_id, predicted_by_id):
    true_positive = 0
    false_positive = 0
    false_negative = 0
    exact_records = 0

    for utterance_id, gold in gold_by_id.items():
        predicted = predicted_by_id.get(utterance_id, set())

        true_positive += len(gold & predicted)
        false_positive += len(predicted - gold)
        false_negative += len(gold - predicted)

        if gold == predicted:
            exact_records += 1

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_record_accuracy": exact_records / len(gold_by_id),
        "exact_records": exact_records,
        "total_records": len(gold_by_id)
    }


# ------------------------------------------------------------
# 8. TRAIN AND EVALUATE
# ------------------------------------------------------------

all_results = {}
total_training_time = 0
total_test_time = 0

for field in FIELDS:

    print("\n" + "=" * 65)
    print("FIELD:", field)
    print("=" * 65)

    training_start = time.perf_counter()

    vectorizer, model = train_field_model(field)

    training_time = time.perf_counter() - training_start
    total_training_time += training_time

    gold_by_id = {}
    baseline_by_id = {}
    ml_by_id = {}
    detailed_results = []

    testing_start = time.perf_counter()

    for record in test_records:
        uid = record["utterance_id"]
        text = record["text"]

        reference = record.get(field)

        gold = {reference} if reference else set()

        baseline_prediction = (
            baseline_records[uid]
            .get("prediction", {})
            .get(field)
        )

        baseline = (
            {baseline_prediction}
            if baseline_prediction else set()
        )

        ml_predictions = set(
            predict_spans(text, vectorizer, model)
        )

        gold_by_id[uid] = gold
        baseline_by_id[uid] = baseline
        ml_by_id[uid] = ml_predictions

        detailed_results.append({
            "utterance_id": uid,
            "text": text,
            "reference": reference,
            "rule_based_prediction": sorted(baseline),
            "ml_prediction": sorted(ml_predictions)
        })

    testing_time = time.perf_counter() - testing_start
    total_test_time += testing_time

    baseline_metrics = evaluate_predictions(
        gold_by_id,
        baseline_by_id
    )

    ml_metrics = evaluate_predictions(
        gold_by_id,
        ml_by_id
    )

    all_results[field] = {
        "training_time_seconds": training_time,
        "testing_time_seconds": testing_time,
        "baseline": baseline_metrics,
        "lightweight_ml": ml_metrics,
        "examples": detailed_results
    }

    for name, metrics in [
        ("RULE-BASED BASELINE", baseline_metrics),
        ("LIGHTWEIGHT ML", ml_metrics)
    ]:
        print("\n", name)
        print("TP:", metrics["true_positive"])
        print("FP:", metrics["false_positive"])
        print("FN:", metrics["false_negative"])
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1: {metrics['f1']:.4f}")
        print(
            "Exact record accuracy:",
            f"{metrics['exact_record_accuracy']:.2%}"
        )

    print(f"\nTraining time: {training_time:.4f} seconds")
    print(f"Testing time: {testing_time:.4f} seconds")


# ------------------------------------------------------------
# 9. SAVE RESULTS
# ------------------------------------------------------------

output = {
    "experiment": "WANAS rule-based vs lightweight ML",
    "training_records": len(train_records),
    "testing_records": len(test_records),
    "random_seed": 42,
    "fields": all_results,
    "total_training_time_seconds": total_training_time,
    "total_testing_time_seconds": total_test_time
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)
print("Total training time:", round(total_training_time, 4), "seconds")
print("Total testing time:", round(total_test_time, 4), "seconds")
print("Results saved to:")
print(OUTPUT_FILE)
print("\nOriginal dataset and baseline files were NOT modified.")

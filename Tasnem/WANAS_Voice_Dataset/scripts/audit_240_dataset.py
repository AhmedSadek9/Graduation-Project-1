import json
from pathlib import Path
from collections import Counter

DATASET_PATH = Path(
    r"D:\WANAS_Voice_Dataset\data\WANAS_medication_voice_commands_240_new.json"
)

EXPECTED_INTENTS = [
    "CONFIRMATION",
    "DENIAL",
    "DELAY",
    "UNCERTAINTY",
    "PRIOR_DOSE",
    "SCHEDULE_QUESTION"
]

EXPECTED_LANGUAGES = ["en", "ar-EG"]

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

records = dataset["records"]

errors = []
warnings = []

# 1. Total records
if len(records) != 240:
    errors.append(f"Expected 240 records, found {len(records)}.")

# 2. Required fields
required_fields = [
    "utterance_id",
    "language",
    "text",
    "intent",
    "medicine",
    "medicine_span",
    "time_expression",
    "relevant_time",
    "needs_clarification",
    "annotation_rationale"
]

for record in records:
    uid = record.get("utterance_id", "UNKNOWN")

    for field in required_fields:
        if field not in record:
            errors.append(f"{uid}: Missing field '{field}'.")

    if not isinstance(record.get("text"), str) or not record["text"].strip():
        errors.append(f"{uid}: Empty or invalid text.")

    if not isinstance(record.get("needs_clarification"), bool):
        errors.append(f"{uid}: needs_clarification must be True or False.")

# 3. Unique IDs and texts
ids = [r.get("utterance_id") for r in records]
texts = [r.get("text") for r in records]

duplicate_ids = [
    item for item, count in Counter(ids).items()
    if count > 1
]

duplicate_texts = [
    item for item, count in Counter(texts).items()
    if count > 1
]

if duplicate_ids:
    errors.append(f"Duplicate IDs: {duplicate_ids}")

if duplicate_texts:
    errors.append(f"Duplicate utterances: {duplicate_texts}")

# 4. Language and intent distribution
language_counts = Counter(r.get("language") for r in records)
intent_counts = Counter(r.get("intent") for r in records)

print("\n========== FINAL DATASET AUDIT ==========")
print(f"Total records: {len(records)}")
print(f"Unique IDs: {len(set(ids))}")
print(f"Unique texts: {len(set(texts))}")

print("\nLANGUAGE DISTRIBUTION")
for language in EXPECTED_LANGUAGES:
    print(f"{language}: {language_counts.get(language, 0)}")
    if language_counts.get(language, 0) != 120:
        errors.append(f"Unexpected count for language {language}.")

print("\nINTENT DISTRIBUTION")
for intent in EXPECTED_INTENTS:
    print(f"{intent}: {intent_counts.get(intent, 0)}")
    if intent_counts.get(intent, 0) != 40:
        errors.append(f"Unexpected count for intent {intent}.")

# 5. Language-intent balance
print("\nLANGUAGE / INTENT BALANCE")

for language in EXPECTED_LANGUAGES:
    for intent in EXPECTED_INTENTS:
        count = sum(
            1 for r in records
            if r.get("language") == language
            and r.get("intent") == intent
        )

        print(f"{language} | {intent}: {count}")

        if count != 20:
            errors.append(
                f"Expected 20 records for {language} / {intent}, found {count}."
            )

# 6. Annotation span validation
span_fields = [
    "medicine_span",
    "time_expression",
    "negation_span",
    "duration_span"
]

for record in records:
    uid = record.get("utterance_id", "UNKNOWN")
    utterance = record.get("text", "")

    for field in span_fields:
        span = record.get(field)

        if span is not None:
            if not isinstance(span, str) or not span:
                errors.append(f"{uid}: Invalid {field}.")
            elif span not in utterance:
                errors.append(
                    f"{uid}: {field} '{span}' is not an exact text substring."
                )

    medicine = record.get("medicine")
    medicine_span = record.get("medicine_span")

    if medicine is not None and medicine_span is not None:
        if medicine != medicine_span:
            warnings.append(
                f"{uid}: medicine and medicine_span do not match."
            )

# 7. Intent and relevant-time checks
valid_times = {
    "CURRENT",
    "PAST",
    "FUTURE",
    "UNCERTAIN",
    "NOT_SPECIFIED"
}

for record in records:
    uid = record.get("utterance_id", "UNKNOWN")

    if record.get("intent") not in EXPECTED_INTENTS:
        errors.append(f"{uid}: Invalid intent.")

    if record.get("relevant_time") not in valid_times:
        errors.append(
            f"{uid}: Unexpected relevant_time '{record.get('relevant_time')}'."
        )

# 8. Final results
print("\n========== AUDIT RESULTS ==========")

print(f"Errors: {len(errors)}")
print(f"Warnings: {len(warnings)}")

if errors:
    print("\nERROR DETAILS")
    for error in errors:
        print("-", error)

if warnings:
    print("\nWARNINGS")
    for warning in warnings:
        print("-", warning)

if not errors:
    print("\nSTRUCTURAL AUDIT PASSED")
else:
    print("\nSTRUCTURAL AUDIT FAILED")

print("\nDataset was NOT modified.")
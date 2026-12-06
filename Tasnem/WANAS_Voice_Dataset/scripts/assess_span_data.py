
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

# ============================================================
# WANAS - LABELED SPAN DATA SUFFICIENCY ASSESSMENT
# ============================================================

DATA_FILE = Path(
    r"D:\WANAS_Voice_Dataset\data\WANAS_medication_voice_commands_240_new.json"
)

FIELDS = {
    "medicine": "medicine_span",
    "time": "time_expression",
    "duration": "duration_span",
    "negation": "negation_span",
}


def load_records():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        records = data.get("records", data.get("utterances"))
        if isinstance(records, list):
            return records

    raise ValueError("Could not find the dataset records list.")


def find_span(text, span):
    """Find exact annotated span, allowing case differences."""
    if not isinstance(text, str) or not isinstance(span, str):
        return None

    position = text.casefold().find(span.casefold())

    if position == -1:
        return None

    return position, position + len(span)


def tokenize_with_offsets(text):
    """Simple word/punctuation tokenizer with character offsets."""
    return [
        (match.group(), match.start(), match.end())
        for match in re.finditer(r"\w+|[^\w\s]", text, re.UNICODE)
    ]


def assess_field(records, field_name, annotation_key):
    labeled = []
    missing = 0
    invalid = []
    unique_spans = set()

    by_language = defaultdict(Counter)
    by_intent = defaultdict(Counter)

    bio_counts = Counter()

    for record in records:
        text = record.get("text", "")
        span = record.get(annotation_key)
        language = record.get("language", "UNKNOWN")
        intent = record.get("intent", "UNKNOWN")

        if span is None:
            missing += 1
            continue

        if not isinstance(span, str) or not span.strip():
            invalid.append(record)
            continue

        offsets = find_span(text, span)

        if offsets is None:
            invalid.append(record)
            continue

        start, end = offsets
        labeled.append(record)
        unique_spans.add(span.casefold())

        by_language[language]["labeled"] += 1
        by_intent[intent]["labeled"] += 1

        tokens = tokenize_with_offsets(text)

        for token, token_start, token_end in tokens:
            overlaps = token_start < end and token_end > start

            if not overlaps:
                bio_counts["O"] += 1
            elif token_start >= start and token_end <= end:
                # First token of the span is B; remaining tokens are I.
                if token_start == min(
                    t[1] for t in tokens
                    if t[1] < end and t[2] > start
                ):
                    bio_counts["B"] += 1
                else:
                    bio_counts["I"] += 1
            else:
                bio_counts["PARTIAL"] += 1

    print("\n" + "=" * 65)
    print(f"FIELD: {field_name.upper()}")
    print("=" * 65)

    print(f"Total records: {len(records)}")
    print(f"Labeled spans: {len(labeled)}")
    print(f"Missing spans: {missing}")
    print(f"Invalid/non-matching spans: {len(invalid)}")
    print(f"Unique span expressions: {len(unique_spans)}")

    print("\nBy language:")
    for language, counts in sorted(by_language.items()):
        print(f"  {language}: {counts['labeled']}")

    print("\nBy intent:")
    for intent, counts in sorted(by_intent.items()):
        print(f"  {intent}: {counts['labeled']}")

    print("\nApproximate BIO token counts:")
    print(f"  B tokens: {bio_counts['B']}")
    print(f"  I tokens: {bio_counts['I']}")
    print(f"  O tokens: {bio_counts['O']}")
    print(f"  Partial token overlaps: {bio_counts['PARTIAL']}")

    if invalid:
        print("\nInvalid span examples:")
        for record in invalid[:5]:
            print(
                record.get("utterance_id"),
                "| text:", record.get("text"),
                "| span:", record.get(annotation_key)
            )

    return {
        "field": field_name,
        "labeled": len(labeled),
        "missing": missing,
        "invalid": len(invalid),
        "unique_spans": len(unique_spans),
        "languages": {
            key: value["labeled"]
            for key, value in by_language.items()
        },
        "intents": {
            key: value["labeled"]
            for key, value in by_intent.items()
        },
        "bio_counts": dict(bio_counts),
    }


def main():
    print("=" * 65)
    print("WANAS TOKEN-CLASSIFIER DATA SUFFICIENCY ASSESSMENT")
    print("=" * 65)

    records = load_records()
    print(f"\nDataset loaded: {len(records)} records")

    results = []

    for field_name, annotation_key in FIELDS.items():
        results.append(
            assess_field(records, field_name, annotation_key)
        )

    output_file = DATA_FILE.parent / "span_data_assessment.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print("ASSESSMENT SUMMARY")
    print("=" * 65)

    for result in results:
        print(
            f"{result['field']:12} "
            f"| labeled: {result['labeled']:3} "
            f"| unique spans: {result['unique_spans']:3} "
            f"| invalid: {result['invalid']:3}"
        )

    print("\nAssessment saved to:")
    print(output_file)

    print("\nOriginal dataset was NOT modified.")


if __name__ == "__main__":
    main()

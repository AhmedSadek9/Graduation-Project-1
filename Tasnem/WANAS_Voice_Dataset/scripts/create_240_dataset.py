
import json
from pathlib import Path
from collections import Counter

# ============================================================
# WANAS MEDICATION VOICE COMMANDS DATASET
# 240 NEW UTTERANCES
#
# Languages:
#   en    = English
#   ar-EG = Egyptian Arabic
#
# Intents:
#   CONFIRMATION
#   DENIAL
#   DELAY
#   UNCERTAINTY
#   PRIOR_DOSE
#   SCHEDULE_QUESTION
# ============================================================


OUTPUT_FILE = (
    Path("data")
    / "WANAS_medication_voice_commands_240_new.json"
)

INTENTS = [
    "CONFIRMATION",
    "DENIAL",
    "DELAY",
    "UNCERTAINTY",
    "PRIOR_DOSE",
    "SCHEDULE_QUESTION",
]

LANGUAGES = ["en", "ar-EG"]

records = []


# ============================================================
# MEDICINE OPTIONS
# ============================================================

MEDICINES_EN = [
    "blood pressure tablet",
    "vitamin capsule",
    "stomach medicine",
    "allergy tablet",
    "diabetes medicine",
]

MEDICINES_AR = [
    "قرص الضغط",
    "كبسولة الفيتامين",
    "دواء المعدة",
    "قرص الحساسية",
    "دواء السكر",
]


# ============================================================
# DATA GENERATION HELPER
# ============================================================

def add_group(
    language,
    intent,
    templates,
    values,
    relevant_time,
    medicine_required=True,
    time_expression=None,
    delay_minutes=None,
    duration_span=None,
    negation_present=False,
    negation_span=None,
    needs_clarification=False,
    rationale="",
):
    """
    Creates 20 utterances for one language and one intent.

    Four sentence patterns multiplied by five values
    produce 20 unique utterances.
    """

    if len(templates) != 4:
        raise ValueError(
            f"{intent}/{language}: expected 4 templates."
        )

    if len(values) != 5:
        raise ValueError(
            f"{intent}/{language}: expected 5 values."
        )

    for template in templates:
        for value in values:

            if medicine_required:
                medicine = value
                text = template.format(med=medicine)

                medicine_span = medicine

                if medicine not in text:
                    raise ValueError(
                        f"Medicine span missing: {text}"
                    )

            else:
                medicine = None
                medicine_span = None
                text = template.format(value=value)

            actual_time_expression = time_expression
            actual_delay = delay_minutes
            actual_duration_span = duration_span

            if intent == "DELAY":
                actual_time_expression = value
                actual_delay = value["minutes"]
                actual_duration_span = value["span"]
                text = template.format(
                    duration=value["span"]
                )

            elif intent == "PRIOR_DOSE":
                actual_time_expression = value
                text = template.format(time=value)

            elif intent == "SCHEDULE_QUESTION":
                actual_time_expression = value
                text = template.format(time=value)

            elif intent == "CONFIRMATION":
                text = template.format(med=medicine)

            elif intent == "DENIAL":
                text = template.format(med=medicine)

            elif intent == "UNCERTAINTY":
                text = template.format(med=medicine)

            if negation_span is not None:
                if negation_span not in text:
                    raise ValueError(
                        f"Negation span missing: {text}"
                    )

            records.append({
                "language": language,
                "text": text,
                "intent": intent,
                "medicine": medicine,
                "medicine_span": medicine_span,
                "time_expression": actual_time_expression,
                "relevant_time": relevant_time,
                "postponement_duration_minutes": actual_delay,
                "duration_span": actual_duration_span,
                "negation_present": negation_present,
                "negation_span": negation_span,
                "needs_clarification": needs_clarification,
                "annotation_rationale": rationale,
            })


# ============================================================
# 1. CONFIRMATION — ENGLISH
# ============================================================

add_group(
    language="en",
    intent="CONFIRMATION",
    templates=[
        "I took my {med} just now.",
        "Yes, I have taken the {med} just now.",
        "The {med} is done; I took it just now.",
        "I can confirm that I swallowed my {med} just now.",
    ],
    values=MEDICINES_EN,
    relevant_time="CURRENT",
    time_expression="just now",
    rationale=(
        "Clearly confirms that the current medication dose "
        "has been taken."
    ),
)


# ============================================================
# 2. CONFIRMATION — EGYPTIAN ARABIC
# ============================================================

add_group(
    language="ar-EG",
    intent="CONFIRMATION",
    templates=[
        "أنا أخدت {med} دلوقتي.",
        "أيوه، أنا خدت {med} دلوقتي.",
        "خلاص، أنا أخدت {med} دلوقتي.",
        "بأكدلك إني بلعت {med} دلوقتي.",
    ],
    values=MEDICINES_AR,
    relevant_time="CURRENT",
    time_expression="دلوقتي",
    rationale="تأكيد واضح على أخذ الجرعة الحالية.",
)


# ============================================================
# 3. DENIAL — ENGLISH
# ============================================================

add_group(
    language="en",
    intent="DENIAL",
    templates=[
        "I haven't taken my {med} yet.",
        "No, I haven't swallowed the {med}.",
        "I haven't had the {med} for this reminder.",
        "I haven't taken the scheduled {med} yet.",
    ],
    values=MEDICINES_EN,
    relevant_time="CURRENT",
    negation_present=True,
    negation_span="haven't",
    rationale=(
        "Clearly denies taking the current scheduled dose. "
        "It must not be classified as confirmation."
    ),
)


# ============================================================
# 4. DENIAL — EGYPTIAN ARABIC
# ============================================================

add_group(
    language="ar-EG",
    intent="DENIAL",
    templates=[
        "أنا لسه ماخدتش {med}.",
        "لأ، ماخدتش {med} لحد دلوقتي.",
        "أنا ماخدتش {med} بتاع التذكير ده.",
        "لسه ماخدتش الجرعة بتاعة {med}.",
    ],
    values=MEDICINES_AR,
    relevant_time="CURRENT",
    negation_present=True,
    negation_span="ماخدتش",
    rationale="نفي واضح لأخذ الجرعة الحالية.",
)


# ============================================================
# 5. DELAY — ENGLISH
# ============================================================

DELAY_VALUES_EN = [
    {"span": "5 minutes", "minutes": 5},
    {"span": "10 minutes", "minutes": 10},
    {"span": "15 minutes", "minutes": 15},
    {"span": "30 minutes", "minutes": 30},
    {"span": "one hour", "minutes": 60},
]

add_group(
    language="en",
    intent="DELAY",
    templates=[
        "Please remind me about my medicine in {duration}.",
        "Wait {duration}, then remind me about the dose.",
        "Can you snooze my medication reminder for {duration}?",
        "I'm busy right now. Remind me again after {duration}.",
    ],
    values=DELAY_VALUES_EN,
    relevant_time="FUTURE",
    medicine_required=False,
    rationale=(
        "Requests postponement of a reminder. "
        "It does not confirm or deny taking the medication."
    ),
)


# ============================================================
# 6. DELAY — EGYPTIAN ARABIC
# ============================================================

DELAY_VALUES_AR = [
    {"span": "خمس دقايق", "minutes": 5},
    {"span": "عشر دقايق", "minutes": 10},
    {"span": "ربع ساعة", "minutes": 15},
    {"span": "نص ساعة", "minutes": 30},
    {"span": "ساعة", "minutes": 60},
]

add_group(
    language="ar-EG",
    intent="DELAY",
    templates=[
        "فكرني بالجرعة بعد {duration}.",
        "استنى {duration} وبعدين فكرني بالدواء.",
        "ممكن تأجل التذكير لمدة {duration}؟",
        "أنا مشغول دلوقتي، فكرني تاني بعد {duration}.",
    ],
    values=DELAY_VALUES_AR,
    relevant_time="FUTURE",
    medicine_required=False,
    rationale="طلب تأجيل التذكير وليس تأكيد أو نفي أخذ الجرعة.",
)


# ============================================================
# 7. UNCERTAINTY — ENGLISH
# ============================================================

add_group(
    language="en",
    intent="UNCERTAINTY",
    templates=[
        "I'm not sure whether I took my {med}.",
        "I can't remember if I swallowed the {med}; I'm not sure.",
        "I think I may have taken the {med}, but I'm not sure.",
        "I'm not sure if the {med} from this reminder was taken.",
    ],
    values=MEDICINES_EN,
    relevant_time="UNCERTAIN",
    negation_present=True,
    negation_span="not sure",
    needs_clarification=True,
    rationale=(
        "Expresses uncertainty about the current dose. "
        "Requires clarification and must not become confirmation."
    ),
)


# ============================================================
# 8. UNCERTAINTY — EGYPTIAN ARABIC
# ============================================================

add_group(
    language="ar-EG",
    intent="UNCERTAINTY",
    templates=[
        "مش متأكد إذا كنت أخدت {med} ولا لأ.",
        "أنا مش متأكد إني بلعت {med}.",
        "يمكن أكون أخدت {med} بس مش متأكد.",
        "مش متأكد إذا جرعة {med} بتاعة التذكير اتاخدت.",
    ],
    values=MEDICINES_AR,
    relevant_time="UNCERTAIN",
    negation_present=True,
    negation_span="مش متأكد",
    needs_clarification=True,
    rationale="عدم يقين بشأن الجرعة الحالية ويحتاج إلى استيضاح.",
)


# ============================================================
# 9. PRIOR_DOSE — ENGLISH
# ============================================================

PRIOR_TIMES_EN = [
    "yesterday morning",
    "last night",
    "two hours ago",
    "after breakfast yesterday",
    "earlier this morning",
]

add_group(
    language="en",
    intent="PRIOR_DOSE",
    templates=[
        "I took my medicine {time}.",
        "I already had my dose {time}.",
        "My medication was taken {time}.",
        "I remember swallowing the medicine {time}.",
    ],
    values=PRIOR_TIMES_EN,
    relevant_time="PAST",
    medicine_required=False,
    rationale=(
        "Reports a completed dose in the past, "
        "not confirmation of the current reminder."
    ),
)


# ============================================================
# 10. PRIOR_DOSE — EGYPTIAN ARABIC
# ============================================================

PRIOR_TIMES_AR = [
    "امبارح الصبح",
    "امبارح بالليل",
    "من ساعتين",
    "بعد الفطار امبارح",
    "الصبح بدري النهارده",
]

add_group(
    language="ar-EG",
    intent="PRIOR_DOSE",
    templates=[
        "أنا أخدت الدوا {time}.",
        "أنا كنت واخد الجرعة {time}.",
        "الدواء أخدته {time}.",
        "فاكر إني بلعت الدوا {time}.",
    ],
    values=PRIOR_TIMES_AR,
    relevant_time="PAST",
    medicine_required=False,
    rationale="الإبلاغ عن جرعة سابقة وليس تأكيد الجرعة الحالية.",
)


# ============================================================
# 11. SCHEDULE QUESTION — ENGLISH
# ============================================================

SCHEDULE_TIMES_EN = [
    "tomorrow morning",
    "after breakfast tomorrow",
    "tonight",
    "before lunch tomorrow",
    "at bedtime tonight",
]

add_group(
    language="en",
    intent="SCHEDULE_QUESTION",
    templates=[
        "Which medicine am I supposed to take {time}?",
        "Do I have a medication scheduled {time}?",
        "Can you check what I should take {time}?",
        "What does my medication schedule say about {time}?",
    ],
    values=SCHEDULE_TIMES_EN,
    relevant_time="FUTURE",
    medicine_required=False,
    needs_clarification=True,
    rationale=(
        "Asks for medication schedule information. "
        "The system must check the schedule before answering."
    ),
)


# ============================================================
# 12. SCHEDULE QUESTION — EGYPTIAN ARABIC
# ============================================================

SCHEDULE_TIMES_AR = [
    "بكرة الصبح",
    "بكرة بعد الفطار",
    "الليلة",
    "بكرة قبل الغدا",
    "النهارده قبل النوم",
]

add_group(
    language="ar-EG",
    intent="SCHEDULE_QUESTION",
    templates=[
        "أنهي دوا المفروض آخده {time}؟",
        "هل عندي دواء معاده {time}؟",
        "ممكن تشوف المفروض آخد إيه {time}؟",
        "جدول الأدوية بيقول آخد إيه {time}؟",
    ],
    values=SCHEDULE_TIMES_AR,
    relevant_time="FUTURE",
    medicine_required=False,
    needs_clarification=True,
    rationale="سؤال عن جدول الأدوية ويحتاج إلى مراجعة الجدول.",
)


# ============================================================
# ASSIGN UNIQUE IDS
# ============================================================

for index, record in enumerate(records, start=1):

    record["scenario_id"] = (
        f"WANAS_NEW_SC_{index:03d}"
    )

    record["utterance_id"] = (
        f"WANAS_NEW_{index:03d}"
    )


# ============================================================
# VALIDATION
# ============================================================

errors = []

expected_total = 240

if len(records) != expected_total:
    errors.append(
        f"Expected {expected_total} records, got {len(records)}"
    )


# Check unique IDs

scenario_ids = [
    r["scenario_id"] for r in records
]

utterance_ids = [
    r["utterance_id"] for r in records
]

if len(scenario_ids) != len(set(scenario_ids)):
    errors.append("Duplicate scenario IDs found.")

if len(utterance_ids) != len(set(utterance_ids)):
    errors.append("Duplicate utterance IDs found.")


# Check language distribution

language_counts = Counter(
    r["language"] for r in records
)

if language_counts != {
    "en": 120,
    "ar-EG": 120
}:
    errors.append(
        f"Incorrect language distribution: {language_counts}"
    )


# Check intent distribution

intent_counts = Counter(
    r["intent"] for r in records
)

for intent in INTENTS:

    if intent_counts[intent] != 40:
        errors.append(
            f"{intent}: expected 40 records, "
            f"got {intent_counts[intent]}"
        )


# Check language x intent distribution

for language in LANGUAGES:

    for intent in INTENTS:

        count = sum(
            1 for r in records
            if r["language"] == language
            and r["intent"] == intent
        )

        if count != 20:
            errors.append(
                f"{language}/{intent}: "
                f"expected 20, got {count}"
            )


# Check required fields and annotation types

for record in records:

    uid = record["utterance_id"]
    text = record["text"]

    required_fields = [
        "scenario_id",
        "utterance_id",
        "language",
        "text",
        "intent",
        "medicine",
        "medicine_span",
        "time_expression",
        "relevant_time",
        "postponement_duration_minutes",
        "duration_span",
        "negation_present",
        "negation_span",
        "needs_clarification",
        "annotation_rationale",
    ]

    for field in required_fields:

        if field not in record:
            errors.append(
                f"{uid}: missing field {field}"
            )

    if not isinstance(
        record["negation_present"], bool
    ):
        errors.append(
            f"{uid}: negation_present must be boolean"
        )

    if not isinstance(
        record["needs_clarification"], bool
    ):
        errors.append(
            f"{uid}: needs_clarification must be boolean"
        )

    if not isinstance(text, str) or not text.strip():
        errors.append(
            f"{uid}: empty utterance text"
        )

    if not record["annotation_rationale"].strip():
        errors.append(
            f"{uid}: missing annotation rationale"
        )

    # Validate medicine spans

    medicine_span = record["medicine_span"]

    if medicine_span is not None:

        if medicine_span not in text:
            errors.append(
                f"{uid}: medicine span not found in text"
            )

    # Validate negation spans

    negation_span = record["negation_span"]

    if record["negation_present"]:

        if not negation_span:
            errors.append(
                f"{uid}: negation span is missing"
            )

        elif negation_span not in text:
            errors.append(
                f"{uid}: negation span not found in text"
            )

    elif negation_span is not None:
        errors.append(
            f"{uid}: negation span exists but negation is False"
        )

    # Validate delay fields

    if record["intent"] == "DELAY":

        if record["postponement_duration_minutes"] is None:
            errors.append(
                f"{uid}: delay duration is missing"
            )

        if record["duration_span"] not in text:
            errors.append(
                f"{uid}: duration span not found in text"
            )

    else:

        if record["postponement_duration_minutes"] is not None:
            errors.append(
                f"{uid}: non-delay record has delay minutes"
            )

        if record["duration_span"] is not None:
            errors.append(
                f"{uid}: non-delay record has duration span"
            )

    # Uncertainty must require clarification

    if record["intent"] == "UNCERTAINTY":

        if not record["needs_clarification"]:
            errors.append(
                f"{uid}: uncertainty must require clarification"
            )

    # Schedule questions must require clarification

    if record["intent"] == "SCHEDULE_QUESTION":

        if not record["needs_clarification"]:
            errors.append(
                f"{uid}: schedule question must require clarification"
            )

    # Prior dose must refer to the past

    if record["intent"] == "PRIOR_DOSE":

        if record["relevant_time"] not in [
            "PAST",
            "RECENT_PAST"
        ]:
            errors.append(
                f"{uid}: prior dose must have a past time label"
            )


# ============================================================
# PRINT AUDIT REPORT
# ============================================================

print("\n========== WANAS DATASET AUDIT ==========")

print("Total records:", len(records))

print("\nLanguage distribution:")
print(dict(language_counts))

print("\nIntent distribution:")
print(dict(intent_counts))

print("\nLanguage x intent distribution:")

for language in LANGUAGES:

    for intent in INTENTS:

        count = sum(
            1 for r in records
            if r["language"] == language
            and r["intent"] == intent
        )

        print(f"{language} | {intent}: {count}")


print("\n========== VALIDATION ERRORS ==========")

if errors:

    for error in errors:
        print("-", error)

    print("\nAUDIT FAILED.")
    print("The JSON file was NOT saved.")

    raise SystemExit(1)

else:

    print("No automatic validation errors found.")
    print("\nAUDIT PASSED.")


# ============================================================
# SAVE JSON FILE
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

dataset = {
    "dataset_name": (
        "WANAS Medication Voice Commands Dataset"
    ),
    "version": "1.0",
    "dataset_type": "new_synthetic_utterances",
    "languages": LANGUAGES,
    "total_scenarios": len(records),
    "total_utterances": len(records),
    "intents": INTENTS,
    "records": records,
}

with OUTPUT_FILE.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        dataset,
        file,
        ensure_ascii=False,
        indent=4
    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n========== DATASET CREATED ==========")

print("File:", OUTPUT_FILE.resolve())
print("Total utterances:", len(records))
print("English:", language_counts["en"])
print("Egyptian Arabic:", language_counts["ar-EG"])

print("\nDataset successfully saved.")

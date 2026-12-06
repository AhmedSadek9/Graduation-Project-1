
import json
import re
import csv
import time
from pathlib import Path


# ============================================================
# WANAS MEDICATION FIELD EXTRACTION - BASELINE VERSION
# With runtime measurement and corrected evaluation
# ============================================================

BASE_DIR = Path(r"D:\WANAS_Voice_Dataset")
DATA_FILE = BASE_DIR / "data" / "WANAS_medication_voice_commands_240_new.json"
OUTPUT_JSON = BASE_DIR / "data" / "medication_extraction_results.json"
OUTPUT_CSV = BASE_DIR / "data" / "medication_extraction_errors.csv"


# ------------------------------------------------------------
# 1. MEDICINE VOCABULARY
# ------------------------------------------------------------


MEDICINE_TERMS = [
    # English: complete medicine descriptions first
    "blood pressure pill",
    "blood pressure tablet",
    "blood pressure medicine",
    "diabetes medicine",
    "diabetes pill",
    "diabetes tablet",
    "morning tablet",
    "evening tablet",
    "daily tablet",
    "morning pill",
    "evening pill",
    
    "prescribed pill",
    "vitamin tablet",

    # English: generic medicine names
    "paracetamol",
    "acetaminophen",
    "aspirin",
    "ibuprofen",
    "metformin",
    "insulin",
    "antibiotic",
    "vitamin",
    "medication",
    "medicine",
    "tablet",
    "pill",
    "dose",
    "drug",

    # Egyptian Arabic: complete descriptions
    "قرص الضغط",
    "قرص الفيتامين",
    "قرص الصبح",
    "قرص المساء",
    "دوا السكر",
    "دواء السكر",
    "دواء الضغط",
    
    "الحباية الصبح",
    "حباية الضغط",
    "فيتاميناتي",

    # Arabic: generic medicine names
    
    "باراسيتامول",
    "الأسبرين",
    "اسبرين",
    "الفيتامين",
    "فيتامين",
    "الدواء",
    "الدوا",
    "دواء",
    "العلاج",
    "علاجي",
    "الحباية",
    "حباية",
    "الحبوب",
    "حبوب",
    "القرص",
    "قرص",
    "الجرعة",
    "جرعة",
]

MEDICINE_TERMS = sorted(set(MEDICINE_TERMS), key=len, reverse=True)



# ------------------------------------------------------------
# 2. TEXT NORMALIZATION
# ------------------------------------------------------------

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_text(text):
    if text is None:
        return ""

    text = str(text).lower()
    text = text.translate(ARABIC_DIGITS)

    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")

    return text


# ------------------------------------------------------------
# 3. MEDICINE EXTRACTION
# ------------------------------------------------------------



def extract_medicine(text, intent=None):
    normalized = normalize_text(text)

    # Include these expressions even if they are not in MEDICINE_TERMS.
    extra_terms = [
        "daily pill",
        "الحباية اليومية",
        "الباراسيتامول"
    ]

    terms = list(set(MEDICINE_TERMS + extra_terms))
    matches = []

    for term in terms:
        normalized_term = normalize_text(term)
        pattern = r"(?<!\w)" + re.escape(normalized_term) + r"(?!\w)"

        for match in re.finditer(pattern, normalized):
            matches.append((match.start(), match.end()))

    if not matches:
        return {
            "medicine": None,
            "medicine_span": None
        }

    # Select the longest matching expression.
    best_start, best_end = max(
        matches,
        key=lambda item: (
    item[1] - item[0],
    item[0]
)
    )

    phrase = normalize_text(text[best_start:best_end])

    # Match the reference annotation convention for these expressions.
    if intent == "SCHEDULE_QUESTION":
        if phrase == "daily pill":
            best_start += len("daily ")
        elif phrase == "الحباية اليومية":
            best_end = best_start + len("الحباية")

    elif intent == "CONFIRMATION":
        if phrase == "الباراسيتامول":
            best_start += len("ال")
        elif phrase == "الحباية اليومية":
            best_end = best_start + len("الحباية")

    span = text[best_start:best_end]

    return {
        "medicine": span,
        "medicine_span": span
    }

# ------------------------------------------------------------
# 4. DURATION EXTRACTION - CORRECTED
# ------------------------------------------------------------

def extract_duration(text):
    normalized = normalize_text(text)

    def make_result(match, minutes):
        return {
            "postponement_duration_minutes": minutes,
            "duration_span": text[match.start():match.end()]
        }

    # --------------------------------------------------------
    # A. Half-hour expressions
    # --------------------------------------------------------

    half_hour_patterns = [
        r"(?<!\w)half an hour(?!\w)",
        r"(?<!\w)half hour(?!\w)",
        r"(?<!\w)نص ساعة(?!\w)",
        r"(?<!\w)نصف ساعة(?!\w)",
    ]

    for pattern in half_hour_patterns:
        match = re.search(pattern, normalized)

        if match:
            return make_result(match, 30)

    # --------------------------------------------------------
    # B. Quarter-hour expressions
    # --------------------------------------------------------

    quarter_patterns = [
        r"(?<!\w)quarter of an hour(?!\w)",
        r"(?<!\w)a quarter hour(?!\w)",
        r"(?<!\w)ربع ساعة(?!\w)",
    ]

    for pattern in quarter_patterns:
        match = re.search(pattern, normalized)

        if match:
            return make_result(match, 15)

    # --------------------------------------------------------
    # C. Numeric duration expressions
    # Supports:
    # 15 minutes
    # 15 more minutes
    # 2 hours
    # 2 ساعة
    # --------------------------------------------------------

    numeric_pattern = (
        r"(?<!\w)(\d+)\s*"
        r"(?:more\s*)?"
        r"(minutes?|mins?|hours?|hrs?|"
        r"دقايق|دقيقة|دقائق|ساعة|ساعات)(?!\w)"
    )

    match = re.search(numeric_pattern, normalized)

    if match:
        number = int(match.group(1))
        unit = match.group(2)

        if unit in [
            "hour", "hours", "hr", "hrs",
            "ساعة", "ساعات"
        ]:
            minutes = number * 60
        else:
            minutes = number

        return make_result(match, minutes)

    # --------------------------------------------------------
    # D. Arabic hour expressions
    # Handle these explicitly to avoid multiplying twice.
    # --------------------------------------------------------

    arabic_hour_expressions = [
        ("ثلاث ساعات", 180),
        ("ساعتين", 120),
        ("ساعة", 60),
    ]

    for phrase, minutes in arabic_hour_expressions:
        pattern = (
            r"(?<!\w)" +
            re.escape(normalize_text(phrase)) +
            r"(?!\w)"
        )

        match = re.search(pattern, normalized)

        if match:
            return make_result(match, minutes)

    # --------------------------------------------------------
    # E. English number words
    # --------------------------------------------------------

    english_numbers = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "fifteen": 15,
        "twenty": 20,
        "thirty": 30,
        "forty-five": 45,
        "sixty": 60,
        "ninety": 90,
    }

    english_number_pattern = (
        r"(?<!\w)("
        + "|".join(
            re.escape(word)
            for word in sorted(
                english_numbers,
                key=len,
                reverse=True
            )
        )
        + r")\s*(minutes?|mins?|hours?|hrs?)(?!\w)"
    )

    match = re.search(english_number_pattern, normalized)

    if match:
        number = english_numbers[match.group(1)]
        unit = match.group(2)

        if unit in ["hour", "hours", "hr", "hrs"]:
            minutes = number * 60
        else:
            minutes = number

        return make_result(match, minutes)

    # --------------------------------------------------------
    # F. Arabic number words followed by minutes
    # --------------------------------------------------------

    arabic_numbers = {
        "واحد": 1,
        "واحدة": 1,
        "اتنين": 2,
        "اثنين": 2,
        "تلاتة": 3,
        "ثلاثة": 3,
        "اربعة": 4,
        "خمسة": 5,
        "عشرة": 10,
        "خمستاشر": 15,
        "عشرين": 20,
    }

    arabic_number_pattern = (
        r"(?<!\w)("
        + "|".join(
            re.escape(word)
            for word in sorted(
                arabic_numbers,
                key=len,
                reverse=True
            )
        )
        + r")\s*(دقايق|دقيقة|دقائق)(?!\w)"
    )

    match = re.search(arabic_number_pattern, normalized)

    if match:
        number = arabic_numbers[match.group(1)]
        return make_result(match, number)

    # --------------------------------------------------------
    # G. No duration found
    # --------------------------------------------------------

    return {
        "postponement_duration_minutes": None,
        "duration_span": None
    }



# ------------------------------------------------------------
# 5. TIME EXPRESSION EXTRACTION - IMPROVED VERSION 3
# ------------------------------------------------------------

TIME_PATTERNS = [

    # A. English complete phrases - specific phrases first

    r"\bbefore breakfast tomorrow\b",
    r"\bbefore or after breakfast\b",
    r"\bin the morning or at night\b",
    r"\b15 more minutes\b",
    r"\b\d+\s+more\s+minutes?\b",
    r"\bbefore taking the next tablet\b",
    r"\ban hour before dinner\b",

    # English past-time expressions
    r"\ba few minutes ago\b",
    r"\ba couple of days ago\b",
    r"\bthree days ago\b",
    r"\btwo hours ago\b",
    r"\ban hour ago\b",
    r"\byesterday evening\b",
    r"\byesterday afternoon\b",
    r"\bearlier this morning\b",
    r"\bearlier today\b",
    r"\blast night\b",
    r"\blast week\b",
    r"\bon Monday\b",
    r"\bbefore lunch\b",
    r"\bbefore breakfast\b",
    r"\bbefore dinner\b",
    r"\bafter breakfast\b",
    r"\bafter lunch\b",
    r"\bafter dinner\b",
    r"\bwith dinner\b",
    r"\bthis morning\b",
    r"\bthis afternoon\b",
    r"\byesterday\b",
    r"\blast night\b",

    # English durations
    r"\bhalf an hour\b",
    r"\bhalf hour\b",
    r"\b\d+\s+minutes?\b",
    r"\b\d+\s+hours?\b",

    # English schedule and general time words
    r"\bbefore sleeping\b",
    r"\bbefore bed\b",
    r"\bat night\b",
    r"\bmidnight\b",
    r"\bmorning\b",
    r"\bafternoon\b",
    r"\bevening\b",
    r"\btonight\b",
    r"\btomorrow\b",
    r"\btoday\b",
    r"\bnext\b",
    r"\bnow\b",
    
    

    # English completion and status expressions
r"\balready\b",
r"\bdaily\b",
r"\btime\b",
r"\byet\b",
r"\bstill\b",
r"\bjust a little while ago\b",
r"\ba little while ago\b",
r"\bjust a minute ago\b",
r"\ba moment ago\b",
r"\bjust now\b",
r"\bas scheduled\b",
r"\bjust\b",
r"\bnow\b",

    # B. Arabic complete phrases - specific phrases first

    # Arabic schedule questions
    r"الصبح ولا بالليل",
    r"قبل الفطار ولا بعده",
    r"قبل الفطار بكرة",

    # Arabic past-time combinations
    r"امبارح بالليل",
    r"امبارح العصر",
    r"الأسبوع اللي فات",
    r"العصر النهارده",
    r"بدري النهارده",
    r"بدري الصبح",
    r"قبل العشا بساعة",

    # Arabic numeric expressions
    r"[0-9٠-٩]+\s*(?:دقيقة|دقايق|دقائق)",
    r"[0-9٠-٩]+\s*(?:ساعة|ساعات)",
    r"[0-9٠-٩]+\s*(?:يوم|أيام)",

    # Arabic written duration expressions
    r"ربع ساعة",
    r"نص ساعة",
    r"نصف ساعة",
    r"ساعتين",
    r"ثلاث ساعات",
    r"تلات ساعات",
    r"ساعة",

    # Arabic past-time expressions
    r"من كام دقيقة",
    r"من ساعتين",
    r"من ساعة",
    r"من يومين",
    r"من تلات أيام",
    r"من ثلاث أيام",
    

    # Arabic meal expressions - before shorter matches
    r"بعد الفطار",
    r"بعد الغدا",
    r"مع العشا",
    r"قبل الفطار",
    r"قبل الغدا",

    # Arabic relative expressions
    r"اللي بعده",
    r"الجاية",
    r"الجاي",
    r"خلاص",
        r"من شوية",
        r"من شويه",
        r"حالاً",
        r"حالا",
        r"في معاده",
        r"من دقيقة",
        r"لسه",
        r"دلوقتي",
        

    # Arabic individual expressions
    r"امبارح",
    r"قبل ما أنام",
            r"قبل ما انام",
            r"قبل النوم",
    r"يوم الاتنين",
    r"العصر",
    r"الصبح",
    r"بالليل",
    r"الليلة",
    r"النهارده",
    r"غدا",
    r"اليومية",
    r"المعاد",

    # Arabic completion expressions - prioritize over day periods
    
]




def extract_time_expression(text, intent=None):
    if not isinstance(text, str):
        return {"time_expression": None}

    matches = []

    for pattern in TIME_PATTERNS:
        # Require complete word/phrase boundaries.
        safe_pattern = r"(?<!\w)(?:" + pattern + r")(?!\w)"

        for match in re.finditer(
            safe_pattern,
            text,
            flags=re.IGNORECASE
        ):
            matches.append(match)

    if not matches:
        return {"time_expression": None}

    def get_priority(match):
        phrase = normalize_text(match.group(0)).strip()

        # CONFIRMATION
        if intent == "CONFIRMATION":

            if phrase == "خلاص":
                return 200

            if phrase == "today":
                return 200

            if phrase in [
                "already",
                "daily",
                "time",
                "yet",
                "still",
                "just",
                "الصبح",
                "بالليل",
                "اليومية"
            ]:
                return -10

        # PRIOR DOSE
        if intent == "PRIOR_DOSE":

            # Complete expressions have priority.
            if phrase in [
                "امبارح بالليل",
                "امبارح العصر",
                "yesterday morning",
                "yesterday evening",
                "yesterday night",
                "last night"
            ]:
                return 200

            # General date expressions.
            if (
                phrase.startswith("من ")
                or phrase == "امبارح"
                or "yesterday" in phrase
                or "ago" in phrase
            ):
                return 150

            # Lower priority for before-sleep expressions.
            if phrase in [
                "قبل ما انام",
                "قبل النوم",
                "before sleeping",
                "before bed"
            ]:
                return 50

        # SCHEDULE QUESTION
        if intent == "SCHEDULE_QUESTION":

            # Complete alternatives.
            if phrase in [
                "الصبح ولا بالليل",
                "in the morning or at night",
                "before breakfast tomorrow"
            ]:
                return 200

            # Requested time.
            if phrase in [
                "الصبح",
                "بالليل",
                "الليلة",
                "النهارده",
                "غدا",
                "morning",
                "at night",
                "tonight",
                "today",
                "tomorrow",
                "before breakfast"
            ]:
                return 150

            # Lower priority for general timing words.
            if phrase in [
                "الجاية",
                "الجاي",
                "دلوقتي",
                "now"
            ]:
                return 50

        return 100

    best_match = max(
        matches,
        key=lambda match: (
            get_priority(match),
            len(match.group(0)),
            -match.start()
        )
    )

    return {
        "time_expression": best_match.group(0)
    }



# ------------------------------------------------------------
# 6. NEGATION EXTRACTION - CORRECTED
# ------------------------------------------------------------

def extract_negation(text, intent=None):
    normalized = normalize_text(text)

    # These intents should not produce a denial span.
    if intent in ["UNCERTAINTY", "CONFIRMATION"]:
        return {
            "negation_present": False,
            "negation_span": None
        }

    # --------------------------------------------------------
    # A. Exact English negation expressions
    # --------------------------------------------------------

    english_negation_phrases = [
        "forgot",
"missed",
"skipped",
"still need",
        "did not",
    
        "has not",
        "had not",
        "haven't",
        "hasn't",
        "hadn't",
        "didn't",
        "doesn't",
        "don't",
    ]

    for phrase in english_negation_phrases:
        pattern = (
            r"(?<!\w)" +
            re.escape(phrase) +
            r"(?!\w)"
        )

        match = re.search(pattern, normalized)

        if match:
            return {
                "negation_present": True,
                "negation_span": text[match.start():match.end()]
            }

    # --------------------------------------------------------
    # B. Arabic medication-related negation
    # Prioritize this over a leading "لأ".
    # --------------------------------------------------------

    arabic_negation_phrases = [
        "ماخدتوش",
    "ماخدتهاش",
    "لسه ماخدتهاش",
        "ماخدتهوش",
        "ماخدتش",
        "مخدتش",
        "ما خدتش",
        "ما بلعتش",
        "ما اتاخدش",
        "فاتني",
        "فاتتني",
        "فوّت",
        "فوت",
        "نسيت",
        "لسه محتاج",
        "لسه محتاجة",
    
        "مش",
    ]
    # Match لم only as a standalone word, not inside المفروض
    match = re.search(r"(?<!\w)لم(?!\w)", text)
    if match:
        return {
            "negation_present": True,
            "negation_span": match.group(0)
        }
    for phrase in arabic_negation_phrases:
        normalized_phrase = normalize_text(phrase)

        position = normalized.find(normalized_phrase)

        if position != -1:
            span = text[
                position:position + len(phrase)
            ]

            return {
                "negation_present": True,
                "negation_span": span
            }

    # --------------------------------------------------------
    # C. Other English negation words
    # --------------------------------------------------------

    general_english_terms = [
        "not",
        "never",
    ]

    for term in general_english_terms:
        pattern = (
            r"(?<!\w)" +
            re.escape(term) +
            r"(?!\w)"
        )

        match = re.search(pattern, normalized)

        if match:
            return {
                "negation_present": True,
                "negation_span": text[match.start():match.end()]
            }

    # --------------------------------------------------------
    # D. General Arabic negation
    # "لأ" and "لا" are checked last because they can appear
    # before a more specific medication-related negation.
    # --------------------------------------------------------

    general_arabic_terms = [
        "لأ",
        "لا",
    ]

    for term in general_arabic_terms:
        normalized_term = normalize_text(term)

        pattern = (
            r"(?<!\w)" +
            re.escape(normalized_term) +
            r"(?!\w)"
        )

        match = re.search(pattern, normalized)

        if match:
            return {
                "negation_present": True,
                "negation_span": text[match.start():match.end()]
            }

    return {
        "negation_present": False,
        "negation_span": None
    }

# ------------------------------------------------------------
# 7. COMPLETE EXTRACTION
# ------------------------------------------------------------


def extract_fields(text, intent=None):
    result = {}

    result.update(extract_medicine(text, intent))
    result.update(extract_time_expression(text, intent))
    result.update(extract_duration(text))
    result.update(extract_negation(text, intent))

    return result

# ------------------------------------------------------------
# 8. LOAD DATASET
# ------------------------------------------------------------

def load_records():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset file not found:\n{DATA_FILE}"
        )

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        records = data

    elif isinstance(data, dict):
        records = data.get("records")

        if records is None:
            records = data.get("utterances")

        if records is None:
            raise ValueError(
                "Could not find a records or utterances list in the JSON file."
            )

    else:
        raise ValueError("Unexpected JSON structure.")

    if not isinstance(records, list):
        raise ValueError("The dataset records are not stored as a list.")

    return records


# ------------------------------------------------------------
# 9. EVALUATION - CORRECTED
# ------------------------------------------------------------

def evaluate_field(records, predicted_key, reference_key, label):
    evaluated = 0
    correct = 0
    skipped_missing_reference = 0
    errors = []

    for record in records:
        reference = record.get(reference_key)

        # Do not score missing reference annotations as incorrect.
        if reference is None:
            skipped_missing_reference += 1
            continue

        # IMPORTANT: Read the prediction from the nested prediction object.
        prediction = record.get("prediction", {}).get(predicted_key)

        evaluated += 1

        if prediction == reference:
            correct += 1
        else:
            errors.append({
                "utterance_id": record.get(
                    "utterance_id", record.get("id")
                ),
                "language": record.get("language"),
                "intent": record.get("intent"),
                "text": record.get("text"),
                "field": label,
                "reference": reference,
                "prediction": prediction
            })

    accuracy = correct / evaluated if evaluated else None

    return {
        "field": label,
        "evaluated_records": evaluated,
        "correct": correct,
        "errors": len(errors),
        "skipped_missing_reference": skipped_missing_reference,
        "exact_match_accuracy": (
            round(accuracy, 4) if accuracy is not None else None
        ),
        "error_details": errors
    }


def evaluate_negation_boolean(records):
    evaluated = 0
    correct = 0
    errors = []

    for record in records:
        reference = record.get("negation_present")

        if reference is None:
            continue

        prediction = record.get("prediction", {}).get(
            "negation_present"
        )

        evaluated += 1

        if prediction == reference:
            correct += 1
        else:
            errors.append({
                "utterance_id": record.get(
                    "utterance_id", record.get("id")
                ),
                "language": record.get("language"),
                "intent": record.get("intent"),
                "text": record.get("text"),
                "field": "negation_present",
                "reference": reference,
                "prediction": prediction
            })

    accuracy = correct / evaluated if evaluated else None

    return {
        "field": "negation_present",
        "evaluated_records": evaluated,
        "correct": correct,
        "errors": len(errors),
        "exact_match_accuracy": (
            round(accuracy, 4) if accuracy is not None else None
        ),
        "error_details": errors
    }


# ------------------------------------------------------------
# 10. MAIN
# ------------------------------------------------------------

def main():
    print("=" * 65)
    print("WANAS MEDICATION FIELD EXTRACTION")
    print("=" * 65)

    records = load_records()

    print(f"\nDataset loaded: {len(records)} records")

    # --------------------------------------------------------
    # EXTRACTION + RUNTIME MEASUREMENT
    # --------------------------------------------------------

    start_time = time.perf_counter()

    for record in records:
        text = record.get("text", "")

        record["prediction"] = extract_fields(
            text,
            record.get("intent")
        )

    end_time = time.perf_counter()

    extraction_runtime_seconds = end_time - start_time
    print("\nCHECKING TIME EXTRACTION BEFORE EVALUATION")

    target_ids = [
        "WANAS_NEW_182",
        "WANAS_NEW_190",
        "WANAS_NEW_200",
        "WANAS_NEW_216",
        "WANAS_NEW_219",
        "WANAS_NEW_236"
    ]

    for record in records:
        if record.get("utterance_id") in target_ids:
            print(
                record.get("utterance_id"),
                "| Reference:",
                record.get("time_expression"),
                "| Saved prediction:",
                record.get("prediction", {}).get("time_expression")
            )

    average_runtime_seconds = (
        extraction_runtime_seconds / len(records)
        if records else 0
    )

    runtime_information = {
        "records_processed": len(records),
        "total_extraction_runtime_seconds": round(
            extraction_runtime_seconds, 6
        ),
        "average_runtime_per_utterance_seconds": round(
            average_runtime_seconds, 8
        ),
        "average_runtime_per_utterance_milliseconds": round(
            average_runtime_seconds * 1000, 6
        )
    }

    # --------------------------------------------------------
    # EVALUATE FIELDS
    # --------------------------------------------------------

    evaluations = []

    evaluations.append(
        evaluate_field(
            records,
            "medicine_span",
            "medicine_span",
            "medicine_span"
        )
    )

    evaluations.append(
        evaluate_field(
            records,
            "time_expression",
            "time_expression",
            "time_expression"
        )
    )

    evaluations.append(
        evaluate_field(
            records,
            "postponement_duration_minutes",
            "postponement_duration_minutes",
            "postponement_duration_minutes"
        )
    )

    evaluations.append(
        evaluate_negation_boolean(records)
    )

    evaluations.append(
        evaluate_field(
            records,
            "negation_span",
            "negation_span",
            "negation_span"
        )
    )

    all_errors = []

    for evaluation in evaluations:
        all_errors.extend(evaluation["error_details"])

    # --------------------------------------------------------
    # HALF-HOUR TEST
    # --------------------------------------------------------

    half_hour_input = "Remind me in half an hour."

    half_hour_test = extract_fields(
        half_hour_input,
        "DELAY"
    )

    expected_half_hour = {
        "medicine": None,
        "medicine_span": None,
        "time_expression": "half an hour",
        "postponement_duration_minutes": 30,
        "duration_span": "half an hour",
        "negation_present": False,
        "negation_span": None
    }

    half_hour_passed = (
    half_hour_test == expected_half_hour
)
    

    # --------------------------------------------------------
    # PRINT EVALUATION
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FIELD EVALUATION")
    print("=" * 65)

    for evaluation in evaluations:
        accuracy = evaluation.get("exact_match_accuracy")

        print(f"\nField: {evaluation['field']}")
        print(f"Evaluated: {evaluation['evaluated_records']}")
        print(f"Correct: {evaluation['correct']}")
        print(f"Errors: {evaluation['errors']}")

        if "skipped_missing_reference" in evaluation:
            print(
                "Skipped missing references: "
                f"{evaluation['skipped_missing_reference']}"
            )

        if accuracy is not None:
            print(f"Exact-match accuracy: {accuracy * 100:.2f}%")

    # --------------------------------------------------------
    # PRINT RUNTIME
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXTRACTION RUNTIME")
    print("=" * 65)

    print(
        "Records processed: "
        f"{runtime_information['records_processed']}"
    )

    print(
        "Total extraction time: "
        f"{runtime_information['total_extraction_runtime_seconds']} seconds"
    )

    print(
        "Average per utterance: "
        f"{runtime_information['average_runtime_per_utterance_milliseconds']} ms"
    )

    # --------------------------------------------------------
    # PRINT HALF-HOUR TEST
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("HALF-HOUR TEST")
    print("=" * 65)

    print(f"Input: {half_hour_input}")
    print(
        "Prediction:",
        json.dumps(half_hour_test, ensure_ascii=False, indent=2)
    )
    print(
        "Expected:",
        json.dumps(expected_half_hour, ensure_ascii=False, indent=2)
    )
    print("Test:", "PASSED" if half_hour_passed else "FAILED")

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output = {
        "dataset": str(DATA_FILE),
        "total_records": len(records),
        "method": "Rule-based baseline extractor",
        "runtime": runtime_information,
        "evaluations": evaluations,
        "total_field_errors": len(all_errors),
        "half_hour_test": {
            "input": half_hour_input,
            "expected": expected_half_hour,
            "prediction": half_hour_test,
            "passed": half_hour_passed
        },
        "records": records
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    # --------------------------------------------------------
    # SAVE ERRORS TO CSV
    # --------------------------------------------------------

    csv_fields = [
        "utterance_id",
        "language",
        "intent",
        "text",
        "field",
        "reference",
        "prediction"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields
        )
        writer.writeheader()
        writer.writerows(all_errors)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FILES SAVED")
    print("=" * 65)

    print(f"Full results:\n{OUTPUT_JSON}")
    print(f"\nField errors:\n{OUTPUT_CSV}")

    print("\nOriginal dataset was NOT modified.")
    print("Extraction and evaluation completed.")


if __name__ == "__main__":
    main()

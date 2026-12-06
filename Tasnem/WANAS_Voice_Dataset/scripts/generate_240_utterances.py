
import json
from pathlib import Path
from collections import Counter

# ============================================================
# WANAS MEDICATION VOICE COMMANDS DATASET
# 240 NEW SYNTHETIC UTTERANCES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "WANAS_medication_voice_commands_240_new.json"

INTENTS = [
    "CONFIRMATION",
    "DENIAL",
    "DELAY",
    "UNCERTAINTY",
    "PRIOR_DOSE",
    "SCHEDULE_QUESTION",
]

RECORDS = []


def add_record(
    language,
    intent,
    text,
    medicine=None,
    medicine_span=None,
    time_expression=None,
    relevant_time="NOT_SPECIFIED",
    postponement_duration_minutes=None,
    duration_span=None,
    negation_present=False,
    negation_span=None,
    needs_clarification=False,
    annotation_rationale="",
):
    number = len(RECORDS) + 1

    RECORDS.append({
        "scenario_id": f"WANAS_NEW_SC_{number:03d}",
        "utterance_id": f"WANAS_NEW_{number:03d}",
        "language": language,
        "text": text,
        "intent": intent,
        "medicine": medicine,
        "medicine_span": medicine_span,
        "time_expression": time_expression,
        "relevant_time": relevant_time,
        "postponement_duration_minutes": postponement_duration_minutes,
        "duration_span": duration_span,
        "negation_present": negation_present,
        "negation_span": negation_span,
        "needs_clarification": needs_clarification,
        "annotation_rationale": annotation_rationale,
    })


# ============================================================
# 1. CONFIRMATION — ENGLISH (20)
# ============================================================

english_confirmations = [
    ("I took my paracetamol just now.", "paracetamol", "paracetamol"),
    ("Yes, I have taken my blood pressure tablet.", "blood pressure tablet", "blood pressure tablet"),
    ("I already took the aspirin today.", "aspirin", "aspirin"),
    ("Done, I swallowed my vitamin tablet.", "vitamin", "vitamin tablet"),
    ("I took my medicine a moment ago.", "medicine", "medicine"),
    ("Yes, my morning tablet is taken.", "morning tablet", "morning tablet"),
    ("I have just taken the prescribed pill.", "prescribed pill", "prescribed pill"),
    ("Don't worry, I took my diabetes medicine.", "diabetes medicine", "diabetes medicine"),
    ("I finished taking my tablet now.", "tablet", "tablet"),
    ("Yes, I took the medicine already.", "medicine", "medicine"),
    ("My evening pill has been taken.", "evening pill", "evening pill"),
    ("I swallowed my medication a little while ago.", "medication", "medication"),
    ("I took the tablet after breakfast.", "tablet", "tablet"),
    ("Yes, I remembered and took my medicine.", "medicine", "medicine"),
    ("The dose is done; I took my pill.", "pill", "pill"),
    ("I have taken my prescribed medication.", "medication", "medication"),
    ("I took my tablet just a minute ago.", "tablet", "tablet"),
    ("Yes, I took my medicine as scheduled.", "medicine", "medicine"),
    ("My daily pill is already taken.", "daily pill", "daily pill"),
    ("I just finished taking the medicine.", "medicine", "medicine"),
]

for text, medicine, span in english_confirmations:
    add_record(
        "en", "CONFIRMATION", text,
        medicine, span, "just now", "CURRENT",
        needs_clarification=False,
        annotation_rationale="Explicitly confirms that the medication was taken."
    )


# ============================================================
# 2. CONFIRMATION — EGYPTIAN ARABIC (20)
# ============================================================

arabic_confirmations = [
    ("أيوه، أنا أخدت الباراسيتامول دلوقتي.", "باراسيتامول"),
    ("خدت قرص الضغط بتاعي خلاص.", "قرص الضغط"),
    ("أنا أخدت الأسبرين النهارده.", "الأسبرين"),
    ("أيوه، أخدت فيتاميناتي حالاً.", "فيتاميناتي"),
    ("خدت الدوا بتاعي من شوية.", "الدوا"),
    ("قرص الصبح أخدته خلاص.", "قرص الصبح"),
    ("أنا لسه واخد الدوا الموصوف لي.", "الدوا"),
    ("متقلقش، أخدت دوا السكر.", "دوا السكر"),
    ("خلصت وأخدت القرص دلوقتي.", "القرص"),
    ("أيوه، أنا أخدت الدوا خلاص.", "الدوا"),
    ("قرص بالليل اتاخد خلاص.", "قرص"),
    ("أنا بلعت الدوا من شوية.", "الدوا"),
    ("أخدت القرص بعد الفطار.", "القرص"),
    ("افتكرت وأخدت الدوا أهو.", "الدوا"),
    ("الجرعة خلصت، أنا أخدت الحباية.", "الحباية"),
    ("أخدت العلاج اللي الدكتور كتبهولي.", "العلاج"),
    ("أنا أخدت القرص من دقيقة.", "القرص"),
    ("أيوه، أخدت الدوا في معاده.", "الدوا"),
    ("الحباية اليومية أخدتها خلاص.", "الحباية"),
    ("لسه مخلص أخد الدوا.", "الدوا"),
]

for text, medicine in arabic_confirmations:
    add_record(
        "ar-EG", "CONFIRMATION", text,
        medicine, medicine, "دلوقتي", "CURRENT",
        needs_clarification=False,
        annotation_rationale="بيأكد بوضوح إنه أخد الدوا."
    )


# ============================================================
# 3. DENIAL — ENGLISH (20)
# ============================================================

english_denials = [
    ("I haven't taken my paracetamol yet.", "paracetamol", "haven't"),
    ("No, I did not take the aspirin.", "aspirin", "did not"),
    ("I forgot to take my blood pressure tablet.", "blood pressure tablet", "forgot"),
    ("I haven't had my medicine today.", "medicine", "haven't"),
    ("No, my vitamin tablet is still not taken.", "vitamin tablet", "not"),
    ("I didn't swallow the prescribed pill.", "prescribed pill", "didn't"),
    ("I have not taken my diabetes medicine.", "diabetes medicine", "not"),
    ("No, I missed my morning tablet.", "morning tablet", "missed"),
    ("I haven't taken the medication.", "medication", "haven't"),
    ("The tablet is still here; I didn't take it.", "tablet", "didn't"),
    ("No, I skipped my evening pill.", "evening pill", "skipped"),
    ("I did not take the medicine after breakfast.", "medicine", "did not"),
    ("I forgot my daily pill.", "daily pill", "forgot"),
    ("No, I haven't taken that dose.", "dose", "haven't"),
    ("I still need to take my tablet.", "tablet", "still need"),
    ("I did not take my medicine this morning.", "medicine", "did not"),
    ("No, the medication hasn't been taken.", "medication", "hasn't"),
    ("I missed the dose today.", "dose", "missed"),
    ("I haven't swallowed the pill.", "pill", "haven't"),
    ("No, I haven't taken anything yet.", None, "haven't"),
]

for text, medicine, negation in english_denials:
    span = medicine
    add_record(
        "en", "DENIAL", text,
        medicine, span, "yet", "CURRENT",
        negation_present=True, negation_span=negation,
        needs_clarification=False,
        annotation_rationale="Explicitly denies taking the current scheduled dose."
    )


# ============================================================
# 4. DENIAL — EGYPTIAN ARABIC (20)
# ============================================================

arabic_denials = [
    ("لأ، لسه ماخدتش الباراسيتامول.", "الباراسيتامول", "ماخدتش"),
    ("لأ، أنا ماخدتش الأسبرين.", "الأسبرين", "ماخدتش"),
    ("نسيت آخد قرص الضغط.", "قرص الضغط", "نسيت"),
    ("أنا ماخدتش الدوا النهارده.", "الدوا", "ماخدتش"),
    ("قرص الفيتامين لسه ماخدتوش.", "قرص الفيتامين", "ماخدتوش"),
    ("ماخدتش الحباية اللي الدكتور كتبها.", "الحباية", "ماخدتش"),
    ("لأ، ماخدتش دوا السكر.", "دوا السكر", "ماخدتش"),
    ("فاتني قرص الصبح.", "قرص الصبح", "فاتني"),
    ("أنا لسه ماخدتش العلاج.", "العلاج", "ماخدتش"),
    ("القرص لسه موجود، أنا ماخدتوش.", "القرص", "ماخدتوش"),
    ("لأ، فوت قرص بالليل.", "قرص", "فوت"),
    ("ماخدتش الدوا بعد الفطار.", "الدوا", "ماخدتش"),
    ("نسيت الحباية اليومية.", "الحباية اليومية", "نسيت"),
    ("لأ، الجرعة دي لسه ماخدتهاش.", "الجرعة", "ماخدتهاش"),
    ("لسه محتاج آخد القرص.", "القرص", "لسه محتاج"),
    ("ماخدتش الدوا الصبح.", "الدوا", "ماخدتش"),
    ("العلاج لسه ماتاخدش.", "العلاج", "ماتاخدش"),
    ("الجرعة فاتتني النهارده.", "الجرعة", "فاتتني"),
    ("أنا ما بلعتش الحباية.", "الحباية", "ما بلعتش"),
    ("لأ، لسه ماخدتش أي حاجة.", None, "ماخدتش"),
]

for text, medicine, negation in arabic_denials:
    add_record(
        "ar-EG", "DENIAL", text,
        medicine, medicine, "لسه", "CURRENT",
        negation_present=True, negation_span=negation,
        needs_clarification=False,
        annotation_rationale="بينفي بوضوح إنه أخد الجرعة الحالية."
    )


# ============================================================
# 5. DELAY — ENGLISH (20)
# ============================================================

english_delays = [
    ("Remind me to take my medicine in 10 minutes.", "10 minutes", 10),
    ("I'll take the tablet in 15 minutes.", "15 minutes", 15),
    ("Please remind me after 20 minutes.", "20 minutes", 20),
    ("I need half an hour before taking my pill.", "half an hour", 30),
    ("Remind me again in 5 minutes.", "5 minutes", 5),
    ("I'll take my medication in 25 minutes.", "25 minutes", 25),
    ("Give me 30 minutes, then remind me about the dose.", "30 minutes", 30),
    ("Please remind me in 45 minutes to take it.", "45 minutes", 45),
    ("I'll take it after 10 minutes.", "10 minutes", 10),
    ("Remind me in 1 hour to take my tablet.", "1 hour", 60),
    ("I need 15 more minutes before my medicine.", "15 more minutes", 15),
    ("Can you remind me after 5 minutes?", "5 minutes", 5),
    ("Wait 20 minutes and remind me about my pill.", "20 minutes", 20),
    ("I'll have the medicine in 2 hours.", "2 hours", 120),
    ("Remind me in 30 minutes, please.", "30 minutes", 30),
    ("I am busy now; remind me in 10 minutes.", "10 minutes", 10),
    ("I'll take the dose after 45 minutes.", "45 minutes", 45),
    ("Please wait 1 hour before reminding me again.", "1 hour", 60),
    ("Remind me about my medication in 3 hours.", "3 hours", 180),
    ("I can take it in 20 minutes.", "20 minutes", 20),
]

for text, duration, minutes in english_delays:
    add_record(
        "en", "DELAY", text,
        time_expression=duration,
        relevant_time="FUTURE",
        postponement_duration_minutes=minutes,
        duration_span=duration,
        needs_clarification=False,
        annotation_rationale="Requests or states a future postponement with an explicit duration."
    )


# ============================================================
# 6. DELAY — EGYPTIAN ARABIC (20)
# ============================================================

arabic_delays = [
    ("فكرني آخد الدوا كمان ١٠ دقايق.", "١٠ دقايق", 10),
    ("هاخد القرص بعد ربع ساعة.", "ربع ساعة", 15),
    ("فكرني بعد ٢٠ دقيقة لو سمحت.", "٢٠ دقيقة", 20),
    ("محتاج نص ساعة وبعدين آخد الحباية.", "نص ساعة", 30),
    ("فكرني كمان ٥ دقايق.", "٥ دقايق", 5),
    ("هاخد العلاج بعد ٢٥ دقيقة.", "٢٥ دقيقة", 25),
    ("اديني نص ساعة وفكرني بالجرعة.", "نص ساعة", 30),
    ("فكرني بعد ٤٥ دقيقة آخده.", "٤٥ دقيقة", 45),
    ("هاخده بعد ١٠ دقايق.", "١٠ دقايق", 10),
    ("فكرني بعد ساعة آخد القرص.", "ساعة", 60),
    ("محتاج ١٥ دقيقة كمان قبل الدوا.", "١٥ دقيقة", 15),
    ("ممكن تفكرني بعد ٥ دقايق؟", "٥ دقايق", 5),
    ("استنى ٢٠ دقيقة وفكرني بالحباية.", "٢٠ دقيقة", 20),
    ("هاخد الدوا بعد ساعتين.", "ساعتين", 120),
    ("فكرني بعد نص ساعة من فضلك.", "نص ساعة", 30),
    ("أنا عندي شغل دلوقتي، فكرني بعد ١٠ دقايق.", "١٠ دقايق", 10),
    ("هاخد الجرعة بعد ٤٥ دقيقة.", "٤٥ دقيقة", 45),
    ("استنى ساعة قبل ما تفكرني تاني.", "ساعة", 60),
    ("فكرني بالعلاج بعد ٣ ساعات.", "٣ ساعات", 180),
    ("أقدر آخده بعد ٢٠ دقيقة.", "٢٠ دقيقة", 20),
]

for text, duration, minutes in arabic_delays:
    add_record(
        "ar-EG", "DELAY", text,
        time_expression=duration,
        relevant_time="FUTURE",
        postponement_duration_minutes=minutes,
        duration_span=duration,
        needs_clarification=False,
        annotation_rationale="بيطلب أو بيحدد تأجيل الجرعة لمدة واضحة."
    )


# ============================================================
# 7. UNCERTAINTY — ENGLISH (20)
# ============================================================

english_uncertainties = [
    ("I'm not sure if I took my medicine.", "medicine"),
    ("I can't remember whether I had the tablet.", "tablet"),
    ("Maybe I took my pill, but I'm not certain.", "pill"),
    ("I don't remember taking the aspirin.", "aspirin"),
    ("I'm unsure if the morning dose was taken.", "morning dose"),
    ("I might have taken my medication already.", "medication"),
    ("I can't recall if I swallowed the tablet.", "tablet"),
    ("I'm not certain whether I took the vitamin.", "vitamin"),
    ("I think I took the medicine, but I'm unsure.", "medicine"),
    ("Did I already take my blood pressure pill? I can't remember.", "blood pressure pill"),
    ("I'm confused about whether I took the dose.", "dose"),
    ("I may have forgotten my evening tablet, I'm not sure.", "evening tablet"),
    ("I don't know if I took my diabetes medicine.", "diabetes medicine"),
    ("I'm having trouble remembering if I took the pill.", "pill"),
    ("Possibly I took it, but I can't be sure.", None),
    ("I can't tell whether the medicine was taken.", "medicine"),
    ("I'm uncertain about my medication today.", "medication"),
    ("I vaguely remember taking the tablet.", "tablet"),
    ("I'm not sure if I took anything this morning.", None),
    ("I might have missed the dose; I really can't remember.", "dose"),
]

for text, medicine in english_uncertainties:
    add_record(
        "en", "UNCERTAINTY", text,
        medicine, medicine,
        relevant_time="UNCERTAIN",
        negation_present=False,
        needs_clarification=True,
        annotation_rationale="Expresses uncertainty about whether the current dose was taken; confirmation is needed."
    )


# ============================================================
# 8. UNCERTAINTY — EGYPTIAN ARABIC (20)
# ============================================================

arabic_uncertainties = [
    ("مش متأكد أنا أخدت الدوا ولا لأ.", "الدوا"),
    ("مش فاكر إذا كنت أخدت القرص.", "القرص"),
    ("يمكن أكون أخدت الحباية، بس مش متأكد.", "الحباية"),
    ("مش فاكر إني أخدت الأسبرين ولا لأ.", "الأسبرين"),
    ("مش متأكد جرعة الصبح اتاخدت ولا لأ.", "جرعة الصبح"),
    ("ممكن أكون أخدت العلاج خلاص.", "العلاج"),
    ("مش فاكر إذا كنت بلعت القرص.", "القرص"),
    ("مش متأكد أخدت الفيتامين ولا لأ.", "الفيتامين"),
    ("أعتقد إني أخدت الدوا، بس مش متأكد.", "الدوا"),
    ("أنا مش فاكر أخدت قرص الضغط ولا لأ.", "قرص الضغط"),
    ("مش عارف إذا كنت أخدت الجرعة.", "الجرعة"),
    ("يمكن نسيت قرص بالليل، مش متأكد.", "قرص"),
    ("مش عارف أخدت دوا السكر ولا لأ.", "دوا السكر"),
    ("مش قادر أفتكر إذا كنت أخدت الحباية.", "الحباية"),
    ("ممكن أكون أخدته، بس مش متأكد.", None),
    ("مش عارف الدوا اتاخد ولا لأ.", "الدوا"),
    ("أنا محتار إذا كنت أخدت العلاج النهارده.", "العلاج"),
    ("فاكر إني أخدت القرص بس مش متأكد.", "القرص"),
    ("مش متأكد إذا كنت أخدت حاجة الصبح.", None),
    ("يمكن الجرعة فاتتني، مش فاكر.", "الجرعة"),
]

for text, medicine in arabic_uncertainties:
    add_record(
        "ar-EG", "UNCERTAINTY", text,
        medicine, medicine,
        relevant_time="UNCERTAIN",
        negation_present=False,
        needs_clarification=True,
        annotation_rationale="بيعبر عن عدم التأكد إذا كانت الجرعة الحالية اتاخدت؛ محتاج توضيح."
    )


# ============================================================
# 9. PRIOR_DOSE — ENGLISH (20)
# ============================================================

english_prior = [
    ("I took my medicine yesterday.", "yesterday"),
    ("I had the tablet last night.", "last night"),
    ("I took the pill two hours ago.", "two hours ago"),
    ("I already took my dose this morning.", "this morning"),
    ("I took the medicine before lunch.", "before lunch"),
    ("I had my medication earlier today.", "earlier today"),
    ("I took the tablet last week.", "last week"),
    ("I swallowed the pill an hour ago.", "an hour ago"),
    ("I took my medicine three days ago.", "three days ago"),
    ("I had the dose yesterday evening.", "yesterday evening"),
    ("I took the tablet before breakfast.", "before breakfast"),
    ("I took my medication this afternoon.", "this afternoon"),
    ("I had my medicine a few minutes ago.", "a few minutes ago"),
    ("I took the pill earlier this morning.", "earlier this morning"),
    ("I took my dose last night before bed.", "last night"),
    ("I had the medicine on Monday.", "on Monday"),
    ("I took the tablet a couple of days ago.", "a couple of days ago"),
    ("I swallowed my medication this morning.", "this morning"),
    ("I took the dose an hour before dinner.", "an hour before dinner"),
    ("I had my pill yesterday afternoon.", "yesterday afternoon"),
]

for text, time in english_prior:
    add_record(
        "en", "PRIOR_DOSE", text,
        time_expression=time,
        relevant_time="PAST",
        needs_clarification=False,
        annotation_rationale="Reports a medication-taking event at an explicitly past time, not confirmation of the current dose."
    )


# ============================================================
# 10. PRIOR_DOSE — EGYPTIAN ARABIC (20)
# ============================================================

arabic_prior = [
    ("أنا أخدت الدوا امبارح.", "امبارح"),
    ("أخدت القرص امبارح بالليل.", "امبارح بالليل"),
    ("أخدت الحباية من ساعتين.", "من ساعتين"),
    ("أنا أخدت الجرعة الصبح.", "الصبح"),
    ("أخدت الدوا قبل الغدا.", "قبل الغدا"),
    ("أنا أخدت العلاج بدري النهارده.", "بدري النهارده"),
    ("أخدت القرص الأسبوع اللي فات.", "الأسبوع اللي فات"),
    ("بلعت الحباية من ساعة.", "من ساعة"),
    ("أخدت الدوا من تلات أيام.", "من تلات أيام"),
    ("أخدت الجرعة امبارح بالليل.", "امبارح بالليل"),
    ("أخدت القرص قبل الفطار.", "قبل الفطار"),
    ("أخدت العلاج العصر النهارده.", "العصر النهارده"),
    ("أخدت الدوا من كام دقيقة.", "من كام دقيقة"),
    ("أخدت الحباية بدري الصبح.", "بدري الصبح"),
    ("أخدت الجرعة امبارح قبل ما أنام.", "امبارح"),
    ("أخدت الدوا يوم الاتنين.", "يوم الاتنين"),
    ("أخدت القرص من يومين.", "من يومين"),
    ("بلعت العلاج الصبح.", "الصبح"),
    ("أخدت الجرعة قبل العشا بساعة.", "قبل العشا بساعة"),
    ("أخدت الحباية امبارح العصر.", "امبارح العصر"),
]

for text, time in arabic_prior:
    add_record(
        "ar-EG", "PRIOR_DOSE", text,
        time_expression=time,
        relevant_time="PAST",
        needs_clarification=False,
        annotation_rationale="بيحكي عن جرعة اتاخدت في وقت سابق، مش بيأكد الجرعة الحالية."
    )


# ============================================================
# 11. SCHEDULE_QUESTION — ENGLISH (20)
# ============================================================

english_schedule = [
    "When should I take my next dose?",
    "Am I supposed to take my medicine now?",
    "Should I take the tablet before or after breakfast?",
    "What time is my evening medication due?",
    "Do I take another pill today?",
    "Should I take my medicine with food?",
    "Is my next dose scheduled for tonight?",
    "How long should I wait before taking the next tablet?",
    "Do I need to take the morning dose now?",
    "Should I take this medicine before sleeping?",
    "When is my next tablet due?",
    "Am I meant to take the pill after lunch?",
    "Is it time for my medication?",
    "Should I take the next dose with dinner?",
    "What is the correct time for my medicine?",
    "Do I take my tablet in the morning or at night?",
    "Should I take another dose before bed?",
    "When do I need to take my daily pill?",
    "Is the medicine due before breakfast tomorrow?",
    "Can you tell me when to take my next dose?",
]

for text in english_schedule:
    add_record(
        "en", "SCHEDULE_QUESTION", text,
        relevant_time="NOT_SPECIFIED",
        needs_clarification=True,
        annotation_rationale="Asks about medication timing or schedule; the correct schedule must be checked."
    )


# ============================================================
# 12. SCHEDULE_QUESTION — EGYPTIAN ARABIC (20)
# ============================================================

arabic_schedule = [
    "إمتى آخد الجرعة الجاية؟",
    "المفروض آخد الدوا دلوقتي؟",
    "آخد القرص قبل الفطار ولا بعده؟",
    "ميعاد علاج بالليل الساعة كام؟",
    "محتاج آخد حباية تانية النهارده؟",
    "آخد الدوا مع الأكل؟",
    "الجرعة الجاية معادها الليلة؟",
    "أستنى قد إيه قبل ما آخد القرص اللي بعده؟",
    "آخد جرعة الصبح دلوقتي؟",
    "آخد الدوا قبل النوم؟",
    "إمتى ميعاد القرص الجاي؟",
    "المفروض آخد الحباية بعد الغدا؟",
    "هو جه ميعاد العلاج؟",
    "آخد الجرعة الجاية مع العشا؟",
    "إيه المعاد الصح عشان آخد الدوا؟",
    "آخد القرص الصبح ولا بالليل؟",
    "آخد جرعة تانية قبل ما أنام؟",
    "إمتى آخد الحباية اليومية؟",
    "الدوا معاده قبل الفطار بكرة؟",
    "ممكن تقولي آخد الجرعة الجاية إمتى؟",
]

for text in arabic_schedule:
    add_record(
        "ar-EG", "SCHEDULE_QUESTION", text,
        relevant_time="NOT_SPECIFIED",
        needs_clarification=True,
        annotation_rationale="بيسأل عن ميعاد أو جدول الدوا؛ لازم نراجع الجدول الصحيح."
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_dataset(records):
    errors = []

    if len(records) != 240:
        errors.append(f"Expected 240 records, found {len(records)}")

    ids = [r["utterance_id"] for r in records]
    scenario_ids = [r["scenario_id"] for r in records]

    if len(set(ids)) != len(ids):
        errors.append("Duplicate utterance IDs found")

    if len(set(scenario_ids)) != len(scenario_ids):
        errors.append("Duplicate scenario IDs found")

    language_counts = Counter(r["language"] for r in records)
    if language_counts != {"en": 120, "ar-EG": 120}:
        errors.append(f"Incorrect language distribution: {language_counts}")

    intent_counts = Counter(
        (r["language"], r["intent"]) for r in records
    )

    for language in ("en", "ar-EG"):
        for intent in INTENTS:
            count = intent_counts[(language, intent)]
            if count != 20:
                errors.append(
                    f"{language} / {intent}: expected 20, found {count}"
                )

    allowed_times = {
        "CURRENT", "FUTURE", "PAST",
        "RECENT_PAST", "UNCERTAIN", "NOT_SPECIFIED"
    }

    for r in records:
        if not r["text"].strip():
            errors.append(f"Empty text: {r['utterance_id']}")

        if r["relevant_time"] not in allowed_times:
            errors.append(f"Invalid relevant_time: {r['utterance_id']}")

        if r["medicine_span"] is not None:
            if r["medicine_span"] not in r["text"]:
                errors.append(
                    f"Medicine span not found in text: {r['utterance_id']}"
                )

        if r["duration_span"] is not None:
            if r["duration_span"] not in r["text"]:
                errors.append(
                    f"Duration span not found in text: {r['utterance_id']}"
                )

        if r["negation_span"] is not None:
            if r["negation_span"] not in r["text"]:
                errors.append(
                    f"Negation span not found in text: {r['utterance_id']}"
                )

        if r["intent"] == "DELAY":
            if not isinstance(r["postponement_duration_minutes"], int):
                errors.append(
                    f"Missing delay duration: {r['utterance_id']}"
                )
            if not r["duration_span"]:
                errors.append(
                    f"Missing duration span: {r['utterance_id']}"
                )
        elif r["postponement_duration_minutes"] is not None:
            errors.append(
                f"Non-delay record has delay minutes: {r['utterance_id']}"
            )

        if r["intent"] == "UNCERTAINTY" and not r["needs_clarification"]:
            errors.append(
                f"Uncertainty must require clarification: {r['utterance_id']}"
            )

        if r["intent"] == "SCHEDULE_QUESTION" and not r["needs_clarification"]:
            errors.append(
                f"Schedule question must require clarification: {r['utterance_id']}"
            )

        if r["intent"] == "PRIOR_DOSE" and r["relevant_time"] != "PAST":
            errors.append(
                f"Prior dose must be past: {r['utterance_id']}"
            )

    return errors


# ============================================================
# BUILD AND SAVE DATASET
# ============================================================

dataset = {
    "dataset_name": "WANAS Medication Voice Commands Dataset",
    "version": "1.0",
    "dataset_type": "240 new synthetic utterances",
    "languages": ["en", "ar-EG"],
    "total_scenarios": 240,
    "total_utterances": 240,
    "intents": INTENTS,
    "records": RECORDS,
}

errors = validate_dataset(RECORDS)

print("\n========== WANAS 240 DATASET AUDIT ==========")
print("Total records:", len(RECORDS))
print("Languages:", dict(Counter(r["language"] for r in RECORDS)))
print("Intents:", dict(Counter(r["intent"] for r in RECORDS)))

print("\n========== LANGUAGE / INTENT BALANCE ==========")
for language in ("en", "ar-EG"):
    for intent in INTENTS:
        count = sum(
            1 for r in RECORDS
            if r["language"] == language and r["intent"] == intent
        )
        print(f"{language} | {intent}: {count}")

print("\n========== VALIDATION ==========")

if errors:
    print("Dataset validation FAILED.")
    for error in errors:
        print("-", error)
    raise SystemExit("Fix validation errors before saving.")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(dataset, file, ensure_ascii=False, indent=4)

print("Dataset validation PASSED.")
print("\nSaved successfully to:")
print(OUTPUT_FILE)
print("\nIMPORTANT: This is a synthetic draft. Human semantic review is still required.")

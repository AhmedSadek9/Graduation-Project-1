# WANAS Medication Voice Commands Dataset
## Annotation Guidelines

Version: 1.0

## 1. Dataset Purpose

This dataset contains direct voice commands and medication-related
statements spoken by patients to the WANAS smart glasses.

It is designed to evaluate how accurately WANAS understands medication
status, reminder requests, uncertainty, and medication schedule questions.

The dataset contains independent English and Egyptian Arabic utterances.
Arabic examples are not translations of English examples.

## 2. Dataset Composition

- Total target: 240 utterances
- English (en): 120 utterances
- Egyptian Arabic (ar-EG): 120 utterances
- Six intents
- Target per intent: 20 English + 20 Arabic

## 3. Intent Definitions

### CONFIRMATION

The patient explicitly confirms taking the current scheduled medication dose.

Examples:
- "Yes, I took the dose you reminded me about."
- "أيوه، أنا أخدت الجرعة اللي فكرتني بيها."

Important:
- The statement must refer to the current scheduled dose.
- A vague statement about taking medicine in the past is not automatically
  a current confirmation.

### DENIAL

The patient indicates that the current scheduled dose has not been taken
or was skipped.

Examples:
- "I haven't taken today's dose."
- "لسه ماخدتش جرعة النهارده."

Important:
- A denial must never be converted into a confirmation.
- Explicit negative words should be captured in negation_span.

### DELAY

The patient asks WANAS to remind them to take the medication later.

Examples:
- "Remind me in twenty minutes."
- "فكرني كمان نص ساعة."

Important:
- This is a reminder request, not a confirmation that the dose was taken.
- Record a postponement duration only when an explicit duration is stated.
- Convert explicit durations into minutes.

### UNCERTAINTY

The patient cannot remember or is unsure whether the current scheduled
dose was taken.

Examples:
- "I can't remember if I took today's medicine."
- "مش فاكر أنا أخدت جرعة النهارده ولا لأ."

Important:
- Do not classify uncertainty as confirmation or denial.
- Set needs_clarification to true.
- WANAS should ask for clarification or follow its safe verification process.
- Do not update medication status based on uncertainty alone.

### PRIOR_DOSE

The patient reports taking a dose during an earlier medication period,
rather than confirming the current scheduled dose.

Examples:
- "I took my medicine last night."
- "أنا أخدت الدوا امبارح بالليل."

Important:
- A previous dose does not confirm the current scheduled dose.
- Distinguish explicit past references from current medication status.

### SCHEDULE_QUESTION

The patient asks which medication to take or when a medication dose is due.

Examples:
- "Which medicine should I take now?"
- "هو معاد الدوا جه؟"

Important:
- The system must consult the medication schedule or ask for clarification.
- Set needs_clarification to true when the schedule must be resolved.
- Do not invent medication names or dose times.

## 4. Critical Intent Distinctions

| Situation | Correct intent |
|---|---|
| Confirms taking the current scheduled dose | CONFIRMATION |
| Says the current dose was not taken | DENIAL |
| Requests a reminder later | DELAY |
| Cannot remember whether the current dose was taken | UNCERTAINTY |
| Reports taking an earlier dose | PRIOR_DOSE |
| Asks which medicine or when to take it | SCHEDULE_QUESTION |

## 5. Field Annotation Rules

### scenario_id
A stable identifier for the underlying utterance scenario.

### utterance_id
A unique identifier for each record.

### language
Use:
- en
- ar-EG

### text
The exact spoken utterance. Preserve natural wording and language.

### intent
One of the six defined intent labels.

### medicine
A normalized medication reference, including generic references such
as medicine, tablet, or dose. Use null if no medication reference exists.

### medicine_span
The exact text span referring to the medication in the utterance.
Use null if no medication reference exists.

### time_expression
The exact words expressing a time or temporal reference.
Use null if no such expression exists.

### relevant_time
Use one of:
- CURRENT: current scheduled dose or present medication period.
- FUTURE: a requested future reminder or future medication time.
- PAST: an earlier medication period.
- RECENT_PAST: a dose described as just taken or recently completed.
- UNCERTAIN: the time or dose status cannot be established.
- NOT_SPECIFIED: no clear temporal relationship is expressed.

### postponement_duration_minutes
A positive number representing an explicitly stated reminder delay.
Use null if no explicit duration is given.

### duration_span
The exact words expressing the postponement duration.
Use null when no explicit duration is stated.

### negation_present
A boolean indicating whether an explicit linguistic negation marker
appears in the utterance.

This includes words such as:
- English: no, not, never, haven't, can't.
- Egyptian Arabic: لا، لأ، مش، ما...ش.

A sentence can express a negative meaning without a separate negation
marker. Annotate the actual words, not just the meaning.

### negation_span
The exact negation word or phrase.
Use null when no explicit negation marker appears.

### needs_clarification
Set true when the system cannot safely determine the intended medication
or dose status without additional information.

In particular:
- UNCERTAINTY: true.
- SCHEDULE_QUESTION: true when the schedule must be resolved.

### annotation_rationale
A short explanation supporting the selected intent and important fields.

## 6. Span Accuracy

All non-null spans must appear exactly in the original utterance.

Do not translate, paraphrase, or normalize a span.

For example:
- text: "I haven't taken my medicine today."
- negation_span: "haven't"
- medicine_span: "my medicine"
- time_expression: "today"

The normalized medicine value may differ from its original text span.

## 7. Language Quality

English examples must sound natural in everyday speech.

Egyptian Arabic examples must use natural Egyptian colloquial expressions,
not literal translations from English or formal Arabic.

The two language groups contain independent examples.

Vary sentence structure, vocabulary, and phrasing while preserving
the intended medication scenario.

## 8. Dataset Quality and Split Rules

- Every utterance_id must be unique.
- Every scenario_id must be unique unless records are deliberate paraphrases
  of the same underlying scenario.
- Paraphrases of the same scenario must remain in the same data split.
- Keep the six intent classes balanced.
- Keep English and Egyptian Arabic balanced.
- Review labels and spans manually before accepting generated records.

## 9. Safety-Critical Rules

- Never treat uncertainty as confirmation.
- Never treat a historical dose as confirmation of the current dose.
- Never treat a reminder delay as confirmation that medication was taken.
- Never invent medication names or schedule details.
- Ask for clarification when medication status cannot be established safely.

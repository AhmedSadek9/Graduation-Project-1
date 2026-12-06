
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

BASE_DIR = Path(r"D:\WANAS_Voice_Dataset")
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

REPORT_TITLE = "WANAS Medication Extraction Evaluation Report"
REPORT_DATE = "4 December 2026"

sections = [
    ("1. Executive Summary", [
        "This report compares a rule-based extractor with a lightweight machine-learning (ML) extractor for medicine-name and time-expression span extraction in the WANAS medication voice-command dataset.",
        "The evaluation used a held-out test set of 48 utterances. The rule-based extractor achieved higher precision, recall, F1-score, and exact-record accuracy than the lightweight ML approach for both evaluated fields.",
        "The main conclusion is that the rule-based extractor currently outperforms lightweight ML on both medicine-name extraction and time-expression extraction. The ML approach requires further improvement before it can be considered a better replacement."
    ]),
    ("2. Dataset Description", [
        "Dataset: WANAS_medication_voice_commands_240_new.json",
        "Total dataset size: 240 utterances.",
        "Training set: 192 utterances.",
        "Held-out test set: 48 utterances.",
        "Split random seed: 42.",
        "The test set contains 24 English utterances and 24 Egyptian Arabic utterances.",
        "The test set is balanced across six intents, with eight examples per intent: CONFIRMATION, DENIAL, DELAY, UNCERTAINTY, PRIOR_DOSE, and SCHEDULE_QUESTION.",
        "The dataset contains 240 scenario IDs for 240 utterances. The split audit found no scenario IDs crossing between training and test sets."
    ]),
    ("3. Train/Test Separation Audit", [
        "The split audit checked record IDs, train/test overlap, exact duplicate groups, and scenario IDs.",
        "Results: 240 dataset records; 192 training IDs; 48 test IDs; zero missing IDs; zero IDs outside the dataset; zero train/test ID overlap; zero exact duplicate groups crossing the split; and zero scenarios crossing the split.",
        "The ML feature vectorizer was fitted using training features only. Test features were transformed using the already-fitted vectorizer. The test records were not used to fit the model."
    ]),
    ("4. Methodology", [
        "Two approaches were compared: a rule-based extractor and a lightweight token-level ML extractor.",
        "The ML approach used DictVectorizer and LogisticRegression. Separate models were trained for the evaluated extraction fields.",
        "Token features included the current word, prefixes and suffixes, neighboring words, character n-grams, token length, digit information, and token position.",
        "The ML model used class_weight='balanced', max_iter=1000, and random_state=42. Token labels used the BIO scheme: B, I, and O.",
        "The rule-based results were loaded from the existing medication extraction evaluation results. Both approaches were evaluated against the same held-out test references."
    ]),
    ("5. Quantitative Results", [
        "The following metrics were calculated on the 48-utterance test set. Precision, recall, and F1 are span-level metrics. Exact-record accuracy measures the proportion of records where the extracted span set exactly matched the reference."
    ]),
    ("6. Error Analysis", [
        "The detailed field-level error records are saved in medication_test_error_analysis.csv.",
        "The rule-based medicine extractor produced three false-positive medicine spans, mainly by treating generic words such as 'medicine', 'الدوا', or 'القرص' as specific medicine names when the reference contained no medicine span.",
        "The rule-based time extractor produced two false positives by extracting routine descriptors such as 'evening' and 'daily' as time expressions.",
        "The lightweight ML medicine extractor showed partial spans, missed medicine spans, and additional context words. Examples included extracting 'pill' instead of 'daily pill', missing 'دوا السكر', and adding words such as 'morning' or 'الصبح' beyond the reference span.",
        "The lightweight ML time extractor showed extra words, incomplete spans, fragmented expressions, and false positives. For example, it sometimes added surrounding words to an otherwise correct expression or extracted routine descriptors when the reference contained no time span.",
        "The error CSV contains field-level system errors. A row represents an error for one system and one field; the total row count should not be interpreted as the number of unique utterances."
    ]),
    ("7. Interpretation", [
        "For medicine extraction, the rule-based approach achieved an F1-score of 96.30%, compared with 83.95% for lightweight ML.",
        "For time-expression extraction, the rule-based approach achieved an F1-score of 97.30%, compared with 70.73% for lightweight ML.",
        "The rule-based approach performed better on this dataset, including higher exact-record accuracy for both fields.",
        "The results suggest that the current ML feature set and training data are not yet sufficient to outperform the existing rules, particularly for time expressions and Egyptian Arabic phrasing."
    ]),
    ("8. Limitations", [
        "The evaluation uses a constructed 240-utterance dataset rather than spontaneous recordings from real users.",
        "The test set is held out by scenario ID, but linguistic patterns and templates may still be similar across the dataset.",
        "The current comparison evaluates medicine-name and time-expression spans only. It does not evaluate postponement-duration extraction or negation extraction.",
        "Per-language performance metrics have not yet been calculated, so the overall results should not be interpreted as proving equal performance in English and Egyptian Arabic.",
        "The results should not be treated as evidence of clinical safety or readiness for deployment without further testing."
    ]),
    ("9. Recommendations and Next Steps", [
        "Keep the rule-based extractor as the current baseline for the two evaluated fields.",
        "Review the saved field-level errors and improve rules that incorrectly extract generic medicine words or routine descriptors as spans.",
        "Calculate separate English and Egyptian Arabic metrics to identify language-specific weaknesses.",
        "Continue evaluating postponement duration and negation as separate extraction fields.",
        "If the labeled span dataset grows, consider testing a stronger multilingual token-classification model using the same scenario-separated evaluation design.",
        "Keep the test set fixed during development and avoid tuning against its labels."
    ]),
    ("10. Reproducibility and Files", [
        "Dataset: data/WANAS_medication_voice_commands_240_new.json",
        "Split manifest: data/medication_extractor_split.json",
        "Error analysis: data/medication_test_error_analysis.csv",
        "The report documents the comparison of the rule-based and lightweight ML extractors using the saved evaluation results."
    ])
]

metrics = [
    ["Field", "System", "Precision", "Recall", "F1-score", "Exact-record accuracy"],
    ["Medicine span", "Rule-based", "92.86%", "100.00%", "96.30%", "93.75%"],
    ["Medicine span", "Lightweight ML", "80.95%", "87.18%", "83.95%", "77.08%"],
    ["Time expression", "Rule-based", "94.74%", "100.00%", "97.30%", "95.83%"],
    ["Time expression", "Lightweight ML", "63.04%", "80.56%", "70.73%", "70.83%"],
]

# Create Markdown report
md_lines = [
    f"# {REPORT_TITLE}",
    f"**Date:** {REPORT_DATE}",
    "",
    "## Quantitative Results",
    "| Field | System | Precision | Recall | F1-score | Exact-record accuracy |",
    "|---|---|---:|---:|---:|---:|",
]
for row in metrics[1:]:
    md_lines.append("| " + " | ".join(row) + " |")

for heading, paragraphs in sections:
    md_lines.extend(["", f"## {heading.split('. ', 1)[1]}"])
    for paragraph in paragraphs:
        md_lines.extend(["", paragraph])

md_path = DATA_DIR / "WANAS_Medication_Extraction_Evaluation_Report.md"
md_path.write_text("\n".join(md_lines), encoding="utf-8")

# Create Word report
doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
section.left_margin = Inches(0.8)
section.right_margin = Inches(0.8)

normal = doc.styles["Normal"]
normal.font.name = "Aptos"
normal.font.size = Pt(10)

title = doc.add_heading(REPORT_TITLE, 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
date_para = doc.add_paragraph(REPORT_DATE)
date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading("Quantitative Results", level=1)
table = doc.add_table(rows=1, cols=len(metrics[0]))
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.style = "Light Shading Accent 1"

for i, heading in enumerate(metrics[0]):
    table.rows[0].cells[i].text = heading

for row in metrics[1:]:
    cells = table.add_row().cells
    for i, value in enumerate(row):
        cells[i].text = value

for heading, paragraphs in sections:
    doc.add_heading(heading, level=1)
    for paragraph in paragraphs:
        doc.add_paragraph(paragraph)

docx_path = DATA_DIR / "WANAS_Medication_Extraction_Evaluation_Report.docx"
doc.save(docx_path)

print("Report files created successfully:")
print(docx_path)
print(md_path)

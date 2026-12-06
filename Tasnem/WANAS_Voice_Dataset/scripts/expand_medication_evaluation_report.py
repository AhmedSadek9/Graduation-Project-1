from pathlib import Path
from docx import Document
from docx.shared import Pt
import json

DATA = Path(r"D:\WANAS_Voice_Dataset\data")

original_docx = DATA / "WANAS_Medication_Extraction_Evaluation_Report.docx"
original_md = DATA / "WANAS_Medication_Extraction_Evaluation_Report.md"

results_file = DATA / "medication_language_specific_results.json"
baseline_file = DATA / "medication_extraction_results.json"

language_results = json.loads(results_file.read_text(encoding="utf-8"))
baseline = json.loads(baseline_file.read_text(encoding="utf-8"))

# New filenames preserve the original reports.
output_docx = DATA / "WANAS_Medication_Extraction_Evaluation_Report_Expanded.docx"
output_md = DATA / "WANAS_Medication_Extraction_Evaluation_Report_Expanded.md"

# -----------------------------
# Language-specific metrics
# -----------------------------
doc = Document(original_docx)

doc.add_page_break()
doc.add_heading("11. Language-Specific Evaluation", level=1)

doc.add_paragraph(
    "The 48-record held-out test set was divided into 24 English (en) "
    "and 24 Egyptian Arabic (ar-EG) utterances. Metrics were calculated "
    "separately for each language and extraction field."
)

headers = [
    "Field", "Language", "System", "Precision",
    "Recall", "F1-score", "Exact accuracy"
]

table = doc.add_table(rows=1, cols=len(headers))
table.style = "Light Shading Accent 1"

for i, header in enumerate(headers):
    table.rows[0].cells[i].text = header

for field, language_data in language_results.items():
    for language, systems in language_data.items():
        for system, metrics in systems.items():
            row = table.add_row().cells
            values = [
                field,
                language,
                "Rule-based" if system == "rule_based" else "Lightweight ML",
                f"{metrics['precision']:.2%}",
                f"{metrics['recall']:.2%}",
                f"{metrics['F1']:.2%}",
                f"{metrics['exact_record_accuracy']:.2%}",
            ]
            for i, value in enumerate(values):
                row[i].text = value

doc.add_heading("Language-Specific Interpretation", level=2)

doc.add_paragraph(
    "For medicine-span extraction, the rule-based system achieved an "
    "F1-score of 97.56% in English and 95.00% in Egyptian Arabic. "
    "Lightweight ML achieved 85.71% in English and 82.05% in Egyptian Arabic."
)

doc.add_paragraph(
    "For time-expression extraction, the rule-based system achieved "
    "95.00% F1 in English and 100.00% in Egyptian Arabic. Lightweight ML "
    "achieved 87.80% in English but only 53.66% in Egyptian Arabic."
)

doc.add_paragraph(
    "The largest language-specific weakness is therefore lightweight ML "
    "time-expression extraction in Egyptian Arabic. Its lower precision "
    "and recall indicate difficulty identifying complete time spans without "
    "adding unrelated words or missing parts of expressions."
)

doc.add_heading("12. Additional Rule-Based Field Results", level=1)

doc.add_paragraph(
    "The original rule-based evaluation also included postponement duration "
    "and negation fields. These results are reported separately because "
    "the lightweight ML comparison did not evaluate these fields."
)

additional_headers = [
    "Field", "Evaluated records", "Correct", "Errors",
    "Skipped missing reference", "Exact-match accuracy"
]

additional_table = doc.add_table(rows=1, cols=len(additional_headers))
additional_table.style = "Light Shading Accent 1"

for i, header in enumerate(additional_headers):
    additional_table.rows[0].cells[i].text = header

selected_fields = {
    "postponement_duration_minutes",
    "negation_present",
    "negation_span",
}

for item in baseline["evaluations"]:
    if item["field"] not in selected_fields:
        continue

    row = additional_table.add_row().cells
    values = [
        item["field"],
        str(item["evaluated_records"]),
        str(item["correct"]),
        str(item["errors"]),
        str(item.get("skipped_missing_reference", 0)),
        f"{item['exact_match_accuracy']:.2%}",
    ]

    for i, value in enumerate(values):
        row[i].text = value

doc.add_heading("Interpretation and Limitations", level=2)

doc.add_paragraph(
    "The rule-based extractor achieved 40/40 correct postponement-duration "
    "evaluations, 240/240 correct negation-presence evaluations, and 40/40 "
    "correct negation-span evaluations. These are results on the current "
    "annotated dataset. Records skipped because a reference span or value "
    "was missing were not included in the corresponding span/value accuracy."
)

doc.add_paragraph(
    "No ML comparison is available for postponement duration, negation "
    "presence, or negation spans. Therefore, the results do not establish "
    "that rule-based extraction is better than ML for those fields."
)

doc.add_paragraph(
    "The language-specific test contains 24 records per language. "
    "These results are useful for identifying weaknesses, but the sample "
    "is limited and should be expanded before drawing broad conclusions "
    "about language performance."
)

doc.save(output_docx)

# -----------------------------
# Markdown expanded report
# -----------------------------
md = original_md.read_text(encoding="utf-8")

appendix = """

## 11. Language-Specific Evaluation

The 48-record held-out test set contains 24 English (`en`) and 24 Egyptian Arabic (`ar-EG`) utterances.

| Field | Language | System | Precision | Recall | F1-score | Exact-record accuracy |
|---|---|---|---:|---:|---:|---:|
"""

for field, language_data in language_results.items():
    for language, systems in language_data.items():
        for system, metrics in systems.items():
            name = "Rule-based" if system == "rule_based" else "Lightweight ML"
            appendix += (
                f"| {field} | {language} | {name} | "
                f"{metrics['precision']:.2%} | "
                f"{metrics['recall']:.2%} | "
                f"{metrics['F1']:.2%} | "
                f"{metrics['exact_record_accuracy']:.2%} |\n"
            )

appendix += """

### Language-Specific Interpretation

For medicine-span extraction, rule-based F1 was 97.56% in English and 95.00% in Egyptian Arabic. Lightweight ML achieved 85.71% in English and 82.05% in Egyptian Arabic.

For time-expression extraction, rule-based F1 was 95.00% in English and 100.00% in Egyptian Arabic. Lightweight ML achieved 87.80% in English and 53.66% in Egyptian Arabic.

The largest language-specific weakness is lightweight ML time-expression extraction in Egyptian Arabic. Its lower precision and recall indicate difficulty identifying complete time spans without adding unrelated words or missing parts of expressions.

## 12. Additional Rule-Based Field Results

The original rule-based evaluation also included postponement duration and negation. These fields were not included in the lightweight ML comparison.

| Field | Evaluated records | Correct | Errors | Skipped missing reference | Exact-match accuracy |
|---|---:|---:|---:|---:|---:|
"""

for item in baseline["evaluations"]:
    if item["field"] not in selected_fields:
        continue

    appendix += (
        f"| {item['field']} | {item['evaluated_records']} | "
        f"{item['correct']} | {item['errors']} | "
        f"{item.get('skipped_missing_reference', 0)} | "
        f"{item['exact_match_accuracy']:.2%} |\n"
    )

appendix += """

### Interpretation and Limitations

The rule-based extractor achieved 40/40 correct postponement-duration evaluations, 240/240 correct negation-presence evaluations, and 40/40 correct negation-span evaluations.

Records skipped because a reference span or value was missing were not included in the corresponding span/value accuracy. No ML comparison is available for these three fields, so these results do not establish that rule-based extraction is better than ML for them.

The language-specific test contains 24 records per language. These results are useful for identifying weaknesses, but the sample is limited and should be expanded before drawing broad conclusions about language performance.
"""

output_md.write_text(md + appendix, encoding="utf-8")

print("Expanded reports created successfully:")
print(output_docx)
print(output_md)

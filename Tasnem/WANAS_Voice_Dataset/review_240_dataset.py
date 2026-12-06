import json
from pathlib import Path

DATASET_PATH = Path(
    r"D:\WANAS_Voice_Dataset\data\WANAS_medication_voice_commands_240_new.json"
)

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

records = dataset["records"]

print("\n========== DATASET REVIEW ==========")
print(f"Total records: {len(records)}")

# Start with English confirmation utterances.
selected = [
    record for record in records
    if record["language"] == "en"
    and record["intent"] == "CONFIRMATION"
]

print("\n========== BATCH 1: ENGLISH CONFIRMATION ==========")
print(f"Records in this batch: {len(selected)}")

for index, record in enumerate(selected, start=1):
    print("\n" + "-" * 65)
    print(f"Review number: {index}")
    print(f"Utterance ID: {record['utterance_id']}")
    print(f"Scenario ID: {record['scenario_id']}")
    print(f"Text: {record['text']}")
    print(f"Medicine: {record['medicine']}")
    print(f"Medicine span: {record['medicine_span']}")
    print(f"Time expression: {record['time_expression']}")
    print(f"Relevant time: {record['relevant_time']}")
    print(f"Needs clarification: {record['needs_clarification']}")
    print(f"Rationale: {record['annotation_rationale']}")

print("\n========== END OF BATCH 1 ==========")
print("The dataset was NOT modified.")
import csv
import time
from pathlib import Path

from src.ocr.easy_engine import EasyEngine
from src.ocr.paddle_engine import PaddleEngine

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR.parent / "data_collection" / "selected_40"
GT_FILE = DATA_DIR / "ground_truth_template.csv"
OUTPUT_FILE = DATA_DIR / "benchmark_predictions.csv"

with GT_FILE.open("r", encoding="utf-8-sig", newline="") as f:
    samples = list(csv.DictReader(f))

engines = {
    "easy": EasyEngine(lang=["ar", "en"]),
    "paddle": PaddleEngine(lang="en"),
}

fields = [
    "sample_id", "document_type", "image_path",
    "engine", "extracted_text", "confidence",
    "confidence_scale", "status", "processing_time", "error"
]

total_start = time.perf_counter()
total_runs = len(samples) * len(engines)
completed = 0

with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for sample in samples:
        image_path = DATA_DIR / sample["image_path"]

        for engine_name, engine in engines.items():
            completed += 1
            print(f"[{completed}/{total_runs}] {engine_name}: {sample['sample_id']}")

            try:
                result = engine.extract_text(str(image_path))
            except Exception as exc:
                result = {
                    "status": "error",
                    "engine": engine_name,
                    "error": f"{type(exc).__name__}: {exc",
                }

            writer.writerow({
                "sample_id": sample["sample_id"],
                "document_type": sample["document_type"],
                "image_path": sample["image_path"],
                "engine": engine_name,
                "extracted_text": result.get("extracted_text", ""),
                "confidence": result.get("confidence"),
                "confidence_scale": result.get("confidence_scale"),
                "status": result.get("status", "error"),
                "processing_time": result.get("processing_time"),
                "error": result.get("error", ""),
            })
            f.flush()

print(f"\nFinished: {completed} OCR runs")
print(f"Total elapsed: {time.perf_counter() - total_start:.2f} seconds")
print(f"Results saved to: {OUTPUT_FILE}")

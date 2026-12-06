
import re
import csv
import time
import random
from pathlib import Path

import numpy as np
from datasets import load_from_disk
import easyocr
from paddleocr import PaddleOCR


# =========================
# Configuration
# =========================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "medocr_vision"
OUTPUT_DIR = BASE_DIR / "benchmark_results"

SPLIT = "validation"
SEED = 42
SAMPLE_SIZE = 100


# =========================
# Metrics
# =========================

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def edit_distance(a, b):
    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):
        current = [i]

        for j, char_b in enumerate(b, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (char_a != char_b)

            current.append(min(insertion, deletion, substitution))

        previous = current

    return previous[-1]


def calculate_cer(reference, prediction):
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)

    if not reference:
        return 0.0 if not prediction else 1.0

    return edit_distance(reference, prediction) / len(reference)


def calculate_wer(reference, prediction):
    reference_words = normalize_text(reference).split()
    prediction_words = normalize_text(prediction).split()

    if not reference_words:
        return 0.0 if not prediction_words else 1.0

    return edit_distance(reference_words, prediction_words) / len(reference_words)


def extract_numbers(text):
    return re.findall(r"\d+(?:[.,/-]\d+)*", text)


def numeric_exact_match(reference, prediction):
    return extract_numbers(reference) == extract_numbers(prediction)


# =========================
# OCR Engines
# =========================

def run_easyocr(reader, image):
    results = reader.readtext(image, detail=0)
    return " ".join(results)


def run_paddleocr(reader, image):
    results = reader.predict(input=image)

    if not results:
        return ""

    texts = results[0].get("rec_texts", [])
    return " ".join(texts)


# =========================
# Main Benchmark
# =========================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset split: {SPLIT}")
    dataset = load_from_disk(str(DATASET_DIR))
    data = dataset[SPLIT]

    # Select a reproducible subset
    if SAMPLE_SIZE > len(data):
        raise ValueError(
            f"SAMPLE_SIZE ({SAMPLE_SIZE}) exceeds "
            f"validation size ({len(data)})"
        )

    random.seed(SEED)
    sample_indices = sorted(
        random.sample(range(len(data)), SAMPLE_SIZE)
    )

    data = data.select(sample_indices)

    print(f"Selected {len(data)} images from {SPLIT}")
    print(f"Random seed: {SEED}")

    print("\nInitializing EasyOCR...")
    easy_reader = easyocr.Reader(["en"], gpu=False)

    print("\nInitializing PaddleOCR...")
    paddle_reader = PaddleOCR(lang="en")

    records = []
    total = len(data)

    for index in range(total):
        sample = data[index]

        image = np.array(sample["image"].convert("RGB"))
        reference = sample["text"]

        original_sample_id = sample_indices[index]

        print(f"\nImage {index + 1}/{total}")
        print(f"Original validation ID: {original_sample_id}")

        # EasyOCR
        start = time.perf_counter()
        easy_text = run_easyocr(easy_reader, image)
        easy_time = time.perf_counter() - start

        # PaddleOCR
        start = time.perf_counter()
        paddle_text = run_paddleocr(paddle_reader, image)
        paddle_time = time.perf_counter() - start

        records.append({
            "sample_id": original_sample_id,
            "reference_text": reference,

            "easyocr_text": easy_text,
            "easyocr_cer": calculate_cer(reference, easy_text),
            "easyocr_wer": calculate_wer(reference, easy_text),
            "easyocr_numeric_exact": numeric_exact_match(
                reference, easy_text
            ),
            "easyocr_time_sec": easy_time,

            "paddleocr_text": paddle_text,
            "paddleocr_cer": calculate_cer(reference, paddle_text),
            "paddleocr_wer": calculate_wer(reference, paddle_text),
            "paddleocr_numeric_exact": numeric_exact_match(
                reference, paddle_text
            ),
            "paddleocr_time_sec": paddle_time,
        })

        print("EasyOCR:", easy_text[:120])
        print("PaddleOCR:", paddle_text[:120])

    # =========================
    # Save Per-image Results
    # =========================

    results_file = OUTPUT_DIR / "per_image_results.csv"

    with open(
        results_file,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

    # =========================
    # Summary
    # =========================

    summary = []

    for engine in ["easyocr", "paddleocr"]:
        summary.append({
            "engine": engine,
            "split": SPLIT,
            "sample_size": SAMPLE_SIZE,
            "seed": SEED,

            "average_cer": np.mean([
                row[f"{engine}_cer"] for row in records
            ]),

            "average_wer": np.mean([
                row[f"{engine}_wer"] for row in records
            ]),

            "numeric_exact_match_rate": np.mean([
                row[f"{engine}_numeric_exact"]
                for row in records
            ]),

            "average_time_sec": np.mean([
                row[f"{engine}_time_sec"]
                for row in records
            ]),
        })

    summary_file = OUTPUT_DIR / "summary.csv"

    with open(
        summary_file,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=summary[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary)

    # =========================
    # Print Summary
    # =========================

    print("\n" + "=" * 50)
    print("BENCHMARK SUMMARY")
    print("=" * 50)

    for result in summary:
        print(f"\nEngine: {result['engine']}")
        print(f"Sample size: {result['sample_size']}")
        print(f"Average CER: {result['average_cer']:.4f}")
        print(f"Average WER: {result['average_wer']:.4f}")
        print(
            f"Numeric exact match: "
            f"{result['numeric_exact_match_rate']:.2%}"
        )
        print(
            f"Average time/image: "
            f"{result['average_time_sec']:.2f} sec"
        )

    print("\nBenchmark completed!")
    print(f"Per-image results: {results_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()

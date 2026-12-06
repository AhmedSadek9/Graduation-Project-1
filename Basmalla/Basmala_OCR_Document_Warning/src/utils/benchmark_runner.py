import time
from pathlib import Path
import numpy as np
import pandas as pd

from src.pipeline.ocr_pipeline import OCRPipeline
from src.utils.evaluation import normalize_text, calculate_cer, calculate_wer

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR.parent / "wanas_november_dataset"
MANIFEST_PATH = DATA_DIR / "manifest_100_cpu_annotated.csv"
IMAGES_DIR = DATA_DIR / "dev_images"
OUTPUT_DIR = PROJECT_DIR / "data" / "outputs" / "november_100_benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_numeric_match(crit_str, hypothesis):
    if pd.isna(crit_str) or not str(crit_str).strip():
        return np.nan
    hyp_norm = normalize_text(hypothesis)
    tokens = [normalize_text(t) for t in str(crit_str).split("|") if normalize_text(t)]
    if not tokens:
        return np.nan
    matched = sum(
        1 for tok in tokens
        if tok in hyp_norm or tok.replace(" ", "") in hyp_norm.replace(" ", "")
    )
    return matched / len(tokens)


def run_single_engine_benchmark(display_name: str, engine_key: str, engine_config: dict):
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"مش لاقي ملف الداتا: {MANIFEST_PATH}\n"
            "اتأكدي إنك حطيتي manifest_100_cpu_annotated.csv جوه wanas_november_dataset/"
        )

    df = pd.read_csv(MANIFEST_PATH)
    pipeline = OCRPipeline(engine=engine_key, engine_config=engine_config, preprocess=False)

    print("=" * 60)
    print(f"RUNNING BENCHMARK: {display_name} ({len(df)} images)")
    print("=" * 60)

    detailed_rows = []
    latencies_ms = []
    cers, wers, num_matches = [], [], []
    empty_or_fail = 0

    for idx, row in df.iterrows():
        img_path = IMAGES_DIR / row["filename"]
        has_gt = bool(row["has_ground_truth_text"])
        ref_text = str(row["reference_text"]).strip() if has_gt and pd.notna(row["reference_text"]) else None

        t0 = time.perf_counter()
        res = pipeline.run(str(img_path), ground_truth=ref_text)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        pred_text = (res.get("extracted_text") or "").strip()
        status = res.get("status", "error")

        if status != "success" or len(normalize_text(pred_text)) < 3:
            empty_or_fail += 1

        cer = res.get("cer") if (has_gt and status == "success") else (calculate_cer(ref_text, pred_text) if has_gt else np.nan)
        wer = res.get("wer") if (has_gt and status == "success") else (calculate_wer(ref_text, pred_text) if has_gt else np.nan)
        num_m = compute_numeric_match(row["critical_numbers_dates"], pred_text) if has_gt else np.nan

        if has_gt:
            if pd.notna(cer): cers.append(float(cer))
            if pd.notna(wer): wers.append(float(wer))
            if pd.notna(num_m): num_matches.append(float(num_m))

        detailed_rows.append({
            "engine": display_name,
            "doc_id": row["doc_id"],
            "origin_id": row["origin_id"],
            "split": row["split"],
            "document_type": row["document_type"],
            "expected_review_label": row["review_label"],
            "predicted_warning_status": res.get("warning_status"),
            "predicted_warnings": "|".join(res.get("warnings", [])),
            "confidence": res.get("confidence"),
            "latency_ms": round(dt_ms, 2),
            "cer": round(float(cer), 4) if pd.notna(cer) else None,
            "wer": round(float(wer), 4) if pd.notna(wer) else None,
            "numeric_match": round(float(num_m), 4) if pd.notna(num_m) else None,
            "reference_text": ref_text if ref_text else "",
            "extracted_text": pred_text,
            "status": status,
            "error": res.get("error") or "",
        })

        if (idx + 1) % 20 == 0:
            print(f"[{display_name}] Processed {idx + 1}/{len(df)} images...")

    summary = {
        "Engine": display_name,
        "Total_Images": len(df),
        "Evaluated_EN_Samples": len(cers),
        "Median_Latency_ms": round(float(np.median(latencies_ms)), 1),
        "P95_Latency_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "Mean_CER_EN_%": round(float(np.mean(cers)) * 100, 2) if cers else None,
        "Mean_WER_EN_%": round(float(np.mean(wers)) * 100, 2) if wers else None,
        "Exact_Numeric_Match_%": round(float(np.mean(num_matches)) * 100, 2) if num_matches else None,
        "Empty_or_Fail_Rate_%": round((empty_or_fail / len(df)) * 100, 2),
    }

    pred_file = OUTPUT_DIR / f"{engine_key}_predictions_100.csv"
    sum_file = OUTPUT_DIR / f"{engine_key}_summary_100.csv"

    pd.DataFrame(detailed_rows).to_csv(pred_file, index=False, encoding="utf-8-sig")
    pd.DataFrame([summary]).to_csv(sum_file, index=False, encoding="utf-8-sig")

    print("\n" + "-" * 60)
    print(f"SUMMARY FOR {display_name}:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Saved predictions to: {pred_file}")
    print("-" * 60)
    return summary
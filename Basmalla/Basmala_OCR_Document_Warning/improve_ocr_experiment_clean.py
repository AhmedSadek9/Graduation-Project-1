import re
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from src.pipeline.ocr_pipeline import OCRPipeline
from src.utils.evaluation import calculate_cer, calculate_wer, normalize_text

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR.parent / "wanas_november_dataset"
BENCH_DIR = BASE_DIR / "data" / "outputs" / "november_100_benchmark"
OUT_DIR = BENCH_DIR / "preprocessing_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_IDS = ["ORIG_0736_V1", "ORIG_0228_V1", "ORIG_0092_V1", "ORIG_1143_V1", "ORIG_0784_V1"]
ENGINES = ["tesseract", "easy", "paddle"]


def find_image(doc_id: str) -> Path | None:
    if not DATASET_DIR.exists():
        return None
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
        for p in DATASET_DIR.rglob(ext):
            if doc_id.upper() in p.name.upper():
                return p
    return None


def calc_numeric_match(ref_text: str, ext_text: str) -> float | None:
    norm_ref = normalize_text(ref_text or "")
    norm_ext = normalize_text(ext_text or "")
    ref_nums = re.findall(r"\d+(?:[.,:/-]\d+)*", norm_ref)
    if not ref_nums:
        return None
    ext_nums = set(re.findall(r"\d+(?:[.,:/-]\d+)*", norm_ext))
    hits = sum(1 for n in ref_nums if n in ext_nums)
    return round(hits / len(ref_nums), 4)


def crop_center_upscale(img: np.ndarray, crop_ratio: float = 0.55, scale: float = 1.8) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    cropped = img[y0 : y0 + ch, x0 : x0 + cw]
    new_w = max(1, int(cropped.shape[1] * scale))
    new_h = max(1, int(cropped.shape[0] * scale))
    return cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def deskew_clahe(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    _, bw = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(bw > 0))
    angle = 0.0
    if len(coords) > 50:
        rect = cv2.minAreaRect(coords)
        raw_angle = rect[-1]
        if raw_angle < -45:
            raw_angle = -(90 + raw_angle)
        else:
            raw_angle = -raw_angle
        if abs(raw_angle) <= 15.0:
            angle = raw_angle

    if abs(angle) > 0.2:
        h, w = enhanced.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        enhanced = cv2.warpAffine(enhanced, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def main():
    paddle_csv = BENCH_DIR / "paddle_predictions_100.csv"
    if not paddle_csv.exists():
        print(f"Missing {paddle_csv}. Run the baseline benchmark first.")
        return

    base_df = pd.read_csv(paddle_csv)
    sub = base_df[base_df["doc_id"].isin(SAMPLE_IDS)].copy()

    variants = ["raw", "crop_upscale", "deskew_clahe"]
    records = []

    for _, r in sub.iterrows():
        doc_id = r["doc_id"]
        ref_text = "" if pd.isna(r.get("reference_text")) else str(r.get("reference_text"))
        img_path = find_image(doc_id)
        if img_path is None:
            print(f"[SKIP] Image not found for {doc_id}")
            continue

        orig_img = cv2.imread(str(img_path))
        if orig_img is None:
            print(f"[SKIP] Failed to read {img_path}")
            continue

        variant_paths = {}
        for v_name in variants:
            if v_name == "raw":
                out_img = orig_img
            elif v_name == "crop_upscale":
                out_img = crop_center_upscale(orig_img)
            else:
                out_img = deskew_clahe(orig_img)

            tmp_path = OUT_DIR / f"{doc_id}_{v_name}.jpg"
            cv2.imwrite(str(tmp_path), out_img)
            variant_paths[v_name] = tmp_path

        for eng in ENGINES:
            # Keep preprocess=False because we save preprocessed variants explicitly
            pipe = OCRPipeline(engine=eng, preprocess=False)
            for v_name, v_path in variant_paths.items():
                t0 = time.perf_counter()
                res = pipe.run(str(v_path), ground_truth=ref_text if ref_text.strip() else None)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                ext_text = res.get("extracted_text") or ""
                status = res.get("status") or ""
                warn_status = res.get("warning_status") or res.get("predicted_warning_status") or ""

                cer = res.get("cer")
                wer = res.get("wer")
                if ref_text.strip() and status == "success":
                    if cer is None:
                        cer = calculate_cer(ref_text, ext_text)
                    if wer is None:
                        wer = calculate_wer(ref_text, ext_text)
                else:
                    cer = None
                    wer = None

                num_match = calc_numeric_match(ref_text, ext_text) if ref_text.strip() else None

                records.append({
                    "doc_id": doc_id,
                    "document_type": r.get("document_type"),
                    "engine": eng,
                    "variant": v_name,
                    "status": status,
                    "cer": cer,
                    "wer": wer,
                    "numeric_match": num_match,
                    "warning_status": warn_status,
                    "latency_ms": round(elapsed_ms, 2),
                    "reference_text": ref_text,
                    "extracted_text": ext_text,
                })

    out_df = pd.DataFrame(records)
    out_csv = OUT_DIR / "experiment_5_samples_comparison.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved experiment results to {out_csv} ({len(out_df)} rows)")

    if not out_df.empty:
        summary = out_df.groupby(["engine", "variant"], as_index=False).agg(
            mean_cer=("cer", "mean"),
            mean_wer=("wer", "mean"),
            mean_num_match=("numeric_match", "mean"),
            median_latency_ms=("latency_ms", "median"),
        )
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
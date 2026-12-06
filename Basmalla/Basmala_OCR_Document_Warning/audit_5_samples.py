import os
import re
from pathlib import Path
import pandas as pd

# عدّلي المسار ده لو فولدر الصور wanas_november_dataset موجود في مكان تاني
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR.parent / "wanas_november_dataset"
OUTPUTS_DIR = BASE_DIR / "data" / "outputs" / "november_100_benchmark"

SAMPLE_IDS = ["ORIG_0736_V1", "ORIG_0228_V1", "ORIG_1143_V1", "ORIG_0784_V1", "ORIG_0092_V1"]

def find_image_path(doc_id: str, origin_id: str = "") -> str:
    candidates = []
    if DATASET_DIR.exists():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
            for p in DATASET_DIR.rglob(ext):
                name_up = p.name.upper()
                if doc_id.upper() in name_up or (origin_id and str(origin_id).upper() in name_up):
                    candidates.append(str(p))
    return candidates[0] if candidates else "NOT_FOUND_IN_DATASET_DIR"

def extract_numbers(text) -> list[str]:
    if pd.isna(text):
        return []
    return re.findall(r"\d+(?:[.,:/-]\d+)*", str(text))

def main():
    paddle_path = OUTPUTS_DIR / "paddle_predictions_100.csv"
    if not paddle_path.exists():
        print(f"ملف {paddle_path} غير موجود. اتأكدي من تشغيل run_paddleocr_100.py الأول.")
        return

    df = pd.read_csv(paddle_path)
    sub = df[df["doc_id"].isin(SAMPLE_IDS)].copy()

    rows_out = []
    for doc_id in SAMPLE_IDS:
        matches = sub[sub["doc_id"] == doc_id]
        if matches.empty:
            print(f"[{doc_id}] غير موجود في paddle_predictions_100.csv")
            continue
        r = matches.iloc[0]
        origin_id = r.get("origin_id", "")
        img_path = find_image_path(doc_id, origin_id)
        ref_nums = extract_numbers(r.get("reference_text", ""))
        ext_nums = extract_numbers(r.get("extracted_text", ""))
        matched_nums = [n for n in ref_nums if n in ext_nums]

        print("=" * 80)
        print(f"DOC_ID: {doc_id} | Type: {r.get('document_type')} | Expected Label: {r.get('expected_review_label')}")
        print(f"Image Path: {img_path}")
        print(f"CER: {r.get('cer')} | WER: {r.get('wer')} | numeric_match: {r.get('numeric_match')} | warning: {r.get('predicted_warning_status')}")
        print(f"REF Nums: {ref_nums} | EXT Nums: {ext_nums} | Matched: {matched_nums}")
        print(f"REF Text: {r.get('reference_text')}")
        print(f"EXT Text: {repr(str(r.get('extracted_text', ''))[:250])}")

        rows_out.append({
            "doc_id": doc_id,
            "document_type": r.get("document_type"),
            "expected_review_label": r.get("expected_review_label"),
            "image_path": img_path,
            "cer": r.get("cer"),
            "wer": r.get("wer"),
            "numeric_match": r.get("numeric_match"),
            "predicted_warning_status": r.get("predicted_warning_status"),
            "ref_numbers": ", ".join(ref_nums),
            "ext_numbers": ", ".join(ext_nums),
            "matched_numbers": ", ".join(matched_nums),
            "reference_text": r.get("reference_text"),
            "extracted_text": r.get("extracted_text"),
        })

    out_csv = OUTPUTS_DIR / "audit_5_samples_review.csv"
    pd.DataFrame(rows_out).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("=" * 80)
    print(f"تم حفظ ملف المراجعة بنجاح في: {out_csv}")

if __name__ == "__main__":
    main()
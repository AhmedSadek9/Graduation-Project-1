import pandas as pd
from src.utils.benchmark_runner import run_single_engine_benchmark, OUTPUT_DIR
from src.utils.evaluation import normalize_text

if __name__ == "__main__":
    run_single_engine_benchmark(
        display_name="PaddleOCR",
        engine_key="paddle",
        engine_config={
            "lang": "en",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        },
    )

    # تجميع جدول المقارنة بين التلات موديلات
    summary_files = sorted(OUTPUT_DIR.glob("*_summary_100.csv"))
    if summary_files:
        combined = pd.concat([pd.read_csv(f) for f in summary_files], ignore_index=True)
        comp_path = OUTPUT_DIR / "FINAL_OCR_COMPARISON_100.csv"
        combined.to_csv(comp_path, index=False, encoding="utf-8-sig")
        print("\n============================================================")
        print("FINAL 3-ENGINE COMPARISON TABLE:")
        print("============================================================")
        print(combined.to_string(index=False))

    # تجهيز ملف تسليم تقى وتسنيم (readable / partial / empty)
    paddle_preds = OUTPUT_DIR / "paddle_predictions_100.csv"
    if paddle_preds.exists():
        df_p = pd.read_csv(paddle_preds)
        df_p["text_quality_bucket"] = df_p["extracted_text"].apply(
            lambda x: "empty" if len(normalize_text(x)) < 3 else ("partial" if len(normalize_text(x)) < 40 else "readable")
        )
        handoff_path = OUTPUT_DIR / "handoff_samples_for_toqa_and_tasneem.csv"
        df_p.groupby("text_quality_bucket").head(5).to_csv(handoff_path, index=False, encoding="utf-8-sig")
        print(f"\nHandoff file for Toqa & Tasneem saved to: {handoff_path}")
import os
from pathlib import Path
import re
import time
import cv2
import easyocr
import numpy as np
from paddleocr import PaddleOCR
import pandas as pd
import pytesseract

# ==========================================
# 1. المسارات (Paths)
# ==========================================
BASE_DIR = Path(
    r"C:\Users\HP\Downloads\Basmala_OCR_Document_Warning_updated\wanas_november_dataset"
)
IMAGES_DIR = BASE_DIR / "dev_images"
MANIFEST_PATH = BASE_DIR / "manifest_103_updated_english.csv"
OUT_RAW_CSV = BASE_DIR / "benchmark_results_103_updated.csv"
OUT_SUMMARY_CSV = BASE_DIR / "benchmark_summary_103_updated.csv"

df = pd.read_csv(MANIFEST_PATH)
print(f"Loaded manifest: {len(df)} rows")

# فحص سريع إن كل الصور موجودة
missing = [
    f for f in df["filename"] if not (IMAGES_DIR / str(f).strip()).exists()
]
print(f"Missing images in dev_images: {len(missing)}")
if missing:
  print("Missing list:", missing[:10])


# ==========================================
# 2. دوال المعالجة المسبقة (Preprocessing)
# ==========================================
def preprocess_variants(img_bgr):
  variants = {}
  # 1. raw
  variants["raw"] = img_bgr

  # 2. crop_upscale (تقصيص الحواف الفاضية وتكبير 1.5x)
  gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
  _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
  coords = cv2.findNonZero(thresh)
  if coords is not None:
    x, y, w, h = cv2.boundingRect(coords)
    pad = 15
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(img_bgr.shape[1], x + w + pad), min(
        img_bgr.shape[0], y + h + pad
    )
    cropped = img_bgr[y1:y2, x1:x2]
  else:
    cropped = img_bgr
  upscaled = cv2.resize(
      cropped, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC
  )
  variants["crop_upscale"] = upscaled

  # 3. deskew_clahe (تحسين التباين CLAHE)
  lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
  l, a, b = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
  cl = clahe.apply(l)
  enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
  variants["deskew_clahe"] = enhanced

  return variants


# ==========================================
# 3. دوال التقييم (CER, WER, Critical Numbers)
# ==========================================
def normalize_text(s):
  if pd.isna(s):
    return ""
  s = str(s).lower()
  s = re.sub(r"[^a-z0-9\s\./%]", " ", s)
  return re.sub(r"\s+", " ", s).strip()


def levenshtein(seq1, seq2):
  dp = list(range(len(seq2) + 1))
  for i, c1 in enumerate(seq1, 1):
    prev, dp[0] = dp[0], i
    for j, c2 in enumerate(seq2, 1):
      temp = dp[j]
      dp[j] = prev if c1 == c2 else 1 + min(prev, dp[j], dp[j - 1])
      prev = temp
  return dp[-1]


def compute_cer(ref, hyp):
  ref_n, hyp_n = normalize_text(ref), normalize_text(hyp)
  if not ref_n:
    return 0.0 if not hyp_n else 1.0
  return levenshtein(ref_n, hyp_n) / len(ref_n)


def compute_wer(ref, hyp):
  ref_w, hyp_w = normalize_text(ref).split(), normalize_text(hyp).split()
  if not ref_w:
    return 0.0 if not hyp_w else 1.0
  return levenshtein(ref_w, hyp_w) / len(ref_w)


def critical_numbers_recall(crit_str, hyp):
  if pd.isna(crit_str) or not str(crit_str).strip():
    return np.nan
  items = [
      x.strip().lower() for x in str(crit_str).split("|") if x.strip()
  ]
  if not items:
    return np.nan
  hyp_n = normalize_text(hyp)
  hyp_compact = hyp_n.replace(" ", "")
  matched = 0
  for item in items:
    item_n = normalize_text(item)
    if item_n in hyp_n or item_n.replace(" ", "") in hyp_compact:
      matched += 1
  return (matched / len(items)) * 100.0


# ==========================================
# 4. تهيئة المحركات الثلاثة (متوافق مع PaddleOCR 3.x)
# ==========================================
# لو Tesseract مش في الـ PATH عندك، فكي الكومنت عن السطر الجاي:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

easy_reader = easyocr.Reader(["en"], gpu=False)
paddle_reader = PaddleOCR(use_textline_orientation=True, lang="en")


def run_ocr(engine, img_bgr):
  if engine == "tesseract":
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return pytesseract.image_to_string(gray, lang="eng")
  elif engine == "easy":
    res = easy_reader.readtext(img_bgr, detail=0)
    return " ".join(res)
  elif engine == "paddle":
    if hasattr(paddle_reader, "predict"):
      res = paddle_reader.predict(img_bgr)
      texts = []
      for item in res:
        if isinstance(item, dict) and "rec_texts" in item:
          texts.extend(item["rec_texts"])
        elif hasattr(item, "get") and item.get("rec_texts"):
          texts.extend(item["rec_texts"])
      return " ".join(str(t) for t in texts)
    else:
      res = paddle_reader.ocr(img_bgr)
      if not res or not res[0]:
        return ""
      return " ".join([line[1][0] for line in res[0]])
  return ""


# ==========================================
# 5. تشغيل البايبلاين على العينات الجاهزة للتقييم (62 عينة)
# ==========================================
eval_df = df[
    (df["review_label"] == "ok_no_review")
    & (df["has_ground_truth_text"] == True)
].copy()
print(f"Running OCR benchmark on {len(eval_df)} benchmark_ready documents...")

records = []
engines = ["paddle", "easy", "tesseract"]

for idx, row in eval_df.iterrows():
  img_path = IMAGES_DIR / str(row["filename"]).strip()
  img = cv2.imread(str(img_path))
  if img is None:
    print(f"[SKIP] Could not read: {img_path}")
    continue

  variants = preprocess_variants(img)
  for var_name, var_img in variants.items():
    for eng in engines:
      t0 = time.time()
      try:
        pred_text = run_ocr(eng, var_img)
      except Exception as e:
        pred_text = ""
        print(f"[ERR] {row['doc_id']} | {eng} | {var_name}: {e}")
      elapsed = time.time() - t0

      cer = compute_cer(row["reference_text"], pred_text)
      wer = compute_wer(row["reference_text"], pred_text)
      crit_rec = critical_numbers_recall(
          row["critical_numbers_dates"], pred_text
      )

      records.append({
          "doc_id": row["doc_id"],
          "filename": row["filename"],
          "split": row["split"],
          "document_type": row["document_type"],
          "capture_condition": row["capture_condition"],
          "variant": var_name,
          "engine": eng,
          "cer": round(cer, 4),
          "wer": round(wer, 4),
          "critical_recall_pct": (
              round(crit_rec, 2) if not np.isnan(crit_rec) else np.nan
          ),
          "latency_sec": round(elapsed, 3),
          "predicted_text": pred_text,
          "reference_text": row["reference_text"],
      })
  print(f"Done: {row['doc_id']} ({row['document_type']})")

res_df = pd.DataFrame(records)
res_df.to_csv(OUT_RAW_CSV, index=False)

summary = (
    res_df.groupby(["document_type", "engine", "variant"], as_index=False)
    .agg(
        samples=("doc_id", "count"),
        mean_cer=("cer", "mean"),
        mean_wer=("wer", "mean"),
        mean_critical_recall_pct=("critical_recall_pct", "mean"),
        mean_latency_sec=("latency_sec", "mean"),
    )
    .round(4)
)
summary.to_csv(OUT_SUMMARY_CSV, index=False)

print("\n=== SUMMARY ===")
print(summary.to_string(index=False))
print(f"\nSaved:\n- {OUT_RAW_CSV}\n- {OUT_SUMMARY_CSV}")
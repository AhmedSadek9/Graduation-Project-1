from difflib import SequenceMatcher
from pathlib import Path
import re
import time
import cv2
import numpy as np
from paddleocr import PaddleOCR
import pandas as pd

BASE_DIR = Path(
    r"C:\Users\HP\Downloads\Basmala_OCR_Document_Warning_updated\wanas_november_dataset"
)
IMAGES_DIR = BASE_DIR / "dev_images"
MANIFEST_PATH = BASE_DIR / "manifest_103_updated_english.csv"
OUT_DIR = BASE_DIR / "preprocessing_ablation_results"
OUT_DIR.mkdir(exist_ok=True)
DETAILED_CSV = OUT_DIR / "step1_ablation_detailed.csv"

df = pd.read_csv(MANIFEST_PATH)

# تشغيل التجربة على كل الـ 70 عينة الإنجليزي الجاهزة
eval_df = df[df["has_ground_truth_text"] == True].reset_index(drop=True)
print(
    f"Target: Running isolated preprocessing ablation on all {len(eval_df)}"
    " English samples..."
)

# تحميل النتائج السابقة (الـ 16 عينة) عشان منعيدهمش
if DETAILED_CSV.exists():
  existing_df = pd.read_csv(DETAILED_CSV)
  records = existing_df.to_dict("records")
  done_pairs = set(zip(existing_df["doc_id"], existing_df["variant"]))
  print(f"Loaded {len(done_pairs)} already-completed runs (skipping them).")
else:
  records = []
  done_pairs = set()


# ==========================================
# دوال المعالجة المعزولة (كل واحدة لوحدها)
# ==========================================
def apply_deskew(img):
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  gray_inv = cv2.bitwise_not(gray)
  thresh = cv2.threshold(
      gray_inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
  )[1]
  coords = np.column_stack(np.where(thresh > 0))
  if len(coords) < 50:
    return img.copy()
  angle = cv2.minAreaRect(coords)[-1]
  if angle < -45:
    angle = -(90 + angle)
  else:
    angle = -angle
  if abs(angle) < 1.0 or abs(angle) > 35.0:
    return img.copy()
  h, w = img.shape[:2]
  M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
  return cv2.warpAffine(
      img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
  )


def apply_perspective(img):
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  blurred = cv2.GaussianBlur(gray, (5, 5), 0)
  edged = cv2.Canny(blurred, 50, 150)
  contours, _ = cv2.findContours(
      edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
  h, w = img.shape[:2]
  img_area = h * w

  for c in contours:
    if cv2.contourArea(c) < 0.25 * img_area:
      continue
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
      pts = approx.reshape(4, 2).astype("float32")
      s = pts.sum(axis=1)
      diff = np.diff(pts, axis=1)
      rect = np.array(
          [
              pts[np.argmin(s)],
              pts[np.argmin(diff)],
              pts[np.argmax(s)],
              pts[np.argmax(diff)],
          ],
          dtype="float32",
      )
      (tl, tr, br, bl) = rect
      maxW = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
      maxH = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
      if maxW < 100 or maxH < 100:
        return img.copy()
      dst = np.array(
          [[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]],
          dtype="float32",
      )
      M = cv2.getPerspectiveTransform(rect, dst)
      return cv2.warpPerspective(img, M, (maxW, maxH))
  return img.copy()


def apply_clahe(img):
  lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
  l, a, b = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
  l_eq = clahe.apply(l)
  merged = cv2.merge((l_eq, a, b))
  return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


VARIANTS = {
    "raw": lambda im: im,
    "deskew": apply_deskew,
    "perspective": apply_perspective,
    "clahe": apply_clahe,
}


# ==========================================
# دوال حساب المقاييس (CER, WER, Numeric Match)
# ==========================================
def normalize_text(t):
  return re.sub(
      r"\s+", " ", re.sub(r"[^a-z0-9\s\.\-\/]", " ", str(t).lower())
  ).strip()


def compute_cer(ref, hyp):
  ref_n, hyp_n = normalize_text(ref), normalize_text(hyp)
  if not ref_n:
    return 0.0 if not hyp_n else 1.0
  sm = SequenceMatcher(None, ref_n, hyp_n)
  matches = sum(block.size for block in sm.get_matching_blocks())
  edits = max(len(ref_n), len(hyp_n)) - matches
  return round(edits / len(ref_n), 4)


def compute_wer(ref, hyp):
  ref_w, hyp_w = normalize_text(ref).split(), normalize_text(hyp).split()
  if not ref_w:
    return 0.0 if not hyp_w else 1.0
  sm = SequenceMatcher(None, ref_w, hyp_w)
  matches = sum(block.size for block in sm.get_matching_blocks())
  edits = max(len(ref_w), len(hyp_w)) - matches
  return round(edits / len(ref_w), 4)


def compute_num_match(crit_str, hyp):
  if pd.isna(crit_str) or not str(crit_str).strip():
    return np.nan
  expected = [x.strip() for x in str(crit_str).split("|") if x.strip()]
  if not expected:
    return np.nan
  hyp_nums = set(re.findall(r"\d+(?:\.\d+)?", str(hyp)))
  hits = sum(1 for e in expected if e in hyp_nums)
  return round(hits / len(expected), 4)


# ==========================================
# تشغيل التقييم على باقي العينات مع حفظ مستمر
# ==========================================
ocr = PaddleOCR(use_textline_orientation=True, lang="en")
total_docs = len(eval_df)

for idx, row in eval_df.iterrows():
  doc_id = row["doc_id"]
  if all((doc_id, v) in done_pairs for v in VARIANTS):
    continue

  img_path = IMAGES_DIR / str(row["filename"])
  orig_img = cv2.imread(str(img_path))
  if orig_img is None:
    print(f"[{idx+1}/{total_docs}] Missing image: {img_path}")
    continue

  print(f"[{idx+1}/{total_docs}] Processing {doc_id} ({row['document_type']})...")
  for var_name, fn in VARIANTS.items():
    if (doc_id, var_name) in done_pairs:
      continue

    t0 = time.perf_counter()
    proc_img = fn(orig_img)
    res = ocr.predict(proc_img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    texts, scores = [], []
    for item in res:
      if isinstance(item, dict):
        texts.extend(item.get("rec_texts", []))
        scores.extend(item.get("rec_scores", []))
      elif hasattr(item, "get"):
        texts.extend(item.get("rec_texts") or [])
        scores.extend(item.get("rec_scores") or [])

    hyp_text = " ".join(str(t).strip() for t in texts if str(t).strip())
    avg_conf = (sum(scores) / len(scores)) if scores else 0.0

    records.append({
        "doc_id": doc_id,
        "document_type": row["document_type"],
        "split": row["split"],
        "variant": var_name,
        "cer": compute_cer(row["reference_text"], hyp_text),
        "wer": compute_wer(row["reference_text"], hyp_text),
        "numeric_match": compute_num_match(
            row.get("critical_numbers_dates", ""), hyp_text
        ),
        "avg_conf": round(avg_conf, 4),
        "latency_ms": round(elapsed_ms, 2),
        "predicted_text": hyp_text,
    })
    done_pairs.add((doc_id, var_name))

  # حفظ بعد كل مستند عشان مفيش شغل يضيع أبداً
  pd.DataFrame(records).to_csv(DETAILED_CSV, index=False)

res_df = pd.DataFrame(records)
# فلترة النتايج النهائية للـ 70 عينة الحالية فقط
res_df = res_df[res_df["doc_id"].isin(eval_df["doc_id"])].copy()
res_df.to_csv(DETAILED_CSV, index=False)

# ==========================================
# تقارير الملخص + فحص النقط العشرية والتواريخ والخط الصغير
# ==========================================
summary = (
    res_df.groupby(["document_type", "variant"], as_index=False)
    .agg(
        samples=("doc_id", "count"),
        mean_cer=("cer", "mean"),
        mean_wer=("wer", "mean"),
        mean_num_match=("numeric_match", "mean"),
        mean_conf=("avg_conf", "mean"),
        mean_latency_ms=("latency_ms", "mean"),
    )
    .round(4)
)

overall = (
    res_df.groupby("variant", as_index=False)
    .agg(
        samples=("doc_id", "count"),
        mean_cer=("cer", "mean"),
        mean_wer=("wer", "mean"),
        mean_num_match=("numeric_match", "mean"),
        mean_conf=("avg_conf", "mean"),
        mean_latency_ms=("latency_ms", "mean"),
    )
    .round(4)
)

summary.to_csv(OUT_DIR / "step1_ablation_by_doctype.csv", index=False)
overall.to_csv(OUT_DIR / "step1_ablation_overall.csv", index=False)

# تقرير فحص النقط العشرية والتواريخ والخط الصغير بعد كل تحويل منفصل
raw_ref = res_df[res_df["variant"] == "raw"].set_index("doc_id")
inspection_rows = []
for v in ["deskew", "perspective", "clahe"]:
  sub = res_df[res_df["variant"] == v].set_index("doc_id")
  for doc_id, r in sub.iterrows():
    if doc_id not in raw_ref.index:
      continue
    var_text = str(r.get("predicted_text", ""))
    raw_text = str(raw_ref.loc[doc_id, "predicted_text"])
    raw_decimals = set(re.findall(r"\d+\.\d+", raw_text))
    var_decimals = set(re.findall(r"\d+\.\d+", var_text))
    lost_decimals = raw_decimals - var_decimals
    raw_dates = set(re.findall(r"\b(?:\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4})\b", raw_text))
    var_dates = set(re.findall(r"\b(?:\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4})\b", var_text))
    lost_dates = raw_dates - var_dates
    inspection_rows.append({
        "doc_id": doc_id,
        "document_type": r["document_type"],
        "variant": v,
        "cer_change_vs_raw": round(r["cer"] - raw_ref.loc[doc_id, "cer"], 4),
        "num_match_change_vs_raw": (
            round(r["numeric_match"] - raw_ref.loc[doc_id, "numeric_match"], 4)
            if pd.notna(r["numeric_match"])
            else np.nan
        ),
        "raw_decimals": "|".join(sorted(raw_decimals)),
        "variant_decimals": "|".join(sorted(var_decimals)),
        "lost_decimals": "|".join(sorted(lost_decimals)),
        "raw_dates": "|".join(sorted(raw_dates)),
        "variant_dates": "|".join(sorted(var_dates)),
        "lost_dates": "|".join(sorted(lost_dates)),
        "raw_ocr_text": raw_text,
        "variant_ocr_text": var_text,
    })

insp_path = OUT_DIR / "step1_decimal_dates_fineprint_inspection.csv"
pd.DataFrame(inspection_rows).to_csv(insp_path, index=False)

print("\n=== OVERALL ABLATION SUMMARY (ALL 70 SAMPLES) ===")
print(overall.to_string(index=False))
print("\n=== BY DOCUMENT TYPE (ALL 70 SAMPLES) ===")
print(summary.to_string(index=False))
print(f"\nSaved decimal/dates/fine-print inspection report to: {insp_path}")
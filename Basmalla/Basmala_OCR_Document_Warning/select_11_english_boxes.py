from difflib import SequenceMatcher
from pathlib import Path
import random
import re
import cv2
from huggingface_hub import hf_hub_download, list_repo_files
import numpy as np
from paddleocr import PaddleOCR
import pandas as pd

BASE_DIR = Path(
    r"C:\Users\HP\Downloads\Basmala_OCR_Document_Warning_updated\wanas_november_dataset"
)
IMAGES_DIR = BASE_DIR / "dev_images"
MANIFEST_PATH = BASE_DIR / "manifest_103_updated_english.csv"
TEMP_DIR = BASE_DIR / "hf_candidate_meds"
TEMP_DIR.mkdir(exist_ok=True)

REPO_ID = "gokuljegadeesan/Medicine_boxes_annotated"
df = pd.read_csv(MANIFEST_PATH)

missing_mask = (df["document_type"] == "medicine_package") & (
    df["has_ground_truth_text"] == False
)
missing_indices = df[missing_mask].index.tolist()
print(
    f"Target slots to fill with UNIQUE, PURE English medicine boxes:"
    f" {len(missing_indices)}"
)


# ==========================================
# 1. بناء بصمات الصور والنصوص الموجودة لمنع أي تكرار
# ==========================================
def compute_dhash(img_path, hash_size=8):
  img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
  if img is None:
    return None
  resized = cv2.resize(img, (hash_size + 1, hash_size))
  diff = resized[:, 1:] > resized[:, :-1]
  return sum([2**i for (i, v) in enumerate(diff.flatten()) if v])


def hamming_dist(h1, h2):
  return bin(h1 ^ h2).count("1")


existing_hashes = []
existing_filenames = set(df["filename"].astype(str).str.strip())
for img_p in IMAGES_DIR.glob("*.*"):
  h = compute_dhash(img_p)
  if h is not None:
    existing_hashes.append(h)

existing_texts = [
    str(t).lower().strip()
    for t in df["reference_text"].dropna().tolist()
    if str(t).strip()
]
existing_med_tokens = set()
for t in existing_texts:
  # استخراج الكلمات المميزة لأسماء الأدوية (أكتر من 4 حروف)
  for w in re.findall(r"[a-z]{5,}", t):
    if w not in {
        "tablets",
        "tablet",
        "capsules",
        "capsule",
        "coated",
        "film",
        "oral",
        "suspension",
        "cream",
        "drops",
    }:
      existing_med_tokens.add(w)

print(
    f"Loaded {len(existing_hashes)} existing image hashes and"
    f" {len(existing_med_tokens)} existing medicine tokens for deduplication."
)

# ==========================================
# 2. جلب وخلط قائمة الصور من Hugging Face
# ==========================================
all_files = list_repo_files(REPO_ID, repo_type="dataset")
img_files = [
    f
    for f in all_files
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
    and ("train/images/" in f or "valid/images/" in f or "test/images/" in f)
    and Path(f).name not in existing_filenames
]
random.seed(42)
random.shuffle(img_files)
print(f"Found {len(img_files)} unseen candidate images in HF repo.")

ocr_en = PaddleOCR(use_textline_orientation=True, lang="en")
ocr_ar = PaddleOCR(use_textline_orientation=True, lang="ar")


def extract_texts_and_scores(ocr_engine, img_path):
  res = ocr_engine.predict(str(img_path))
  texts, scores = [], []
  for item in res:
    if isinstance(item, dict):
      texts.extend(item.get("rec_texts", []))
      scores.extend(item.get("rec_scores", []))
    elif hasattr(item, "get"):
      texts.extend(item.get("rec_texts") or [])
      scores.extend(item.get("rec_scores") or [])
  return [str(t).strip() for t in texts if str(t).strip()], scores


selected_candidates = []
selected_hashes = []
selected_texts = []
skipped_arabic = 0
skipped_duplicate = 0

for remote_path in img_files:
  if len(selected_candidates) >= len(missing_indices):
    break

  local_path = hf_hub_download(
      repo_id=REPO_ID,
      filename=remote_path,
      repo_type="dataset",
      local_dir=TEMP_DIR,
  )

  # حماية 1: فحص البصمة البصرية (dHash) ضد الصور الموجودة والصور المختارة جديداً
  cand_hash = compute_dhash(local_path)
  if cand_hash is not None:
    if any(hamming_dist(cand_hash, eh) <= 8 for eh in existing_hashes) or any(
        hamming_dist(cand_hash, sh) <= 8 for sh in selected_hashes
    ):
      skipped_duplicate += 1
      print(f"[SKIPPED - VISUAL DUPLICATE] {remote_path}")
      continue

  # حماية 2: فحص واستبعاد أي صورة فيها عربي
  ar_texts, ar_scores = extract_texts_and_scores(ocr_ar, local_path)
  if any(
      re.search(r"[\u0600-\u06FF]{2,}", t) and s > 0.70
      for t, s in zip(ar_texts, ar_scores)
  ):
    skipped_arabic += 1
    continue

  # حماية 3: قراءة الإنجليزي + منع تكرار اسم الدواء أو تشابه النص
  en_texts, en_scores = extract_texts_and_scores(ocr_en, local_path)
  full_en = " ".join(en_texts)
  full_en_low = full_en.lower()
  avg_conf = (sum(en_scores) / len(en_scores)) if en_scores else 0.0

  alpha_words = re.findall(r"[A-Za-z]{4,}", full_en)
  has_num = bool(re.search(r"\d", full_en))
  if not (
      len(alpha_words) >= 2
      and has_num
      and len(full_en) >= 15
      and avg_conf >= 0.85
  ):
    continue

  # التأكد إن اسم الدواء مش متكرر في المانيفست ولا في اللي اخترناهم
  cand_tokens = {
      w
      for w in re.findall(r"[a-z]{5,}", full_en_low)
      if w
      not in {
          "tablets",
          "tablet",
          "capsules",
          "capsule",
          "coated",
          "film",
          "oral",
          "suspension",
          "cream",
          "drops",
      }
  }
  is_text_dup = (
      bool(cand_tokens & existing_med_tokens)
      or any(
          SequenceMatcher(None, full_en_low, et).ratio() > 0.55
          for et in existing_texts
      )
      or any(
          SequenceMatcher(None, full_en_low, st).ratio() > 0.55
          for st in selected_texts
      )
  )
  if is_text_dup:
    skipped_duplicate += 1
    print(f"[SKIPPED - MEDICINE DUPLICATE] {remote_path} -> {full_en}")
    continue

  selected_candidates.append({
      "remote_path": remote_path,
      "local_path": Path(local_path),
      "ocr_text": full_en,
      "confidence": round(avg_conf, 3),
  })
  if cand_hash is not None:
    selected_hashes.append(cand_hash)
  selected_texts.append(full_en_low)
  existing_med_tokens.update(cand_tokens)
  print(
      f"[{len(selected_candidates)}/11 UNIQUE ENGLISH] (conf={avg_conf:.2f}):"
      f" {full_en}"
  )

candidates_df = pd.DataFrame([
    {
        "slot_index": idx,
        "old_doc_id": df.loc[idx, "doc_id"],
        "split": df.loc[idx, "split"],
        "new_hf_file": cand["remote_path"],
        "local_temp_path": str(cand["local_path"]),
        "confidence": cand["confidence"],
        "detected_english_text": cand["ocr_text"],
    }
    for idx, cand in zip(missing_indices, selected_candidates)
])
out_preview = BASE_DIR / "candidates_11_english_meds_preview.csv"
candidates_df.to_csv(out_preview, index=False)
print(
    f"\nDone! Skipped {skipped_arabic} Arabic & {skipped_duplicate} Duplicate"
    f" boxes.\nSaved 11 UNIQUE pure English boxes to: {out_preview}"
)
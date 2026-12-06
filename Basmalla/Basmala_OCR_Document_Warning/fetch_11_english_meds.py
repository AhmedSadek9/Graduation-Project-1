from difflib import SequenceMatcher
from pathlib import Path
import random
import re
import cv2
from huggingface_hub import hf_hub_download, list_repo_files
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
print(f"Need {len(missing_indices)} images.")


def compute_dhash(img_path, hash_size=8):
  img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
  if img is None:
    return None
  resized = cv2.resize(img, (hash_size + 1, hash_size))
  diff = resized[:, 1:] > resized[:, :-1]
  return sum([2**i for (i, v) in enumerate(diff.flatten()) if v])


def hamming_dist(h1, h2):
  return bin(h1 ^ h2).count("1")


existing_hashes = [
    h
    for p in IMAGES_DIR.glob("*.*")
    if (h := compute_dhash(p)) is not None
]
existing_texts = [
    str(t).lower().strip()
    for t in df["reference_text"].dropna().tolist()
    if str(t).strip()
]

all_files = list_repo_files(REPO_ID, repo_type="dataset")
# ناخد الصور الأصلية بدون _aug1 عشان الجودة تبقى عالية
img_files = [
    f
    for f in all_files
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
    and "_aug" not in f
    and ("train/images/" in f or "valid/images/" in f or "test/images/" in f)
]
random.seed(123)
random.shuffle(img_files)
print(f"Scanning {len(img_files)} clean non-aug images in {REPO_ID}...")

ocr_en = PaddleOCR(use_textline_orientation=False, lang="en")
selected = []
selected_hashes = []

for remote_path in img_files:
  if len(selected) >= len(missing_indices):
    break
  lp = hf_hub_download(
      repo_id=REPO_ID,
      filename=remote_path,
      repo_type="dataset",
      local_dir=TEMP_DIR,
  )

  h_val = compute_dhash(lp)
  if h_val is not None and (
      any(hamming_dist(h_val, eh) <= 6 for eh in existing_hashes)
      or any(hamming_dist(h_val, sh) <= 6 for sh in selected_hashes)
  ):
    continue

  img = cv2.imread(str(lp))
  if img is None:
    continue
  res = ocr_en.predict(img)
  texts, scores = [], []
  for item in res:
    if isinstance(item, dict):
      texts.extend(item.get("rec_texts", []))
      scores.extend(item.get("rec_scores", []))
    elif hasattr(item, "get"):
      texts.extend(item.get("rec_texts") or [])
      scores.extend(item.get("rec_scores") or [])

  full_en = " ".join(str(t).strip() for t in texts if str(t).strip())
  avg_conf = (sum(scores) / len(scores)) if scores else 0.0
  words = re.findall(r"[A-Za-z]{4,}", full_en)

  # شرط مرن وواقعي: كلمتين إنجليزي على الأقل وثقة > 0.78 ومش متكررة نصياً
  if len(words) >= 2 and avg_conf >= 0.78 and len(full_en) >= 10:
    if any(
        SequenceMatcher(None, full_en.lower(), et).ratio() > 0.65
        for et in existing_texts
    ):
      continue
    idx = missing_indices[len(selected)]
    selected.append({
        "slot_index": idx,
        "old_doc_id": df.loc[idx, "doc_id"],
        "split": df.loc[idx, "split"],
        "new_hf_file": remote_path,
        "local_temp_path": str(lp),
        "confidence": round(avg_conf, 3),
        "detected_english_text": full_en,
    })
    if h_val is not None:
      selected_hashes.append(h_val)
    existing_texts.append(full_en.lower())
    print(f"[{len(selected)}/11] ({avg_conf:.2f}) -> {full_en}")

out = BASE_DIR / "candidates_11_english_meds_preview.csv"
pd.DataFrame(selected).to_csv(out, index=False)
print(f"\nDONE! Saved {len(selected)}/11 to {out}")
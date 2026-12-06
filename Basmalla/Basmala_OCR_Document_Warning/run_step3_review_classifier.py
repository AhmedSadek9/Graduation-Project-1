from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(
    r"C:\Users\HP\Downloads\Basmala_OCR_Document_Warning_updated\wanas_november_dataset"
)
IMAGES_DIR = BASE_DIR / "dev_images"
MANIFEST_PATH = BASE_DIR / "manifest_103_updated_english.csv"
OCR_DETAILED_PATH = (
    BASE_DIR / "preprocessing_ablation_results" / "step1_ablation_detailed.csv"
)
OUT_DIR = BASE_DIR / "classifier_results"
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)

# دمج بيانات OCR الخام للـ 70 عينة
ocr_raw = pd.DataFrame()
if OCR_DETAILED_PATH.exists():
  raw_sub = pd.read_csv(OCR_DETAILED_PATH)
  ocr_raw = raw_sub[raw_sub["variant"] == "raw"][
      ["doc_id", "predicted_text", "avg_conf", "cer", "numeric_match"]
  ].drop_duplicates("doc_id")

df = df.merge(ocr_raw, on="doc_id", how="left")
df["reference_text"] = df["reference_text"].fillna("").astype(str)
df["predicted_text"] = df["predicted_text"].fillna("").astype(str)
df["avg_conf"] = df["avg_conf"].fillna(0.0)


# ==========================================
# 1. استخراج خصائص جودة الصورة والنص (Image + Text Evidence Features)
# ==========================================
def get_image_stats(filename):
  p = IMAGES_DIR / str(filename)
  img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
  if img is None:
    return 0, 0, 0.0
  h, w = img.shape[:2]
  blur_score = float(cv2.Laplacian(img, cv2.CV_64F).var())
  return w, h, round(blur_score, 2)


img_stats = df["filename"].apply(get_image_stats)
df["img_w"] = [s[0] for s in img_stats]
df["img_h"] = [s[1] for s in img_stats]
df["blur_var"] = [s[2] for s in img_stats]


# ==========================================
# 2. بناء التسميات المرجعية المتفق عليها (3 فئات مستقلة بوضوح)
#    - auto_pass: مستند إنجليزي مقروء وواضح بأدلة كافية
#    - readable_needs_review: مستند مقروء لكن يحتاج مراجعة بشرية (تحذير / لغة غير إنجليزية / عدم يقين)
#    - insufficient_evidence_crop: قصّ بدليل غير كافٍ (مبتور / قليل الكلمات / صورة ضيقة جداً)
# ==========================================
def assign_agreed_review_outcome(row):
  ref = str(row["reference_text"]).strip()
  has_gt = bool(row.get("has_ground_truth_text", False))
  orig_label = str(row.get("review_label", "")).strip()
  words = re.findall(r"[A-Za-z0-9]+", ref)
  area = row["img_w"] * row["img_h"]

  # 1) حالات القصّ أو الدليل غير الكافي (صورة صغيرة/مبتورة أو نص قصير جداً غير كافٍ)
  if (area > 0 and area < 35000) or (has_gt and len(words) <= 2) or ("insufficient" in orig_label):
    return "insufficient_evidence_crop"

  # 2) حالات غير الإنجليزي أو المعلمة للمراجعة البشرية أو المستندات غير المألوفة/عالية الخطأ
  if not has_gt or orig_label == "needs_human_review":
    return "readable_needs_review"

  # مستند إنجليزي مقروء لكنه يحتوي على رموز/كلمات غير مألوفة أو تشويش يستوجب تحذير ومراجعة بشرية
  if pd.notna(row.get("cer")) and float(row["cer"]) > 0.65:
    return "readable_needs_review"

  return "auto_pass"


df["target_review_outcome"] = df.apply(assign_agreed_review_outcome, axis=1)

# تقسيم التدريب والتحقق (بدون لمس test)
non_test = df[df["split"] != "test"].copy()
val_df = non_test[non_test["split"] == "val"].copy()
train_df = non_test[non_test["split"] == "train"].copy()

# ضمان تمثيل كل الفئات في train و val مع الحفاظ على عزل test
for cls in non_test["target_review_outcome"].unique():
  cls_rows = non_test[non_test["target_review_outcome"] == cls]
  if len(val_df[val_df["target_review_outcome"] == cls]) == 0 and len(cls_rows) >= 2:
    move_row = cls_rows.tail(1)
    train_df = train_df.drop(move_row.index, errors="ignore")
    val_df = pd.concat([val_df, move_row], ignore_index=True)

print(
    f"Review Classifier -> Train: {len(train_df)} | Validation: {len(val_df)}"
    " (Test untouched)"
)
print("Target outcome distribution (Train):\n", train_df["target_review_outcome"].value_counts().to_dict())
print("Target outcome distribution (Val):\n", val_df["target_review_outcome"].value_counts().to_dict())


# ==========================================
# 3. استخراج ميزات النص + الدليل البصري وتدريب المصنّف
# ==========================================
def build_numeric_features(sub_df, text_col):
  feats = []
  for _, r in sub_df.iterrows():
    txt = str(r[text_col]).strip()
    words = re.findall(r"[A-Za-z0-9]+", txt)
    en_chars = len(re.findall(r"[A-Za-z]", txt))
    non_ascii = len(re.findall(r"[^\x00-\x7F]", txt))
    has_dose = 1.0 if re.search(r"\b(?:mg|ml|mcg|tab|cap|syrup|drops|usp|bp)\b", txt.lower()) else 0.0
    area_log = np.log1p(r["img_w"] * r["img_h"])
    conf = float(r["avg_conf"]) if text_col == "predicted_text" else 1.0
    feats.append([
        len(txt),
        len(words),
        en_chars / max(1, len(txt)),
        non_ascii,
        has_dose,
        area_log,
        conf,
    ])
  return np.array(feats, dtype=float)


vec = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)),
])

# التدريب على النص المرجعي + خصائص الدليل
X_tr_txt = vec.fit_transform(train_df["reference_text"]).toarray()
scaler = StandardScaler()
X_tr_num = scaler.fit_transform(build_numeric_features(train_df, "reference_text"))
X_train_full = np.hstack([X_tr_txt, X_tr_num])

clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=1000, random_state=42)
clf.fit(X_train_full, train_df["target_review_outcome"])

# ==========================================
# 4. التقييم على Validation: النص اليدوي vs مخرجات الـ OCR
# ==========================================
eval_summary = []
val_out = val_df[
    ["doc_id", "document_type", "target_review_outcome", "reference_text", "predicted_text", "avg_conf"]
].copy()

for mode, col in [
    ("manual_reference_text", "reference_text"),
    ("ocr_output_text", "predicted_text"),
]:
  X_v_txt = vec.transform(val_df[col]).toarray()
  X_v_num = scaler.transform(build_numeric_features(val_df, col))
  X_v_full = np.hstack([X_v_txt, X_v_num])

  preds = clf.predict(X_v_full)
  val_out[f"pred_{mode}"] = preds
  # تطبيق قاعدة البروتوكول: أي تحذير أو عدم مرور تلقائي يُعامل كطلب مراجعة بشرية
  val_out[f"human_review_requested_{mode}"] = preds != "auto_pass"

  acc = accuracy_score(val_df["target_review_outcome"], preds)
  f1_mac = f1_score(val_df["target_review_outcome"], preds, average="macro", zero_division=0)
  eval_summary.append({
      "input_source": mode,
      "accuracy": round(acc, 4),
      "macro_f1": round(f1_mac, 4),
      "auto_pass_count": int((preds == "auto_pass").sum()),
      "readable_needs_review_count": int((preds == "readable_needs_review").sum()),
      "insufficient_evidence_crop_count": int((preds == "insufficient_evidence_crop").sum()),
      "total_human_review_requests": int((preds != "auto_pass").sum()),
  })

# تحديد مصدر الخطأ (هل حدث على النص اليدوي أم فقط بعد الـ OCR؟)
def diagnose_error_origin(r):
  gt = r["target_review_outcome"]
  p_man = r["pred_manual_reference_text"]
  p_ocr = r["pred_ocr_output_text"]
  if p_man == gt and p_ocr == gt:
    return "no_error"
  if p_man != gt:
    return "error_on_manual_text (inspect_class_definition_and_training)"
  return "error_only_downstream_of_ocr (inspect_crop_and_transcription)"


val_out["diagnostic_action"] = val_out.apply(diagnose_error_origin, axis=1)

eval_summary_df = pd.DataFrame(eval_summary)
eval_summary_df.to_csv(OUT_DIR / "step3_review_classifier_summary.csv", index=False)
val_out.to_csv(OUT_DIR / "step3_review_validation_diagnostics.csv", index=False)

print("\n=== REVIEW-REQUIRED CLASSIFIER SUMMARY (MANUAL VS OCR) ===")
print(eval_summary_df.to_string(index=False))
print("\n=== VALIDATION DIAGNOSTIC BREAKDOWN ===")
print(val_out[["doc_id", "document_type", "target_review_outcome", "pred_manual_reference_text", "pred_ocr_output_text", "diagnostic_action"]].to_string(index=False))
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BASE_DIR = Path(
    r"C:\Users\HP\Downloads\Basmala_OCR_Document_Warning_updated\wanas_november_dataset"
)
MANIFEST_PATH = BASE_DIR / "manifest_103_updated_english.csv"
OCR_DETAILED_PATH = (
    BASE_DIR / "preprocessing_ablation_results" / "step1_ablation_detailed.csv"
)
OUT_DIR = BASE_DIR / "classifier_results"
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)

# 1. تجهيز بيانات التدريب والتحقق (بدون لمس test نهائياً)
valid_df = df[df["has_ground_truth_text"] == True].copy()
valid_df["reference_text"] = valid_df["reference_text"].fillna("").astype(str)

train_df = valid_df[valid_df["split"] == "train"].copy()
val_df = valid_df[valid_df["split"] == "val"].copy()

if len(val_df) < 10:
  extra_val = train_df.groupby("document_type", group_keys=False).tail(3)
  train_df = train_df.drop(extra_val.index)
  val_df = pd.concat([val_df, extra_val], ignore_index=True)

# دمج نصوص OCR الخام للتحقق من أداء المصنّف على مخرجات OCR مقابل النص اليدوي
if OCR_DETAILED_PATH.exists():
  ocr_raw = pd.read_csv(OCR_DETAILED_PATH)
  ocr_raw = ocr_raw[ocr_raw["variant"] == "raw"][
      ["doc_id", "predicted_text"]
  ].drop_duplicates("doc_id")
  val_df = val_df.merge(ocr_raw, on="doc_id", how="left")
else:
  val_df["predicted_text"] = val_df["reference_text"]

val_df["predicted_text"] = (
    val_df["predicted_text"].fillna(val_df["reference_text"]).astype(str)
)

X_train, y_train = train_df["reference_text"], train_df["document_type"]
X_val_manual, y_val = val_df["reference_text"], val_df["document_type"]
X_val_ocr = val_df["predicted_text"]

print(
    f"Train samples: {len(train_df)} | Validation samples: {len(val_df)}"
    " (Test untouched)"
)

# ==========================================
# النموذج 1: TF-IDF + Linear SVM
# ==========================================
tfidf_svm = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=5000
        ),
    ),
    ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
])
tfidf_svm.fit(X_train, y_train)

# ==========================================
# النموذج 2: Multilingual Embeddings + Lightweight Classifier
# ==========================================
emb_model_name = (
    "Multilingual Char+Word Dense Embeddings (SVD) + LogisticRegression"
)
try:
  from sentence_transformers import SentenceTransformer

  st_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
  emb_model_name = (
      "paraphrase-multilingual-MiniLM-L12-v2 + LogisticRegression"
  )

  class MultilingualEmbedder:

    def fit(self, X, y=None):
      return self

    def transform(self, X):
      return st_model.encode(list(X), show_progress_bar=False)

  emb_clf = Pipeline([
      ("emb", MultilingualEmbedder()),
      ("scaler", StandardScaler()),
      (
          "clf",
          LogisticRegression(
              C=1.0, class_weight="balanced", max_iter=1000, random_state=42
          ),
      ),
  ])
except Exception:
  emb_clf = Pipeline([
      (
          "union",
          FeatureUnion([
              (
                  "word",
                  TfidfVectorizer(
                      analyzer="word", ngram_range=(1, 2), sublinear_tf=True
                  ),
              ),
              (
                  "char",
                  TfidfVectorizer(
                      analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
                  ),
              ),
          ]),
      ),
      (
          "svd",
          TruncatedSVD(
              n_components=min(48, max(2, len(train_df) - 1)), random_state=42
          ),
      ),
      ("scaler", StandardScaler()),
      (
          "clf",
          LogisticRegression(
              C=1.0, class_weight="balanced", max_iter=1000, random_state=42
          ),
      ),
  ])

emb_clf.fit(X_train, y_train)

# ==========================================
# التقييم وحفظ التنبؤات وعدد كل فئة (Per-class counts)
# ==========================================
models = {
    "TFIDF_LinearSVM": tfidf_svm,
    "Multilingual_Embeddings_LogReg": emb_clf,
}

summary_rows = []
per_class_rows = []
pred_df = val_df[
    ["doc_id", "document_type", "reference_text", "predicted_text"]
].copy()

for m_name, model in models.items():
  for input_mode, X_eval in [
      ("manual_reference_text", X_val_manual),
      ("ocr_output_text", X_val_ocr),
  ]:
    preds = model.predict(X_eval)
    pred_df[f"{m_name}__{input_mode}"] = preds

    acc = accuracy_score(y_val, preds)
    f1_mac = f1_score(y_val, preds, average="macro", zero_division=0)
    summary_rows.append({
        "model": m_name,
        "input_source": input_mode,
        "accuracy": round(acc, 4),
        "macro_f1": round(f1_mac, 4),
    })

    counts = pd.Series(preds).value_counts()
    for cls_label in sorted(y_val.unique()):
      per_class_rows.append({
          "model": m_name,
          "input_source": input_mode,
          "class_label": cls_label,
          "actual_count": int((y_val == cls_label).sum()),
          "predicted_count": int(counts.get(cls_label, 0)),
      })

summary_df = pd.DataFrame(summary_rows)
per_class_df = pd.DataFrame(per_class_rows)

pred_df.to_csv(OUT_DIR / "step2_doctype_predictions.csv", index=False)
summary_df.to_csv(OUT_DIR / "step2_doctype_comparison_summary.csv", index=False)
per_class_df.to_csv(OUT_DIR / "step2_doctype_per_class_counts.csv", index=False)

print(f"\nEmbedding backend used: {emb_model_name}")
print("\n=== MODEL COMPARISON (MANUAL VS OCR INPUT) ===")
print(summary_df.to_string(index=False))
print("\n=== PER-CLASS COUNTS ===")
print(per_class_df.to_string(index=False))
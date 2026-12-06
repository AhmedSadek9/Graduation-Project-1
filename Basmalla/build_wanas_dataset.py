import os
import re
import cv2
import shutil
import random
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_COL = os.path.join(BASE_DIR, "data_collection")

# مسارات المدخلات
PRESC_DIR = os.path.join(DATA_COL, "prescriptions_600", "prescription_dataset_600")
PRESC_IMG_DIR = os.path.join(PRESC_DIR, "selected_prescriptions")
PRESC_CSV = os.path.join(PRESC_DIR, "filtered_prescriptions.csv")
MED_BOX_DIR = os.path.join(DATA_COL, "medicine_boxes_annotated")
UNFAMILIAR_DIR = os.path.join(DATA_COL, "unfamiliar")  # نفس اسم الفولدر اللي فكيتي ضغطه

# مسارات المخرجات المنظمة
OUT_DIR = os.path.join(BASE_DIR, "wanas_november_dataset")
DEV_IMAGES_DIR = os.path.join(OUT_DIR, "dev_images")
RESERVED_DIR = os.path.join(OUT_DIR, "reserved_for_ahmed")

for d in [DEV_IMAGES_DIR, RESERVED_DIR]:
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)

records = []
origin_counter = 1

def extract_critical_numbers(text):
    if not text:
        return ""
    matches = re.findall(
        r'\b\d+(?:\.\d+)?\s*(?:mg|ml|gm|g|mcg|days?|months?|weeks?|drops?|tablets?|capsules?|%|/\d+)\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
        str(text), flags=re.IGNORECASE
    )
    return " | ".join(dict.fromkeys([m.strip() for m in matches]))

# 1. الروشتات (كلها بعد إزالة التكرار)
if os.path.exists(PRESC_CSV):
    df_p = pd.read_csv(PRESC_CSV).drop_duplicates(subset=["original_filename"])
    for _, row in df_p.iterrows():
        fname = str(row["original_filename"]).strip()
        src = os.path.join(PRESC_IMG_DIR, fname)
        if os.path.exists(src):
            oid = f"ORIG_{origin_counter:04d}"
            origin_counter += 1
            ref_txt = str(row["reference_text"]).strip()
            records.append({
                "origin_id": oid,
                "src_path": src,
                "document_type": "prescription",
                "review_label": "ok_no_review",
                "capture_condition": "handwritten_clean",
                "reference_text": ref_txt,
                "critical_numbers_dates": extract_critical_numbers(ref_txt),
                "has_ground_truth_text": True
            })

# 2. علب الأدوية (كلها)
for split_sub in ["train", "valid", "test"]:
    img_sub = os.path.join(MED_BOX_DIR, split_sub, "images")
    if os.path.exists(img_sub):
        for f in sorted(os.listdir(img_sub)):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                oid = f"ORIG_{origin_counter:04d}"
                origin_counter += 1
                records.append({
                    "origin_id": oid,
                    "src_path": os.path.join(img_sub, f),
                    "document_type": "medicine_package",
                    "review_label": "ok_no_review",
                    "capture_condition": "package_photo",
                    "reference_text": "",
                    "critical_numbers_dates": "",
                    "has_ground_truth_text": False
                })

# 3. الصور غير المألوفة (unfamiliar) - الـ 67 صورة
if os.path.exists(UNFAMILIAR_DIR):
    for root, _, files in os.walk(UNFAMILIAR_DIR):
        for f in sorted(files):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                oid = f"ORIG_{origin_counter:04d}"
                origin_counter += 1
                records.append({
                    "origin_id": oid,
                    "src_path": os.path.join(root, f),
                    "document_type": "unfamiliar",
                    "review_label": "needs_human_review",
                    "capture_condition": "non_medical_doc",
                    "reference_text": "",
                    "critical_numbers_dates": "",
                    "has_ground_truth_text": False
                })

# 4. توليد 50 صورة غير صالحة للقراءة (unreadable) متوازنة مع باقي الكلاسات
random.seed(42)
sample_for_corrupt = random.sample(records, min(50, len(records)))
temp_corrupt_dir = os.path.join(OUT_DIR, "_temp_corrupt")
os.makedirs(temp_corrupt_dir, exist_ok=True)

for idx, item in enumerate(sample_for_corrupt):
    img = cv2.imread(item["src_path"])
    if img is None:
        continue
    oid = f"ORIG_{origin_counter:04d}"
    origin_counter += 1
    
    if idx % 2 == 0:
        degraded = cv2.GaussianBlur(img, (51, 51), 30)
        cond = "severe_blur"
    else:
        h, w = img.shape[:2]
        degraded = img[0:max(30, h//6), 0:max(30, w//6)]
        cond = "insufficient_crop"
        
    corrupt_path = os.path.join(temp_corrupt_dir, f"{oid}_bad.jpg")
    cv2.imwrite(corrupt_path, degraded)
    records.append({
        "origin_id": oid,
        "src_path": corrupt_path,
        "document_type": "unreadable",
        "review_label": "unreadable_insufficient",
        "capture_condition": cond,
        "reference_text": "",
        "critical_numbers_dates": "",
        "has_ground_truth_text": False
    })

# 5. تقسيم الداتا الكاملة بالـ origin_id (60% train / 20% val / 20% test_reserved)
all_oids = [r["origin_id"] for r in records]
random.shuffle(all_oids)
n = len(all_oids)
train_oids = set(all_oids[:int(0.6 * n)])
val_oids = set(all_oids[int(0.6 * n):int(0.8 * n)])

manifest_rows = []
for r in records:
    oid = r["origin_id"]
    doc_id = f"{oid}_V1"
    ext = os.path.splitext(r["src_path"])[1] or ".jpg"
    new_fname = f"{doc_id}{ext}"
    
    if oid in train_oids:
        split = "train"
        dest = os.path.join(DEV_IMAGES_DIR, new_fname)
    elif oid in val_oids:
        split = "val"
        dest = os.path.join(DEV_IMAGES_DIR, new_fname)
    else:
        split = "test_reserved"
        dest = os.path.join(RESERVED_DIR, new_fname)
        
    shutil.copy2(r["src_path"], dest)
    manifest_rows.append({
        "doc_id": doc_id,
        "origin_id": oid,
        "filename": new_fname,
        "split": split,
        "document_type": r["document_type"],
        "review_label": r["review_label"],
        "capture_condition": r["capture_condition"],
        "reference_text": r["reference_text"],
        "critical_numbers_dates": r["critical_numbers_dates"],
        "has_ground_truth_text": r["has_ground_truth_text"]
    })

shutil.rmtree(temp_corrupt_dir, ignore_errors=True)

df_full = pd.DataFrame(manifest_rows)
df_full.to_csv(os.path.join(OUT_DIR, "manifest_full.csv"), index=False, encoding="utf-8-sig")

# 6. استخراج عينة 100 صورة متوازنة للـ CPU (35 روشتة + 35 علبة دواء + 15 unfamiliar + 15 unreadable)
dev_df = df_full[df_full["split"].isin(["train", "val"])]
cpu_parts = [
    dev_df[dev_df["document_type"] == "prescription"].sample(n=min(35, len(dev_df[dev_df["document_type"] == "prescription"])), random_state=42),
    dev_df[dev_df["document_type"] == "medicine_package"].sample(n=min(35, len(dev_df[dev_df["document_type"] == "medicine_package"])), random_state=42),
    dev_df[dev_df["document_type"] == "unfamiliar"].sample(n=min(15, len(dev_df[dev_df["document_type"] == "unfamiliar"])), random_state=42),
    dev_df[dev_df["document_type"] == "unreadable"].sample(n=min(15, len(dev_df[dev_df["document_type"] == "unreadable"])), random_state=42)
]
df_cpu_100 = pd.concat(cpu_parts)
df_cpu_100.to_csv(os.path.join(OUT_DIR, "manifest_100_cpu.csv"), index=False, encoding="utf-8-sig")

# حفظ ملف أحمد المحجوز
df_full[df_full["split"] == "test_reserved"].to_csv(
    os.path.join(RESERVED_DIR, "ahmed_reserved_manifest.csv"), index=False, encoding="utf-8-sig"
)

print("=== تم بناء الداتا سيت بنجاح ===")
print(f"1. الداتا الكاملة (manifest_full.csv): {len(df_full)} صورة")
print(df_full["document_type"].value_counts())
print(f"\n2. عينة الـ CPU المتوازنة (manifest_100_cpu.csv): {len(df_cpu_100)} صورة")
print(df_cpu_100["document_type"].value_counts())
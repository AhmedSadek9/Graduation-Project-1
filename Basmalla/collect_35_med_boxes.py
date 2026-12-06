import os
import shutil
import zipfile
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "wanas_november_dataset")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest_100_cpu.csv")
DEV_IMAGES = os.path.join(DATA_DIR, "dev_images")

df = pd.read_csv(MANIFEST_PATH)
med_df = df[df["document_type"] == "medicine_package"]

zip_path = os.path.join(BASE_DIR, "med_boxes_35.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fname in med_df["filename"]:
        src = os.path.join(DEV_IMAGES, fname)
        if os.path.exists(src):
            zf.write(src, arcname=fname)

print(f"جاهز! اتجمع {len(med_df)} صورة في الملف: {zip_path}")
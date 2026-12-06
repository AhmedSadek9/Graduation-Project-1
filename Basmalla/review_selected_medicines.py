from PIL import Image, ImageDraw
import os, csv

src = "data_collection/selected_40/medicines"
out = "data_collection/review_sheets/final_medicine_review"
os.makedirs(out, exist_ok=True)

files = sorted(f for f in os.listdir(src) if f.lower().endswith((".jpg",".jpeg",".png")))
sheet = Image.new("RGB", (1250, 1600), "white")
draw = ImageDraw.Draw(sheet)
rows = []

for idx, f in enumerate(files, 1):
    im = Image.open(os.path.join(src, f)).convert("RGB")
    im.thumbnail((230, 170))
    col, row = (idx-1) % 5, (idx-1) // 5
    x, y = col*250 + 10, row*200 + 10
    draw.text((x+3, y), f"ID {idx}", fill="red")
    sheet.paste(im, (x+(230-im.width)//2, y+25))
    draw.text((x+3, y+185), f[:28], fill="black")
    rows.append({"ID": idx, "filename": f})

sheet.save(os.path.join(out, "medicine_selected_40.jpg"), quality=95)

with open(os.path.join(out, "medicine_review_mapping.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["ID","filename"])
    w.writeheader()
    w.writerows(rows)

print("Images in review sheet:", len(files))
print("Review sheet:", out)

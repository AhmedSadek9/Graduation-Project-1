"""Configurable Tesseract OCR adapter. Confidence is normalized to 0..1."""
from pathlib import Path
import os
import time
import cv2
import pytesseract
from pytesseract import Output
from .standard_output import OCRResult


class TesseractEngine:
    def __init__(self, lang="eng", executable=None, config="--oem 3 --psm 6"):
        self.lang = lang
        self.config = config
        default_exe = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if executable:
            pytesseract.pytesseract.tesseract_cmd = executable
        elif os.path.exists(default_exe):
            pytesseract.pytesseract.tesseract_cmd = default_exe

    def extract_text(self, image_path):
        start = time.perf_counter()
        path = Path(image_path)

        if not path.is_file():
            return OCRResult(
                status="error",
                engine="tesseract",
                processing_time=time.perf_counter() - start,
                error=f"Image not found: {path}",
            ).to_dict()

        try:
            img = cv2.imread(str(path))
            if img is None:
                return OCRResult(
                    status="error",
                    engine="tesseract",
                    processing_time=time.perf_counter() - start,
                    error="Unreadable or corrupt image",
                ).to_dict()

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            data = pytesseract.image_to_data(
                gray, lang=self.lang, config=self.config, output_type=Output.DICT
            )

            words, scores = [], []
            for txt, conf in zip(data.get("text", []), data.get("conf", [])):
                clean_txt = str(txt).strip()
                if clean_txt:
                    words.append(clean_txt)
                    try:
                        c_val = float(conf)
                        if c_val >= 0:
                            scores.append(c_val / 100.0)
                    except ValueError:
                        pass

            text = " ".join(words).strip()
            avg_conf = (sum(scores) / len(scores)) if scores else None

            return OCRResult(
                extracted_text=text,
                confidence=avg_conf,
                confidence_scale="0-1" if avg_conf is not None else None,
                status="success" if text else "no_text",
                engine="tesseract",
                processing_time=time.perf_counter() - start,
            ).to_dict()

        except Exception as e:
            return OCRResult(
                status="error",
                engine="tesseract",
                processing_time=time.perf_counter() - start,
                error=f"{type(e).__name__}: {e}",
            ).to_dict()


def extract_text(image_path, lang="eng", **options):
    return TesseractEngine(lang=lang, **options).extract_text(image_path)
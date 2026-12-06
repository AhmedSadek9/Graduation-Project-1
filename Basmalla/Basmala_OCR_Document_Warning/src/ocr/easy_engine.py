"""Configurable EasyOCR adapter. Confidence is EasyOCR recognition score (0..1)."""
from pathlib import Path
import time
from .standard_output import OCRResult


class EasyEngine:
    def __init__(self, lang=None, **options):
        self.lang = lang or ["ar", "en"]
        self.options = options
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            import easyocr
            self._ocr = easyocr.Reader(self.lang, **self.options)
        return self._ocr

    def extract_text(self, image_path):
        start = time.perf_counter()
        path = Path(image_path)

        if not path.is_file():
            return OCRResult(
                status="error",
                engine="easy",
                processing_time=time.perf_counter() - start,
                error=f"Image not found: {path}"
            ).to_dict()

        try:
            results = self._get_ocr().readtext(str(path))
            lines, scores = [], []

            for item in results:
                if len(item) >= 3:
                    text, score = item[1], item[2]
                    if str(text).strip():
                        lines.append(str(text))
                        if score is not None:
                            scores.append(float(score))

            text = "\n".join(lines)
            conf = sum(scores) / len(scores) if scores else None

            return OCRResult(
                text, conf,
                "0-1" if conf is not None else None,
                "success" if text else "no_text",
                "easy",
                time.perf_counter() - start
            ).to_dict()

        except Exception as e:
            return OCRResult(
                status="error",
                engine="easy",
                processing_time=time.perf_counter() - start,
                error=f"{type(e).__name__}: {e}"
            ).to_dict()


def extract_text(image_path, lang=None, **options):
    return EasyEngine(lang=lang, **options).extract_text(image_path)

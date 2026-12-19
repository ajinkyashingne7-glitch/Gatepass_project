import re
import threading
import cv2

_reader = None
_reader_lock = threading.Lock()


def clean_plate_text(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
    return cleaned.strip()


def init_reader():
    """Lazily initialize the EasyOCR reader. Safe to call from multiple threads."""
    global _reader
    try:
        with _reader_lock:
            if _reader is None:
                import easyocr

                _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception:
        # If the reader fails to initialize, keep _reader as None
        _reader = None


def read_plate_text(image):
    """Read text from the provided image using EasyOCR. Returns (text, confidence).

    If the OCR reader is not available, returns empty result immediately.
    """
    global _reader
    if _reader is None:
        init_reader()
        if _reader is None:
            return "", 0.0

    if image is None or getattr(image, 'size', 0) == 0:
        return "", 0.0

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    h, w = image.shape[:2]
    if w < 200:
        scale = int(200 / w) + 1
        image = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    image = cv2.GaussianBlur(image, (3, 3), 0)
    _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    try:
        results = _reader.readtext(image, detail=1, paragraph=False)
    except Exception:
        return "", 0.0

    if not results:
        return "", 0.0

    candidates = []
    for item in results:
        try:
            _, text, confidence = item
        except Exception:
            continue
        cleaned = clean_plate_text(text)
        if cleaned:
            candidates.append((cleaned, confidence))

    if not candidates:
        return "", 0.0

    combined_text = "".join(text for text, _ in candidates)
    combined_confidence = sum(confidence for _, confidence in candidates) / len(candidates)
    best_text, best_confidence = max(candidates, key=lambda x: x[1])

    if len(combined_text) > len(best_text):
        return combined_text, combined_confidence

    return best_text, best_confidence

"""Image processing and OCR pipeline."""

from __future__ import annotations

import hashlib
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

LOGGER = logging.getLogger(__name__)

try:
    from PIL import Image, ImageFilter, ImageOps
except Exception:  # pragma: no cover
    Image = None
    ImageFilter = None
    ImageOps = None

try:
    import pytesseract
except Exception:  # pragma: no cover
    pytesseract = None


@dataclass
class OCRResult:
    chunk_id: str
    document_id: str
    page_number: int
    content_type: str
    ocr_text: str
    image_path: str


class ImageProcessor:
    def __init__(self, processed_dir: str | Path = "data/extracted_images") -> None:
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _chunk_id(document_id: str, image_path: str) -> str:
        return f"{document_id}-1-image-{hashlib.md5(image_path.encode('utf-8')).hexdigest()[:16]}"

    def preprocess(self, image_path: str | Path) -> Path:
        path = Path(image_path)
        output_path = self.processed_dir / f"processed_{path.name}"
        if Image is None:
            shutil.copy(path, output_path)
            return output_path
        img = Image.open(path).convert("RGB")
        img = ImageOps.grayscale(img)
        img = ImageOps.autocontrast(img)
        img = img.filter(ImageFilter.SHARPEN)
        img.save(output_path)
        return output_path

    def ocr(self, image_path: str | Path) -> str:
        if pytesseract is None or Image is None:
            return ""
        try:
            text = pytesseract.image_to_string(Image.open(image_path))
            return " ".join(text.split())
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("OCR failed: %s", exc)
            return ""

    def process_image(self, image_path: str | Path) -> OCRResult:
        original = Path(image_path)
        preprocessed = self.preprocess(original)
        text = self.ocr(preprocessed)
        return OCRResult(
            chunk_id=self._chunk_id(original.stem, str(original)),
            document_id=original.stem,
            page_number=1,
            content_type="image",
            ocr_text=text,
            image_path=str(original),
        )

    @staticmethod
    def to_metadata(result: OCRResult) -> Dict[str, Optional[str]]:
        return {
            "chunk_id": result.chunk_id,
            "document_id": result.document_id,
            "page_number": result.page_number,
            "content_type": result.content_type,
            "content": result.ocr_text,
            "image_path": result.image_path,
        }

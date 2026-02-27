"""Document parsing utilities for multimodal RAG ingestion."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

LOGGER = logging.getLogger(__name__)

try:
    import fitz  # type: ignore
except Exception:  # pragma: no cover
    fitz = None


@dataclass
class ParsedChunk:
    chunk_id: str
    document_id: str
    page_number: int
    content_type: str
    content: str
    bbox: Optional[List[float]] = None
    image_path: Optional[str] = None


class DocumentParser:
    def __init__(self, image_output_dir: str | Path = "data/extracted_images") -> None:
        self.image_output_dir = Path(image_output_dir)
        self.image_output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _chunk_id(document_id: str, page_number: int, content_type: str, content: str) -> str:
        payload = f"{document_id}|{page_number}|{content_type}|{content[:300]}".encode("utf-8")
        return f"{document_id}-{page_number}-{content_type}-{hashlib.sha256(payload).hexdigest()[:16]}"

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 3000, overlap: int = 200) -> List[str]:
        normalized = " ".join(text.split())
        if not normalized:
            return []
        chunks: List[str] = []
        start = 0
        while start < len(normalized):
            end = min(start + chunk_size, len(normalized))
            candidate = normalized[start:end]
            chunks.append(candidate)
            if end == len(normalized):
                break
            start = max(0, end - overlap)
        return chunks

    def _extract_tables(self, page: Any, page_num: int, document_id: str) -> List[ParsedChunk]:
        chunks: List[ParsedChunk] = []
        for block in page.get_text("blocks"):
            x0, y0, x1, y1, text, *_ = block
            lines = [line for line in text.split("\n") if line.strip()]
            if len(lines) >= 2 and sum(1 for line in lines if "|" in line or "\t" in line) >= 1:
                summary = "Table summary: " + " ; ".join(lines[:8])
                chunks.append(
                    ParsedChunk(
                        chunk_id=self._chunk_id(document_id, page_num, "table", summary),
                        document_id=document_id,
                        page_number=page_num,
                        content_type="table",
                        content=summary,
                        bbox=[x0, y0, x1, y1],
                    )
                )
        return chunks

    def parse_pdf(self, file_path: str | Path) -> List[ParsedChunk]:
        path = Path(file_path)
        document_id = path.stem
        if fitz is None:
            LOGGER.warning("PyMuPDF unavailable; using raw PDF fallback for %s", path)
            raw = path.read_bytes().decode("latin-1", errors="ignore")
            text = " ".join(raw.replace("\x00", " ").split())
            return [
                ParsedChunk(
                    chunk_id=self._chunk_id(document_id, 1, "text", text[:2000]),
                    document_id=document_id,
                    page_number=1,
                    content_type="text",
                    content=text[:2000] or f"PDF content from {path.name}",
                )
            ]

        chunks: List[ParsedChunk] = []
        with fitz.open(path) as doc:
            for idx, page in enumerate(doc, start=1):
                for piece in self._chunk_text(page.get_text("text")):
                    chunks.append(
                        ParsedChunk(
                            chunk_id=self._chunk_id(document_id, idx, "text", piece),
                            document_id=document_id,
                            page_number=idx,
                            content_type="text",
                            content=piece,
                        )
                    )
                chunks.extend(self._extract_tables(page, idx, document_id))
                for img_idx, image in enumerate(page.get_images(full=True)):
                    xref = image[0]
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n - pix.alpha > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    image_path = self.image_output_dir / f"{document_id}_p{idx}_img{img_idx}.png"
                    pix.save(image_path)
                    chunks.append(
                        ParsedChunk(
                            chunk_id=self._chunk_id(document_id, idx, "image", str(image_path)),
                            document_id=document_id,
                            page_number=idx,
                            content_type="image",
                            content=str(image_path),
                            image_path=str(image_path),
                        )
                    )
        return chunks

    def parse_txt(self, file_path: str | Path) -> List[ParsedChunk]:
        path = Path(file_path)
        document_id = path.stem
        chunks = []
        for piece in self._chunk_text(path.read_text(encoding="utf-8")):
            chunks.append(
                ParsedChunk(
                    chunk_id=self._chunk_id(document_id, 1, "text", piece),
                    document_id=document_id,
                    page_number=1,
                    content_type="text",
                    content=piece,
                )
            )
        return chunks

    def parse(self, file_path: str | Path) -> List[ParsedChunk]:
        path = Path(file_path)
        if path.suffix.lower() == ".pdf":
            return self.parse_pdf(path)
        if path.suffix.lower() == ".txt":
            return self.parse_txt(path)
        raise ValueError(f"Unsupported document format: {path.suffix}")

    @staticmethod
    def to_metadata(chunk: ParsedChunk) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "page_number": chunk.page_number,
            "content_type": chunk.content_type,
            "content": chunk.content,
        }
        if chunk.bbox:
            data["bbox"] = json.dumps(chunk.bbox)
        if chunk.image_path:
            data["image_path"] = chunk.image_path
        return data

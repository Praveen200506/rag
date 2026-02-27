from pathlib import Path

from src.ingestion.document_parser import DocumentParser
from src.ingestion.image_processor import ImageProcessor


def test_parse_text_document() -> None:
    parser = DocumentParser()
    chunks = parser.parse("sample_documents/field_report_alpha.txt")
    assert chunks
    assert any(c.content_type == "text" for c in chunks)


def test_process_image_document() -> None:
    processor = ImageProcessor()
    result = processor.process_image("sample_documents/product_roadmap.png")
    assert Path(result.image_path).exists()
    assert result.content_type == "image"

"""Generate synthetic sample documents for local demos/tests.

This script intentionally creates binary PNG/JPG artifacts at runtime so that the
repository can stay free of committed binary files.
"""

from __future__ import annotations

import base64
from pathlib import Path

PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7ZVxQAAAAASUVORK5CYII="
JPG_B64 = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wCEAAkGBxAQEBAQEBAPEA8QDxAQDw8QEA8QFREWFhURFRUYHSggGBolGxUVITEhJSkrLi4uFx8zODMtNygtLisBCgoKDg0OFQ8PGi0dHR0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLf/AABEIAAEAAQMBIgACEQEDEQH/xAAWAAEBAQAAAAAAAAAAAAAAAAAAAQL/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAgP/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCwAA8A/9k="


def write_minimal_pdf(path: Path, title: str, body: str) -> None:
    text = f"{title}\\n{body}\\nTable: Metric | Value | Trend\\nRevenue | 12M | Up\\nUsers | 140k | Up"
    stream = f"BT /F1 11 Tf 50 760 Td ({text}) Tj ET"
    pdf = f"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Count 1 /Kids [3 0 R] >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj
4 0 obj
<< /Length {len(stream)} >>
stream
{stream}
endstream
endobj
5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj
xref
0 6
0000000000 65535 f
0000000010 00000 n
0000000060 00000 n
0000000117 00000 n
0000000243 00000 n
0000000337 00000 n
trailer
<< /Root 1 0 R /Size 6 >>
startxref
412
%%EOF"""
    path.write_bytes(pdf.encode("latin-1", errors="ignore"))


def generate_sample_documents(output_dir: str | Path = "sample_documents") -> None:
    """Generate the full 10-document mixed-format sample dataset."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pdfs = [
        ("market_report_q1.pdf", "Market Report Q1", "Two-column analysis discusses growth by region and channel."),
        ("operations_dashboard.pdf", "Operations Dashboard", "Chart on page 1 indicates downtime reduction trends."),
        ("finance_overview.pdf", "Finance Overview", "Multi-column narrative highlights margin changes by month."),
        ("research_transformers.pdf", "Research Transformers", "Paper compares model sizes and benchmark quality."),
        ("research_vision_language.pdf", "Research Vision Language", "Study analyzes cross-modal retrieval and grounding."),
    ]
    for name, title, body in pdfs:
        write_minimal_pdf(out / name, title, body)

    (out / "product_roadmap.png").write_bytes(base64.b64decode(PNG_B64))
    (out / "sales_chart.jpg").write_bytes(base64.b64decode(JPG_B64))
    (out / "incident_summary.png").write_bytes(base64.b64decode(PNG_B64))

    (out / "field_report_alpha.txt").write_text(
        "Field report alpha describes healthcare adoption and chart interpretation on page 3.",
        encoding="utf-8",
    )
    (out / "field_report_beta.txt").write_text(
        "Field report beta details table findings and visual evidence from dashboard snapshots.",
        encoding="utf-8",
    )


if __name__ == "__main__":
    generate_sample_documents()

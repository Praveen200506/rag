import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_sample_documents import generate_sample_documents


def pytest_sessionstart(session):
    generate_sample_documents(ROOT / "sample_documents")

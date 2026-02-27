# Production-Grade Multimodal RAG System

A complete multimodal Retrieval-Augmented Generation system for PDFs, images, and text with cross-modal retrieval and grounded answer generation via FastAPI.

## Features
- PDF/TXT/Image ingestion with metadata-rich chunking.
- OCR preprocessing pipeline with graceful failure behavior.
- CLIP-compatible embedding interface (`clip-ViT-B-32`) with deterministic fallback.
- ChromaDB persistent index with in-memory fallback for constrained environments.
- Cross-modal retrieval (text query -> text/image/table evidence).
- Vision-language generation via OpenAI GPT-4o (fallback local grounded summarizer).
- REST API endpoints for ingestion and query.
- Automated pytest suite and evaluation notebook.

## Project Structure

```text
src/
  api/main.py
  ingestion/document_parser.py
  ingestion/image_processor.py
  embeddings/model_loader.py
  retrieval/retriever.py
  generation/generator.py
  vector_store/chroma_manager.py
tests/
sample_documents/ (generated at runtime; binary artifacts are not committed)
evaluation/evaluation.ipynb
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Environment Configuration
Set in `.env`:
- `OPENAI_API_KEY` (optional, enables GPT-4o/4V)
- `OPENAI_MODEL` (default `gpt-4o-mini`)
- `CHROMA_DIR` (default `data/chroma`)

If `OPENAI_API_KEY` is missing, system uses a deterministic local fallback response strategy.

## Generate/Refresh Sample Documents
```bash
python scripts/generate_sample_documents.py
```
This creates 10 mixed-format files locally under `sample_documents/`.

## Ingest Documents
```bash
python -c "from src.api.main import ingest_directory; print(ingest_directory('sample_documents'))"
```

## Run API
```bash
uvicorn src.api.main:app --reload --port 8000
```

## Query Example
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What does the chart on page 3 show?", "top_k": 4}'
```

## Run Evaluation
Open and run:
```bash
jupyter notebook evaluation/evaluation.ipynb
```

## Run Tests
```bash
pytest tests/
```

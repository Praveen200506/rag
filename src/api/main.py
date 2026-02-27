"""FastAPI entrypoint for production-style multimodal RAG."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.embeddings.model_loader import EmbeddingModel
from src.generation.generator import AnswerGenerator
from src.ingestion.document_parser import DocumentParser
from src.ingestion.image_processor import ImageProcessor
from src.retrieval.retriever import MultimodalRetriever
from src.vector_store.chroma_manager import ChromaManager

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

app = FastAPI(title="Multimodal RAG API", version="1.0.0")

embedding_model = EmbeddingModel()
vector_store = ChromaManager()
retriever = MultimodalRetriever(embedding_model=embedding_model, vector_store=vector_store)
generator = AnswerGenerator()
parser = DocumentParser()
img_processor = ImageProcessor()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    document_id: str
    page_number: int
    content_type: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]


class IngestResponse(BaseModel):
    indexed_chunks: int


def ingest_directory(input_dir: str | Path = "sample_documents") -> int:
    """Ingest all sample documents and upsert to vector DB with dedupe."""
    input_path = Path(input_dir)
    if not input_path.exists():
        LOGGER.warning("Input directory missing: %s", input_dir)
        return 0

    ids, embeds, metas, docs = [], [], [], []
    for path in sorted(input_path.iterdir()):
        if path.suffix.lower() not in {".pdf", ".txt", ".png", ".jpg", ".jpeg"}:
            continue

        if path.suffix.lower() in {".pdf", ".txt"}:
            chunks = parser.parse(path)
            for chunk in chunks:
                if vector_store.exists(chunk.chunk_id):
                    continue
                if chunk.content_type == "image" and chunk.image_path:
                    emb = embedding_model.embed_image(chunk.image_path)
                elif chunk.content_type == "table":
                    emb = embedding_model.embed_table(chunk.content)
                else:
                    emb = embedding_model.embed_text(chunk.content)
                ids.append(chunk.chunk_id)
                embeds.append(emb)
                metas.append(parser.to_metadata(chunk))
                docs.append(chunk.content)
        else:
            ocr = img_processor.process_image(path)
            if not vector_store.exists(ocr.chunk_id):
                combined = f"{ocr.ocr_text} {ocr.image_path}".strip()
                emb = embedding_model.embed_image(ocr.image_path)
                ids.append(ocr.chunk_id)
                embeds.append(emb)
                metas.append(img_processor.to_metadata(ocr))
                docs.append(combined)

    if ids:
        vector_store.upsert(ids=ids, embeddings=embeds, metadatas=metas, documents=docs)
    LOGGER.info("Indexed %d new chunks", len(ids))
    return len(ids)


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    indexed = ingest_directory()
    return IngestResponse(indexed_chunks=indexed)


@app.post("/query", response_model=QueryResponse)
def query_endpoint(payload: QueryRequest) -> QueryResponse:
    try:
        context = retriever.retrieve(payload.query, top_k=payload.top_k)
        answer, sources = generator.generate(payload.query, context)
        cleaned = [
            Source(
                document_id=s.get("document_id", "unknown"),
                page_number=int(s.get("page_number", 1)),
                content_type=s.get("content_type", "text"),
                snippet=str(s.get("snippet", "")),
            )
            for s in sources
        ]
        return QueryResponse(answer=answer, sources=cleaned)
    except Exception as exc:
        LOGGER.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

# Multimodal RAG Architecture

## Component Diagram

```text
                +---------------------+
Documents ----> | Ingestion Pipeline  | --chunks--> +------------------+
(PDF/TXT/Image) | (Parser + OCR)      |             | Embedding Model  |
                +---------------------+             | (CLIP space)     |
                                                    +--------+---------+
                                                             |
                                                             v
                                                     +---------------+
                                                     | Chroma Vector |
                                                     | Store         |
                                                     +-------+-------+
                                                             |
Query -----------------> +---------------------+             |
                         | Retriever + Fusion  | <-----------+
                         +----------+----------+
                                    |
                                    v
                          +---------------------+
                          | VLM Generator       |
                          | GPT-4o / fallback   |
                          +----------+----------+
                                     |
                                     v
                                 REST API
```

## Data Flow
1. `/ingest` scans `sample_documents/`.
2. PDF/TXT are parsed into text/table/image chunks with metadata.
3. Images are preprocessed and OCR is attempted; failures are non-fatal.
4. Chunks are embedded in a shared CLIP semantic space.
5. Embeddings + metadata are upserted into one hybrid collection (`content_type` filter).
6. `/query` embeds the user question and performs per-modality retrieval.
7. Scores are normalized and merged, then reranked.
8. Generator produces grounded answer with source references.

## Design Decisions
- **Chunking strategy**: Character-based chunking (~3000 chars with overlap) approximates 500–800 tokens for long prose.
- **Hybrid indexing**: Single collection with `content_type` metadata; supports unified storage while enabling modality-specific filtering.
- **Table handling**: Tables are summarized as text (`Table summary: ...`) and embedded via text encoder.
- **Prompt engineering**: Prompt explicitly requires page references and visual wording (e.g., “As shown in the chart on page X…”).
- **Fusion strategy**: Run top-k per modality, normalize by per-modality max score, merge, dedupe by chunk id, rerank globally.

## Scaling Considerations
- Shard by tenant/document namespace using Chroma collections.
- Replace fallback hash embeddings with GPU-backed CLIP inference service.
- Move ingestion to async jobs (Celery/RQ) and stream status in API.
- Cache OCR and embedding artifacts in object storage + redis.

## Latency Optimizations
- Embedding model is singleton-loaded.
- Duplicate chunks are skipped using deterministic chunk IDs.
- Query uses narrow per-modality filters and small top-k.
- Preprocessed images are reused in OCR path.

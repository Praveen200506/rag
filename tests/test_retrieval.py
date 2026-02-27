from src.embeddings.model_loader import EmbeddingModel
from src.retrieval.retriever import MultimodalRetriever
from src.vector_store.chroma_manager import ChromaManager


def test_cross_modal_retrieval_returns_sources() -> None:
    embed = EmbeddingModel()
    store = ChromaManager(persist_directory="data/chroma_test", collection_name="test_mm")

    ids = ["t1", "i1", "tb1"]
    docs = ["Revenue growth increased in Q1", "sample_documents/sales_chart.jpg", "Table summary: Revenue | 12M"]
    metas = [
        {"document_id": "docA", "page_number": 1, "content_type": "text", "content": docs[0]},
        {"document_id": "docA", "page_number": 2, "content_type": "image", "content": docs[1], "image_path": docs[1]},
        {"document_id": "docA", "page_number": 3, "content_type": "table", "content": docs[2]},
    ]
    vectors = [embed.embed_text(docs[0]), embed.embed_image(docs[1]), embed.embed_table(docs[2])]
    store.upsert(ids=ids, embeddings=vectors, metadatas=metas, documents=docs)

    retriever = MultimodalRetriever(embed, store)
    result = retriever.retrieve("What does revenue chart show?", top_k=2)
    assert result["sources"]
    assert any(s["content_type"] in {"text", "image", "table"} for s in result["sources"])

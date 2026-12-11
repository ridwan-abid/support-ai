from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import settings
from app.rag.chunking import PolicyChunk, load_all_policy_chunks
from app.rag.embeddings import embed_texts


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


def ensure_collection(qdrant: QdrantClient) -> None:
    existing = {c.name for c in qdrant.get_collections().collections}
    if settings.qdrant_collection_name not in existing:
        qdrant.create_collection(
            collection_name=settings.qdrant_collection_name,
            vectors_config=VectorParams(
                size=settings.embedding_dim,
                distance=Distance.COSINE,
            ),
        )


def ingest_docs(docs_dir: Path = Path("data/docs")) -> tuple[int, int]:
    chunks: list[PolicyChunk] = load_all_policy_chunks(docs_dir=docs_dir)
    if not chunks:
        return 0, 0

    qdrant = get_qdrant_client()
    try:
        ensure_collection(qdrant)
        vectors = embed_texts([c.text for c in chunks])

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={"document": chunk.document, "section": chunk.section, "text": chunk.text},
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        qdrant.upsert(
            collection_name=settings.qdrant_collection_name,
            points=points,
            wait=True,
        )
        total_points = qdrant.count(collection_name=settings.qdrant_collection_name).count
        return len(points), total_points
    finally:
        qdrant.close()


if __name__ == "__main__":
    upserted, total = ingest_docs()
    print(
        f"Upserted {upserted} chunks into '{settings.qdrant_collection_name}'. "
        f"Total points in collection: {total}."
    )

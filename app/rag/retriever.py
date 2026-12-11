import math
from collections import Counter

from app.core.config import settings
from app.rag.embeddings import embed_texts
from app.rag.ingest import get_qdrant_client
from app.rag.rerank import RetrievedChunk, rerank_chunks, tokenize


def compute_bm25_scores(
    query: str,
    corpus: list[RetrievedChunk],
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    if not corpus:
        return {}

    tokenized_docs = [tokenize(c.text) for c in corpus]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(doc) for doc in tokenized_docs) / n_docs or 1.0

    df: Counter[str] = Counter()
    for doc in tokenized_docs:
        df.update(set(doc))

    query_terms = tokenize(query)
    scores: dict[str, float] = {}

    for chunk, doc_tokens in zip(corpus, tokenized_docs, strict=True):
        tf = Counter(doc_tokens)
        doc_len = len(doc_tokens)
        score = 0.0

        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            freq = tf[term]
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        scores[chunk.chunk_id] = score
    return scores


def reciprocal_rank_fusion(
    dense_ranked: list[RetrievedChunk],
    bm25_ranked: list[RetrievedChunk],
    k: int = 60,
) -> list[RetrievedChunk]:
    by_id: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense_ranked, start=1):
        by_id[chunk.chunk_id] = chunk
        chunk.rrf_score += 1.0 / (k + rank)

    for rank, chunk in enumerate(bm25_ranked, start=1):
        target = by_id.setdefault(chunk.chunk_id, chunk)
        target.bm25_score = chunk.bm25_score
        target.rrf_score += 1.0 / (k + rank)

    return sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)


def retrieve_relevant_chunks(query: str, top_n: int | None = None) -> list[RetrievedChunk]:
    query_vector = embed_texts([query])[0]
    qdrant = get_qdrant_client()

    try:
        dense_hits = qdrant.query_points(
            collection_name=settings.qdrant_collection_name,
            query=query_vector,
            limit=settings.top_k_candidates,
            with_payload=True,
        ).points

        dense_ranked: list[RetrievedChunk] = []
        for hit in dense_hits:
            payload = hit.payload or {}
            dense_ranked.append(
                RetrievedChunk(
                    chunk_id=str(hit.id),
                    document=payload.get("document", ""),
                    section=payload.get("section", ""),
                    text=payload.get("text", ""),
                    dense_score=float(hit.score),
                )
            )
        all_points, _ = qdrant.scroll(
            collection_name=settings.qdrant_collection_name,
            limit=200,
            with_payload=True,
        )
        corpus = [
            RetrievedChunk(
                chunk_id=str(p.id),
                document=(p.payload or {}).get("document", ""),
                section=(p.payload or {}).get("section", ""),
                text=(p.payload or {}).get("text", ""),
            )
            for p in all_points
        ]
        bm25_map = compute_bm25_scores(query=query, corpus=corpus)
        for chunk in corpus:
            chunk.bm25_score = bm25_map.get(chunk.chunk_id, 0.0)

        bm25_ranked = [
            c for c in sorted(corpus, key=lambda x: x.bm25_score, reverse=True) if c.bm25_score > 0
        ][: settings.top_k_candidates]

        fused = reciprocal_rank_fusion(dense_ranked, bm25_ranked)
        return rerank_chunks(query, fused, top_n=top_n or settings.top_n_reranked)
    finally:
        qdrant.close()

import re
from dataclasses import dataclass

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "should",
    "that",
    "the",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}


@dataclass
class RetrievedChunk:
    chunk_id: str
    document: str
    section: str
    text: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    final_score: float = 0.0


def tokenize(text: str) -> list[str]:
    raw_token = re.findall(r"[a-z0-9$]+(?:[.-][a-z0-9]+)*", text.lower())
    return [tok for tok in raw_token if tok not in STOP_WORDS]


def rerank_chunks(
    query: str,
    candidates: list[RetrievedChunk],
    top_n: int = 5,
) -> list[RetrievedChunk]:
    """Score candidates using dense similarity and coverage-weighted BM25."""
    if not candidates:
        return []

    query_tokens = set(tokenize(query))

    for chunk in candidates:
        if chunk.bm25_score > 0 and query_tokens:
            doc_tokens = set(tokenize(chunk.text))
            coverage = len(query_tokens & doc_tokens) / len(query_tokens)
            bm25_norm = (chunk.bm25_score / (chunk.bm25_score + 1.5)) * coverage
        else:
            bm25_norm = 0.0

        chunk.final_score = round((0.55 * max(chunk.dense_score, 0.0)) + (0.45 * bm25_norm), 4)

    ranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)
    return ranked[:top_n]
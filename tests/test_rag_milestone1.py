from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.agent.state import ClassifierOutput
from app.agent.summarizer import ConversationSummary
from app.db.models import Message
from app.rag.chunking import load_all_policy_chunks
from app.rag.rerank import RetrievedChunk, rerank_chunks
from app.rag.retriever import compute_bm25_scores, reciprocal_rank_fusion


def test_chunking_is_deterministic_and_idempotent() -> None:
    first_run = load_all_policy_chunks(Path("data/docs"))
    second_run = load_all_policy_chunks(Path("data/docs"))

    assert len(first_run) == 9
    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]
    assert len({c.chunk_id for c in first_run}) == len(first_run)


def test_bm25_and_rrf_boost_matching_chunks() -> None:
    c1 = RetrievedChunk(
        chunk_id="1",
        document="shipping_and_delivery.md",
        section="Shipping Tiers",
        text="Standard shipping costs $5.99 or free over $50.00.",
        dense_score=0.75,
    )
    c2 = RetrievedChunk(
        chunk_id="2",
        document="returns_and_refunds.md",
        section="Refund Fees",
        text="Standard returns incur a $6.99 return shipping label fee.",
        dense_score=0.72,
    )
    bm25_scores = compute_bm25_scores("How much is the $6.99 return fee?", [c1, c2])
    assert bm25_scores["2"] > bm25_scores["1"]

    c1.bm25_score = bm25_scores["1"]
    c2.bm25_score = bm25_scores["2"]
    fused = reciprocal_rank_fusion([c1, c2], [c2, c1])
    reranked = rerank_chunks("How much is the $6.99 return fee?", fused, top_n=2)
    assert reranked[0].chunk_id == "2"


def test_low_retrieval_score_escalates_via_graph(
    client: TestClient,
    api_headers: dict[str, str],
    isolated_customers: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cust_id, _ = isolated_customers
    weak_chunk = RetrievedChunk(
        chunk_id="99",
        document="warranty_and_damages.md",
        section="Damaged on Arrival (DOA)",
        text="Approved DOA claims receive a free replacement shipment.",
        final_score=0.25,
    )

    monkeypatch.setattr(
        "app.agent.nodes._call_classifier_llm",
        lambda _prompt: ClassifierOutput(intent="policy_question"),
    )

    def fake_rewrite(
        query: str,
        history: list[Message],
        summary: ConversationSummary | None = None,
    ) -> str:
        _ = (history, summary)
        return query

    def fake_retrieve(query: str, top_n: int = 5) -> list[RetrievedChunk]:
        _ = (query, top_n)
        return [weak_chunk]

    monkeypatch.setattr("app.agent.nodes.rewrite_query", fake_rewrite)
    monkeypatch.setattr("app.agent.nodes.retrieve_relevant_chunks", fake_retrieve)
    monkeypatch.setattr("app.agent.nodes.trigger_escalation_workflow", lambda *a, **kw: True)

    response = client.post(
        "/support/messages",
        headers=api_headers,
        json={
            "customer_id": cust_id,
            "message": "What is your policy on mountain bike tires?",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["action"] == "escalate"
    assert body["decision"] == "escalate"
    assert body["escalation_reason"] == "low_retrieval_score"
    assert body["case_id"] is not None
    assert body["sources"] == []
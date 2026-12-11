# tests/test_milestone2_conversations.py  [M4 EDITED]
from types import SimpleNamespace
from typing import Any, TypedDict
import uuid

from fastapi.testclient import TestClient
import pytest

from app.agent.state import ClassifierOutput
from app.agent.summarizer import ConversationSummary
from app.core.config import settings
from app.db.models import Message
from app.rag.rerank import RetrievedChunk


class RewriteCall(TypedDict):
    query: str
    history_len: int
    summary: ConversationSummary | None


class RecordedCalls(TypedDict):
    rewrite_calls: list[RewriteCall]
    summary_calls: list[int]


@pytest.fixture(autouse=True)
def mock_graph_llm_calls(monkeypatch: pytest.MonkeyPatch) -> RecordedCalls:
    recorded: RecordedCalls = {
        "rewrite_calls": [],
        "summary_calls": [],
    }

    monkeypatch.setattr(
        "app.agent.nodes._call_classifier_llm",
        lambda _prompt: ClassifierOutput(intent="policy_question"),
    )

    def fake_rewrite(
        query: str,
        history: list[Message],
        summary: ConversationSummary | None = None,
    ) -> str:
        recorded["rewrite_calls"].append(
            {"query": query, "history_len": len(history), "summary": summary}
        )
        return f"standalone: {query}"

    def fake_retrieve(query: str, top_n: int = 5) -> list[RetrievedChunk]:
        _ = (query, top_n)
        return [
            RetrievedChunk(
                chunk_id="chunk-1",
                document="returns_and_refunds.md",
                section="Standard Return Window",
                text="Items may be returned within 30 days.",
                final_score=0.92,
            )
        ]

    class FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            config = kwargs.get("config")
            # Ground check structured call vs draft text call
            if getattr(config, "response_mime_type", None) == "application/json":
                return SimpleNamespace(
                    parsed=None,
                    text='{"grounded": true, "unsupported_claims": []}',
                )
            prompt = str(kwargs.get("contents", ""))
            user_line = prompt.split("=== CUSTOMER MESSAGE ===\n")[-1].splitlines()[0]
            return SimpleNamespace(
                parsed=None,
                text=(
                    f"Grounded reply to: {user_line} "
                    "[returns_and_refunds.md - Standard Return Window]"
                ),
            )

    fake_client = SimpleNamespace(models=FakeModels())

    def fake_summarize(
        previous_summary: ConversationSummary | None,
        recent_messages: list[Message],
    ) -> ConversationSummary:
        _ = previous_summary
        recorded["summary_calls"].append(len(recent_messages))
        return ConversationSummary(
            narrative="Customer asked multiple policy questions.",
            order_ids=["ORD-1001"],
            key_facts=["30-day return window confirmed"],
            open_questions=[],
        )

    monkeypatch.setattr("app.agent.nodes.rewrite_query", fake_rewrite)
    monkeypatch.setattr("app.agent.nodes.retrieve_relevant_chunks", fake_retrieve)
    monkeypatch.setattr("app.agent.nodes.get_gemini_client", lambda: fake_client)
    monkeypatch.setattr("app.agent.nodes.summarize_conversation", fake_summarize)
    monkeypatch.setattr("app.agent.nodes.trigger_escalation_workflow", lambda *a, **kw: True)
    monkeypatch.setattr("app.api.messages.trigger_escalation_workflow", lambda *a, **kw: True)

    return recorded


def test_create_and_fetch_conversation(
    client: TestClient,
    api_headers: dict[str, str],
    isolated_customers: tuple[str, str],
) -> None:
    cust_a, _ = isolated_customers

    create_res = client.post(
        "/support/messages",
        headers=api_headers,
        json={"customer_id": cust_a, "message": "What is your return policy?"},
    )
    assert create_res.status_code == 200
    body = create_res.json()
    conv_id: str = body["conversation_id"]
    assert body["decision"] == "answer"
    assert "Grounded reply to: What is your return policy?" in body["answer"]

    fetch_res = client.get(
        f"/conversations/{conv_id}",
        headers={"X-Customer-ID": cust_a},
    )
    assert fetch_res.status_code == 200
    conv_data = fetch_res.json()
    assert conv_data["id"] == conv_id
    assert len(conv_data["messages"]) == 2


def test_append_multi_turn_conversation(
    client: TestClient,
    api_headers: dict[str, str],
    isolated_customers: tuple[str, str],
    mock_graph_llm_calls: RecordedCalls,
) -> None:
    cust_a, _ = isolated_customers

    r1 = client.post(
        "/support/messages",
        headers=api_headers,
        json={"customer_id": cust_a, "message": "Can I return shoes?"},
    )
    conv_id: str = r1.json()["conversation_id"]

    r2 = client.post(
        "/support/messages",
        headers=api_headers,
        json={
            "customer_id": cust_a,
            "conversation_id": conv_id,
            "message": "What if they were on sale?",
        },
    )
    assert r2.status_code == 200
    assert mock_graph_llm_calls["rewrite_calls"][-1]["history_len"] == 2

    fetch_res = client.get(
        f"/conversations/{conv_id}",
        headers={"X-Customer-ID": cust_a},
    )
    assert len(fetch_res.json()["messages"]) == 4


def test_cross_customer_denial_and_auth_checks(
    client: TestClient,
    api_headers: dict[str, str],
    isolated_customers: tuple[str, str],
) -> None:
    cust_a, cust_b = isolated_customers

    create_res = client.post(
        "/support/messages",
        headers=api_headers,
        json={"customer_id": cust_a, "message": "Return policy question"},
    )
    conv_id: str = create_res.json()["conversation_id"]

    append_forbidden = client.post(
        "/support/messages",
        headers=api_headers,
        json={
            "customer_id": cust_b,
            "conversation_id": conv_id,
            "message": "Follow up",
        },
    )
    assert append_forbidden.status_code == 403


def test_history_cap_and_five_turn_rolling_summary(
    client: TestClient,
    api_headers: dict[str, str],
    isolated_customers: tuple[str, str],
    mock_graph_llm_calls: RecordedCalls,
) -> None:
    cust_a, _ = isolated_customers
    conv_id: str | None = None
    total_turns = settings.summary_every_n_turns + 1

    for turn in range(1, total_turns + 1):
        payload: dict[str, str] = {
            "customer_id": cust_a,
            "message": f"Turn {turn} question",
        }
        if conv_id is not None:
            payload["conversation_id"] = conv_id

        res = client.post("/support/messages", headers=api_headers, json=payload)
        assert res.status_code == 200
        conv_id = res.json()["conversation_id"]

    assert len(mock_graph_llm_calls["summary_calls"]) == 1
    assert mock_graph_llm_calls["summary_calls"][0] == settings.summary_every_n_turns * 2

    conv_data = client.get(
        f"/conversations/{conv_id}", headers={"X-Customer-ID": cust_a}
    ).json()
    assert conv_data["summary"]["narrative"] == "Customer asked multiple policy questions."
    assert len(conv_data["messages"]) == total_turns * 2
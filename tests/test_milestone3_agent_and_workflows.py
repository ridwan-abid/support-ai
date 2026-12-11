from types import SimpleNamespace
from typing import Any
import uuid

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.decision import run_support_agent
from app.agent.state import ClassifierOutput
from app.agent.tools import (
    ToolExecutionState,
    apply_deterministic_safety_net,
    build_support_tools,
)
from app.core.security import VerifiedCustomerClaims, issue_verification_token
from app.db.models import Approval, AuditLog, FailedWebhookEvent, SupportCase
from app.db.repository import append_message
from app.orders.provider import MockOrderProvider


def test_agent_tools_enforce_verification_ownership_and_high_value_priority(
    db_session: Session,
    isolated_customers: tuple[str, str],
) -> None:
    _ = isolated_customers
    provider = MockOrderProvider()

    unverified_state = ToolExecutionState()
    unverified_tools = {
        fn.__name__: fn
        for fn in build_support_tools(
            db=db_session,
            claims=None,
            order_provider=provider,
            state=unverified_state,
        )
    }
    res_unverified = unverified_tools["lookup_order"]("ORD-1001")
    assert res_unverified["status"] == "unverified"
    assert unverified_tools["list_my_orders"]()["status"] == "unverified"

    alice_claims = VerifiedCustomerClaims(
        customer_id="cust_alice", email="alice@example.com", exp=9_999_999_999
    )
    alice_state = ToolExecutionState()
    alice_tools = {
        fn.__name__: fn
        for fn in build_support_tools(
            db=db_session,
            claims=alice_claims,
            order_provider=provider,
            state=alice_state,
        )
    }

    ok_lookup = alice_tools["lookup_order"]("ord-1002")
    assert ok_lookup["status"] == "ok"
    assert ok_lookup["order"]["policy_flags"]["within_60m_cancellation_window"] is True

    forbidden_lookup = alice_tools["lookup_order"]("ORD-2001")
    assert forbidden_lookup["status"] == "unauthorized"

    my_orders = alice_tools["list_my_orders"]()
    assert my_orders["status"] == "ok"
    assert {o["order_id"] for o in my_orders["orders"]} == {"ORD-1001", "ORD-1002"}

    bob_claims = VerifiedCustomerClaims(
        customer_id="cust_bob", email="bob@example.com", exp=9_999_999_999
    )
    bob_state = ToolExecutionState()
    bob_tools = {
        fn.__name__: fn
        for fn in build_support_tools(
            db=db_session,
            claims=bob_claims,
            order_provider=provider,
            state=bob_state,
        )
    }
    bob_tools["lookup_order"]("ORD-2001")
    esc_res = bob_tools["escalate_to_human"](
        reason="refund_request",
        summary="Bob wants a refund on his $340 jacket.",
        priority="normal",
        order_id="ORD-2001",
    )
    assert esc_res["status"] == "escalated"
    assert esc_res["priority"] == "high"
    assert bob_state.escalated is True
    assert bob_state.escalation_priority == "high"
    assert bob_state.escalated_order_id == "ORD-2001"


def test_deterministic_safety_net_guardrails() -> None:
    state_human = ToolExecutionState()
    apply_deterministic_safety_net(
        user_message="Please let me speak to a human agent right now.",
        assistant_reply="How can I assist you today?",
        state=state_human,
    )
    assert state_human.escalated is True
    assert state_human.escalation_reason == "customer_requested_human"
    assert state_human.escalation_priority == "normal"

    state_refund = ToolExecutionState()
    apply_deterministic_safety_net(
        user_message="Can I get my money back?",
        assistant_reply="Good news! Your refund has been approved and will arrive soon.",
        state=state_refund,
    )
    assert state_refund.escalated is True
    assert state_refund.escalation_reason == "unauthorized_refund_promise_guard"
    assert state_refund.escalation_priority == "high"


def test_run_support_agent_manual_tool_loop(
    db_session: Session,
    isolated_customers: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = isolated_customers
    provider = MockOrderProvider()
    claims = VerifiedCustomerClaims(
        customer_id="cust_bob", email="bob@example.com", exp=9_999_999_999
    )

    turns = [
        SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
            function_calls=[SimpleNamespace(name="lookup_order", args={"order_id": "ORD-2001"})],
            text="",
        ),
        SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
            function_calls=[
                SimpleNamespace(
                    name="escalate_to_human",
                    args={
                        "reason": "high_value_refund",
                        "summary": "Refund request for ORD-2001 ($340.00).",
                        "priority": "normal",
                        "order_id": "ORD-2001",
                    },
                )
            ],
            text="",
        ),
        SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
            function_calls=[],
            text="Your refund request for ORD-2001 has been submitted for specialist approval.",
        ),
    ]

    class FakeModels:
        def __init__(self) -> None:
            self.idx = 0

        def generate_content(self, **kwargs: Any) -> Any:
            _ = kwargs
            out = turns[self.idx]
            self.idx += 1
            return out

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr("app.agent.decision.get_gemini_client", lambda: fake_client)

    result = run_support_agent(
        db=db_session,
        user_message="I want a refund for ORD-2001",
        conversation_summary=None,
        recent_messages=[],
        retrieved_chunks=[],
        claims=claims,
        order_provider=provider,
    )
    assert result.action == "escalate"
    assert result.escalation_priority == "high"
    assert result.escalated_order_id == "ORD-2001"
    assert "ORD-2001" in result.referenced_order_ids
    assert "submitted for specialist approval" in result.reply


def test_webhook_idempotency_replay_and_conflict(
    client: TestClient,
    api_headers: dict[str, str],
    db_session: Session,
    isolated_customers: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cust_a, _ = isolated_customers
    graph_invocations = 0

    class FakeGraph:
        def invoke(self, state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            nonlocal graph_invocations
            graph_invocations += 1
            cfg = config["configurable"]
            msg = append_message(
                cfg["db"],
                conversation_id=uuid.UUID(state["conversation_id"]),
                role="assistant",
                content="Hello! How can I help?",
                metadata={"intent": "smalltalk", "decision": "answer", "action": "reply"},
            )
            return {
                "intent": "smalltalk",
                "decision": "answer",
                "draft": "Hello! How can I help?",
                "assistant_message_id": str(msg.id),
                "sources": [],
                "retrieval_score": 0.0,
                "rewritten_query": state["message"],
            }

    monkeypatch.setattr("app.api.messages.get_support_graph", lambda: FakeGraph())

    idem_key = f"idem-{uuid.uuid4().hex[:12]}"
    payload = {"channel": "web", "customer_ref": cust_a, "message": "Hello there"}

    first = client.post(
        "/support/messages",
        headers={**api_headers, "Idempotency-Key": idem_key},
        json=payload,
    )
    assert first.status_code == 200
    assert graph_invocations == 1

    duplicate = client.post(
        "/support/messages",
        headers={**api_headers, "Idempotency-Key": idem_key},
        json=payload,
    )
    assert duplicate.status_code == 200
    assert duplicate.json() == first.json()
    assert graph_invocations == 1

    conflict = client.post(
        "/support/messages",
        headers={**api_headers, "Idempotency-Key": idem_key},
        json={"channel": "web", "customer_ref": cust_a, "message": "Different payload"},
    )
    assert conflict.status_code == 409

    conflict_audit = db_session.scalar(
        select(AuditLog).where(
            AuditLog.event_type == "idempotency_conflict",
            AuditLog.actor_ref == cust_a,
            AuditLog.outcome == "denied",
        )
    )
    assert conflict_audit is not None


def test_verified_refund_escalation_end_to_end(
    client: TestClient,
    api_headers: dict[str, str],
    db_session: Session,
    isolated_customers: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = isolated_customers
    bob_token = issue_verification_token(customer_id="cust_bob", email="bob@example.com")
    wf2_calls: list[dict[str, Any]] = []

    def fake_trigger_wf2(db: Session, **kwargs: Any) -> bool:
        _ = db
        wf2_calls.append(kwargs)
        return True

    monkeypatch.setattr(
        "app.agent.nodes._call_classifier_llm",
        lambda _prompt: ClassifierOutput(
            intent="action_request",
            action_type="refund",
            order_id="ORD-2001",
        ),
    )
    monkeypatch.setattr("app.agent.nodes.trigger_escalation_workflow", fake_trigger_wf2)

    res = client.post(
        "/support/messages",
        headers={**api_headers, "X-Verification-Token": bob_token},
        json={
            "channel": "telegram",
            "customer_ref": "tg_bob_123",
            "message": "Please refund order ORD-2001",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verified"] is True
    assert body["customer_id"] == "cust_bob"
    assert body["action"] == "escalate"
    assert body["escalation_priority"] == "high"
    assert body["escalated_order_id"] == "ORD-2001"
    assert body["approval_id"] is not None
    assert body["case_id"] is not None
    assert len(wf2_calls) == 1

    approval = db_session.get(Approval, uuid.UUID(body["approval_id"]))
    assert approval is not None
    assert approval.status == "pending"
    assert approval.order_id == "ORD-2001"

    case = db_session.get(SupportCase, uuid.UUID(body["case_id"]))
    assert case is not None
    assert case.priority == "high"
    assert case.workflow_triggered is True

    approval_audit = db_session.scalar(
        select(AuditLog).where(
            AuditLog.event_type == "approval_requested",
            AuditLog.actor_ref == "cust_bob",
            AuditLog.resource_id == body["approval_id"],
            AuditLog.outcome == "pending",
        )
    )
    assert approval_audit is not None


def test_failed_webhook_dead_letter_store_list_and_replay(
    client: TestClient,
    api_headers: dict[str, str],
    db_session: Session,
    isolated_customers: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = isolated_customers
    sample_payload = {
        "channel": "web",
        "customer_ref": "cust_retry",
        "message": "Track my shipment",
        "message_id": "msg-retry-001",
    }

    create_res = client.post(
        "/internal/failed-webhooks",
        headers=api_headers,
        json={
            "workflow_name": "Support AI - Inbound Message Router",
            "execution_id": "exec-42",
            "failed_node": "Call Support AI",
            "error_message": "504 Gateway Timeout",
            "payload": sample_payload,
        },
    )
    assert create_res.status_code == 201
    event_id = create_res.json()["id"]
    assert create_res.json()["status"] == "pending"

    list_res = client.get("/internal/failed-webhooks", headers=api_headers)
    assert list_res.status_code == 200
    assert any(item["id"] == event_id for item in list_res.json())

    replayed_calls: list[dict[str, Any]] = []

    def fake_post(
        self: httpx.Client,
        url: str,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        _ = self
        replayed_calls.append({"url": url, "json": json, "headers": headers})
        req = httpx.Request("POST", url)
        return httpx.Response(200, request=req, json={"action": "reply", "reply": "Replayed OK"})

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    replay_res = client.post(
        f"/internal/failed-webhooks/{event_id}/replay",
        headers=api_headers,
    )
    assert replay_res.status_code == 200
    assert replay_res.json()["status"] == "replayed"
    assert replay_res.json()["n8n_response"]["reply"] == "Replayed OK"
    assert len(replayed_calls) == 1
    assert replayed_calls[0]["json"] == sample_payload

    db_session.expire_all()
    db_record = db_session.get(FailedWebhookEvent, uuid.UUID(event_id))
    assert db_record is not None
    assert db_record.status == "replayed"
    assert db_record.replayed_at is not None

    missing_replay = client.post(
        f"/internal/failed-webhooks/{uuid.uuid4()}/replay",
        headers=api_headers,
    )
    assert missing_replay.status_code == 404
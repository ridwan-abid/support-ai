from types import SimpleNamespace
from typing import Any
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.nodes import classify_node, decide_node
from app.agent.state import ClassifierOutput, SupportState
from app.core.config import settings
from app.core.security import issue_verification_token
from app.db.models import Approval, SupportCase


def test_classifier_retry_once_then_escalate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def broken_classifier(_prompt: str) -> ClassifierOutput:
        nonlocal calls
        calls += 1
        raise ValueError("Invalid JSON from model")

    monkeypatch.setattr("app.agent.nodes._call_classifier_llm", broken_classifier)

    out = classify_node(
        {
            "customer_id": "cust_1",
            "conversation_id": str(uuid.uuid4()),
            "message": "Ambiguous input",
            "history": [],
            "step_count": 0,
        },
        config={},
    )
    assert calls == 2
    assert out["needs_human"] is True
    assert out["escalation_reason"] == "classifier_parse_failure"


def test_angry_and_human_triggers_bypass_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    def should_not_call(_prompt: str) -> ClassifierOutput:
        raise AssertionError("Classifier LLM should not be called on deterministic triggers")

    monkeypatch.setattr("app.agent.nodes._call_classifier_llm", should_not_call)

    human_out = classify_node(
        {
            "customer_id": "cust_1",
            "conversation_id": str(uuid.uuid4()),
            "message": "Please let me talk to a human agent",
            "history": [],
            "step_count": 0,
        },
        config={},
    )
    assert human_out["needs_human"] is True
    assert human_out["escalation_reason"] == "customer_requested_human"

    legal_out = classify_node(
        {
            "customer_id": "cust_1",
            "conversation_id": str(uuid.uuid4()),
            "message": "This is a scam and I am contacting my lawyer for a chargeback!",
            "history": [],
            "step_count": 0,
        },
        config={},
    )
    assert legal_out["needs_human"] is True
    assert legal_out["escalation_reason"] == "angry_or_legal_language"


def test_hard_step_limit_forces_escalation() -> None:
    out = decide_node(
        {
            "customer_id": "cust_1",
            "conversation_id": str(uuid.uuid4()),
            "message": "Loop test",
            "step_count": settings.max_graph_steps,
            "needs_human": False,
        },
        config={},
    )
    assert out["decision"] == "escalate"
    assert out["needs_human"] is True
    assert out["escalation_reason"] == "max_graph_steps_reached"


def test_order_status_unverified_clarifies_and_verified_answers(
    client: TestClient,
    api_headers: dict[str, str],
    isolated_customers: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = isolated_customers

    monkeypatch.setattr(
        "app.agent.nodes._call_classifier_llm",
        lambda _prompt: ClassifierOutput(intent="order_status", order_id="ORD-1001"),
    )

    class FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            config = kwargs.get("config")
            if getattr(config, "response_mime_type", None) == "application/json":
                return SimpleNamespace(
                    parsed=None,
                    text='{"grounded": true, "unsupported_claims": []}',
                )
            return SimpleNamespace(
                parsed=None,
                text="Order ORD-1001 is SHIPPED via UPS with tracking 1Z999AA10123456784.",
            )

    monkeypatch.setattr(
        "app.agent.nodes.get_gemini_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )

    # 1. Unverified -> clarify (NOT escalate)
    r_unverified = client.post(
        "/support/messages",
        headers=api_headers,
        json={"customer_ref": "cust_alice", "message": "Where is order ORD-1001?"},
    )
    assert r_unverified.status_code == 200
    b1 = r_unverified.json()
    assert b1["decision"] == "clarify"
    assert b1["action"] == "reply"

    # 2. Verified -> lookup_order succeeds -> answer
    alice_token = issue_verification_token("cust_alice", "alice@example.com")
    r_verified = client.post(
        "/support/messages",
        headers={**api_headers, "X-Verification-Token": alice_token},
        json={
            "customer_ref": "cust_alice",
            "conversation_id": b1["conversation_id"],
            "message": "Where is order ORD-1001?",
        },
    )
    assert r_verified.status_code == 200
    b2 = r_verified.json()
    assert b2["decision"] == "answer"
    assert "SHIPPED" in b2["reply"]


def test_refund_request_hitl_interrupt_and_resume_workflow(
    client: TestClient,
    api_headers: dict[str, str],
    db_session: Session,
    isolated_customers: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = isolated_customers
    workflow2_calls: list[dict[str, Any]] = []

    def fake_trigger_wf2(db: Session, **kwargs: Any) -> bool:
        _ = db
        workflow2_calls.append(kwargs)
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

    bob_token = issue_verification_token("cust_bob", "bob@example.com")

    # 1. Customer requests a refund -> creates pending Approval + open SupportCase + triggers Workflow 2
    res = client.post(
        "/support/messages",
        headers={**api_headers, "X-Verification-Token": bob_token},
        json={
            "customer_ref": "cust_bob",
            "message": "Please refund my order ORD-2001.",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["action"] == "escalate"
    assert body["approval_id"] is not None
    assert body["case_id"] is not None
    assert len(workflow2_calls) == 1
    assert workflow2_calls[0]["escalation_priority"] == "high"  # $340 > $250

    approval_uuid = uuid.UUID(body["approval_id"])
    approval_row = db_session.get(Approval, approval_uuid)
    assert approval_row is not None
    assert approval_row.status == "pending"
    assert approval_row.action_type == "refund"
    assert approval_row.order_id == "ORD-2001"

    case_row = db_session.scalar(
        select(SupportCase).where(SupportCase.id == uuid.UUID(body["case_id"]))
    )
    assert case_row is not None
    assert case_row.workflow_triggered is True

    # 2. Human manager approves via POST /approvals/{id}/resolve -> resumes LangGraph checkpoint
    resolve_res = client.post(
        f"/approvals/{approval_uuid}/resolve",
        headers=api_headers,
        json={
            "decision": "approved",
            "reviewed_by": "lead_agent_sarah",
            "reviewer_note": "Full refund issued to original card.",
        },
    )
    assert resolve_res.status_code == 200
    resolved_body = resolve_res.json()
    assert resolved_body["approval"]["status"] == "approved"
    assert "approved" in resolved_body["resumed_reply"].lower()
    assert "Full refund issued to original card." in resolved_body["resumed_reply"]

    # 3. Resolving the same approval a second time returns 409 Conflict
    duplicate_resolve = client.post(
        f"/approvals/{approval_uuid}/resolve",
        headers=api_headers,
        json={
            "decision": "approved",
            "reviewed_by": "lead_agent_sarah",
        },
    )
    assert duplicate_resolve.status_code == 409
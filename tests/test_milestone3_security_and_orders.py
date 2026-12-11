import time
from collections.abc import Iterator

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.security import (
    decode_verification_token,
    issue_verification_token,
)
from app.db.models import AuditLog, Customer
from app.db.session import SessionLocal
from app.orders.store_provider import StoreApiOrderProvider


@pytest.fixture
def cleanup_seeded_customers() -> Iterator[None]:
    """Ensure seeded order customer IDs (cust_alice, cust_bob) are cleaned after verify tests."""
    yield
    with SessionLocal() as db:
        db.execute(delete(Customer).where(Customer.id.in_(["cust_alice", "cust_bob"])))
        db.commit()


def test_api_key_required_across_protected_endpoints(client: TestClient) -> None:
    # Missing X-API-Key
    r_msg = client.post("/support/messages", json={"customer_ref": "c1", "message": "Hi"})
    assert r_msg.status_code == 401

    r_verify = client.post(
        "/customers/verify", json={"order_id": "ORD-1001", "email": "alice@example.com"}
    )
    assert r_verify.status_code == 401

    r_order = client.get("/orders/ORD-1001")
    assert r_order.status_code == 401

    r_internal = client.get("/internal/failed-webhooks")
    assert r_internal.status_code == 401

    # Wrong X-API-Key
    r_wrong = client.get("/orders/ORD-1001", headers={"X-API-Key": "wrong-key"})
    assert r_wrong.status_code == 401


def test_verification_token_issue_decode_tamper_and_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = issue_verification_token(customer_id="cust_alice", email="alice@example.com")
    claims = decode_verification_token(token)
    assert claims.customer_id == "cust_alice"
    assert claims.email == "alice@example.com"

    # Malformed token
    with pytest.raises(HTTPException) as exc_malformed:
        decode_verification_token("not-a-valid-token")
    assert exc_malformed.value.status_code == 401

    # Tampered signature
    encoded_part, sig_part = token.split(".")
    tampered = f"{encoded_part}.{'A' * len(sig_part)}"
    with pytest.raises(HTTPException) as exc_sig:
        decode_verification_token(tampered)
    assert exc_sig.value.status_code == 401

    # Expired token
    future_time = claims.exp + 10
    monkeypatch.setattr(time, "time", lambda: future_time)
    with pytest.raises(HTTPException) as exc_exp:
        decode_verification_token(token)
    assert exc_exp.value.status_code == 401
    assert "expired" in exc_exp.value.detail.lower()


def test_customer_verify_and_order_ownership_checks(
    client: TestClient,
    api_headers: dict[str, str],
    db_session: Session,
    isolated_customers: tuple[str, str],
    cleanup_seeded_customers: None,
) -> None:
    _ = (isolated_customers, cleanup_seeded_customers)

    # 1. Wrong email for ORD-1001 -> 403 + audit log denied
    bad_verify = client.post(
        "/customers/verify",
        headers=api_headers,
        json={"order_id": "ORD-1001", "email": "attacker@example.com"},
    )
    assert bad_verify.status_code == 403

    denied_audit = db_session.scalar(
        select(AuditLog).where(
            AuditLog.event_type == "customer_verification",
            AuditLog.actor_ref == "attacker@example.com",
            AuditLog.outcome == "denied",
        )
    )
    assert denied_audit is not None

    # 2. Valid credentials (case/whitespace normalized) -> 200 + token
    good_verify = client.post(
        "/customers/verify",
        headers=api_headers,
        json={"order_id": " ord-1001 ", "email": " ALICE@EXAMPLE.COM "},
    )
    assert good_verify.status_code == 200
    verify_body = good_verify.json()
    assert verify_body["verified"] is True
    assert verify_body["customer_id"] == "cust_alice"
    alice_token: str = verify_body["verification_token"]

    # 3. GET /orders/ORD-1001 without verification token -> 401
    unverified_order = client.get("/orders/ORD-1001", headers=api_headers)
    assert unverified_order.status_code == 401

    # 4. GET /orders/ORD-1001 with Alice's token -> 200
    alice_order = client.get(
        "/orders/ORD-1001",
        headers={**api_headers, "X-Verification-Token": alice_token},
    )
    assert alice_order.status_code == 200
    assert alice_order.json()["order_id"] == "ORD-1001"
    assert alice_order.json()["status"] == "SHIPPED"

    # 5. Cross-customer IDOR: Alice tries to read Bob's ORD-2001 -> 403
    idor_attempt = client.get(
        "/orders/ORD-2001",
        headers={**api_headers, "X-Verification-Token": alice_token},
    )
    assert idor_attempt.status_code == 403

    idor_audit = db_session.scalar(
        select(AuditLog).where(
            AuditLog.event_type == "order_access",
            AuditLog.actor_ref == "cust_alice",
            AuditLog.resource_id == "ORD-2001",
            AuditLog.outcome == "denied",
        )
    )
    assert idor_audit is not None
    assert idor_audit.details["reason"] == "ownership_mismatch"

    # 6. Non-existent order -> 404
    missing_order = client.get(
        "/orders/ORD-9999",
        headers={**api_headers, "X-Verification-Token": alice_token},
    )
    assert missing_order.status_code == 404


def test_store_api_order_provider_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(self: httpx.Client, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
        _ = (self, headers)
        request = httpx.Request("GET", url)
        if url.endswith("/ORD-500"):
            return httpx.Response(
                200,
                request=request,
                json={
                    "order_number": "ord-500",
                    "fulfillment_status": "fulfilled",
                    "grand_total": 149.50,
                    "currency": "USD",
                    "created_at": "2026-12-08T10:00:00+00:00",
                    "customer": {
                        "id": "cust_500",
                        "email": "Sam@Example.com",
                        "full_name": "Sam Lee",
                    },
                    "shipping": {"formatted_address": "10 Main St, Austin, TX"},
                    "shipment": {
                        "carrier": "USPS",
                        "tracking_code": "9400111899",
                        "eta_date": "2026-12-11",
                    },
                    "line_items": [
                        {"sku": "VG-01", "title": "Trail Pack", "qty": 1, "price": 149.50}
                    ],
                },
            )
        return httpx.Response(404, request=request)

    monkeypatch.setattr(httpx.Client, "get", fake_get)

    provider = StoreApiOrderProvider(base_url="https://store.example.test", api_token="secret")
    order = provider.get_order("ord-500")
    assert order is not None
    assert order.order_id == "ORD-500"
    assert order.status == "SHIPPED"
    assert order.customer_email == "sam@example.com"
    assert order.carrier == "USPS"
    assert len(order.items) == 1

    assert provider.get_order("ORD-MISSING") is None
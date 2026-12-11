from collections.abc import Iterator
from datetime import datetime, timezone
import uuid

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
import pytest
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.agent.graph import set_checkpointer_override
from app.core.config import settings
from app.db.models import (
    Approval,
    AuditLog,
    Customer,
    FailedWebhookEvent,
    IdempotencyRecord,
    SupportCase,
)
from app.db.session import SessionLocal
from app.main import app
from app.orders.provider import MockOrderProvider, get_order_provider


@pytest.fixture
def api_headers() -> dict[str, str]:
    return {"X-API-Key": settings.n8n_api_key}


@pytest.fixture
def db_session() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def client() -> Iterator[TestClient]:
    fresh_provider = MockOrderProvider()
    app.dependency_overrides[get_order_provider] = lambda: fresh_provider
    set_checkpointer_override(InMemorySaver())
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        set_checkpointer_override(None)


@pytest.fixture
def isolated_customers() -> Iterator[tuple[str, str]]:
    started_at = datetime.now(timezone.utc)
    cust_a = f"test_cust_a_{uuid.uuid4().hex[:8]}"
    cust_b = f"test_cust_b_{uuid.uuid4().hex[:8]}"

    yield cust_a, cust_b

    with SessionLocal() as db:
        db.execute(delete(Customer).where(Customer.id.in_([cust_a, cust_b])))
        db.execute(delete(SupportCase).where(SupportCase.created_at >= started_at))
        db.execute(delete(Approval).where(Approval.created_at >= started_at))
        db.execute(delete(AuditLog).where(AuditLog.created_at >= started_at))
        db.execute(delete(IdempotencyRecord).where(IdempotencyRecord.created_at >= started_at))
        db.execute(delete(FailedWebhookEvent).where(FailedWebhookEvent.created_at >= started_at))
        db.commit()
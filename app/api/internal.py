import uuid
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import require_api_key
from app.db.models import FailedWebhookEvent, utcnow
from app.db.session import get_db

router = APIRouter(
    prefix="/internal/failed-webhooks",
    tags=["Internal Replay"],
    dependencies=[Depends(require_api_key)],
)

class FailedWebhookCreate(BaseModel):
    workflow_name: str = Field(..., min_length=1, max_length=128)
    execution_id: str | None = Field(default=None, max_length=64)
    failed_node: str | None = Field(default=None, max_length=128)
    error_message: str = Field(..., min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)

@router.post("", status_code=status.HTTP_201_CREATED)
def store_failed_webhook(
    body: FailedWebhookCreate,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    record = FailedWebhookEvent(
        workflow_name=body.workflow_name,
        execution_id=body.execution_id,
        failed_node=body.failed_node,
        error_message=body.error_message,
        payload=body.payload,
        status="pending",
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"id": str(record.id), "status": record.status}


@router.get("")
def list_failed_webhooks(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    stmt = (
        select(FailedWebhookEvent)
        .order_by(FailedWebhookEvent.created_at.desc())
        .limit(50)
    )
    rows = list(db.scalars(stmt).all())
    return [
        {
            "id": str(r.id),
            "workflow_name": r.workflow_name,
            "failed_node": r.failed_node,
            "error_message": r.error_message,
            "status": r.status,
            "payload": r.payload,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.post("/{event_id}/replay")
def replay_failed_webhook(
    event_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    record = db.get(FailedWebhookEvent, event_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Failed webhook event not found.",
        )


    with httpx.Client(timeout=25.0) as client:
        resp = client.post(
            settings.n8n_inbound_webhook_url,
            json=record.payload,
            headers={"X-Webhook-Secret": settings.n8n_webhook_secret},
        )
        resp.raise_for_status()

    record.status = "replayed"
    record.replayed_at = utcnow()
    db.commit()
    return {"id": str(record.id), "status": "replayed", "n8n_response": resp.json()}
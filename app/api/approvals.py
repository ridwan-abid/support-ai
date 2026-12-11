from datetime import datetime
from typing import Any, Literal
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from langgraph.types import Command
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agent.graph import get_support_graph
from app.core.config import settings
from app.core.security import require_api_key
from app.db.models import Approval
from app.db.repository import (
    ApprovalAlreadyResolvedError,
    ApprovalNotFoundError,
    get_approval,
    list_approvals,
    resolve_approval_record,
    write_audit_log,
)
from app.db.session import get_db
from app.orders.base import OrderProvider
from app.orders.provider import get_order_provider

router = APIRouter(
    prefix="/approvals",
    tags=["Approvals"],
    dependencies=[Depends(require_api_key)],
)


class ApprovalRead(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    thread_id: str
    customer_id: str
    order_id: str | None
    action_type: str
    proposed_details: dict[str, Any]
    status: str
    reviewed_by: str | None
    reviewer_note: str | None
    created_at: datetime
    resolved_at: datetime | None


class ApprovalResolveRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    reviewed_by: str = Field(..., min_length=1, max_length=128)
    reviewer_note: str | None = Field(default=None, max_length=1000)


class ApprovalResolveResponse(BaseModel):
    approval: ApprovalRead
    resumed_reply: str
    conversation_id: uuid.UUID


def _to_read(row: Approval) -> ApprovalRead:
    return ApprovalRead(
        id=row.id,
        conversation_id=row.conversation_id,
        thread_id=row.thread_id,
        customer_id=row.customer_id,
        order_id=row.order_id,
        action_type=row.action_type,
        proposed_details=row.proposed_details or {},
        status=row.status,
        reviewed_by=row.reviewed_by,
        reviewer_note=row.reviewer_note,
        created_at=row.created_at,
        resolved_at=row.resolved_at,
    )


@router.get("", response_model=list[ApprovalRead])
def get_approvals_list(
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> list[ApprovalRead]:
    rows = list_approvals(db, status_filter=status_filter)
    return [_to_read(r) for r in rows]


@router.get("/{approval_id}", response_model=ApprovalRead)
def get_approval_detail(
    approval_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> ApprovalRead:
    row = get_approval(db, approval_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval {approval_id} not found.",
        )
    return _to_read(row)


@router.post("/{approval_id}/resolve", response_model=ApprovalResolveResponse)
def resolve_approval(
    approval_id: uuid.UUID,
    body: ApprovalResolveRequest,
    db: Session = Depends(get_db),
    order_provider: OrderProvider = Depends(get_order_provider),
) -> ApprovalResolveResponse:
    """Approve or reject a pending action and resume the interrupted LangGraph thread."""
    try:
        approval = resolve_approval_record(
            db,
            approval_id=approval_id,
            decision=body.decision,
            reviewed_by=body.reviewed_by.strip(),
            reviewer_note=body.reviewer_note.strip() if body.reviewer_note else None,
        )
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ApprovalAlreadyResolvedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    write_audit_log(
        db,
        event_type="approval_resolved",
        actor_ref=body.reviewed_by.strip(),
        resource_type="approval",
        resource_id=str(approval.id),
        outcome=body.decision,
        details={
            "conversation_id": str(approval.conversation_id),
            "order_id": approval.order_id,
            "action_type": approval.action_type,
        },
    )

    graph = get_support_graph()
    graph_config: RunnableConfig = {
        "configurable": {
            "thread_id": approval.thread_id,
            "db": db,
            "order_provider": order_provider,
        },
        "recursion_limit": settings.graph_recursion_limit,
    }

    resumed_state = graph.invoke(
        Command(
            resume={
                "decision": body.decision,
                "reviewed_by": body.reviewed_by.strip(),
                "reviewer_note": body.reviewer_note,
            }
        ),
        config=graph_config,
    )

    resumed_reply = str(
        resumed_state.get("draft")
        or f"Your request has been {body.decision} by a support specialist."
    )

    return ApprovalResolveResponse(
        approval=_to_read(approval),
        resumed_reply=resumed_reply,
        conversation_id=approval.conversation_id,
    )



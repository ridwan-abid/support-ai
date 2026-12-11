import hashlib
import json
import uuid
from typing import Any, Literal

from pydantic import ValidationError
from sqlalchemy import select, func
from sqlalchemy.orm import Session, selectinload

from app.agent.summarizer import ConversationSummary
from app.db.models import (
    Approval,  # [M4 ADDED]
    AuditLog,
    Conversation,
    Customer,
    IdempotencyRecord,
    Message,
    SupportCase,  # [M4 ADDED]
    utcnow,
)
from app.core.config import settings

class ConversationNotFoundError(Exception):
    pass


class ConversationAccessError(Exception):
    pass


class ApprovalNotFoundError(Exception):  # [M4 ADDED]
    pass


class ApprovalAlreadyResolvedError(Exception):  # [M4 ADDED]
    pass


def parse_summary(raw_summary: dict[str,Any] | None) -> ConversationSummary | None:
    if not raw_summary:
        return None
    try:
        return ConversationSummary.model_validate(raw_summary)
    except ValidationError:
        return None


def get_or_create_customer(
        db: Session,
        customer_id: str,
        email: str | None = None,
        name: str | None = None,
) -> Customer:
    customer = db.get(Customer, customer_id)
    if customer is None:
        customer = Customer(id=customer_id, email=email, name=name)
        db.add(customer)
        db.commit()
        db.refresh(customer)
    return customer

def get_or_create_conversation(
    db: Session,
    customer_id: str,
    conversation_id: uuid.UUID | None = None,
    title: str | None = None,
) -> Conversation:
    if conversation_id is None:
        conversation = Conversation(customer_id=customer_id, title=title)
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        return conversation
    conversation = db.get(Conversation,conversation_id)
    if conversation is None:
        raise ConversationNotFoundError(f"Conversation {conversation_id} not found.")
    if conversation.customer_id != customer_id:
        raise ConversationAccessError("Customer does not own this conversation.")
    return conversation


def append_message(
        db: Session,
        conversation_id: uuid.UUID,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        metadata_json = metadata or {}
    )
    db.add(message)
    conversation = db.get(Conversation, conversation_id)
    if conversation is not None:
        conversation.updated_at = utcnow()

    db.commit()
    db.refresh(message)
    return message


def count_messages(db: Session, conversation_id: uuid.UUID) -> int:
    stmt = select(func.count(Message.id)).where(Message.conversation_id == conversation_id)
    return int(db.scalar(stmt) or 0)


def get_recent_messages(
        db: Session,
        conversation_id: uuid.UUID,
        limit: int,
) -> list[Message]:
    """Return up to `limit` most recent messages in chronological order."""
    if limit <= 0:
        return []
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )
    rows = list(db.scalars(stmt).all())
    rows.reverse()
    return rows


def update_conversation_summary(
        db: Session,
        conversation_id: uuid.UUID,
        summary: ConversationSummary,
) -> None:
    conversation = db.get(Conversation, conversation_id)
    if conversation is not None:
        conversation.summary = summary.model_dump()
        conversation.updated_at = utcnow()
        db.commit()


def get_authorized_conversation(
        db:Session,
        conversation_id: uuid.UUID,
        customer_id: str,
) -> Conversation:
    stmt = (
        select(Conversation)
        .options(selectinload(Conversation.messages))
        .where(Conversation.id == conversation_id)
    )
    conversation = db.scalar(stmt)
    if conversation is None:
        raise ConversationNotFoundError(f"Conversation {conversation_id} not found.")
    if conversation.customer_id != customer_id:
        raise ConversationAccessError("Customer is not authorized to view this conversation.")
    return conversation




def compute_request_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of an incoming JSON request body."""
    canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()

def get_idempotency_record(
    db: Session,
    idempotency_key: str,
) -> IdempotencyRecord | None:
    return db.get(IdempotencyRecord, idempotency_key)

def save_idempotency_record(
    db: Session,
    *,
    idempotency_key: str,
    endpoint: str,
    request_hash: str,
    status_code: int,
    response_body: dict[str, Any],
) -> IdempotencyRecord:
    record = IdempotencyRecord(
        idempotency_key=idempotency_key,
        endpoint=endpoint,
        request_hash=request_hash,
        status_code=status_code,
        response_body=response_body,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record

def write_audit_log(
    db: Session,
    *,
    event_type: str,
    actor_ref: str,
    outcome: str,
    resource_type: str | None = None,
    resource_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    """Persist an append-only security/access audit event."""
    entry = AuditLog(
        event_type=event_type,
        actor_ref=actor_ref,
        resource_type=resource_type,
        resource_id=resource_id,
        outcome=outcome,
        details=details or {},
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry

def count_consecutive_low_retrievals(db: Session, conversation_id: uuid.UUID) -> int:
    """Count trailing assistant turns in this conversation that failed policy retrieval."""
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id, Message.role == "assistant")
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(5)
    )
    streak = 0
    for msg in db.scalars(stmt).all():
        meta = msg.metadata_json or {}
        if meta.get("intent") == "policy_question":
            conf = float(meta.get("confidence", 0))
            if conf < settings.retreival_score_threshold:
                streak += 1
                continue
        break
    return streak

def create_support_case(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    customer_id: str,
    reason: str,
    summary: str,
    priority: str = "normal",
    order_id: str | None = None,
    status: str = "open",
) -> SupportCase:
    case = SupportCase(
        conversation_id=conversation_id,
        customer_id=customer_id,
        order_id=order_id,
        reason=reason,
        priority=priority,
        summary=summary,
        status=status,
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return case

def mark_support_case_triggered(
    db: Session,
    case_id: uuid.UUID,
    triggered: bool = True,
) -> None:
    case = db.get(SupportCase, case_id)
    if case is not None:
        case.workflow_triggered = triggered
        db.commit()

def close_open_support_cases(db: Session, conversation_id: uuid.UUID) -> None:
    stmt = select(SupportCase).where(
        SupportCase.conversation_id == conversation_id,
        SupportCase.status.in_(["open", "pending_approval"]),
    )
    now = utcnow()
    for case in db.scalars(stmt).all():
        case.status = "resolved"
        case.resolved_at = now
    db.commit()

def get_or_create_pending_approval(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    thread_id: str,
    turn_message_id: str | None,
    customer_id: str,
    action_type: str,
    order_id: str | None,
    proposed_details: dict[str, Any],
) -> tuple[Approval, bool]:
    """Idempotently find or create a pending approval row (safe across LangGraph resume)."""
    stmt = select(Approval).where(
        Approval.thread_id == thread_id,
        Approval.action_type == action_type,
    )
    if turn_message_id:
        stmt = stmt.where(Approval.turn_message_id == turn_message_id)
    else:
        stmt = stmt.where(Approval.status == "pending")

    existing = db.scalar(stmt.order_by(Approval.created_at.desc()))
    if existing is not None:
        return existing, False
    
    approval = Approval(
        conversation_id=conversation_id,
        thread_id=thread_id,
        turn_message_id=turn_message_id,
        customer_id=customer_id,
        order_id=order_id,
        action_type=action_type,
        proposed_details=proposed_details,
        status="pending",
    )
    db.add(approval)
    db.commit()
    db.refresh(approval)
    return approval, True

def get_approval(db: Session, approval_id: uuid.UUID) -> Approval | None:
    return db.get(Approval, approval_id)

def list_approvals(
    db: Session,
    status_filter: str | None = None,
    limit: int = 50,
) -> list[Approval]:
    stmt = select(Approval).order_by(Approval.created_at.desc()).limit(limit)
    if status_filter:
        stmt = stmt.where(Approval.status == status_filter)
    return list(db.scalars(stmt).all())

def resolve_approval_record(
    db: Session,
    *,
    approval_id: uuid.UUID,
    decision: Literal["approved", "rejected"],
    reviewed_by: str,
    reviewer_note: str | None = None,
) -> Approval:
    approval = db.get(Approval, approval_id)
    if approval is None:
        raise ApprovalNotFoundError(f"Approval {approval_id} not found.")
    if approval.status != "pending":
        raise ApprovalAlreadyResolvedError(
            f"Approval {approval_id} is already '{approval.status}'."
        )
    approval.status = decision
    approval.reviewed_by = reviewed_by
    approval.reviewer_note = reviewer_note
    approval.resolved_at = utcnow()
    db.commit()
    db.refresh(approval)
    return approval
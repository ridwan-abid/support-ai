import uuid
from typing import Any, Literal
import logging

from fastapi import APIRouter, Depends, HTTPException, status, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session

from app.agent.graph import get_support_graph  # [M4 ADDED]
from app.agent.decision import SupportAgentOutput, run_support_agent
from app.core.config import settings
from app.agent.query_rewriter import rewrite_query
from app.db.session import get_db
from app.agent.tools import EscalationPriority
from app.db.repository import (
    get_or_create_customer,
    get_or_create_conversation,
    ConversationNotFoundError,
    ConversationAccessError,
    parse_summary,
    count_messages,
    get_recent_messages,
    append_message,
    update_conversation_summary,
    compute_request_hash,
    get_idempotency_record,
    save_idempotency_record,
    write_audit_log,
    count_consecutive_low_retrievals,  # [M4 ADDED]
    create_support_case,  # [M4 ADDED]
    mark_support_case_triggered,  # [M4 ADDED]
)
from app.agent.state import DecisionType, IntentType
from app.core.security import (
    VerifiedCustomerClaims,
    decode_verification_token,
    require_api_key,
)
from app.rag.retriever import retrieve_relevant_chunks
from app.agent.rag_responder import SourceCitation
from app.agent.summarizer import summarize_conversation
from app.orders.base import OrderProvider  
from app.orders.provider import get_order_provider  
from app.rag.rerank import RetrievedChunk  
from app.workflows.notifier import trigger_escalation_workflow



router = APIRouter(prefix="/support", tags=["Support"], dependencies=[Depends(require_api_key)])
logger = logging.getLogger(__name__)

ERROR_FALLBACK_ANSWER = (
    "I'm sorry, I ran into a temporary issue processing your request. "
    "Please try again in a moment."
)


class MessageCreateRequest(BaseModel):
    channel: str = Field(default="web", min_length=1, max_length=32)  # [M3 ADDED]
    customer_ref: str | None = Field(default=None, min_length=1, max_length=64)  # [M3 ADDED]
    customer_id: str | None = Field(default=None, min_length=1, max_length=64)
    text: str | None = Field(default=None, max_length=4000)
    message: str = Field(..., min_length=1, max_length=4000)
    message_id: str | None = Field(default=None, max_length=128)  # [M3 ADDED]
    conversation_id: uuid.UUID | None = None
    verification_token: str | None = None  # [M3 ADDED]

    @model_validator(mode="after")  # [M3 ADDED]
    def ensure_customer_identifier(self) -> "MessageCreateRequest":
        resolved = (self.customer_ref or self.customer_id or "").strip()
        if not resolved:
            raise ValueError("Either 'customer_ref' or 'customer_id' must be provided.")
        self.customer_ref = resolved

        resolved_text = (self.text or self.message or "").strip()
        if not resolved_text:
            raise ValueError("Either 'text' or 'message' must be non-empty.")
        self.text = resolved_text
        self.message = resolved_text
        return self

class MessageCreateResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    status: Literal["ok", "error"] = "ok"
    action: Literal["reply", "escalate"]  # [M3 ADDED] Branching signal for n8n
    decision: DecisionType = "answer"  # [M4 ADDED] Explicit graph decision (answer | clarify | escalate)
    intent: IntentType | None = None  # [M4 ADDED] Classified customer intent
    reply: str  # [M3 ADDED] Primary customer-facing message
    answer: str  # Kept in sync with reply for backward compatibility
    escalation_reason: str | None = None  # [M3 ADDED]
    escalation_summary: str | None = None  # [M3 ADDED]
    escalation_priority: EscalationPriority | None = None  # [M3 ADDED]
    escalated_order_id: str | None = None  # [M3 ADDED]
    case_id: str | None = None  # [M4 ADDED] Created support_cases row ID on escalation
    approval_id: str | None = None  # [M4 ADDED] Created approvals row ID when HITL paused
    verified: bool  # [M3 ADDED]
    customer_id: str | None = None  # [M3 ADDED]
    sources: list[SourceCitation] = Field(default_factory=list[SourceCitation])
    confidence: float = 0.0
    rewritten_query: str


def _extract_cited_sources(  # [M3 ADDED]
    reply_text: str,
    retrieved: list[RetrievedChunk],
) -> list[SourceCitation]:
    lower_reply = reply_text.lower()
    cited: list[SourceCitation] = []
    seen: set[tuple[str, str]] = set()
    for chunk in retrieved:
        tag = f"[{chunk.document} - {chunk.section}]".lower()
        key = (chunk.document, chunk.section)
        if tag in lower_reply and key not in seen:
            seen.add(key)
            cited.append(
                SourceCitation(
                    document=chunk.document,
                    section=chunk.section,
                    score=chunk.final_score,
                )
            )
    return cited



@router.post("/messages", response_model=MessageCreateResponse)
def post_support_message(
    payload: MessageCreateRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_verification_token: str | None = Header(default=None, alias="X-Verification-Token"),
    db: Session = Depends(get_db),
    order_provider: OrderProvider = Depends(get_order_provider),
) -> MessageCreateResponse | JSONResponse:
    actor_ref = payload.customer_ref or payload.customer_id or "unknown"

    # 1. Webhook Idempotency Deduplication
    effective_idem_key = (idempotency_key or payload.message_id or "").strip() or None
    request_hash = compute_request_hash(payload.model_dump(mode="json"))

    if effective_idem_key is not None:
        existing_record = get_idempotency_record(db, effective_idem_key)
        if existing_record is not None:
            if existing_record.request_hash != request_hash:
                write_audit_log(
                    db,
                    event_type="idempotency_conflict",
                    actor_ref=actor_ref,
                    resource_type="endpoint",
                    resource_id="/support/messages",
                    outcome="denied",
                    details={"idempotency_key": effective_idem_key},
                )
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency-Key was already used with a different request payload.",
                )
            return JSONResponse(
                status_code=existing_record.status_code,
                content=existing_record.response_body,
            )

    # 2. Decode Signed Customer Verification Token
    raw_token = (x_verification_token or payload.verification_token or "").strip() or None
    claims: VerifiedCustomerClaims | None = None
    if raw_token is not None:
        claims = decode_verification_token(raw_token)
        get_or_create_customer(db, customer_id=claims.customer_id, email=claims.email)

    effective_customer_id = claims.customer_id if claims is not None else actor_ref
    get_or_create_customer(db, customer_id=effective_customer_id)

    try:
        conversation = get_or_create_conversation(
            db,
            customer_id=effective_customer_id,
            conversation_id=payload.conversation_id,
            title=payload.message[:80],
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ConversationAccessError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    # 3. Load bounded history, summary, and prior failed retrieval streak before appending user turn
    current_summary = parse_summary(conversation.summary)
    messages_per_cycle = settings.summary_every_n_turns * 2
    existing_count = count_messages(db, conversation.id)
    unsummarized_count = existing_count % messages_per_cycle
    tail_limit = min(unsummarized_count, settings.max_history_messages)

    prior_messages = get_recent_messages(db, conversation_id=conversation.id, limit=tail_limit)
    prior_failed_retrievals = count_consecutive_low_retrievals(db, conversation.id)

    user_msg = append_message(
        db,
        conversation_id=conversation.id,
        role="user",
        content=payload.message,
        metadata={"channel": payload.channel},
    )

    # --- [M4 EDITED] 4. Execute LangGraph State Machine ---
    thread_id = f"{conversation.id}:{user_msg.id}"
    initial_state: SupportState = {
        "customer_id": effective_customer_id,
        "conversation_id": str(conversation.id),
        "message": payload.message,
        "history": [{"role": m.role, "content": m.content} for m in prior_messages],
        "intent": None,
        "order_data": None,
        "retrieved": [],
        "retrieval_score": None,
        "draft": None,
        "needs_human": False,
        "escalation_reason": None,
        "verified": claims is not None,
        "customer_email": claims.email if claims is not None else None,
        "channel": payload.channel,
        "turn_message_id": str(user_msg.id),
        "summary": current_summary.model_dump() if current_summary is not None else None,
        "prior_failed_retrievals": prior_failed_retrievals,
        "draft_attempts": 0,
        "step_count": 0,
        "referenced_order_ids": [],
    }

    graph_config = {
        "configurable": {
            "thread_id": thread_id,
            "db": db,
            "order_provider": order_provider,
        },
        "recursion_limit": settings.graph_recursion_limit,
    }

    try:
        graph = get_support_graph()
        result: dict[str, Any] = graph.invoke(initial_state, config=graph_config)

        # Handle HITL interrupt() pause from propose_action_node
        if "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            intr_val = interrupts[0].value if interrupts else {}
            approval_id = str(intr_val.get("approval_id", ""))
            case_id = str(intr_val.get("case_id", ""))
            action_type = str(intr_val.get("action_type", "request")).replace("_", " ")
            order_id = intr_val.get("order_id")
            priority = str(intr_val.get("priority", "normal"))
            summary_note = str(intr_val.get("summary", ""))

            pending_reply = (
                f"Your {action_type} request"
                f"{f' for order {order_id}' if order_id else ''} has been submitted "
                f"for human specialist approval (Approval ID: {approval_id}). "
                "We will update you as soon as it is reviewed."
            )
            assistant_msg = append_message(
                db,
                conversation_id=conversation.id,
                role="assistant",
                content=pending_reply,
                metadata={
                    "intent": result.get("intent", "action_request"),
                    "decision": "escalate",
                    "action": "escalate",
                    "escalation_reason": f"approval_pending:{action_type}",
                    "approval_id": approval_id,
                    "case_id": case_id,
                },
            )

            response_model = MessageCreateResponse(
                conversation_id=conversation.id,
                message_id=assistant_msg.id,
                status="ok",
                action="escalate",
                decision="escalate",
                intent=result.get("intent", "action_request"),
                reply=pending_reply,
                answer=pending_reply,
                escalation_reason=f"approval_pending:{action_type}",
                escalation_summary=summary_note,
                escalation_priority=priority,  # type: ignore[arg-type]
                escalated_order_id=order_id,
                case_id=case_id or None,
                approval_id=approval_id or None,
                verified=claims is not None,
                customer_id=claims.customer_id if claims is not None else None,
                sources=[],
                confidence=0.0,
                rewritten_query=payload.message,
            )
        else:
            decision: DecisionType = result.get("decision") or (
                "escalate" if result.get("needs_human") else "answer"
            )
            action: Literal["reply", "escalate"] = (
                "escalate" if decision == "escalate" else "reply"
            )
            reply_text = str(result.get("draft") or "")
            raw_sources = result.get("sources") or []
            citations = [SourceCitation.model_validate(s) for s in raw_sources]

            response_model = MessageCreateResponse(
                conversation_id=conversation.id,
                message_id=uuid.UUID(str(result["assistant_message_id"])),
                status="ok",
                action=action,
                decision=decision,
                intent=result.get("intent"),
                reply=reply_text,
                answer=reply_text,
                escalation_reason=result.get("escalation_reason"),
                escalation_summary=result.get("escalation_summary"),
                escalation_priority=result.get("escalation_priority"),
                escalated_order_id=result.get("extracted_order_id"),
                case_id=result.get("case_id"),
                approval_id=result.get("approval_id"),
                verified=claims is not None,
                customer_id=claims.customer_id if claims is not None else None,
                sources=citations,
                confidence=float(result.get("retrieval_score") or 0.0),
                rewritten_query=str(result.get("rewritten_query") or payload.message),
            )

    except Exception as exc:
        error_type = type(exc).__name__
        logger.exception("LangGraph pipeline failed for conversation %s", conversation.id)
        reason = f"pipeline_error:{error_type}"
        assistant_msg = append_message(
            db,
            conversation_id=conversation.id,
            role="assistant",
            content=ERROR_FALLBACK_ANSWER,
            metadata={
                "error": error_type,
                "action": "escalate",
                "decision": "escalate",
                "escalation_reason": reason,
            },
        )
        case = create_support_case(
            db,
            conversation_id=conversation.id,
            customer_id=effective_customer_id,
            reason=reason,
            summary="Automated support graph encountered an internal error.",
            priority="high",
            status="open",
        )
        triggered = trigger_escalation_workflow(
            db,
            conversation_id=str(conversation.id),
            customer_id=effective_customer_id,
            channel=payload.channel,
            order_id=None,
            escalation_priority="high",
            escalation_reason=reason,
            escalation_summary="Automated support graph encountered an internal error.",
            text=payload.message,
            case_id=str(case.id),
        )
        mark_support_case_triggered(db, case.id, triggered=triggered)

        response_model = MessageCreateResponse(
            conversation_id=conversation.id,
            message_id=assistant_msg.id,
            status="error",
            action="escalate",
            decision="escalate",
            intent="other",
            reply=ERROR_FALLBACK_ANSWER,
            answer=ERROR_FALLBACK_ANSWER,
            escalation_reason=reason,
            escalation_summary="Automated support graph encountered an internal error.",
            escalation_priority="high",
            case_id=str(case.id),
            verified=claims is not None,
            customer_id=claims.customer_id if claims is not None else None,
            sources=[],
            confidence=0.0,
            rewritten_query=payload.message,
        )

    # 5. Persist Idempotency Record
    if effective_idem_key is not None:
        save_idempotency_record(
            db,
            idempotency_key=effective_idem_key,
            endpoint="/support/messages",
            request_hash=request_hash,
            status_code=status.HTTP_200_OK,
            response_body=response_model.model_dump(mode="json"),
        )

    return response_model
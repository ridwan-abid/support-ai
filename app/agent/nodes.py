from collections.abc import Mapping
from datetime import datetime, timezone
import logging
from typing import Any, cast

from google.genai import types
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.agent.query_rewriter import rewrite_query
from app.agent.state import (
    ClassifierOutput,
    GroundCheckOutput,
    SupportState,
)
from app.agent.summarizer import ConversationSummary, summarize_conversation
from app.agent.triggers import (
    CANCELLATION_WINDOW_MINUTES,
    HIGH_VALUE_REFUND_THRESHOLD,
    detect_angry_or_legal,
    detect_human_request,
    detect_unauthorized_refund_promise,
    extract_order_id_regex,
    should_escalate_action,
)
from app.core.config import settings
from app.db.models import Message
from app.db.repository import (
    append_message,
    close_open_support_cases,
    count_messages,
    create_support_case,
    get_or_create_pending_approval,
    get_recent_messages,
    mark_support_case_triggered,
    update_conversation_summary,
    write_audit_log,
)
from app.orders.base import OrderProvider, OrderRecord
from app.rag.embeddings import get_gemini_client
from app.rag.rerank import RetrievedChunk
from app.rag.retriever import retrieve_relevant_chunks
from app.workflows.notifier import trigger_escalation_workflow

logger = logging.getLogger(__name__)

_CLASSIFIER_SYSTEM_PROMPT = """You are an intent classifier for Veloce Gear e-commerce customer support.
Classify the customer's latest message into exactly one intent:
- "policy_question": general questions about return windows, shipping rates/times, payment methods, warranty, or cancellation rules.
- "order_status": checking status, tracking number, delivery ETA, or items of an existing order.
- "action_request": requesting a refund, return, shipping address change, damaged/defective item replacement, or order cancellation.
- "smalltalk": greetings, thanks, farewells, or pleasantries with no support question.
- "other": out-of-scope topics (e.g., selling mountain bike tires, physical store locations, crypto) or unclear messages.

Rules:
1. Extract `order_id` (format ORD-XXXX) if present in the message or recent history; otherwise null.
2. If intent is "action_request", set `action_type` to one of: "refund", "return", "address_change", "damaged_item", "cancel_order", or "other_action".
3. Set `wants_human` true only if the customer asks for a human/agent/manager.
4. Set `angry_or_legal` true only if the customer uses abusive language, threats, chargeback threats, or legal threats.
5. Output ONLY valid JSON matching the schema."""

_DRAFT_SYSTEM_PROMPT = """You are the Veloce Gear AI Customer Support Specialist.
Write a concise, helpful response using ONLY the provided RETRIEVED POLICY CONTEXT and VERIFIED ORDER DATA.

Rules:
1. For policy facts, include inline citations formatted as [document - section] (e.g., [returns_and_refunds.md - Standard Return Window]).
2. Never invent return windows, fees, tracking numbers, or order statuses.
3. Never promise or approve a refund or billing credit on your own.
4. Keep your response clear, empathetic, and direct."""

_GROUND_CHECK_SYSTEM_PROMPT = """You are a strict factual verification auditor for customer support drafts.
Compare the DRAFT RESPONSE against the RETRIEVED POLICY CONTEXT and VERIFIED ORDER DATA.
Check whether the draft states ANY policy rule, dollar amount, timeframe, tracking detail, order status, or refund approval promise that is NOT explicitly supported by the provided evidence.
Return JSON with `grounded: true` if every claim is supported, or `grounded: false` with `unsupported_claims` listed."""

def _next_step(state: SupportState) -> int:
    return int(state.get("step_count", 0)) + 1

def _history_to_messages(history: list[dict[str, Any]]) -> list[Message]:
    return [
        Message(role=str(item.get("role", "user")), content=str(item.get("content", "")))
        for item in history
    ]

def _parse_summary_dict(raw: dict[str, Any] | None) -> ConversationSummary | None:
    if not raw:
        return None
    try:
        return ConversationSummary.model_validate(raw)
    except ValidationError:
        return None

def _minutes_since_placed(placed_at: datetime) -> int:
    aware_placed = (
        placed_at.replace(tzinfo=timezone.utc)
        if placed_at.tzinfo is None
        else placed_at.astimezone(timezone.utc)
    )
    return max(0, int((datetime.now(timezone.utc) - aware_placed).total_seconds() // 60))

def _serialize_order(order: OrderRecord) -> dict[str, Any]:
    age_minutes = _minutes_since_placed(order.placed_at)
    return {
        "order_id": order.order_id,
        "status": order.status,
        "total_amount": order.total_amount,
        "currency": order.currency,
        "placed_at": order.placed_at.isoformat(),
        "minutes_since_placed": age_minutes,
        "shipping_address": order.shipping_address,
        "carrier": order.carrier,
        "tracking_number": order.tracking_number,
        "estimated_delivery": order.estimated_delivery,
        "items": [item.model_dump() for item in order.items],
        "policy_flags": {
            "within_60m_cancellation_window": (order.status in {"CONFIRMED", "PROCESSING"} and age_minutes <= CANCELLATION_WINDOW_MINUTES),
            "exceeds_250_refund_threshold": order.total_amount > HIGH_VALUE_REFUND_THRESHOLD,
        },
    }

def _call_classifier_llm(prompt: str) -> ClassifierOutput:
    client = get_gemini_client()
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_CLASSIFIER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=ClassifierOutput,
            temperature=0.0,
        ),
    )
    if isinstance(response.parsed, ClassifierOutput):
        return response.parsed
    if response.text:
        return ClassifierOutput.model_validate_json(response.text)
    raise ValueError("Empty classifier response from model.")

#Nodes



def classify_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    _ = config
    step = _next_step(state)
    message = state.get("message", "").strip()
    history = state.get("history") or []
    regex_order_id = extract_order_id_regex(message)

    # Deterministic immediate escalation triggers before calling LLM
    if detect_human_request(message):
        return {
            "step_count": step,
            "intent": "other",
            "extracted_order_id": regex_order_id,
            "needs_human": True,
            "escalation_reason": "customer_requested_human",
            "escalation_priority": "normal",
            "escalation_summary": f"Customer explicitly asked for a human agent: {message[:200]}",
        }

    angry_reason = detect_angry_or_legal(message)
    if angry_reason is not None:
        return {
            "step_count": step,
            "intent": "other",
            "extracted_order_id": regex_order_id,
            "needs_human": True,
            "escalation_reason": angry_reason,
            "escalation_priority": "high",
            "escalation_summary": f"Angry or legal language detected: {message[:200]}",
        }

    recent_lines = "\n".join(
        f"{'Customer' if h.get('role') == 'user' else 'Agent'}: {h.get('content', '')}"
        for h in history[-4:]
    )
    prompt = (
        f"Recent History:\n{recent_lines or 'None'}\n\n"
        f"Latest Customer Message:\n{message}"
    )

    parsed: ClassifierOutput | None = None
    last_error: Exception | None = None

    # Structured output rule: validate JSON with Pydantic; retry once on failure, then escalate.
    for attempt in range(2):
        try:
            retry_note = (
                "\n\nIMPORTANT: Your previous output was invalid JSON. "
                "Return strictly valid JSON matching the schema."
                if attempt == 1
                else ""
            )
            parsed = _call_classifier_llm(prompt + retry_note)
            break
        except Exception as exc:
            last_error = exc
            logger.warning("Classifier attempt %d failed: %s", attempt + 1, exc)

    if parsed is None:
        return {
            "step_count": step,
            "intent": "other",
            "extracted_order_id": regex_order_id,
            "needs_human": True,
            "escalation_reason": "classifier_parse_failure",
            "escalation_priority": "normal",
            "escalation_summary": (
                f"Classifier failed JSON validation twice ({type(last_error).__name__})."
            ),
        }

    normalized_order_id = (
        parsed.order_id.strip().upper() if parsed.order_id else regex_order_id
    )
    referenced = list(state.get("referenced_order_ids") or [])

    if normalized_order_id and normalized_order_id not in referenced:
        referenced.append(normalized_order_id)

    if parsed.wants_human:
        return {
            "step_count": step,
            "intent": parsed.intent,
            "action_type": parsed.action_type,
            "extracted_order_id": normalized_order_id,
            "referenced_order_ids": referenced,
            "needs_human": True,
            "escalation_reason": "customer_requested_human",
            "escalation_priority": "normal",
            "escalation_summary": f"Customer requested human support: {message[:200]}",
        }

    if parsed.angry_or_legal:
        return {
            "step_count": step,
            "intent": parsed.intent,
            "action_type": parsed.action_type,
            "extracted_order_id": normalized_order_id,
            "referenced_order_ids": referenced,
            "needs_human": True,
            "escalation_reason": "angry_or_legal_language",
            "escalation_priority": "high",
            "escalation_summary": f"Hostile/legal threat classified: {message[:200]}",
        }

    if parsed.intent == "other":
        return {
            "step_count": step,
            "intent": "other",
            "extracted_order_id": normalized_order_id,
            "referenced_order_ids": referenced,
            "needs_human": True,
            "escalation_reason": "out_of_scope_query",
            "escalation_priority": "low",
            "escalation_summary": f"Out-of-scope inquiry routed to human: {message[:200]}",
        }

    return {
        "step_count": step,
        "intent": parsed.intent,
        "action_type": parsed.action_type,
        "extracted_order_id": normalized_order_id,
        "referenced_order_ids": referenced,
        "needs_human": False,
        "escalation_reason": None,
    }


def retrieve_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    _ = config
    step = _next_step(state)
    message = state.get("message", "")
    history_msgs = _history_to_messages(state.get("history") or [])
    summary_obj = _parse_summary_dict(state.get("summary"))

    try:
        standalone = rewrite_query(message, history_msgs, summary=summary_obj)
        chunks: list[RetrievedChunk] = retrieve_relevant_chunks(standalone, top_n=settings.top_n_reranked)
    except Exception as exc:
        logger.exception("Policy retrieval failed")
        return {
            "step_count": step,
            "rewritten_query": message,
            "retrieved": [],
            "retrieval_score": 0.0,
            "needs_human": True,
            "escalation_reason": f"tool_error:retrieval:{type(exc).__name__}",
            "escalation_priority": "high",
            "escalation_summary": "Policy retrieval tool raised an unexpected error.",
        }

    top_score = float(chunks[0].final_score) if chunks else 0.0
    relevant = [c for c in chunks if c.final_score >= settings.retreival_score_threshold]
    serialized_chunks = [ # type: ignore[reportUnknownMemberType]
        {
            "chunk_id": c.chunk_id,
            "document": c.document,
            "section": c.section,
            "text": c.text,
            "final_score": c.final_score,
        }
        for c in relevant
    ] 

    if not serialized_chunks or top_score < settings.retreival_score_threshold:
        prior_streak = int(state.get("prior_failed_retrievals", 0))
        is_repeated = (prior_streak + 1) >= settings.repeated_failed_retrieval_limit
        reason = "repeated_failed_retrieval" if is_repeated else "low_retrieval_score"
        return {
            "step_count": step,
            "rewritten_query": standalone,
            "retrieved": [],
            "retrieval_score": top_score,
            "needs_human": True,
            "escalation_reason": reason,
            "escalation_priority": "normal",
            "escalation_summary": (
                f"Policy retrieval score ({top_score:.2f}) fell below threshold "
                f"({settings.retreival_score_threshold}) for query: '{standalone}'."
            ),
        }

    return {
        "step_count": step,
        "rewritten_query": standalone,
        "retrieved": serialized_chunks,
        "retrieval_score": top_score,
        "needs_human": False,
        "escalation_reason": None,
    }

def lookup_order_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    step = _next_step(state)
    cfg = config.get("configurable") or {}
    db: Session = cfg["db"]
    order_provider: OrderProvider = cfg["order_provider"]

    customer_id = state["customer_id"] # type: ignore[reportUnknownMemberType]
    verified = bool(state.get("verified", False))
    customer_email = (state.get("customer_email") or "").strip().lower()
    order_id = state.get("extracted_order_id")

    if not verified or not customer_email:
        write_audit_log(
            db,
            event_type="order_access",
            actor_ref="unverified",
            resource_type="order",
            resource_id=order_id,
            outcome="denied",
            details={"reason": "unverified_graph_lookup"},
        )
        return {
            "step_count": step,
            "order_data": {"status": "unverified", "order_id": order_id},
            "needs_human": False,
        }

    try:
        if order_id:
            order = order_provider.get_order(order_id)
            if order is None:
                write_audit_log(
                    db,
                    event_type="order_access",
                    actor_ref=customer_id,
                    resource_type="order",
                    resource_id=order_id,
                    outcome="denied",
                    details={"reason": "order_not_found"},
                )
                return {
                    "step_count": step,
                    "order_data": {"status": "not_found", "order_id": order_id},
                    "needs_human": False,
                }

            if (
                order.customer_id != customer_id
                or order.customer_email.strip().lower() != customer_email
            ):
                write_audit_log(
                    db,
                    event_type="order_access",
                    actor_ref=customer_id,
                    resource_type="order",
                    resource_id=order.order_id,
                    outcome="denied",
                    details={"reason": "ownership_mismatch"},
                )
                return {
                    "step_count": step,
                    "order_data": {"status": "unauthorized", "order_id": order.order_id},
                    "needs_human": False,
                }

            write_audit_log(
                db,
                event_type="order_access",
                actor_ref=customer_id,
                resource_type="order",
                resource_id=order.order_id,
                outcome="allowed",
                details={"source": "langgraph_lookup_order"},
            )
            return {
                "step_count": step,
                "order_data": {"status": "ok", "order": _serialize_order(order)},
                "needs_human": False,
            }

        # Verified customer did not specify an order ID -> list their orders
        orders = order_provider.list_orders_for_customer(customer_id)
        write_audit_log(
            db,
            event_type="order_access",
            actor_ref=customer_id,
            resource_type="order_list",
            resource_id=customer_id,
            outcome="allowed",
            details={"count": len(orders)},
        )
        if not orders:
            return {
                "step_count": step,
                "order_data": {"status": "no_orders", "orders": []},
                "needs_human": False,
            }
        return {
            "step_count": step,
            "order_data": {
                "status": "ok_list",
                "orders": [_serialize_order(o) for o in orders],
            },
            "needs_human": False,
        }

    except Exception as exc:
        logger.exception("Order lookup failed for customer %s", customer_id)
        return {
            "step_count": step,
            "order_data": None,
            "needs_human": True,
            "escalation_reason": f"tool_error:order_lookup:{type(exc).__name__}",
            "escalation_priority": "high",
            "escalation_summary": "Order provider raised an error during lookup.",
        }




def propose_action_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    step = _next_step(state)
    cfg = config.get("configurable") or {}
    db: Session = cfg["db"]
    order_provider: OrderProvider = cfg["order_provider"]

    customer_id = state["customer_id"] # type: ignore[reportUnknownMemberType]
    conversation_id = state["conversation_id"] # type: ignore[reportUnknownMemberType]
    thread_id = str(cfg.get("thread_id") or conversation_id)
    turn_message_id = state.get("turn_message_id")
    action_type = state.get("action_type") or "other_action"
    order_id = state.get("extracted_order_id")
    verified = bool(state.get("verified", False))
    customer_email = (state.get("customer_email") or "").strip().lower()

    order_snapshot: dict[str, Any] | None = None
    priority = "normal"

    if verified and order_id:
        try:
            order = order_provider.get_order(order_id)
            if (
                order is not None
                and order.customer_id == customer_id
                and order.customer_email.strip().lower() == customer_email
            ):
                order_snapshot = _serialize_order(order)
                if order.total_amount > HIGH_VALUE_REFUND_THRESHOLD:
                    priority = "high"
        except Exception as exc:
            return {
                "step_count": step,
                "needs_human": True,
                "escalation_reason": f"tool_error:propose_action:{type(exc).__name__}",
                "escalation_priority": "high",
                "escalation_summary": "Order lookup failed while preparing action proposal.",
            }

    if action_type == "damaged_item":
        priority = "high"

    # Self-service cancellation within 60 minutes does not require HITL approval
    if (
        action_type == "cancel_order"
        and order_snapshot is not None
        and order_snapshot["policy_flags"]["within_60m_cancellation_window"]
    ):
        return {
            "step_count": step,
            "order_data": {"status": "ok", "order": order_snapshot},
            "approval_status": "not_required",
            "needs_human": False,
        }
    
    # All refund, return, address_change, damaged_item, or late-cancel requests require HITL approval.
    if should_escalate_action(action_type) or action_type == "cancel_order":
        proposed_details: dict[str, Any] = {
            "action_type": action_type,
            "order_id": order_id,
            "verified": verified,
            "customer_message": state.get("message", ""),
            "order_snapshot": order_snapshot,
        }
        summary_text = (
            f"Customer {customer_id} requested '{action_type}'"
            f"{f' for order {order_id}' if order_id else ''}: {state.get('message', '')[:200]}"
        )

        # Idempotent creation so LangGraph node replay on resume never duplicates DB rows or webhooks
        approval, created_now = get_or_create_pending_approval(
            db,
            conversation_id=state["conversation_id"],  # type: ignore[arg-type]
            thread_id=thread_id,
            turn_message_id=turn_message_id,
            customer_id=customer_id,
            action_type=action_type,
            order_id=order_id,
            proposed_details=proposed_details,
        )

        case_id_str = state.get("case_id")
        if created_now:
            case = create_support_case(
                db,
                conversation_id=state["conversation_id"],  # type: ignore[arg-type]
                customer_id=customer_id,
                order_id=order_id,
                reason=f"action_request:{action_type}",
                summary=summary_text,
                priority=priority,
                status="pending_approval",
            )
            case_id_str = str(case.id)
            triggered = trigger_escalation_workflow(
                db,
                conversation_id=str(conversation_id),
                customer_id=customer_id,
                channel=state.get("channel", "web"),
                order_id=order_id,
                escalation_priority=priority,
                escalation_reason=f"action_request:{action_type}",
                escalation_summary=summary_text,
                text=state.get("message", ""),
                case_id=case_id_str,
                approval_id=str(approval.id),
            )
            mark_support_case_triggered(db, case.id, triggered=triggered)
            write_audit_log(
                db,
                event_type="approval_requested",
                actor_ref=customer_id,
                resource_type="approval",
                resource_id=str(approval.id),
                outcome="pending",
                details={
                    "action_type": action_type,
                    "order_id": order_id,
                    "case_id": case_id_str,
                },
            )

        # Pause graph execution in PostgresSaver until POST /approvals/{id}/resolve resumes it
        raw_decision: Any = interrupt(
            {
                "approval_id": str(approval.id),
                "case_id": case_id_str,
                "action_type": action_type,
                "order_id": order_id,
                "customer_id": customer_id,
                "priority": priority,
                "summary": summary_text,
            }
        )

        # --- Execution resumes here after Command(resume=...) ---
        decision_str = "rejected"
        reviewer_note: str | None = None
        if isinstance(raw_decision, Mapping):
            human_decision = cast(Mapping[str, Any], raw_decision)
            decision_str = str(human_decision.get("decision", "rejected")).lower()
            raw_note = human_decision.get("reviewer_note")
            reviewer_note = str(raw_note) if raw_note is not None else None

        return {
            "step_count": step,
            "order_data": {"status": "ok", "order": order_snapshot} if order_snapshot else None,
            "approval_id": str(approval.id),
            "approval_status": decision_str,
            "reviewer_note": reviewer_note,
            "case_id": case_id_str,
            "needs_human": False,
            "escalation_reason": None,
        }

    return {
        "step_count": step,
        "needs_human": True,
        "escalation_reason": "unsupported_action_request",
        "escalation_priority": "normal",
    }



def draft_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    _ = config
    step = _next_step(state)
    attempts = int(state.get("draft_attempts", 0)) + 1
    intent = state.get("intent")
    order_data = state.get("order_data") or {}
    retrieved = state.get("retrieved") or []
    approval_status = state.get("approval_status")

    # 1. Resumed human approval outcome
    if approval_status in {"approved", "rejected"}:
        action_label = (state.get("action_type") or "request").replace("_", " ") 
        order_ref = f" for order {state['extracted_order_id']}" if state.get("extracted_order_id") else ""  # type: ignore[reportUnknownMemberType]
        note_suffix = f" Note from specialist: {state['reviewer_note']}" if state.get("reviewer_note") else ""  # type: ignore[reportUnknownMemberType]
        if approval_status == "approved":
            draft_text = (
                f"Good news — your {action_label} request{order_ref} has been approved by a "
                f"support specialist.{note_suffix}"
            )
        else:
            draft_text = (
                f"Your {action_label} request{order_ref} was reviewed by a support specialist "
                f"and could not be approved under our policy.{note_suffix}"
            )
        return {
            "step_count": step,
            "draft": draft_text,
            "draft_attempts": attempts,
        }

    # 2. Escalation path (needs_human == True)
    if state.get("needs_human"):
        reason = state.get("escalation_reason") or "specialist_review"
        if reason == "customer_requested_human":
            draft_text = (
                "I've connected your conversation with a human support specialist. "
                "Someone from our team will follow up with you shortly."
            )
        elif reason in {"low_retrieval_score", "repeated_failed_retrieval", "out_of_scope_query"}:
            draft_text = (
                "I don't have enough policy information to answer that confidently, so I've "
                "escalated your question to a human support specialist who can assist you."
            )
        else:
            draft_text = (
                "I've escalated your request to a human support specialist for review. "
                "They will follow up with you shortly."
            )
        return {
            "step_count": step,
            "draft": draft_text,
            "draft_attempts": attempts,
        }

    # 3. Clarification needed for order lookup
    order_status = order_data.get("status")
    if intent == "order_status" and order_status in {
        "unverified",
        "not_found",
        "unauthorized",
        "no_orders",
    }:
        if order_status == "unverified":
            draft_text = (
                "I'd be happy to check your order status. Please share your Order ID "
                "(for example, ORD-1001) and the email address used at checkout so I can verify your account."
            )
        elif order_status == "unauthorized":
            draft_text = (
                "I can only share details for orders linked to your verified checkout email. "
                "Please double-check your Order ID or verify with the email used on that order."
            )
        elif order_status == "not_found":
            draft_text = (
                f"I couldn't find an order matching {order_data.get('order_id')}. "
                "Could you double-check the Order ID?"
            )
        else:
            draft_text = "I didn't find any orders under your verified account. Could you share the Order ID?"
        return {
            "step_count": step,
            "draft": draft_text,
            "draft_attempts": attempts,
        }

    # 4. Smalltalk fast path
    if intent == "smalltalk":
        return {
            "step_count": step,
            "draft": "Hello! Welcome to Veloce Gear Support. How can I help you with your order or our policies today?",
            "draft_attempts": attempts,
        }

    # 5. Grounded LLM generation from retrieved policy chunks & verified order data
    policy_block = (
        "\n\n--\n\n".join(
            f"Source: [{c['document']} - {c['section']}]\n{c['text']}" for c in retrieved
        )
        if retrieved
        else "None."
    )
    order_block = str(order_data) if order_data else "None."
    issues = state.get("ground_check_issues") or []
    correction_note = (
        f"\n\nCORRECTION REQUIRED: Remove these unsupported claims from your prior draft: {issues}"
        if issues
        else ""
    )

    prompt = (
        f"=== RETRIEVED POLICY CONTEXT ===\n{policy_block}\n\n"
        f"=== VERIFIED ORDER DATA ===\n{order_block}\n\n"
        f"=== CUSTOMER MESSAGE ===\n{state.get('message', '')}"
        f"{correction_note}"
    )

    try:
        client = get_gemini_client()
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_DRAFT_SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        draft_text = (response.text or "").strip()
        if not draft_text:
            raise ValueError("Empty draft generated.")
        return {
            "step_count": step,
            "draft": draft_text,
            "draft_attempts": attempts,
        }
    except Exception as exc:
        logger.exception("Draft generation failed")
        return {
            "step_count": step,
            "draft": "I've escalated your request to a human support specialist for review.",
            "draft_attempts": attempts,
            "needs_human": True,
            "escalation_reason": f"tool_error:draft:{type(exc).__name__}",
            "escalation_priority": "high",
        }






def ground_check_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    _ = config
    step = _next_step(state)
    draft_text = state.get("draft") or ""
    intent = state.get("intent")
    order_data = state.get("order_data") or {}
    retrieved = state.get("retrieved") or []

    # Deterministic refund-promise guardrail
    if detect_unauthorized_refund_promise(draft_text):
        return {
            "step_count": step,
            "ground_check_passed": False,
            "ground_check_issues": ["Unauthorized refund approval promise detected."],
            "needs_human": True,
            "escalation_reason": "unauthorized_refund_promise_guard",
            "escalation_priority": "high",
        }

    # Skip LLM fact-check for deterministic escalations, smalltalk, HITL outcomes, or clarifications
    if (
        state.get("needs_human")
        or intent == "smalltalk"
        or state.get("approval_status") in {"approved", "rejected"}
        or order_data.get("status") in {"unverified", "not_found", "unauthorized", "no_orders"}
    ):
        return {
            "step_count": step,
            "ground_check_passed": True,
            "ground_check_issues": [],
        }

    evidence_policy = (
        "\n\n".join(f"[{c['document']} - {c['section']}]: {c['text']}" for c in retrieved)
        if retrieved
        else "None."
    )
    prompt = (
        f"RETRIEVED POLICY CONTEXT:\n{evidence_policy}\n\n"
        f"VERIFIED ORDER DATA:\n{order_data or 'None.'}\n\n"
        f"DRAFT RESPONSE:\n{draft_text}"
    )

    try:
        client = get_gemini_client()
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_GROUND_CHECK_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=GroundCheckOutput,
                temperature=0.0,
            ),
        )
        if isinstance(response.parsed, GroundCheckOutput):
            verdict = response.parsed
        elif response.text:
            verdict = GroundCheckOutput.model_validate_json(response.text)
        else:
            raise ValueError("Empty ground_check output.")
    except Exception as exc:
        logger.warning("Ground check failed (%s); escalating safely.", exc)
        return {
            "step_count": step,
            "ground_check_passed": False,
            "ground_check_issues": [f"ground_check_error:{type(exc).__name__}"],
            "needs_human": True,
            "escalation_reason": "ground_check_error",
            "escalation_priority": "normal",
        }

    if verdict.grounded:
        return {
            "step_count": step,
            "ground_check_passed": True,
            "ground_check_issues": [],
        }

    attempts = int(state.get("draft_attempts", 1))
    if attempts >= 2:
        return {
            "step_count": step,
            "ground_check_passed": False,
            "ground_check_issues": verdict.unsupported_claims,
            "needs_human": True,
            "escalation_reason": "ground_check_failed",
            "escalation_priority": "normal",
            "escalation_summary": f"Draft failed grounding twice: {verdict.unsupported_claims}",
        }

    return {
        "step_count": step,
        "ground_check_passed": False,
        "ground_check_issues": verdict.unsupported_claims,
    }





def decide_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    _ = config
    step = _next_step(state)

    if state.get("needs_human") or int(state.get("step_count", 0)) >= settings.max_graph_steps:
        reason = state.get("escalation_reason") or "max_graph_steps_reached"
        return {
            "step_count": step,
            "needs_human": True,
            "escalation_reason": reason,
            "decision": "escalate",
        }

    order_status = (state.get("order_data") or {}).get("status")
    if state.get("intent") == "order_status" and order_status in {
        "unverified",
        "not_found",
        "unauthorized",
        "no_orders",
    }:
        return {
            "step_count": step,
            "decision": "clarify",
        }

    return {
        "step_count": step,
        "decision": "answer",
    }





def _extract_sources_from_draft(
    draft_text: str,
    retrieved: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    lowered = draft_text.lower()
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for chunk in retrieved:
        doc = str(chunk.get("document", ""))
        sec = str(chunk.get("section", ""))
        tag = f"[{doc} - {sec}]".lower()
        if tag in lowered and (doc, sec) not in seen:
            seen.add((doc, sec))
            sources.append(
                {
                    "document": doc,
                    "section": sec,
                    "score": float(chunk.get("final_score", 0.0)),
                }
            )
    return sources


def persist_node(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
    step = _next_step(state)
    cfg = config.get("configurable") or {}
    db: Session = cfg["db"]

    conversation_id = state["conversation_id"] # type: ignore[reportUnknownMemberType]
    customer_id = state["customer_id"] # type: ignore[reportUnknownMemberType]
    decision = state.get("decision") or "answer"
    reply_text = (state.get("draft") or "").strip()
    retrieved = state.get("retrieved") or []
    sources = _extract_sources_from_draft(reply_text, retrieved) if decision == "answer" else []
    top_confidence = float(state.get("retrieval_score") or 0.0)
    rewritten_query = state.get("rewritten_query") or state.get("message", "")

    metadata: dict[str, Any] = {
        "sources": sources,
        "confidence": top_confidence,
        "rewritten_query": rewritten_query,
        "intent": state.get("intent"),
        "decision": decision,
        "action": "escalate" if decision == "escalate" else "reply",
    }
    if state.get("escalation_reason"):
        metadata["escalation_reason"] = state["escalation_reason"] # type: ignore[reportUnknownMemberType]
    if state.get("approval_id"):
        metadata["approval_id"] = state["approval_id"] # type: ignore[reportUnknownMemberType]
        metadata["approval_status"] = state.get("approval_status")

    assistant_msg = append_message(
        db,
        conversation_id=conversation_id,  # type: ignore[arg-type]
        role="assistant",
        content=reply_text,
        metadata=metadata,
    )

    # Rolling 5-turn conversation summary maintenance
    messages_per_cycle = settings.summary_every_n_turns * 2
    total_msgs = count_messages(db, conversation_id)  # type: ignore[arg-type]
    if total_msgs > 0 and total_msgs % messages_per_cycle == 0:
        batch = get_recent_messages(
            db, conversation_id=conversation_id, limit=messages_per_cycle  # type: ignore[arg-type]
        )
        prev_summary = _parse_summary_dict(state.get("summary"))
        updated_summary = summarize_conversation(prev_summary, batch)
        if updated_summary is not None:
            update_conversation_summary(
                db, conversation_id, updated_summary  # type: ignore[arg-type]
            )

    case_id_str = state.get("case_id")
    if decision == "escalate":
        reason = state.get("escalation_reason") or "manual_review"
        priority = state.get("escalation_priority") or "normal"
        summary_note = (
            state.get("escalation_summary")
            or f"Escalated ({reason}): {state.get('message', '')[:200]}"
        )
        order_id = state.get("extracted_order_id")

        case = create_support_case(
            db,
            conversation_id=conversation_id,  # type: ignore[arg-type]
            customer_id=customer_id,
            order_id=order_id,
            reason=reason,
            summary=summary_note,
            priority=priority,
            status="open",
        )
        case_id_str = str(case.id)

        triggered = trigger_escalation_workflow(
            db,
            conversation_id=str(conversation_id),
            customer_id=customer_id,
            channel=state.get("channel", "web"),
            order_id=order_id,
            escalation_priority=priority,
            escalation_reason=reason,
            escalation_summary=summary_note,
            text=state.get("message", ""),
            case_id=case_id_str,
        )
        mark_support_case_triggered(db, case.id, triggered=triggered)

        write_audit_log(
            db,
            event_type="support_escalation",
            actor_ref=customer_id,
            resource_type="support_case",
            resource_id=case_id_str,
            outcome="escalated",
            details={
                "reason": reason,
                "priority": priority,
                "order_id": order_id,
                "workflow_triggered": triggered,
            },
        )
    elif state.get("approval_status") in {"approved", "rejected"}:
        close_open_support_cases(db, conversation_id)  # type: ignore[arg-type]
        write_audit_log(
            db,
            event_type="approval_resolved_notification",
            actor_ref=customer_id,
            resource_type="approval",
            resource_id=state.get("approval_id"),
            outcome=str(state.get("approval_status")),
        )

    return {
        "step_count": step,
        "case_id": case_id_str,
        "assistant_message_id": str(assistant_msg.id),
        "sources": sources,
    }
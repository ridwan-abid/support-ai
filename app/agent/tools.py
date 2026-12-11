from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.security import VerifiedCustomerClaims
from app.db.repository import write_audit_log
from app.orders.base import OrderProvider, OrderRecord

EscalationPriority = Literal["low", "normal", "high", "urgent"]

HIGH_VALUE_REFUND_THRESHOLD = 250.0
CANCELLATION_WINDOW_MINUTES = 60

_VALID_PRIORITIES: set[str] = {"low", "normal", "high", "urgent"}

_EXPLICIT_HUMAN_PHRASES = (
    "human agent",
    "real person",
    "speak to a human",
    "talk to a human",
    "talk to a person",
    "speak to a manager",
    "supervisor",
)

_UNAUTHORIZED_REFUND_PROMISES = (
    "refund has been approved",
    "approved your refund",
    "processed your refund",
    "issued your refund",
    "refund is approved",
)


class ToolExecutionState(BaseModel):
    """Mutable per-request state populated as Gemini invokes tools."""

    escalated: bool = False
    escalation_reason: str | None = None
    escalation_summary: str | None = None
    escalation_priority: EscalationPriority | None = None
    escalated_order_id: str | None = None
    referenced_order_ids: list[str] = Field(default_factory=list)
    inspected_orders: list[OrderRecord] = Field(default_factory=list[OrderRecord])

def _minutes_since_placed(placed_at: datetime) -> int:
    aware_placed = (
        placed_at.replace(tzinfo=timezone.utc)
        if placed_at.tzinfo is None
        else placed_at.astimezone(timezone.utc)
    )
    delta = datetime.now(timezone.utc) - aware_placed
    return max(0, int(delta.total_seconds() // 60))

def _serialize_order_for_agent(order: OrderRecord) -> dict[str, Any]:
    age_minutes = _minutes_since_placed(order.placed_at)
    can_self_cancel = (
        order.status in {"CONFIRMED", "PROCESSING"}
        and age_minutes <= CANCELLATION_WINDOW_MINUTES
    )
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
            "within_60m_cancellation_window": can_self_cancel,
            "exceeds_250_refund_threshold": order.total_amount > HIGH_VALUE_REFUND_THRESHOLD,
        },
    }

def build_support_tools(
    *,
    db: Session,
    claims: VerifiedCustomerClaims | None,
    order_provider: OrderProvider,
    state: ToolExecutionState,
) -> list[Callable[..., dict[str, Any]]]:
    """Bind request-scoped security context into Gemini tool callables."""

    def lookup_order(order_id: str) -> dict[str, Any]:
        """Look up details for a specific order ID (e.g. 'ORD-1001').

        Enforces customer verification and strict ownership before returning order data.
        """
        normalized_id = order_id.strip().upper()
        if normalized_id and normalized_id not in state.referenced_order_ids:
            state.referenced_order_ids.append(normalized_id)

        if claims is None:
            write_audit_log(
                db,
                event_type="order_access",
                actor_ref="unverified",
                resource_type="order",
                resource_id=normalized_id,
                outcome="denied",
                details={"reason": "unverified_tool_lookup"},
            )
            return {
                "status": "unverified",
                "order_id": normalized_id,
                "message": (
                    "Customer identity is not verified. Ask the customer for their Order ID "
                    "and checkout email address before sharing any order information."
                ),
            }

        order = order_provider.get_order(normalized_id)
        if order is None:
            write_audit_log(
                db,
                event_type="order_access",
                actor_ref=claims.customer_id,
                resource_type="order",
                resource_id=normalized_id,
                outcome="denied",
                details={"reason": "order_not_found"},
            )
            return {
                "status": "not_found",
                "order_id": normalized_id,
                "message": f"No order with ID {normalized_id} was found.",
            }

        if (
            order.customer_id != claims.customer_id
            or order.customer_email.strip().lower() != claims.email
        ):
            write_audit_log(
                db,
                event_type="order_access",
                actor_ref=claims.customer_id,
                resource_type="order",
                resource_id=order.order_id,
                outcome="denied",
                details={
                    "reason": "ownership_mismatch",
                    "owner_customer_id": order.customer_id,
                },
            )
            return {
                "status": "unauthorized",
                "order_id": order.order_id,
                "message": (
                    "Access denied: this order belongs to a different account. "
                    "Inform the customer you can only view orders linked to their verified email."
                ),
            }

        write_audit_log(
            db,
            event_type="order_access",
            actor_ref=claims.customer_id,
            resource_type="order",
            resource_id=order.order_id,
            outcome="allowed",
            details={"source": "agent_tool"},
        )
        if all(existing.order_id != order.order_id for existing in state.inspected_orders):
            state.inspected_orders.append(order)

        return {
            "status": "ok",
            "order": _serialize_order_for_agent(order),
        }

    def list_my_orders() -> dict[str, Any]:
        """List all orders belonging to the currently verified customer."""
        if claims is None:
            write_audit_log(
                db,
                event_type="order_access",
                actor_ref="unverified",
                resource_type="order_list",
                resource_id=None,
                outcome="denied",
                details={"reason": "unverified_list_orders"},
            )
            return {
                "status": "unverified",
                "message": "Customer identity is not verified. Ask for Order ID and email first.",
            }

        orders = order_provider.list_orders_for_customer(claims.customer_id)
        write_audit_log(
            db,
            event_type="order_access",
            actor_ref=claims.customer_id,
            resource_type="order_list",
            resource_id=claims.customer_id,
            outcome="allowed",
            details={"count": len(orders)},
        )
        for order in orders:
            if all(existing.order_id != order.order_id for existing in state.inspected_orders):
                state.inspected_orders.append(order)

        return {
            "status": "ok",
            "orders": [_serialize_order_for_agent(order) for order in orders],
        }

    def escalate_to_human(
        reason: str,
        summary: str,
        priority: str = "normal",
        order_id: str | None = None,
    ) -> dict[str, Any]:
        """Escalate this conversation to a human support specialist.

        Call this tool whenever:
        - The customer requests a refund, return authorization, or billing adjustment
          (AI agents cannot approve or issue refunds; they can only submit them for approval).
        - The customer asks to speak with a human agent, manager, or supervisor.
        - The customer reports a damaged, defective, or missing item requiring investigation.
        - Policy documents do not clearly cover the customer's situation.

        Args:
            reason: Short machine-readable snake_case code (e.g. 'refund_request',
                'high_value_refund', 'customer_requested_human', 'damaged_item').
            summary: Concise 1-3 sentence handoff note for the human specialist.
            priority: One of 'low', 'normal', 'high', or 'urgent'. Use 'high' for
                orders over $250 or damaged items; 'urgent' for fraud or safety issues.
            order_id: Related order ID (e.g. 'ORD-2001') if applicable, else null.
        """
        raw_priority = priority.strip().lower()
        normalized_priority: EscalationPriority = (
            raw_priority if raw_priority in _VALID_PRIORITIES else "normal"  # type: ignore[assignment]
        )
        normalized_order_id = order_id.strip().upper() if order_id else None

        if normalized_order_id and normalized_priority != "urgent":
            for inspected in state.inspected_orders:
                if (
                    inspected.order_id == normalized_order_id
                    and inspected.total_amount > HIGH_VALUE_REFUND_THRESHOLD
                ):
                    normalized_priority = "high"
                    break
        state.escalated = True
        state.escalation_reason = reason.strip() or "agent_escalated"
        state.escalation_summary = summary.strip()
        state.escalation_priority = normalized_priority
        state.escalated_order_id = normalized_order_id

        return {
            "status": "escalated",
            "priority": normalized_priority,
            "reason": state.escalation_reason,
            "order_id": normalized_order_id,
            "instruction": (
                "Escalation recorded. Tell the customer clearly that their refund/request has "
                "been submitted for approval and that a human support specialist will handle it. "
                "Do NOT state that the refund is already approved or processed."
            ),
        }

    return [lookup_order, list_my_orders, escalate_to_human]


def apply_deterministic_safety_net(
      *,
        user_message: str,
        assistant_reply: str,
        state: ToolExecutionState,  
) -> None:
    """Enforce non-negotiable escalation invariants after the LLM turn completes."""
    if state.escalated:
        return

    lowered_user = user_message.lower()
    if any(phrase in lowered_user for phrase in _EXPLICIT_HUMAN_PHRASES):
        state.escalated = True
        state.escalation_reason = "customer_requested_human"
        state.escalation_summary = (
            f"Customer explicitly requested human agent: {user_message[:200]}"
        )
        state.escalation_priority = "normal"
        return

    lowered_reply = assistant_reply.lower()
    if any(phrase in lowered_reply for phrase in _UNAUTHORIZED_REFUND_PROMISES):
        state.escalated = True
        state.escalation_reason = "unauthorized_refund_promise_guard"
        state.escalation_summary = (
            "Guardrail triggered: model attempted to confirm/approve a refund without human review."
        )
        state.escalation_priority = "high"
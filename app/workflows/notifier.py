import logging
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.repository import write_audit_log

logger = logging.getLogger(__name__)

def trigger_escalation_workflow(
    db: Session,
    *,
    conversation_id: str,
    customer_id: str,
    channel: str,
    order_id: str | None,
    escalation_priority: str,
    escalation_reason: str,
    escalation_summary: str,
    text: str,
    case_id: str | None = None,
    approval_id: str | None = None,
) -> bool:
    """Trigger n8n Workflow 2 (Support AI - Escalation Handler) for human escalation/approval."""
    payload: dict[str, Any] = {
        "conversation_id": conversation_id,
        "customer_id": customer_id,
        "channel": channel,
        "order_id": order_id or "N/A",
        "escalation_priority": escalation_priority,
        "escalation_reason": escalation_reason,
        "escalation_summary": escalation_summary,
        "text": text,
        "case_id": case_id,
        "approval_id": approval_id,
    }

    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                settings.n8n_escalation_webhook_url,
                json=payload,
                headers={"X-Webhook-Secret": settings.n8n_webhook_secret},
            )
            resp.raise_for_status()

        write_audit_log(
            db,
            event_type="workflow2_triggered",
            actor_ref=customer_id,
            resource_type="support_case",
            resource_id=case_id or conversation_id,
            outcome="triggered",
            details={"reason": escalation_reason, "approval_id": approval_id},
        )
        return True
    except Exception as exc:
        logger.warning(
            "Failed to trigger n8n Workflow 2 for conversation %s: %s",
            conversation_id,
            exc,
        )
        write_audit_log(
            db,
            event_type="workflow2_triggered",
            actor_ref=customer_id,
            resource_type="support_case",
            resource_id=case_id or conversation_id,
            outcome="failed",
            details={"error": type(exc).__name__, "reason": escalation_reason},
        )
        return False

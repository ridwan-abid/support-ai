import logging
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, PrivateAttr, model_validator

logger = logging.getLogger(__name__)

IntentType = Literal[
    "policy_question",
    "order_status",
    "action_request",
    "smalltalk",
    "other",
]

ActionRequestType = Literal[
    "refund",
    "return",
    "address_change",
    "damaged_item",
    "cancel_order",
    "other_action",
]

DecisionType = Literal["answer", "clarify", "escalate"]
EscalationPriority = Literal["low", "normal", "high", "urgent"]

class ClassifierOutput(BaseModel):
    """Strict Pydantic schema for the `classify` node (never includes customer_id)."""

    intent: IntentType
    action_type: ActionRequestType | None = Field(
        default=None,
        description="Populated only when intent == 'action_request'.",
    )
    order_id: str | None = Field(
        default=None,
        description="Normalized order ID like 'ORD-1001' if mentioned in message/history, else null.",
    )
    wants_human: bool = Field(
        default=False,
        description="True if customer explicitly asks for a human, agent, manager, or supervisor.",
    )
    angry_or_legal: bool = Field(
        default=False,
        description="True if message contains hostility, profanity, chargeback, or legal threats.",
    )

    # Excluded from Gemini response_schema & JSON output; accessible in logs/evals
    _raw_action_type: ActionRequestType | None = PrivateAttr(default=None)
    _was_normalized: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def enforce_action_consistency(self) -> "ClassifierOutput":
        self._raw_action_type = self.action_type

        if self.intent != "action_request" and self.action_type is not None:
            logger.debug(
                "ClassifierOutput normalized: cleared action_type=%r for intent=%r",
                self.action_type,
                self.intent,
            )
            object.__setattr__(self, "action_type", None)
            self._was_normalized = True
        elif self.intent == "action_request" and self.action_type is None:
            logger.debug(
                "ClassifierOutput normalized: defaulted missing action_type to 'other_action'"
            )
            object.__setattr__(self, "action_type", "other_action")
            self._was_normalized = True

        return self


class GroundCheckOutput(BaseModel):
    """Strict Pydantic schema for the `ground_check` node."""

    grounded: bool = Field(
        description="True only if every factual claim in the draft is supported by retrieved text or order data."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="List of any claims, prices, windows, or promises not found in the evidence.",
    )


class SupportState(TypedDict, total=False):
    # --- Core Milestone 4 State Fields ---
    customer_id: str
    conversation_id: str
    message: str
    history: list[dict[str, Any]]
    intent: IntentType | None
    order_data: dict[str, Any] | None
    retrieved: list[dict[str, Any]]
    retrieval_score: float | None
    draft: str | None
    needs_human: bool
    escalation_reason: str | None

    # --- Auth, Context & Routing Metadata (All JSON-serializable for PostgresSaver) ---
    verified: bool
    customer_email: str | None
    channel: str
    turn_message_id: str | None
    summary: dict[str, Any] | None
    prior_failed_retrievals: int

    rewritten_query: str
    action_type: ActionRequestType | None
    extracted_order_id: str | None
    proposed_details: dict[str, Any] | None

    # --- HITL Approval & Interrupt Fields ---
    approval_id: str | None
    approval_status: str | None  # pending | approved | rejected
    reviewer_note: str | None

    # --- Grounding, Loop Ceiling & Output Fields ---
    ground_check_passed: bool
    ground_check_issues: list[str]
    draft_attempts: int
    step_count: int
    decision: DecisionType | None

    escalation_priority: EscalationPriority | None
    escalation_summary: str | None
    escalated_order_id: str | None
    referenced_order_ids: list[str]
    case_id: str | None
    assistant_message_id: str | None
    sources: list[dict[str, Any]]
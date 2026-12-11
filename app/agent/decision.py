from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agent.summarizer import ConversationSummary
from app.agent.tools import (
    EscalationPriority,
    ToolExecutionState,
    apply_deterministic_safety_net,
    build_support_tools,
)
from app.core.config import settings
from app.core.security import VerifiedCustomerClaims
from app.db.models import Message
from app.orders.base import OrderProvider
from app.rag.embeddings import get_gemini_client
from app.rag.rerank import RetrievedChunk


MAX_TOOL_ROUNDS = 5


class SupportAgentOutput(BaseModel):
    action: Literal["reply", "escalate"]
    reply: str
    escalation_reason: str | None = None
    escalation_summary: str | None = None
    escalation_priority: EscalationPriority | None = None
    escalated_order_id: str | None = None
    referenced_order_ids: list[str] = Field(default_factory=list)


_SYSTEM_INSTRUCTION = """You are the Veloce Gear AI Customer Support Specialist.

OPERATING RULES:
1. Ground every policy statement in RETRIEVED POLICY CONTEXT and include inline citations formatted as [document - section] (for example, [returns_and_refunds.md - Standard Return Window]). Never invent return windows, fees, or exceptions.
2. Never guess or fabricate order details. Always call `lookup_order` or `list_my_orders` when a customer asks about an order.
3. If `lookup_order` returns `status: "unverified"`, do NOT reveal any order data — politely ask the customer for their Order ID and checkout email address so they can verify.
4. You CANNOT approve, process, or issue refunds or billing credits yourself. Whenever a customer asks for a refund, return authorization, damaged/defective item replacement, or dispute resolution:
   - First look up the order via `lookup_order` (or `list_my_orders` if verified and no order ID was provided).
   - Then call `escalate_to_human`.
   - Finally, tell the customer clearly that their refund request has been submitted for approval and that a human support specialist will handle it. Never claim the refund is already approved.
5. Also call `escalate_to_human` immediately if the customer asks to speak to a human/manager or if neither the retrieved policies nor verified order tools contain enough information to answer safely.
6. Keep responses clear, empathetic, concise, and actionable."""


def _format_summary(summary: ConversationSummary) -> str:
    lines = [f"Overview: {summary.narrative}"]
    if summary.order_ids:
        lines.append(f"Order IDs: {', '.join(summary.order_ids)}")
    if summary.key_facts:
        lines.append(f"Established Facts: {'; '.join(summary.key_facts)}")
    if summary.open_questions:
        lines.append(f"Open Questions: {'; '.join(summary.open_questions)}")
    return "\n".join(lines)

def _format_history(history: list[Message]) -> str:
    bounded = history[-settings.max_history_messages :]
    return "\n".join(
        f"{'Customer' if msg.role == 'user' else 'Agent'}: {msg.content}"
        for msg in bounded
    )

def _format_policy_chunks(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No policy documents matched."
    return "\n\n--\n\n".join(
        f"Source: [{c.document} - {c.section}]\n{c.text}" for c in chunks
    )

def run_support_agent(
    *,
    db: Session,
    user_message: str,
    conversation_summary: ConversationSummary | None,
    recent_messages: list[Message],
    retrieved_chunks: list[RetrievedChunk],
    claims: VerifiedCustomerClaims | None,
    order_provider: OrderProvider,
) -> SupportAgentOutput:
    """Execute the tool-enabled Gemini support agent and return a structured routing decision."""
    state = ToolExecutionState()
    tools = build_support_tools(
        db=db,
        claims=claims,
        order_provider=order_provider,
        state=state,
    )
    tool_registry = {fn.__name__: fn for fn in tools}

    verification_banner = (
        f"VERIFIED (customer_id={claims.customer_id}, email={claims.email})"
        if claims is not None
        else "UNVERIFIED (customer has not verified an order_id + email yet)"
    )

    summary_block = (
        _format_summary(conversation_summary)
        if conversation_summary is not None
        else "None yet."
    )
    history_block = (
        _format_history(recent_messages) if recent_messages else "No prior messages."
    )
    policy_block = _format_policy_chunks(retrieved_chunks)

    initial_prompt = (
        f"=== CUSTOMER VERIFICATION STATUS ===\n{verification_banner}\n\n"
        f"=== CONVERSATION SUMMARY ===\n{summary_block}\n\n"
        f"=== RECENT HISTORY ===\n{history_block}\n\n"
        f"=== RETRIEVED POLICY CONTEXT ===\n{policy_block}\n\n"
        f"=== CUSTOMER MESSAGE ===\n{user_message}"
    )

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=initial_prompt)],
        )
    ]

    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        tools=tools,  # type: ignore[arg-type]
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )

    client: genai.Client = get_gemini_client()
    final_reply = ""

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=contents,
            config=config,
        )

        candidate = response.candidates[0] if response.candidates else None
        if candidate and candidate.content:
            contents.append(candidate.content)

        function_calls = response.function_calls or []
        if not function_calls:
            final_reply = (response.text or "").strip()
            break

        response_parts: list[types.Part] = []
        for fc in function_calls:
            fn_name = fc.name or ""
            fn_args: dict[str, Any] = dict(fc.args) if fc.args else {}
            target_fn = tool_registry.get(fn_name)
            if target_fn is None:
                tool_output: dict[str, Any] = {
                    "status": "error",
                    "message": f"Unknown tool '{fn_name}'.",
                }
            else:
                try:
                    tool_output = target_fn(**fn_args)
                except Exception as exc:
                    tool_output = {
                        "status": "error",
                        "message": f"Tool execution error: {exc}",
                    }

            response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=tool_output,
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))
    if not final_reply:
        if not state.escalated:
            state.escalated = True
            state.escalation_reason = "agent_tool_loop_exhausted"
            state.escalation_summary = (
                "Agent reached maximum tool rounds without a final response."
            )
            state.escalation_priority = "normal"
        final_reply = (
            "Your request has been submitted for review and a human support specialist "
            "will handle it shortly."
        )

    apply_deterministic_safety_net(
        user_message=user_message,
        assistant_reply=final_reply,
        state=state,
    )

    if state.escalated:
        return SupportAgentOutput(
            action="escalate",
            reply=final_reply,
            escalation_reason=state.escalation_reason or "escalated_to_human",
            escalation_summary=state.escalation_summary,
            escalation_priority=state.escalation_priority or "normal",
            escalated_order_id=state.escalated_order_id,
            referenced_order_ids=state.referenced_order_ids,
        )

    return SupportAgentOutput(
        action="reply",
        reply=final_reply,
        referenced_order_ids=state.referenced_order_ids,
    )
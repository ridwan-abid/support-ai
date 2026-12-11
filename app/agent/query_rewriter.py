from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.agent.summarizer import ConversationSummary
from app.core.config import settings
from app.db.models import Message

REWRITE_SYSTEM_PROMPT = """You rewrite follow-up customer support messages into standalone search queries.
Given the earlier conversation summary, recent turns, and the latest customer message:
1. Resolve pronouns and elliptical follow-ups ("it", "that", "those", "what about sale items?") using the provided context.
2. Never answer the customer's question—only produce the standalone search query.
3. If the latest message is already self-contained, return it unchanged and set is_follow_up to false."""


class RewrittenQuery(BaseModel):
    standalone_query: str = Field(
        description=(
        "A concise, self-contained search query for knowledge-base retrieval. "
        "Resolve pronouns and ambiguous references using prior turns and summary, "
        "preserving only entities and constraints directly relevant to the current question "
        "(such as product name, order ID, or policy category). Omit unrelated earlier topics "
        "and conversational filler. Return the user's message unchanged if already self-contained."
    )
    )
    is_follow_up: bool = Field(
        description="True if the message depended on prior conversation context, False otherwise."
    )


def _format_summary(summary: ConversationSummary) -> str:
    lines = [f"Overview: {summary.narrative}"]
    if summary.order_ids:
        lines.append(f"Order IDS: {', '.join(summary.order_ids)}")
    if summary.key_facts:
        lines.append(f"Established Facts: {', '.join(summary.key_facts)}")
    if summary.open_questions:
        lines.append(f"Open Questions: {'; '.join(summary.open_questions)}")
    return "\n".join(lines)


def _format_history(history: list[Message]) -> str:
    return "\n".join(
        f"{'Customer' if msg.role == 'user' else 'Agent'}: {msg.content}"
        for msg in history
    )


def rewrite_query(
        query: str,
        history: list[Message],
        summary: ConversationSummary | None = None,
) -> str:
    """Turn a multi-turn follow-up message into a standalone query using summary + recent turns."""
    cleaned_query = query.strip()
    if not history and summary is None:
        return cleaned_query

    bounded_history = history[-settings.max_history_messages:]
    context_parts: list[str] = []

    if summary is not None:
        context_parts.append(f"Earlier Conversation Summary:\n{_format_summary(summary)}")
    if bounded_history:
        context_parts.append(f"Recent Turns:\n{_format_history(bounded_history)}")

    prompt = (
        f"{'\n\n'.join(context_parts)}\n\n"
        f"Latest Customer Message: {cleaned_query}"
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REWRITE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=RewrittenQuery,
                temperature=0.0,
            ),
        )
        if isinstance(response.parsed, RewrittenQuery):
            rewritten = response.parsed.standalone_query.strip()
            return rewritten if rewritten else cleaned_query
        if response.text:
            parsed = RewrittenQuery.model_validate_json(response.text)
            rewritten = parsed.standalone_query.strip()
            return rewritten if rewritten else cleaned_query
        return cleaned_query
    except Exception:
        return cleaned_query
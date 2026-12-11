import logging
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.core.config import settings
from app.db.models import Message

SUMMARY_SYSTEM_PROMPT = """You summarize e-commerce customer support conversations into concise, factual memory notes.
Rules:
1. Merge the existing summary (if provided) with the new conversation turns into one updated summary.
2. Preserve key facts: customer questions, product names, order IDs, policy rules discussed, and resolutions given.
3. Keep it under 120 words using crisp, factual sentences—no greetings or filler."""


logger = logging.getLogger(__name__)


class ConversationSummary(BaseModel):
    narrative: str = Field(
        description="Concise 1-2 sentence overview of what the customer wants and what was answered."
    )
    order_ids: list[str] = Field(
        default_factory=list,
        description="Exact order IDs or tracking numbers mentioned in the chat.",
    )
    key_facts: list[str] = Field(
        default_factory=list,
        description="Confirmed facts, product names, and policy rules already established.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Unresolved customer questions or pending follow-ups.",
    )


def summarize_conversation(
        previous_summary: ConversationSummary | None,
        recent_messages: list[Message],
) -> ConversationSummary | None:
    """Condense previous structured summary and recent turns into a ConversationSummary."""
    if not recent_messages:
        return previous_summary
    formatted_turns = "\n".join(
        f"{'Customer' if m.role == 'user' else 'Agent'}: {m.content}"
        for m in recent_messages
    )

    sections: list[str] = []
    if previous_summary:
        sections.append(f"Existing Summary JSON:\n{previous_summary.model_dump_json()}")
    sections.append(f"Latest Conversation Turns:\n{formatted_turns}")
    prompt = "\n\n".join(sections)

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SUMMARY_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=ConversationSummary,
                temperature=0.0,
            ),
        )
        if isinstance(response.parsed, ConversationSummary):
            return response.parsed
        if response.text:
            return ConversationSummary.model_validate_json(response.text)
        return previous_summary
    except Exception:
        logger.exception("Conversation summarization failed; retaining previous summary.")
        return previous_summary
    


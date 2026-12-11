from google.genai import types
from pydantic import BaseModel, Field

from app.agent.prompts.rag_prompt import GROUNDED_SYSTEM_PROMPT, FALLBACK_ANSWER
from app.core.config import settings
from app.rag.embeddings import get_gemini_client
from app.rag.rerank import RetrievedChunk
from app.rag.retriever import retrieve_relevant_chunks
from app.agent.summarizer import ConversationSummary
from app.db.models import Message



class SourceCitation(BaseModel):
    document: str
    section: str
    score: float


class SupportAnswer(BaseModel):
    answer: str
    sources: list[SourceCitation]
    confidence: float


class GroundedGeneration(BaseModel):
    answerable: bool = Field(
        description="True only if the Policy Excerpts directly answer the question; False otherwise."
    )
    answer: str = Field(
        description=f'Grounded answer with [document - section] citations, or "{FALLBACK_ANSWER}".'
    )


def _normalize_apostrophes(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'")


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n--\n\n".join(f"Source: [{c.document} - {c.section}]\n{c.text}" for c in chunks)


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

def _extract_cited_sources(
    answer_text: str,
    retrieved: list[RetrievedChunk],
) -> list[SourceCitation]:
    lower_answer = answer_text.lower()
    cited: list[SourceCitation] = []
    seen: set[tuple[str, str]] = set()

    for chunk in retrieved:
        tag = f"[{chunk.document} - {chunk.section}]".lower()
        key = (chunk.document, chunk.section)
        if tag in lower_answer and key not in seen:
            seen.add(key)
            cited.append(
                SourceCitation(
                    document=chunk.document,
                    section=chunk.section,
                    score=chunk.final_score,
                )
            )
    return cited


def generate_ground_answer(
    question: str,
    chunks: list[RetrievedChunk] | None = None,
    history: list[Message] | None = None,
    summary: ConversationSummary | None = None,
) -> SupportAnswer:
    retrieved = chunks if chunks is not None else retrieve_relevant_chunks(question)

    if not retrieved or retrieved[0].final_score < settings.retreival_score_threshold:
        top_score = retrieved[0].final_score if retrieved else 0.0
        return SupportAnswer(
            answer=FALLBACK_ANSWER,
            sources=[],
            confidence=top_score,
        )

    prompt_sections = [f"Policy Excerpts:\n{format_context(retrieved)}"]
    if summary is not None:
        prompt_sections.append(f"Earlier Conversation Summary:\n{_format_summary(summary)}")
    if history:
        prompt_sections.append(f"Recent Conversation History:\n{_format_history(history)}")
    prompt_sections.append(f"Customer Question: {question}")

    client = get_gemini_client()

    response = client.models.generate_content(
        model=settings.llm_model,
        contents="\n\n".join(prompt_sections),
        config=types.GenerateContentConfig(
            system_instruction=GROUNDED_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=GroundedGeneration,
            temperature=0.2,
        ),
    )
    if isinstance(response.parsed, GroundedGeneration):
        parsed = response.parsed
    elif response.text:
        parsed = GroundedGeneration.model_validate_json(response.text)
    else:
        return SupportAnswer(answer=FALLBACK_ANSWER, sources=[], confidence=0.0)
    
    answer_text = parsed.answer.strip()
    normalized_answer = _normalize_apostrophes(answer_text).lower()
    normalized_fallback = _normalize_apostrophes(FALLBACK_ANSWER).lower()

    if not parsed.answerable or not answer_text or normalized_fallback in normalized_answer:
        return SupportAnswer(
            answer=FALLBACK_ANSWER,
            sources=[],
            confidence=0.0,
        )

    citations = _extract_cited_sources(answer_text, retrieved)
    if not citations:
        citations = [
            SourceCitation(
                document=c.document,
                section=c.section,
                score=c.final_score,
            )
            for c in retrieved
            if c.final_score >= settings.retreival_score_threshold
        ]

    return SupportAnswer(
        answer=answer_text,
        sources=citations,
        confidence=retrieved[0].final_score,
    )

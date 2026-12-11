import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.agent.rag_responder import SourceCitation
from app.agent.summarizer import ConversationSummary
from app.db.repository import (
    ConversationAccessError,
    ConversationNotFoundError,
    get_authorized_conversation,
    parse_summary,
)
from app.db.session import get_db

router = APIRouter(prefix="/conversations", tags=["Conversations"])

class MessageMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    sources: list[SourceCitation] = Field(default_factory=list[SourceCitation])
    confidence: float | None = None
    rewritten_query: str | None = None


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: str
    content: str
    metadata: MessageMetadata
    created_at: datetime


class ConversationDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    customer_id: str
    title: str | None
    summary: ConversationSummary | None = None
    created_at: datetime
    updated_at: datetime
    messages: list[MessageRead]


def resolve_customer_id(
        x_customer_id: str | None = Header(default=None, alias="X-Customer-ID"),
) -> str:
    resolved = (x_customer_id or "").strip()
    if not resolved:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Customer identity required via X-Customer-ID header or customer_id query parameter.",
        )
    return resolved

@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conversation_id: uuid.UUID,
    customer_id: str = Depends(resolve_customer_id),
    db: Session = Depends(get_db),
) -> ConversationDetailResponse:
    try:
        conversation = get_authorized_conversation(
            db,
            conversation_id=conversation_id,
            customer_id=customer_id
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

    serialized_messages = [
        MessageRead(
            id=msg.id,
            role=msg.role,
            content=msg.content,
            metadata=MessageMetadata.model_validate(msg.metadata_json or {}),
            created_at=msg.created_at,
        )
        for msg in conversation.messages
    ]

    return ConversationDetailResponse(
        id=conversation.id,
        customer_id=conversation.customer_id,
        title=conversation.title,
        summary=parse_summary(conversation.summary),
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=serialized_messages,
    )
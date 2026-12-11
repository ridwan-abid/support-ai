from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging

from sqlalchemy import text
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from qdrant_client import QdrantClient

from app.agent.graph import close_checkpointer, init_checkpointer  # [M4 ADDED]
from app.api.approvals import router as approvals_router  # [M4 ADDED]
from app.api.messages import router as messages_router
from app.api.conversations import router as conversation_router
from app.api.internal import router as internal_router
from app.api.orders import router as orders_router
from app.core.config import settings
from app.db.session import engine

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    try:
        init_checkpointer()
    except Exception as exc:
        logger.warning("Checkpointer startup skipped (%s); will fallback if needed.", exc)
    yield
    close_checkpointer()

app = FastAPI(title="Support AI", version="0.4.0", lifespan=lifespan)
app.include_router(messages_router)
app.include_router(conversation_router)
app.include_router(orders_router)
app.include_router(internal_router)
app.include_router(approvals_router)  # [M4 ADDED]


def check_postgres() -> str:
    with engine.connect() as conn:
        conn.execute(text("SELECT 1;"))
    return "connected"


def check_qdrant() -> str:
    client = QdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=2
    )
    try:
        client.get_collections()
    finally:
        client.close()
    return "connected"


@app.get("/health")
def health_check() -> JSONResponse:
    checks = {"postgres": "disconnected", "qdrant": "disconnected"}
    healthy = True

    try:
        checks["postgres"] = check_postgres()
    except Exception as exc:
        checks["postgres"] = f"error: {type(exc).__name__}"
        healthy = False

    try:
        checks["qdrant"] = check_qdrant()
    except Exception as exc:
        checks["qdrant"] = f"error: {type(exc).__name__}"
        healthy = False

    code = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(
        status_code=code,
        content={"status": "ok" if healthy else "degraded", **checks},
    )

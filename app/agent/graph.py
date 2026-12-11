import logging
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from app.agent.nodes import (
    classify_node,
    decide_node,
    draft_node,
    ground_check_node,
    lookup_order_node,
    persist_node,
    propose_action_node,
    retrieve_node,
)
from app.agent.state import SupportState
from app.core.config import settings

logger = logging.getLogger(__name__)

_pool: ConnectionPool[Connection[DictRow]] | None = None
_checkpointer: BaseCheckpointSaver[Any] | None = None
_compiled_graph: Any = None

def _route_after_classify(state: SupportState) -> str:
    if state.get("needs_human") or int(state.get("step_count", 0)) >= settings.max_graph_steps:
        return "draft"

    intent = state.get("intent")
    if intent == "policy_question":
        return "retrieve"
    if intent == "order_status":
        return "lookup_order"
    if intent == "action_request":
        return "propose_action"
    return "draft"


def _route_after_ground_check(state: SupportState) -> str:
    step = int(state.get("step_count", 0))
    attempts = int(state.get("draft_attempts", 1))
    if (
        not state.get("ground_check_passed", True)
        and not state.get("needs_human")
        and attempts < 2
        and step < settings.max_graph_steps
    ):
        return "draft"
    return "decide"

def build_support_graph(checkpointer: BaseCheckpointSaver[Any]) -> Any:
    builder = StateGraph(SupportState)

    builder.add_node("classify", classify_node) # type: ignore[reportUnknownMemberType]
    builder.add_node("retrieve", retrieve_node) # type: ignore[reportUnknownMemberType]
    builder.add_node("lookup_order", lookup_order_node) # type: ignore[reportUnknownMemberType]
    builder.add_node("propose_action", propose_action_node) # type: ignore[reportUnknownMemberType]
    builder.add_node("draft", draft_node) # type: ignore[reportUnknownMemberType]
    builder.add_node("ground_check", ground_check_node) # type: ignore[reportUnknownMemberType]
    builder.add_node("decide", decide_node) # type: ignore[reportUnknownMemberType]
    builder.add_node("persist", persist_node) # type: ignore[reportUnknownMemberType]

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        _route_after_classify,
        {
            "retrieve": "retrieve",
            "lookup_order": "lookup_order",
            "propose_action": "propose_action",
            "draft": "draft",
        },
    )
    builder.add_edge("retrieve", "draft")
    builder.add_edge("lookup_order", "draft")
    builder.add_edge("propose_action", "draft")
    builder.add_edge("draft", "ground_check")
    builder.add_conditional_edges(
        "ground_check",
        _route_after_ground_check,
        {
            "draft": "draft",
            "decide": "decide",
        },
    )
    builder.add_edge("decide", "persist")
    builder.add_edge("persist", END)

    return builder.compile(checkpointer=checkpointer) # type: ignore[reportUnknownMemberType]


def init_checkpointer() -> None:
    """Initialize the Postgres-backed LangGraph checkpointer and create tables."""
    global _pool, _checkpointer, _compiled_graph
    if _checkpointer is not None:
        return

    _pool =ConnectionPool[Connection[DictRow]](
        conninfo=settings.database_url,
        max_size=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    pg_saver = PostgresSaver(_pool)
    pg_saver.setup()
    _checkpointer = pg_saver
    _compiled_graph = build_support_graph(_checkpointer)
    logger.info("Initialized LangGraph PostgresSaver checkpointer.")


def close_checkpointer() -> None:
    global _pool, _checkpointer, _compiled_graph
    if _pool is not None:
        _pool.close()
    _pool = None
    _checkpointer = None
    _compiled_graph = None


def set_checkpointer_override(checkpointer: BaseCheckpointSaver[Any] | None) -> None:
    """Allow tests to inject an InMemorySaver or custom checkpointer."""
    global _checkpointer, _compiled_graph
    _checkpointer = checkpointer
    _compiled_graph = build_support_graph(checkpointer) if checkpointer is not None else None


def get_support_graph() -> Any:
    """Return the compiled LangGraph instance, falling back to InMemorySaver if uninitialized."""
    global _checkpointer, _compiled_graph
    if _compiled_graph is not None:
        return _compiled_graph

    try:
        init_checkpointer()
    except Exception as exc:
        logger.warning(
            "PostgresSaver unavailable (%s); falling back to InMemorySaver.", exc
        )
        _checkpointer = InMemorySaver()
        _compiled_graph = build_support_graph(_checkpointer)

    return _compiled_graph
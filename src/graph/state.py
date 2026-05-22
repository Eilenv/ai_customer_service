from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class CustomerServiceState(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    user_profile: dict
    intent: str
    retrieved_docs: list[dict]
    tool_results: list[dict]
    final_response: str
    sources: list[str]
    needs_human: bool
    confidence: float
    token_usage: dict[str, int]


def initial_state(user_id: str, user_profile: dict | None = None) -> CustomerServiceState:
    return {
        "messages": [],
        "user_id": user_id,
        "user_profile": user_profile or {},
        "intent": "",
        "retrieved_docs": [],
        "tool_results": [],
        "final_response": "",
        "sources": [],
        "needs_human": False,
        "confidence": 1.0,
        "token_usage": {},
    }

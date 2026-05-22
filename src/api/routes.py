from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.graph.state import initial_state
from src.graph.router import graph_app
from src.memory.user_memory import user_memory
from src.memory.conversation import conversation_store
from src.monitoring.token_tracker import token_tracker
from src.tools.orders import lookup_order
from src.tools.address import get_address, update_address

router = APIRouter(prefix="/api/v1", tags=["customer-service"])


class ChatRequest(BaseModel):
    user_id: str
    message: str
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    intent: str
    sources: list[str]
    needs_human: bool
    token_usage: dict
    conversation_id: str


class AddressUpdateRequest(BaseModel):
    user_id: str
    new_address: str


class OrderQueryRequest(BaseModel):
    user_id: str
    order_id: str | None = None


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    conv_id = req.conversation_id or req.user_id

    # 加载用户记忆
    profile = user_memory.get(req.user_id)

    # 初始化状态
    state = initial_state(req.user_id, profile)
    conversation_store.append(conv_id, "user", req.message)

    # 添加历史消息
    history = conversation_store.get(conv_id)
    state["messages"] = history

    # 运行 graph
    result = graph_app.invoke(state)

    # 保存记忆
    conversation_store.append(conv_id, "assistant", result["final_response"])
    user_memory.record_interaction(req.user_id, req.message, result["final_response"])
    user_memory.update(req.user_id, "history_summary", result.get("intent", ""))

    return ChatResponse(
        reply=result["final_response"],
        intent=result.get("intent", "general_qa"),
        sources=result.get("sources", []),
        needs_human=result.get("needs_human", False),
        token_usage=token_tracker.snapshot(),
        conversation_id=conv_id,
    )


@router.get("/orders")
def query_orders(user_id: str, order_id: str | None = None):
    orders = lookup_order(user_id, order_id)
    if not orders:
        raise HTTPException(status_code=404, detail="未找到订单")
    return {"orders": orders}


@router.get("/address")
def query_address(user_id: str):
    addr = get_address(user_id)
    if addr is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    return {"user_id": user_id, "address": addr}


@router.post("/address")
def change_address(req: AddressUpdateRequest):
    result = update_address(req.user_id, req.new_address)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result)
    return result


@router.get("/token-usage")
def get_token_usage():
    return token_tracker.snapshot()


@router.get("/health")
def health():
    return {"status": "ok"}

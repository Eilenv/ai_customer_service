from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from src.graph.state import CustomerServiceState
from src.rag.context import get_llm, classify_intent
from src.tools.orders import lookup_order
from src.tools.address import get_address, update_address
from src.tools.fallback import escalate_to_human, check_fallback_needed
from src.memory.user_memory import user_memory
from src.monitoring.token_tracker import token_tracker
from src.monitoring.cache import response_cache

SYSTEM_PROMPT = """你是一个专业的AI智能客服助手。你的职责包括：
1. 查询订单状态和详情
2. 帮助用户修改收货地址
3. 回答常见问题
4. 在无法处理时，升级给人工客服

回复规则：
- 简洁专业，直接回答问题
- 涉及订单和地址操作时，先确认用户身份
- 如果检索到知识库内容，基于检索内容作答
- 每次回答末尾附上信息来源（如有）"""


_FALLBACK_KEYWORDS = {
    "order_query": ["订单", "订", "物流", "快递"],
    "address_change": ["地址", "收货", "改地址"],
    "human_fallback": ["投诉", "退款", "赔偿"],
}


def _keyword_classify(text: str) -> str:
    for intent, kws in _FALLBACK_KEYWORDS.items():
        if any(kw in text for kw in kws):
            return intent
    return "general_qa"


def classify_node(state: CustomerServiceState) -> dict:
    """意图分类节点：分析用户消息，决定对话路由"""
    last_msg = state["messages"][-1]
    user_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
    token_tracker.add(user_text, role="input")

    try:
        result = classify_intent(user_text)
        intent = result.get("intent", "general_qa")
    except Exception:
        intent = _keyword_classify(user_text)

    return {"intent": intent}


def retrieve_node(state: CustomerServiceState) -> dict:
    """RAG 检索节点：从向量数据库检索相关上下文"""
    from src.rag.retriever import load_vectorstore

    last_msg = state["messages"][-1]
    user_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    store = load_vectorstore()
    if store is None:
        return {"retrieved_docs": [], "sources": []}

    results = store.similarity_search_with_score(user_text, k=3)
    docs = []
    sources = []
    for doc, score in results:
        if score < 0.8:  # 相关性阈值
            docs.append({"content": doc.page_content, "score": score})
            sources.append(doc.metadata.get("source", "知识库"))

    return {"retrieved_docs": docs, "sources": sources}


def order_query_node(state: CustomerServiceState) -> dict:
    """订单查询节点"""
    user_id = state["user_id"]
    last_msg = state["messages"][-1]
    user_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    # 尝试解析订单号
    import re
    order_match = re.search(r"ORD-\d{4}", user_text)
    order_id = order_match.group() if order_match else None

    orders = lookup_order(user_id, order_id)
    return {"tool_results": [{"tool": "order_query", "result": orders}]}


def address_change_node(state: CustomerServiceState) -> dict:
    """地址修改节点"""
    user_id = state["user_id"]
    last_msg = state["messages"][-1]
    user_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    current = get_address(user_id)
    if current is None:
        return {"tool_results": [{"tool": "address_change", "result": {"success": False, "reason": "用户不存在"}}]}

    # 尝试从消息中提取新地址
    new_addr = _extract_address(user_text)
    if new_addr is None:
        return {
            "tool_results": [{
                "tool": "address_change",
                "result": {"success": False, "reason": "未能识别新地址", "current_address": current},
            }]
        }

    result = update_address(user_id, new_addr)
    return {"tool_results": [{"tool": "address_change", "result": result}]}


def generate_node(state: CustomerServiceState) -> dict:
    """回复生成节点：基于所有上下文生成最终回复"""
    intent = state["intent"]
    tool_results = state.get("tool_results", [])
    retrieved_docs = state.get("retrieved_docs", [])
    user_profile = state["user_profile"]

    # 组装上下文
    context_parts = []
    if user_profile:
        context_parts.append(f"用户画像: {user_profile}")
    if retrieved_docs:
        docs_text = "\n".join(d.get("content", "") for d in retrieved_docs)
        context_parts.append(f"知识库参考:\n{docs_text}")
    if tool_results:
        context_parts.append(f"工具执行结果:\n{tool_results}")

    context = "\n\n".join(context_parts)

    # 检查缓存
    last_msg = state["messages"][-1]
    user_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
    cached = response_cache.get(state["user_id"], user_text)
    if cached:
        token_tracker.add(cached, role="response_cached")
        return {
            "final_response": cached,
            "needs_human": False,
            "confidence": 0.95,
        }

    llm = get_llm()
    system_msg = SystemMessage(content=SYSTEM_PROMPT)
    history_msgs = state["messages"][:-1]
    context_msg = HumanMessage(content=f"上下文信息:\n{context}\n\n用户问题:\n{user_text}")

    # 估算并记录 token
    full_text = SYSTEM_PROMPT + context + user_text
    token_tracker.add(full_text, role="system_context")

    try:
        response = llm.invoke([system_msg, *history_msgs[-6:], context_msg])
        final_text = response.content
        token_tracker.add(final_text, role="response")

        # 附加来源引用
        sources = state.get("sources", [])
        if sources:
            final_text += "\n\n📎 参考来源: " + ", ".join(sources)

        response_cache.set(state["user_id"], user_text, final_text)

        return {
            "final_response": final_text,
            "needs_human": False,
            "confidence": 0.85,
        }
    except Exception as e:
        return {
            "final_response": "抱歉，系统暂时无法处理您的请求。正在为您转接人工客服...",
            "needs_human": True,
            "confidence": 0.1,
        }


def human_fallback_node(state: CustomerServiceState) -> dict:
    """人工兜底节点"""
    ticket = escalate_to_human(
        state["user_id"],
        reason=f"AI置信度不足 ({state.get('confidence', 'N/A')})",
        context={"last_messages": [str(m) for m in state["messages"][-3:]]},
    )
    return {
        "final_response": f"已为您转接人工客服 (工单号: {ticket['ticket_id']})，请稍候。",
        "needs_human": True,
        "tool_results": [{"tool": "human_fallback", "result": ticket}],
    }


def check_confidence_node(state: CustomerServiceState) -> dict:
    """置信度检查节点：低于阈值则转人工"""
    confidence = state.get("confidence", 1.0)
    return {"needs_human": check_fallback_needed(confidence)}


def _extract_address(text: str) -> str | None:
    """简单从文本中提取地址"""
    keywords = ["地址", "改成", "修改为", "新地址", "改为"]
    for kw in keywords:
        if kw in text:
            idx = text.index(kw) + len(kw)
            candidate = text[idx:].strip().strip("：:是为").strip()
            if candidate:
                return candidate
    return None

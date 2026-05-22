from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.config import settings

_RETRIEVAL_PROMPT = """你是一个客服助手的上下文检索器。
根据用户问题，提取关键语义点。返回一个 JSON:
{"keywords": ["kw1", "kw2"], "intent": "order_query|address_change|general_qa|human_fallback"}
"""


def get_llm() -> ChatOpenAI:
    kwargs = dict(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        temperature=0.3,
    )
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    return ChatOpenAI(**kwargs)


def classify_intent(user_message: str) -> dict:
    llm = get_llm()
    resp = llm.invoke([
        SystemMessage(content=_RETRIEVAL_PROMPT),
        HumanMessage(content=user_message),
    ])
    return _parse_json(resp.content)


def build_context(retrieved_docs: list[dict], user_profile: dict, max_tokens: int = 2000) -> str:
    parts = []
    if user_profile:
        parts.append(f"用户信息：{user_profile}")

    for i, doc in enumerate(retrieved_docs, 1):
        parts.append(f"[来源{i}] {doc.get('content', '')}")

    ctx = "\n\n".join(parts)
    return ctx[: max_tokens * 2]


def _parse_json(raw: str) -> dict:
    import json, re

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        return json.loads(match.group())
    return {"keywords": [], "intent": "general_qa"}
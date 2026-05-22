"""Streamlit 演示界面：AI智能客服系统"""

import os
import time
import hashlib
import streamlit as st

from src.graph.state import initial_state
from src.tools.orders import lookup_order
from src.tools.address import get_address, update_address
from src.tools.fallback import escalate_to_human, check_fallback_needed
from src.memory.user_memory import user_memory
from src.monitoring.token_tracker import token_tracker
from src.monitoring.cache import response_cache


from src.config import settings as _cfg
HAS_API_KEY = bool(_cfg.llm_api_key)

# ---------- Mock RAG engine (no API key, uses test_product.txt locally) ----------

_PRODUCT_DB = {
    "智能插座": {"型号": "SH-P01", "批发价": "$12.5/个", "MOQ": "100个", "认证": "FCC, CE, RoHS", "功能": "手机远程控制，定时开关，电量统计，兼容 Alexa/Google Home"},
    "智能灯泡": {"型号": "LE-RGB", "批发价": "$8.9/个", "MOQ": "200个", "认证": "FCC, CE", "功能": "1600万色，语音调光，场景模式，Wi-Fi 2.4GHz"},
    "门磁传感器": {"型号": "SM-02", "批发价": "$15.8/个", "MOQ": "50个", "功能": "实时监测门窗开关，手机报警，电池寿命12个月"},
}

_FAQ_DB = {
    "MOQ": "不同产品MOQ不同：智能插座100个，灯泡200个，门磁50个。支持混批，总数量达到最高MOQ即可。",
    "起订量": "不同产品MOQ不同：智能插座100个，灯泡200个，门磁50个。支持混批，总数量达到最高MOQ即可。",
    "交货": "确认订单并收到预付款后，样品2-3天，批量订单15-20天。大额订单（>1000个）可加急到10天。",
    "发货": "确认订单并收到预付款后，样品2-3天，批量订单15-20天。大额订单（>1000个）可加急到10天。",
    "付款": "接受T/T（电汇），L/C（信用证），支付宝国际。首次合作通常预付30%定金，尾款见提单副本。",
    "支付": "接受T/T（电汇），L/C（信用证），支付宝国际。首次合作通常预付30%定金，尾款见提单副本。",
    "样品": "提供免费样品，但客户需承担运费。样品会在1-2天内发出。",
    "售后": "产品质保12个月。质量问题，我们承担退换货费用；非质量问题，客户承担运费。提供24小时在线技术支持。",
    "质保": "产品质保12个月。质量问题，我们承担退换货费用；非质量问题，客户承担运费。提供24小时在线技术支持。",
    "联系方式": "邮箱：sales@smarthome.com | 电话：+86 755 1234 5678 | 企业微信：SmartHome_Sale",
    "公司": "SmartHome是一家专注于智能家居产品出口的跨境电商企业，成立于2015年，主要市场为北美、欧洲和东南亚。年销售额超5000万美元，旗下品牌「SmartHome」和「LifeEase」。",
}

_INTENT_KEYWORDS = {
    "order_query": ["订单", "订", "物流", "快递", "到哪"],
    "address_change": ["地址", "改地址", "收货", "修改地址"],
    "human_fallback": ["投诉", "退款", "赔偿", "律师", "消协"],
}


def mock_classify(text: str) -> str:
    for intent, kws in _INTENT_KEYWORDS.items():
        if any(kw in text for kw in kws):
            return intent
    return "general_qa"


def mock_generate(intent: str, user_text: str) -> str:
    if intent == "human_fallback":
        ticket = escalate_to_human("demo-user", "用户问题需人工介入")
        return f"您的问题需要人工客服介入处理。工单已生成：**TKT-{ticket['ticket_id']}**\n预计10分钟内会有客服与您联系。"

    if intent == "address_change":
        for kw in ["改成", "修改为", "新地址", "改为"]:
            if kw in user_text:
                idx = user_text.index(kw) + len(kw)
                new_addr = user_text[idx:].strip().strip("：:是为").strip()
                if new_addr:
                    result = update_address("demo-user", new_addr)
                    return f"地址已更新！\n旧地址：{result['old_address']}\n新地址：{result['new_address']}"
        return f"已收到您的地址修改请求。当前地址为「{get_address('demo-user')}」。\n请回复您的新地址，格式如：改成 上海市浦东新区xxx路100号"

    if intent == "order_query":
        orders = lookup_order("demo-user")
        if not orders:
            return "未找到您的订单记录。请确认是否已登录正确的账号。"
        lines = [f"- **{o['order_id']}** {o['items'][0]['name']} x{o['items'][0]['qty']}  ¥{o['items'][0]['price']}  状态：{o['status']}" for o in orders]
        return "已为您查到以下订单：\n" + "\n".join(lines) + "\n\n请问您需要进一步操作哪个订单？"

    # general_qa: 基于 _FAQ_DB 和 _PRODUCT_DB 做关键词检索
    return _rag_mock_reply(user_text)


def _rag_mock_reply(text: str) -> str:
    """模拟 RAG：关键词匹配知识库 + 产品库"""
    parts: list[str] = []
    sources: list[str] = []

    # 匹配产品
    for pname, info in _PRODUCT_DB.items():
        if pname in text or info["型号"] in text:
            parts.append(
                f"**{pname}**（型号: {info['型号']}）\n"
                f"- 批发价: {info['批发价']} (MOQ {info['MOQ']})\n"
                f"- 认证: {info.get('认证', 'N/A')}\n"
                f"- 功能: {info['功能']}"
            )
            sources.append(f"产品库 - {pname}")

    # 匹配 FAQ
    for kw, answer in _FAQ_DB.items():
        if kw in text:
            parts.append(answer)
            sources.append(f"FAQ - {kw}")
            break  # 只匹配第一个 FAQ

    if not parts:
        parts.append(
            "根据知识库信息：\n"
            "我司主营 **SmartHome** 和 **LifeEase** 品牌智能家居产品出口，"
            "包括智能插座（SH-P01）、LED智能灯泡（LE-RGB）、门磁传感器（SM-02）等。\n\n"
            "您可咨询以下方面：\n"
            "- 产品价格与MOQ\n"
            "- 交货期与物流\n"
            "- 付款方式\n"
            "- 样品申请\n"
            "- 售后服务与质保\n\n"
            "请问您想了解哪个方面？"
        )
        sources.append("知识库 - 公司简介")

    reply = "\n\n".join(parts)
    if sources:
        reply += "\n\n📎 参考来源: " + ", ".join(sources)
    return reply


# ---------- LLM helpers (must be defined before UI code) ----------

def _llm_classify(text: str) -> str:
    from src.rag.context import classify_intent
    result = classify_intent(text)
    return result.get("intent", "general_qa")


def _llm_generate(text: str, intent: str) -> str:
    from src.graph.router import graph_app
    from langchain_core.messages import HumanMessage

    state = initial_state("demo-user", user_memory.get("demo-user"))
    state["messages"] = [HumanMessage(content=text)]

    result = graph_app.invoke(state)
    user_memory.record_interaction("demo-user", text, result["final_response"])
    return result["final_response"]


# ---------- Streamlit UI ----------
st.set_page_config(page_title="AI智能客服系统", page_icon="🤖", layout="wide")

# Sidebar
with st.sidebar:
    st.title("⚙️ 系统面板")

    if not HAS_API_KEY:
        st.warning("⚠️ 未设置 LLM_API_KEY，使用模拟模式运行")

    st.metric("运行模式", "LLM 全功能" if HAS_API_KEY else "模拟演示")

    st.divider()
    st.subheader("Token 用量")
    col1, col2 = st.columns(2)
    col1.metric("累计", f"{token_tracker.total}")
    col2.metric("告警阈值", f"{os.getenv('MAX_TOKEN_ALERT', '100,000')}")

    st.divider()
    st.subheader("图结构 (7节点)")
    st.markdown("""
    ```
    classify ──┬── retrieve ──┬── generate ── END
               ├── order_query ─┘       │
               ├── address_change ─┘    │ (低置信度)
               └── human_fallback ──────┘
    ```
    """)

    st.divider()
    st.subheader("知识库")
    st.caption("test_product.txt — 智能家居跨境电商")
    st.markdown("""
    - SmartHome 智能插座 SH-P01
    - LifeEase LED灯泡 LE-RGB
    - 门磁传感器 SM-02
    - FAQ: MOQ/交货/付款/售后
    """)

    st.divider()
    st.caption("AI智能客服系统 v0.1.0")

# Main chat area
st.title("🤖 AI智能客服系统")
st.caption("具备高级RAG功能 | LangGraph 多轮对话 | 向量检索 | 人工兜底")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.conv_id = hashlib.sha256(str(time.time()).encode()).hexdigest()[:12]
    st.session_state.total_tokens = 0

# Chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            cols = st.columns(len(msg["meta"]))
            for i, (k, v) in enumerate(msg["meta"].items()):
                cols[i].caption(f"{k}: {v}")

# Input
if prompt := st.chat_input("请输入您的问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Step 1: intent classification
        intent = mock_classify(prompt) if not HAS_API_KEY else _llm_classify(prompt)
        intent_labels = {
            "order_query": "📦 订单查询",
            "address_change": "📍 地址修改",
            "general_qa": "📚 知识问答",
            "human_fallback": "👤 人工兜底",
        }

        # Step 2: check cache
        cached = response_cache.get("demo-user", prompt)
        if cached:
            response = cached
            from_cache = True
        else:
            from_cache = False
            with st.spinner(f"意图识别：{intent_labels.get(intent, intent)}..."):
                if HAS_API_KEY:
                    response = _llm_generate(prompt, intent)
                else:
                    time.sleep(0.3)
                    response = mock_generate(intent, prompt)
            response_cache.set("demo-user", prompt, response)

        # Step 3: confidence check
        confidence = 0.85 if intent != "human_fallback" else 0.3
        needs_human = intent == "human_fallback" or not HAS_API_KEY and confidence < 0.5

        # Step 4: track tokens
        token_tracker.add(prompt, role="input")
        token_tracker.add(response, role="response")

        st.markdown(response)

        # Meta tags
        meta_cols = st.columns(4)
        meta_cols[0].caption(f"意图: {intent_labels.get(intent, intent)}")
        meta_cols[1].caption(f"置信度: {confidence:.0%}")
        meta_cols[2].caption(f"Token: {token_tracker.total}")
        meta_cols[3].caption("⚠️ 已转人工" if needs_human else "✅ AI自主处理")

        if from_cache:
            st.caption("⚡ 缓存命中")

        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "meta": {
                "意图": intent_labels.get(intent, intent),
                "置信度": f"{confidence:.0%}",
                "Token": str(token_tracker.total),
            }
        })

        # Auto-escalate if needed
        if needs_human and intent != "human_fallback":
            with st.spinner("转接人工客服中..."):
                time.sleep(0.5)
                ticket = escalate_to_human("demo-user", f"低置信度({confidence:.0%})")
                st.warning(f"已生成工单 {ticket['ticket_id']}，客服将尽快联系您。")

# Clear button
if st.session_state.messages and st.sidebar.button("清空对话", use_container_width=True):
    st.session_state.messages = []
    response_cache._store.clear()
    st.rerun()


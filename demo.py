"""演示脚本：验证所有核心功能"""

import os

from src.graph.state import initial_state
from src.graph.router import graph_app, build_graph
from src.memory.user_memory import user_memory
from src.memory.conversation import conversation_store
from src.tools.orders import lookup_order
from src.tools.address import get_address, update_address
from src.tools.fallback import escalate_to_human, check_fallback_needed
from src.monitoring.token_tracker import token_tracker
from src.monitoring.cache import response_cache


def demo_order_query():
    print("=" * 50)
    print("[场景1] 订单查询工具")
    print("=" * 50)
    orders = lookup_order("u1")
    for o in orders:
        print(f"  订单 {o['order_id']}: {o['status']} | {o['items']}")
    assert len(orders) == 2, "应查到2个订单"
    print("  => 通过")
    print()


def demo_address_change():
    print("=" * 50)
    print("[场景2] 地址修改工具")
    print("=" * 50)
    old = get_address("u1")
    print(f"  旧地址: {old}")
    result = update_address("u1", "上海市浦东新区xxx路100号")
    print(f"  修改结果: {result}")
    assert result["success"] is True
    print("  => 通过")
    print()


def demo_fallback():
    print("=" * 50)
    print("[场景3] 人工兜底机制")
    print("=" * 50)
    print(f"  置信度 0.5 -> 需兜底: {check_fallback_needed(0.5)}")
    print(f"  置信度 0.9 -> 需兜底: {check_fallback_needed(0.9)}")
    assert check_fallback_needed(0.5) is True
    assert check_fallback_needed(0.9) is False
    ticket = escalate_to_human("u1", "AI无法理解用户意图")
    print(f"  工单: {ticket}")
    assert "ticket_id" in ticket
    print("  => 通过")
    print()


def demo_cache():
    print("=" * 50)
    print("[场景4] 响应缓存层")
    print("=" * 50)
    response_cache.set("u1", "退货政策是什么?", "7天内可无理由退货。")
    cached = response_cache.get("u1", "退货政策是什么?")
    print(f"  缓存命中: {cached}")
    assert cached == "7天内可无理由退货。"
    miss = response_cache.get("u1", "从来没问过的问题")
    print(f"  缓存未命中: {miss}")
    assert miss is None
    print("  => 通过")
    print()


def demo_token_tracking():
    print("=" * 50)
    print("[场景5] Token 用量监控")
    print("=" * 50)
    n1 = token_tracker.add("你好，我想查订单", role="input")
    n2 = token_tracker.add("您好，您的订单ORD-1001正在处理中", role="response")
    print(f"  本次输入: {n1} tokens, 本次输出: {n2} tokens")
    print(f"  累计用量: {token_tracker.snapshot()}")
    assert token_tracker.total > 0
    print("  => 通过")
    print()


def demo_memory():
    print("=" * 50)
    print("[场景6] 用户记忆系统")
    print("=" * 50)
    user_memory.update("u1", "preferences", {"language": "zh", "vip": True})
    user_memory.record_interaction("u1", "帮我查订单", "好的，您的订单是...")
    profile = user_memory.get("u1")
    print(f"  用户画像: {profile.get('preferences')}")
    print(f"  交互记录: {len(profile.get('interactions', []))} 条")
    assert profile.get("preferences") == {"language": "zh", "vip": True}
    assert len(profile.get("interactions", [])) >= 1
    print("  => 通过")
    print()


def demo_graph_structure():
    print("=" * 50)
    print("[场景7] Graph 图结构编译")
    print("=" * 50)
    graph = build_graph()
    nodes = list(graph.nodes.keys()) if hasattr(graph, 'nodes') else []
    print(f"  Graph 已编译，节点数: {len(nodes) if nodes else 'N/A (编译成功)'}")
    assert graph is not None
    print("  => 通过")
    print()


def demo_graph_flow():
    """仅在有 API key 时运行完整对话流程"""
    from src.config import settings as _s
    if not _s.llm_api_key:
        print("=" * 50)
        print("[场景8] Graph 对话流程 — 跳过 (需设置 LLM_API_KEY)")
        print("=" * 50)
        return

    print("=" * 50)
    print("[场景8] Graph 完整对话流程")
    print("=" * 50)

    user_id = "u1"
    conv_id = "demo-conv"

    state = initial_state(user_id, user_memory.get(user_id))
    conversation_store.append(conv_id, "user", "帮我查一下订单 ORD-1001")
    state["messages"] = conversation_store.get(conv_id)
    result = graph_app.invoke(state)
    print(f"  用户: 帮我查一下订单 ORD-1001")
    print(f"  意图: {result['intent']}")
    print(f"  客服: {result['final_response'][:120]}...")
    print(f"  需人工: {result['needs_human']}")
    print()
    print("  => 通过")
    print()


if __name__ == "__main__":
    demo_order_query()
    demo_address_change()
    demo_fallback()
    demo_cache()
    demo_token_tracking()
    demo_memory()
    demo_graph_structure()
    demo_graph_flow()
    print("=" * 50)
    print("全部验证完成!")
    print("=" * 50)

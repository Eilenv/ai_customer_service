from langgraph.graph import StateGraph, END

from src.graph.state import CustomerServiceState
from src.graph.nodes import (
    classify_node,
    retrieve_node,
    order_query_node,
    address_change_node,
    generate_node,
    human_fallback_node,
    check_confidence_node,
)


def route_by_intent(state: CustomerServiceState) -> str:
    intent = state["intent"]
    routes = {
        "order_query": "order_query",
        "address_change": "address_change",
        "human_fallback": "human_fallback",
    }
    return routes.get(intent, "retrieve")


def route_after_check(state: CustomerServiceState) -> str:
    return "human_fallback" if state.get("needs_human", False) else END


def build_graph() -> StateGraph:
    graph = StateGraph(CustomerServiceState)

    # 添加节点
    graph.add_node("classify", classify_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("order_query", order_query_node)
    graph.add_node("address_change", address_change_node)
    graph.add_node("generate", generate_node)
    graph.add_node("human_fallback", human_fallback_node)

    # 设置入口
    graph.set_entry_point("classify")

    # 意图路由
    graph.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "retrieve": "retrieve",
            "order_query": "order_query",
            "address_change": "address_change",
            "human_fallback": "human_fallback",
        },
    )

    # 所有分支汇聚到 generate
    graph.add_edge("retrieve", "generate")
    graph.add_edge("order_query", "generate")
    graph.add_edge("address_change", "generate")

    # generate 后检查置信度
    graph.add_conditional_edges(
        "generate",
        route_after_check,
        {"human_fallback": "human_fallback", END: END},
    )

    # human_fallback 结束
    graph.add_edge("human_fallback", END)

    return graph.compile()


graph_app = build_graph()

import uuid
from datetime import datetime, timezone


_MOCK_DB: dict[str, dict] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "user_id": "u1",
        "status": "已发货",
        "items": [{"name": "机械键盘", "qty": 1, "price": 399}],
        "address": "北京市朝阳区xxx路1号",
        "created_at": "2026-05-20T10:00:00Z",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "user_id": "u1",
        "status": "处理中",
        "items": [{"name": "降噪耳机", "qty": 1, "price": 699}],
        "address": "北京市朝阳区xxx路1号",
        "created_at": "2026-05-21T15:30:00Z",
    },
}


def lookup_order(user_id: str, order_id: str | None = None) -> list[dict]:
    """查询用户订单，不传order_id则返回全部订单"""
    orders = [o for o in _MOCK_DB.values() if o["user_id"] == user_id]
    if order_id:
        orders = [o for o in orders if o["order_id"] == order_id]
    return orders

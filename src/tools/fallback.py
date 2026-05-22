_HUMAN_QUEUE: list[dict] = []


def escalate_to_human(user_id: str, reason: str, context: dict | None = None) -> dict:
    """将对话升级给人工客服"""
    ticket = {
        "ticket_id": f"TKT-{abs(hash(f'{user_id}{reason}')) % 10000:04d}",
        "user_id": user_id,
        "reason": reason,
        "context": context or {},
        "status": "pending",
    }
    _HUMAN_QUEUE.append(ticket)
    return ticket


def check_fallback_needed(confidence: float, threshold: float = 0.6) -> bool:
    return confidence < threshold

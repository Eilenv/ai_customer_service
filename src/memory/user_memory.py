from datetime import datetime, timezone
from typing import Any


class UserMemory:
    """简易用户记忆层。在生产环境可替换为 Redis/DB 持久化。"""

    def __init__(self):
        self._store: dict[str, dict] = {}

    def get(self, user_id: str) -> dict:
        return self._store.get(user_id, {"preferences": {}, "history_summary": "", "last_seen": None})

    def update(self, user_id: str, key: str, value: Any):
        profile = self._store.setdefault(
            user_id, {"preferences": {}, "history_summary": "", "last_seen": None}
        )
        profile[key] = value
        profile["last_seen"] = datetime.now(timezone.utc).isoformat()

    def record_interaction(self, user_id: str, question: str, answer: str):
        profile = self.get(user_id)
        interactions = profile.setdefault("interactions", [])
        interactions.append({
            "question": question,
            "answer": answer,
            "ts": datetime.now(timezone.utc).isoformat(),
        })
        if len(interactions) > 50:  # 只保留最近50条
            interactions[:] = interactions[-50:]
        self._store[user_id] = profile


user_memory = UserMemory()

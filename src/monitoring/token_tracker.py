import tiktoken
from threading import Lock

from src.config import settings


class TokenTracker:
    """跟踪 token 消耗，达到阈值时告警"""

    def __init__(self):
        self._total = 0
        self._lock = Lock()
        self._encoder = tiktoken.encoding_for_model("gpt-4o-mini")

    def add(self, text: str, role: str = "response") -> int:
        tokens = len(self._encoder.encode(text))
        with self._lock:
            self._total += tokens
        self._check_alert()
        return tokens

    def add_explicit(self, prompt_tokens: int, completion_tokens: int):
        with self._lock:
            self._total += prompt_tokens + completion_tokens
        self._check_alert()

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    def _check_alert(self):
        if self._total >= settings.max_token_alert:
            print(f"[WARN] Token 用量已达 {self._total}，超出阈值 {settings.max_token_alert}")

    def snapshot(self) -> dict:
        return {"total_tokens": self.total, "alert_threshold": settings.max_token_alert}


token_tracker = TokenTracker()

import hashlib
import time
from threading import Lock

from src.config import settings


class ResponseCache:
    """简单的内存缓存层，可用于缓存常见问题的回答"""

    def __init__(self):
        self._store: dict[str, tuple[float, str]] = {}
        self._lock = Lock()
        self._max_size = settings.cache_max_size
        self._ttl = settings.cache_ttl

    def _key(self, user_id: str, question: str) -> str:
        return hashlib.sha256(f"{user_id}:{question}".encode()).hexdigest()

    def get(self, user_id: str, question: str) -> str | None:
        key = self._key(user_id, question)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            ts, value = entry
            if time.time() - ts > self._ttl:
                del self._store[key]
                return None
            return value

    def set(self, user_id: str, question: str, answer: str):
        key = self._key(user_id, question)
        with self._lock:
            if len(self._store) >= self._max_size:
                oldest = min(self._store, key=lambda k: self._store[k][0])
                del self._store[oldest]
            self._store[key] = (time.time(), answer)


response_cache = ResponseCache()

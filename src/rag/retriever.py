from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import Chroma

from src.config import settings


class QwenEmbeddings(Embeddings):
    """千问 DashScope 原生 Embedding 封装（兼容 LangChain Embeddings 接口）"""

    def __init__(self, api_key: str, model: str = "text-embedding-v2"):
        self.api_key = api_key
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_embed_single(self.api_key, t, self.model) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _embed_single(self.api_key, text, self.model)


def _embed_single(api_key: str, text: str, model: str) -> list[float]:
    import dashscope
    resp = dashscope.TextEmbedding.call(
        model=model,
        input=text,
        api_key=api_key,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Embedding API error: {resp.code} {resp.message}")
    return resp.output["embeddings"][0]["embedding"]


_embeddings: QwenEmbeddings | None = None


def get_embeddings() -> QwenEmbeddings:
    global _embeddings
    if _embeddings is None:
        api_key = settings.embedding_api_key or settings.llm_api_key
        _embeddings = QwenEmbeddings(api_key=api_key, model=settings.embedding_model)
    return _embeddings


def build_vectorstore(docs: list[str]) -> Chroma:
    store = Chroma.from_texts(
        docs,
        get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )
    return store


def load_vectorstore() -> Chroma | None:
    try:
        return Chroma(
            persist_directory=settings.chroma_persist_dir,
            embedding_function=get_embeddings(),
        )
    except Exception:
        return None
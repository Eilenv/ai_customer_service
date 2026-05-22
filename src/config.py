from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM (OpenAI 兼容协议：千问 / DeepSeek / OpenAI 均可)
    llm_api_key: str = ""
    llm_base_url: str = ""  # 千问填 https://dashscope.aliyuncs.com/compatible-mode/v1
    llm_model: str = "qwen-plus"
    embedding_model: str = "text-embedding-v3"  # 千问 embedding
    embedding_api_key: str = ""  # 不填则复用 llm_api_key
    embedding_base_url: str = ""  # 不填则复用 llm_base_url

    chroma_persist_dir: str = "./chroma_data"
    cache_max_size: int = 1000
    cache_ttl: int = 3600
    max_token_alert: int = 100_000
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
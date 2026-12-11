from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    database_url: str = "postgresql://support_user:support_pass@localhost:5432/support_db"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "veloce_policies"

    gemini_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"

    embedding_provider: Literal["ollama", "gemini"] = "ollama"
    ollama_base_url: str = "http://localhost:11470"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768

    retreival_score_threshold: float = 0.37
    top_k_candidates: int = 10
    top_n_reranked: int = 5

    max_history_messages: int = 8
    summary_every_n_turns: int = 5

    n8n_api_key: str = "dev-n8n-api-key-change-me"
    verification_secret_key: str = "dev-hmac-verification-secret-change-me"
    verification_token_ttl_minutes: int = 30

    order_provider_backend: Literal["mock", "store_api"] = "mock"
    store_api_base_url: str = ""
    store_api_token: str = ""

    # --- [M4 ADDED] Workflow 2 Escalation Webhook & Graph Guardrails ---
    n8n_inbound_webhook_url: str = "http://localhost:5755/webhook/support-chat"
    n8n_escalation_webhook_url: str = "http://localhost:5755/webhook/support-escalate"
    n8n_webhook_secret: str = "dev-webhook-secret-change-me-221122"
    
    max_graph_steps: int = 10
    graph_recursion_limit: int = 12
    repeated_failed_retrieval_limit: int = 2


    


settings = Settings()

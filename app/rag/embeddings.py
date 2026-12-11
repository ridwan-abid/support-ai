import ollama
from google import genai
from google.genai import types

from app.core.config import settings


def get_gemini_client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    if settings.embedding_provider == "ollama":
        client = ollama.Client(host=settings.ollama_base_url)
        response = client.embed(
            model=settings.embedding_model,
            input=texts,
        )
        return [list(vec) for vec in response.embeddings]

    if settings.embedding_provider == "gemini":
        client = get_gemini_client()
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                output_dimensionality=settings.embedding_dim,
            ),
        )
        return [list(emb.values) for emb in response.embeddings]

    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")

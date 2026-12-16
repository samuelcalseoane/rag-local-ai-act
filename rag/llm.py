"""Clientes de modelos.

Los embeddings se calculan siempre en local con Ollama. El modelo de generación
es intercambiable: Ollama por defecto, o cualquier servidor compatible con la
API de OpenAI (vLLM, LM Studio, un proveedor europeo...) cambiando dos variables.
"""

from __future__ import annotations

from typing import Protocol

import requests

from .config import Settings

# nomic-embed-text está entrenado con prefijos distintos para documentos y consultas.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class ChatModel(Protocol):
    name: str

    def chat(self, system: str, user: str) -> str: ...


class OllamaEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 32, timeout: int = 120):
        self.url = settings.ollama_url.rstrip("/") + "/api/embed"
        self.model = settings.embed_model
        self.dim = settings.embed_dim
        self.batch_size = batch_size
        self.timeout = timeout
        self._prefixed = "nomic" in self.model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            r = requests.post(self.url, json={"model": self.model, "input": batch}, timeout=self.timeout)
            r.raise_for_status()
            vectors = r.json()["embeddings"]
            for v in vectors:
                if len(v) != self.dim:
                    raise ValueError(
                        f"El modelo {self.model} devuelve vectores de {len(v)} dimensiones; "
                        f"EMBED_DIM={self.dim}. Ajusta EMBED_DIM y vuelve a crear la base de datos."
                    )
            out.extend(vectors)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefix = DOC_PREFIX if self._prefixed else ""
        return self._embed([prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        prefix = QUERY_PREFIX if self._prefixed else ""
        return self._embed([prefix + text])[0]


class OllamaChat:
    def __init__(self, settings: Settings, timeout: int = 300):
        self.url = settings.ollama_url.rstrip("/") + "/api/chat"
        self.name = f"ollama/{settings.llm_model}"
        self.model = settings.llm_model
        self.timeout = timeout

    def chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0},
        }
        r = requests.post(self.url, json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class OpenAICompatChat:
    def __init__(self, settings: Settings, timeout: int = 300):
        if not settings.llm_base_url:
            raise ValueError("LLM_PROVIDER=openai_compat necesita LLM_BASE_URL")
        self.url = settings.llm_base_url.rstrip("/") + "/chat/completions"
        self.name = f"openai_compat/{settings.llm_model}"
        self.model = settings.llm_model
        self.headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        self.timeout = timeout

    def chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
        }
        r = requests.post(self.url, json=payload, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def make_chat_model(settings: Settings) -> ChatModel:
    if settings.llm_provider == "ollama":
        return OllamaChat(settings)
    if settings.llm_provider == "openai_compat":
        return OpenAICompatChat(settings)
    raise ValueError(f"LLM_PROVIDER desconocido: {settings.llm_provider}")

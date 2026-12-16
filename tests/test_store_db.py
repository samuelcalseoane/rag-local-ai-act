"""Prueba de integración con PostgreSQL + pgvector real y embeddings deterministas.

Se ejecuta solo si existe la variable TEST_DATABASE_URL (en CI la define el workflow).
"""

import hashlib
import math
import os
import re

import pytest

from rag.chunking import Chunk
from rag.retrieval import hybrid_search
from rag.store import Store

DB_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL no definida")
DIM = 64


class HashEmbedder:
    """Bolsa de palabras con hashing: sin modelo, pero con similitud coherente entre textos."""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


CHUNKS = [
    Chunk(3, "Considerando 31", 8, "La puntuación social de personas físicas puede dar lugar a resultados discriminatorios."),
    Chunk(0, "Artículo 5 · Prácticas de IA prohibidas", 51, "Queda prohibida la puntuación social de personas físicas."),
    Chunk(1, "Artículo 50 · Obligaciones de transparencia", 82, "Las personas serán informadas de que interactúan con un sistema de IA."),
    Chunk(2, "Artículo 99 · Sanciones", 120, "Multas de hasta 35 000 000 EUR o el 7 % del volumen de negocios."),
]


@pytest.fixture
def store():
    s = Store(DB_URL, DIM)
    s.conn.execute("DROP TABLE IF EXISTS chunks, documents")
    s.init_schema()
    emb = HashEmbedder()
    s.replace_document("test.pdf", "abc", CHUNKS, emb.embed_documents([c.content for c in CHUNKS]))
    yield s
    s.conn.execute("DROP TABLE IF EXISTS chunks, documents")
    s.close()


def test_replace_is_idempotent(store):
    assert store.document_is_current("test.pdf", "abc")
    assert not store.document_is_current("test.pdf", "otro-hash")
    store.replace_document("test.pdf", "abc", CHUNKS, HashEmbedder().embed_documents([c.content for c in CHUNKS]))
    assert store.stats() == (1, 4)


def test_keyword_search_finds_exact_figures(store):
    hits = store.keyword_search("¿multa de 35 000 000?", 3)
    assert hits and hits[0].section.startswith("Artículo 99")


def test_keyword_search_ignores_empty_queries(store):
    assert store.keyword_search("¿?", 3) == []


def test_hybrid_search_puts_norm_before_recitals(store):
    result = hybrid_search(store, HashEmbedder(), "¿Está prohibida la puntuación social?", k_norm=2, k_recitals=1)
    sections = [h.section for h in result.hits]
    assert sections[0].startswith("Artículo 5")
    assert sections[-1] == "Considerando 31"
    assert sum(s.startswith("Considerando") for s in sections) == 1
    assert 0 < result.best_similarity <= 1


def test_pools_split_norm_and_recitals(store):
    norm = store.keyword_search("puntuación social", 10, pool="norma")
    recitals = store.keyword_search("puntuación social", 10, pool="considerandos")
    assert norm and all(not h.section.startswith("Considerando") for h in norm)
    assert [h.section for h in recitals] == ["Considerando 31"]

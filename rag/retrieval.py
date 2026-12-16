"""Búsqueda híbrida: semántica (pgvector) + léxica (texto completo en español).

La búsqueda semántica entiende paráfrasis ("puntuación social" ~ "evaluar a las
personas por su comportamiento"), pero falla con términos exactos como cifras o
números de artículo. La léxica hace justo lo contrario. Las dos listas se
combinan con Reciprocal Rank Fusion, que solo usa posiciones y por eso no
necesita calibrar puntuaciones de escalas distintas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .llm import Embedder
from .store import Hit, Store

RRF_K = 60


@dataclass
class Retrieval:
    hits: list[Hit]
    best_similarity: float  # mejor coseno de la búsqueda vectorial; sirve para abstenerse
    fused_scores: dict[int, float] = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = RRF_K) -> tuple[list[Hit], dict[int, float]]:
    scores: dict[int, float] = {}
    by_id: dict[int, Hit] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + position)
            known = by_id.get(hit.chunk_id)
            if known is None:
                by_id[hit.chunk_id] = hit
            else:  # conserva las puntuaciones de ambas búsquedas
                known.similarity = known.similarity if known.similarity is not None else hit.similarity
                known.rank = known.rank if known.rank is not None else hit.rank
    ordered = sorted(by_id.values(), key=lambda h: scores[h.chunk_id], reverse=True)
    return ordered, scores


def _fused_pool(store: Store, question: str, query_vector: list[float], candidates: int, pool: str | None):
    semantic = store.vector_search(query_vector, candidates, pool)
    lexical = store.keyword_search(question, candidates, pool)
    fused, scores = reciprocal_rank_fusion([semantic, lexical])
    best = max((h.similarity for h in semantic if h.similarity is not None), default=0.0)
    return fused, scores, best


def hybrid_search(
    store: Store,
    embedder: Embedder,
    question: str,
    k_norm: int,
    k_recitals: int = 0,
    candidates: int = 40,
) -> Retrieval:
    """Recupera k_norm fragmentos de artículos/anexos y k_recitals de considerandos.

    La norma va primero en el contexto: es lo que el modelo debe citar. Los considerandos
    se añaden después como contexto interpretativo. En documentos sin considerandos,
    todo cae en el grupo normativo.
    """
    query_vector = embedder.embed_query(question)
    norm, scores, best = _fused_pool(store, question, query_vector, candidates, "norma")
    hits = norm[:k_norm]
    if k_recitals:
        recitals, rec_scores, rec_best = _fused_pool(store, question, query_vector, candidates, "considerandos")
        hits += recitals[:k_recitals]
        scores.update(rec_scores)
        best = max(best, rec_best)
    return Retrieval(hits=hits, best_similarity=best, fused_scores=scores)

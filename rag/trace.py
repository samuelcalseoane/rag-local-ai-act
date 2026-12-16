"""Traza de cada consulta en JSONL: qué se preguntó, qué se recuperó, qué respondió el modelo."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .answer import Answer
from .retrieval import Retrieval


def write_trace(directory: Path, answer: Answer, retrieval: Retrieval) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    trace_id = uuid.uuid4().hex[:12]
    record = {
        "id": trace_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "model": answer.model,
        "question": answer.question,
        "best_similarity": round(retrieval.best_similarity, 4),
        "retrieved": [
            {
                "n": i,
                "chunk_id": h.chunk_id,
                "source": h.source,
                "section": h.section,
                "page": h.page,
                "similarity": None if h.similarity is None else round(h.similarity, 4),
                "keyword_rank": None if h.rank is None else round(h.rank, 4),
                "rrf": round(retrieval.fused_scores.get(h.chunk_id, 0.0), 5),
            }
            for i, h in enumerate(retrieval.hits, start=1)
        ],
        "answer": answer.text,
        "cited": answer.cited,
        "quotes_verified": answer.quotes_verified,
        "quotes_unverified": answer.quotes_unverified,
        "abstained": answer.abstained,
        "skipped_llm": answer.skipped_llm,
        "warnings": answer.warnings,
        "latency_ms": answer.latency_ms,
    }
    path = directory / f"{now:%Y-%m-%d}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return trace_id

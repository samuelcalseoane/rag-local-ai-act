"""Evaluación del sistema con un conjunto de preguntas de referencia.

Cada pregunta indica qué artículos o anexos contienen la respuesta, o que está
fuera del alcance del documento. Se mide:

- recuperación@k: ¿alguno de los k fragmentos recuperados es de la sección esperada?
- cita correcta: ¿la respuesta cita al menos un fragmento de la sección esperada?
- cita literal: ¿el texto entre «» que copia el modelo existe tal cual en el fragmento citado?
- abstención: ¿el sistema dice "no consta" cuando la pregunta está fuera del documento,
  y no lo dice cuando sí está?

Estas métricas no comprueban si la conclusión de la respuesta es correcta: eso requiere
revisión humana (ver eval/revision_manual.md).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from .answer import answer_question
from .config import Settings
from .llm import ChatModel, Embedder
from .retrieval import hybrid_search
from .store import Store

SECTION_KEY_RE = re.compile(r"^(Artículo \d+|Anexo [IVXLC]+|Considerando \d+)")


def section_key(section: str) -> str:
    m = SECTION_KEY_RE.match(section)
    return m.group(1) if m else section


@dataclass
class CaseResult:
    id: str
    question: str
    in_scope: bool
    expected: list[str]
    retrieved: list[str]
    cited: list[str]
    retrieval_hit: bool | None
    citation_hit: bool | None
    quote_verified: bool
    abstained: bool
    skipped_llm: bool  # abstención decidida por el umbral de similitud, sin llamar al modelo
    abstention_ok: bool
    latency_ms: int
    answer: str


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_eval(cases: list[dict], store: Store, embedder: Embedder, model: ChatModel, settings: Settings) -> dict:
    results: list[CaseResult] = []
    for case in cases:
        expected = case.get("expected_sections", [])
        in_scope = bool(expected)
        retrieval = hybrid_search(
            store, embedder, case["question"], settings.top_k_norm, settings.top_k_recitals
        )
        answer = answer_question(case["question"], retrieval, model, settings.min_similarity)
        retrieved = [section_key(h.section) for h in retrieval.hits]
        cited = [section_key(h.section) for h in answer.cited_sources]
        results.append(
            CaseResult(
                id=case["id"],
                question=case["question"],
                in_scope=in_scope,
                expected=expected,
                retrieved=retrieved,
                cited=cited,
                retrieval_hit=any(s in expected for s in retrieved) if in_scope else None,
                citation_hit=any(s in expected for s in cited) if in_scope else None,
                quote_verified=answer.quotes_verified > 0 and answer.quotes_unverified == 0,
                abstained=answer.abstained,
                skipped_llm=answer.skipped_llm,
                abstention_ok=answer.abstained != in_scope,
                latency_ms=answer.latency_ms,
                answer=answer.text,
            )
        )
        r = results[-1]
        if r.in_scope:
            flags = (
                f"recuperación {'sí' if r.retrieval_hit else 'no'} · "
                + ("se abstiene" if r.abstained else
                   f"cita {'sí' if r.citation_hit else 'no'} · literal {'sí' if r.quote_verified else 'no'}")
            )
        else:
            flags = "se abstiene" if r.abstained else "RESPONDE (debía abstenerse)"
        print(f"  {case['id']}: {flags:<52} {case['question'][:55]}", flush=True)

    in_scope = [r for r in results if r.in_scope]
    out_scope = [r for r in results if not r.in_scope]
    latencies = [r.latency_ms for r in results if not r.skipped_llm]

    def rate(values: list[bool]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    summary = {
        "preguntas": len(results),
        "en_alcance": len(in_scope),
        "fuera_de_alcance": len(out_scope),
        "recuperacion": rate([bool(r.retrieval_hit) for r in in_scope]),
        "cita_correcta": rate([bool(r.citation_hit) for r in in_scope]),
        "cita_literal_verificada": rate([r.quote_verified for r in in_scope if not r.abstained]),
        "responde_cuando_debe": rate([not r.abstained for r in in_scope]),
        "se_abstiene_cuando_debe": rate([r.abstained for r in out_scope]),
        "abstenciones_por_umbral": sum(r.skipped_llm for r in results),
        "latencia_mediana_ms": int(median(latencies)) if latencies else None,
        "latencia_media_ms": int(mean(latencies)) if latencies else None,
    }
    return {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo": model.name,
        "embeddings": settings.embed_model,
        "top_k_norma": settings.top_k_norm,
        "top_k_considerandos": settings.top_k_recitals,
        "umbral_similitud": settings.min_similarity,
        "resumen": summary,
        "casos": [asdict(r) for r in results],
    }

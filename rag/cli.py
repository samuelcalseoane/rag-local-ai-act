"""Línea de comandos: python -m rag <comando>."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime
from pathlib import Path

from .answer import answer_question
from .config import Settings
from .evaluate import load_cases, run_eval
from .ingest import ingest_file, iter_files
from .llm import OllamaEmbedder, make_chat_model
from .retrieval import hybrid_search
from .store import Store
from .trace import write_trace


def cmd_init(settings: Settings, _: argparse.Namespace) -> None:
    store = Store(settings.database_url, settings.embed_dim)
    store.init_schema()
    print("Esquema creado (pgvector + índice HNSW + índice de texto completo).")


def cmd_ingest(settings: Settings, args: argparse.Namespace) -> None:
    store = Store(settings.database_url, settings.embed_dim)
    store.init_schema()
    embedder = OllamaEmbedder(settings)
    files = iter_files([Path(p) for p in args.paths])
    if not files:
        sys.exit("No hay ficheros .pdf, .txt o .md en las rutas indicadas.")
    for f in files:
        print(ingest_file(store, embedder, f, settings, force=args.force), flush=True)
    docs, chunks = store.stats()
    print(f"Base de datos: {docs} documentos, {chunks} fragmentos.")


def cmd_ask(settings: Settings, args: argparse.Namespace) -> None:
    store = Store(settings.database_url, settings.embed_dim)
    embedder, model = OllamaEmbedder(settings), make_chat_model(settings)
    retrieval = hybrid_search(
        store, embedder, args.question, args.k or settings.top_k_norm, settings.top_k_recitals
    )
    answer = answer_question(args.question, retrieval, model, settings.min_similarity)
    trace_id = write_trace(settings.traces_dir, answer, retrieval)

    print("\n" + textwrap.fill(answer.text, width=100, replace_whitespace=False) + "\n")
    if answer.cited_sources:
        print("Fuentes:")
        for n in answer.cited:
            h = answer.sources[n - 1]
            print(f"  [{n}] {h.section} · pág. {h.page} · {h.source}")
    if answer.quotes_verified:
        print(f"Citas literales comprobadas en el texto fuente: {answer.quotes_verified}")
    for w in answer.warnings:
        print(f"Aviso: {w}")
    print(f"\n({answer.model} · {answer.latency_ms} ms · traza {trace_id})")

    if args.show_context:
        print("\nFragmentos recuperados:")
        for i, h in enumerate(retrieval.hits, start=1):
            sim = "—" if h.similarity is None else f"{h.similarity:.3f}"
            print(f"\n[{i}] {h.section} · pág. {h.page} · coseno {sim}\n{textwrap.shorten(h.content, 400)}")


def cmd_eval(settings: Settings, args: argparse.Namespace) -> None:
    store = Store(settings.database_url, settings.embed_dim)
    embedder, model = OllamaEmbedder(settings), make_chat_model(settings)
    cases = load_cases(Path(args.file))
    if args.limit:
        cases = cases[: args.limit]
    print(f"Evaluando {len(cases)} preguntas con {model.name}...")
    report = run_eval(cases, store, embedder, model, settings)

    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nResumen:")
    for key, value in report["resumen"].items():
        print(f"  {key:<26} {value}")
    print(f"\nInforme completo: {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Asistente documental local sobre el Reglamento de IA.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Crea las tablas e índices.")

    p = sub.add_parser("ingest", help="Trocea, vectoriza y guarda documentos.")
    p.add_argument("paths", nargs="+", help="Ficheros o carpetas (.pdf, .txt, .md)")
    p.add_argument("--force", action="store_true", help="Reprocesa aunque el fichero no haya cambiado")

    p = sub.add_parser("ask", help="Hace una pregunta.")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=None, help="Fragmentos de artículos/anexos a recuperar")
    p.add_argument("--show-context", action="store_true", help="Muestra los fragmentos recuperados")

    p = sub.add_parser("eval", help="Ejecuta la batería de evaluación.")
    p.add_argument("--file", default="eval/preguntas.jsonl")
    p.add_argument("--limit", type=int, default=None)

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    {"init-db": cmd_init, "ingest": cmd_ingest, "ask": cmd_ask, "eval": cmd_eval}[args.command](settings, args)

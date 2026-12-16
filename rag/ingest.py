"""Ingesta: documento -> fragmentos -> embeddings -> PostgreSQL. Idempotente por hash."""

from __future__ import annotations

from pathlib import Path

from .chunking import chunk_document, read_pages
from .config import Settings
from .llm import Embedder
from .store import Store, file_sha256

SUPPORTED = {".pdf", ".txt", ".md"}


def iter_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED))
        elif p.suffix.lower() in SUPPORTED:
            files.append(p)
    return files


def ingest_file(store: Store, embedder: Embedder, path: Path, settings: Settings, force: bool = False) -> str:
    sha = file_sha256(path)
    source = path.name
    if not force and store.document_is_current(source, sha):
        return f"{source}: sin cambios, se omite"
    chunks = chunk_document(read_pages(path), settings.chunk_max_chars, settings.chunk_overlap_chars)
    if not chunks:
        return f"{source}: no se ha extraído texto"
    vectors = embedder.embed_documents([f"{c.section}\n{c.content}" for c in chunks])
    store.replace_document(source, sha, chunks, vectors)
    sections = len({c.section for c in chunks})
    return f"{source}: {len(chunks)} fragmentos en {sections} secciones"

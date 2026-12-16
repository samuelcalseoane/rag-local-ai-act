"""Almacén de fragmentos en PostgreSQL con pgvector.

Una sola base de datos guarda el texto, sus embeddings y un índice de texto
completo en español. No hace falta un servicio vectorial aparte.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import psycopg

from .chunking import Chunk

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          serial PRIMARY KEY,
    source      text UNIQUE NOT NULL,
    sha256      text NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          serial PRIMARY KEY,
    document_id int NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal     int NOT NULL,
    section     text NOT NULL,
    page        int NOT NULL,
    content     text NOT NULL,
    embedding   vector({dim}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (
                    to_tsvector('spanish', section || ' ' || content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""


@dataclass
class Hit:
    chunk_id: int
    source: str
    section: str
    page: int
    content: str
    similarity: float | None = None  # coseno, solo en la búsqueda vectorial
    rank: float | None = None  # ts_rank_cd, solo en la búsqueda léxica


# Los considerandos explican la norma; los artículos y anexos son la norma. Se buscan por
# separado para que los 180 considerandos, largos y en lenguaje natural, no desplacen
# a los artículos, que son los que hay que citar.
POOLS = {
    None: "TRUE",
    "norma": "c.section NOT LIKE 'Considerando %%'",
    "considerandos": "c.section LIKE 'Considerando %%'",
}


def to_vector_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Store:
    def __init__(self, database_url: str, embed_dim: int):
        self.conn = psycopg.connect(database_url, autocommit=True)
        self.embed_dim = embed_dim

    def close(self) -> None:
        self.conn.close()

    def init_schema(self) -> None:
        self.conn.execute(SCHEMA.format(dim=self.embed_dim))

    def document_is_current(self, source: str, sha256: str) -> bool:
        row = self.conn.execute("SELECT sha256 FROM documents WHERE source = %s", (source,)).fetchone()
        return row is not None and row[0] == sha256

    def replace_document(self, source: str, sha256: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Sustituye un documento y todos sus fragmentos en una única transacción."""
        if len(chunks) != len(vectors):
            raise ValueError("Número de fragmentos y de vectores distinto")
        with self.conn.transaction():
            self.conn.execute("DELETE FROM documents WHERE source = %s", (source,))
            doc_id = self.conn.execute(
                "INSERT INTO documents (source, sha256) VALUES (%s, %s) RETURNING id", (source, sha256)
            ).fetchone()[0]
            with self.conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, ordinal, section, page, content, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                    [
                        (doc_id, c.ordinal, c.section, c.page, c.content, to_vector_literal(v))
                        for c, v in zip(chunks, vectors)
                    ],
                )

    def vector_search(self, query_vector: list[float], k: int, pool: str | None = None) -> list[Hit]:
        lit = to_vector_literal(query_vector)
        rows = self.conn.execute(
            f"""
            SELECT c.id, d.source, c.section, c.page, c.content, 1 - (c.embedding <=> %s::vector)
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE {POOLS[pool]}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (lit, lit, k),
        ).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], r[4], similarity=float(r[5])) for r in rows]

    def keyword_search(self, query: str, k: int, pool: str | None = None) -> list[Hit]:
        # plainto_tsquery une los términos con AND; se cambia a OR para que una
        # pregunta en lenguaje natural no exija que aparezcan todas sus palabras.
        rows = self.conn.execute(
            f"""
            WITH q AS (
                SELECT to_tsquery('spanish',
                       replace(plainto_tsquery('spanish', %s)::text, '&', '|')) AS query
            )
            SELECT c.id, d.source, c.section, c.page, c.content, ts_rank_cd(c.tsv, q.query)
            FROM chunks c JOIN documents d ON d.id = c.document_id, q
            WHERE q.query::text <> '' AND c.tsv @@ q.query AND {POOLS[pool]}
            ORDER BY 6 DESC
            LIMIT %s
            """,
            (query, k),
        ).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], r[4], rank=float(r[5])) for r in rows]

    def stats(self) -> tuple[int, int]:
        docs = self.conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        chunks = self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return docs, chunks

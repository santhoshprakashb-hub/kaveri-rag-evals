"""Chunks and their embeddings in PostgreSQL with pgvector.

Each retrieval configuration has its own set of chunks (`config` column), so
several chunking strategies can sit side by side and be compared on the same
questions.
"""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from kaveri_rag.chunking import Chunk
from kaveri_rag.embedders import DIMENSIONS, Embedder

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id         bigserial PRIMARY KEY,
    config     text NOT NULL,
    embedder   text NOT NULL,
    doc        text NOT NULL,
    title      text NOT NULL,
    ordinal    int  NOT NULL,
    text       text NOT NULL,
    embedding  vector({DIMENSIONS}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_config ON chunks (config, embedder);
"""


def connect(dsn: str) -> psycopg.Connection:
    conn = psycopg.connect(dsn, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def replace_chunks(conn: psycopg.Connection, config: str, embedder: Embedder, chunks: list[Chunk]) -> int:
    vectors = embedder.embed_documents([c.text for c in chunks])
    with conn.transaction():
        conn.execute("DELETE FROM chunks WHERE config = %s AND embedder = %s", (config, embedder.name))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (config, embedder, doc, title, ordinal, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [(config, embedder.name, c.doc, c.title, c.ordinal, c.text, v) for c, v in zip(chunks, vectors)],
            )
    return len(chunks)


def all_chunks(conn: psycopg.Connection, config: str, embedder: str) -> list[dict]:
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute("SELECT id, doc, title, text FROM chunks WHERE config = %s AND embedder = %s ORDER BY id",
                    (config, embedder))
        return cur.fetchall()


def vector_search(conn: psycopg.Connection, config: str, embedder: str, query_vector, k: int) -> list[dict]:
    import numpy as np
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            "SELECT id, doc, title, text, 1 - (embedding <=> %s) AS score FROM chunks "
            "WHERE config = %s AND embedder = %s ORDER BY embedding <=> %s LIMIT %s",
            (np.array(query_vector), config, embedder, np.array(query_vector), k),
        )
        return cur.fetchall()

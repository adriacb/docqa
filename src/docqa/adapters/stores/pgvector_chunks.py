"""
ChunkStore on PostgreSQL + pgvector for the audit text-retrieval path.

Separate table from `documents` (the visual MaxSim path). Stores dense text
embeddings (single vector, cosine distance) plus structured metadata columns so
structural questions resolve by filter and semantic ones by vector search.

A tsvector column backs the BM25-style lexical search (Spanish config) for the
hybrid retriever. Schema:

    chunks (
        id            UUID PRIMARY KEY,
        doc_id        TEXT,
        filename      TEXT,
        page_first    INT,
        page_last     INT,
        section_path  TEXT,
        element_types TEXT[],
        text          TEXT,
        embedding     vector(DIM),
        metadata      JSONB,
        tsv           tsvector  -- generated from text
    )
"""
from __future__ import annotations

import json
import uuid

import numpy as np
import psycopg
from loguru import logger
from pgvector.psycopg import register_vector

from docqa.config import settings
from docqa.kernel.contracts import ChunkStore
from docqa.kernel.model import Chunk, ChunkSearchResult, ElementType


class PgVectorChunkStore(ChunkStore):
    def __init__(self, dsn: str | None = None, dim: int | None = None) -> None:
        self._dsn = dsn or settings.postgres_dsn
        self._dim = dim or settings.text_embedding_dim
        self._conn = psycopg.connect(self._dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        logger.info("PgVectorChunkStore conectado a {}", self._dsn.split("@")[-1])

    def ensure_table(self) -> None:
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id            UUID PRIMARY KEY,
                doc_id        TEXT NOT NULL,
                filename      TEXT NOT NULL,
                page_first    INT  NOT NULL,
                page_last     INT  NOT NULL,
                section_path  TEXT NOT NULL,
                element_types TEXT[] DEFAULT '{{}}',
                text          TEXT DEFAULT '',
                embedding     vector({self._dim}),
                metadata      JSONB DEFAULT '{{}}'::jsonb,
                tsv           tsvector
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id   ON chunks (doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_section  ON chunks (section_path);
            CREATE INDEX IF NOT EXISTS idx_chunks_tsv      ON chunks USING gin (tsv);
            CREATE INDEX IF NOT EXISTS idx_chunks_eltypes  ON chunks USING gin (element_types);
        """)
        logger.info("Tabla 'chunks' verificada (dim={}).", self._dim)

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> list[str]:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks y embeddings deben tener la misma longitud")
        ids: list[str] = []
        with self._conn.cursor() as cur:
            for chunk, emb in zip(chunks, embeddings):
                cid = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.doc_id}:{chunk.section_path}")
                )
                ids.append(cid)
                cur.execute(
                    """
                    INSERT INTO chunks
                        (id, doc_id, filename, page_first, page_last, section_path,
                         element_types, text, embedding, metadata, tsv)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb,
                            to_tsvector('spanish', %s))
                    ON CONFLICT (id) DO UPDATE SET
                        filename      = EXCLUDED.filename,
                        page_first    = EXCLUDED.page_first,
                        page_last     = EXCLUDED.page_last,
                        element_types = EXCLUDED.element_types,
                        text          = EXCLUDED.text,
                        embedding     = EXCLUDED.embedding,
                        metadata      = EXCLUDED.metadata,
                        tsv           = EXCLUDED.tsv
                    """,
                    (
                        cid, chunk.doc_id, chunk.filename, chunk.page_first, chunk.page_last,
                        chunk.section_path, chunk.element_types, chunk.text,
                        np.array(emb, dtype=np.float32), json.dumps(chunk.metadata), chunk.text,
                    ),
                )
        logger.info("Upserted {} chunks en PostgreSQL.", len(chunks))
        return ids

    def search(
        self,
        query_vector: list[float],
        k: int,
        *,
        doc_id: str | None = None,
        section_path: str | None = None,
        element_types: list[ElementType] | None = None,
    ) -> list[ChunkSearchResult]:
        where, params = self._build_filters(doc_id, section_path, element_types)
        params = [np.array(query_vector, dtype=np.float32), *params, k]
        rows = self._conn.execute(
            f"""
            SELECT id, doc_id, filename, page_first, page_last, section_path,
                   element_types, text, metadata,
                   1 - (embedding <=> %s) AS score
            FROM chunks
            {where}
            ORDER BY score DESC
            LIMIT %s
            """,
            params,
        ).fetchall()
        return [self._row_to_result(r) for r in rows]

    def search_bm25(
        self,
        query: str,
        k: int,
        *,
        doc_id: str | None = None,
        section_path: str | None = None,
    ) -> list[ChunkSearchResult]:
        where, params = self._build_filters(doc_id, section_path, None)
        clause = "tsv @@ plainto_tsquery('spanish', %s)"
        where = f"{where} AND {clause}" if where else f"WHERE {clause}"
        params = [query, *params, query, k]
        rows = self._conn.execute(
            f"""
            SELECT id, doc_id, filename, page_first, page_last, section_path,
                   element_types, text, metadata,
                   ts_rank(tsv, plainto_tsquery('spanish', %s)) AS score
            FROM chunks
            {where}
            ORDER BY score DESC
            LIMIT %s
            """,
            params,
        ).fetchall()
        return [self._row_to_result(r) for r in rows]

    def get_by_section(self, doc_id: str, section_path: str) -> list[ChunkSearchResult]:
        rows = self._conn.execute(
            """
            SELECT id, doc_id, filename, page_first, page_last, section_path,
                   element_types, text, metadata, 0.0 AS score
            FROM chunks
            WHERE doc_id = %s AND section_path = %s
            ORDER BY page_first
            """,
            (doc_id, section_path),
        ).fetchall()
        return [self._row_to_result(r) for r in rows]

    def list_documents(self) -> list[dict]:
        rows = self._conn.execute(
            """
            SELECT doc_id, filename, COUNT(*) AS chunk_count,
                   COALESCE(MAX(page_last), 0) AS page_count
            FROM chunks
            GROUP BY doc_id, filename
            ORDER BY doc_id
            """
        ).fetchall()
        return [
            {"doc_id": r[0], "filename": r[1], "chunk_count": r[2], "page_count": r[3]}
            for r in rows
        ]

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
        logger.info("Chunks del documento '{}' eliminados.", doc_id)

    # -------------------------------------------------------------- #
    # Helpers                                                         #
    # -------------------------------------------------------------- #

    @staticmethod
    def _build_filters(
        doc_id: str | None,
        section_path: str | None,
        element_types: list[ElementType] | None,
    ) -> tuple[str, list]:
        clauses: list[str] = []
        params: list = []
        if doc_id:
            clauses.append("doc_id = %s")
            params.append(doc_id)
        if section_path:
            clauses.append("section_path = %s")
            params.append(section_path)
        if element_types:
            clauses.append("element_types && %s")
            params.append([t.value for t in element_types])
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        return where, params

    @staticmethod
    def _row_to_result(row) -> ChunkSearchResult:
        text = row[7] or ""
        return ChunkSearchResult(
            chunk_id=str(row[0]),
            doc_id=row[1],
            filename=row[2],
            page_first=row[3],
            page_last=row[4],
            section_path=row[5],
            score=float(row[9]) if row[9] is not None else 0.0,
            text_snippet=text[:300],
            text=text,
            element_types=row[6] or [],
            metadata=row[8] if isinstance(row[8], dict) else {},
        )

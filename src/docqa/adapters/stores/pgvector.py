"""
VectorStore sobre PostgreSQL + pgvector con MaxSim nativo via binary quantization.

Compatible con PostgreSQL >= 15, AlloyDB, y cualquier fork con extensión pgvector.
La cuantización binaria (bit(128)[]) reduce el almacenamiento ~32x respecto a
float32 y permite MaxSim via Hamming distance ejecutada en C nativo de PostgreSQL.

Esquema:
    documents (
        id         UUID PRIMARY KEY,
        doc_id     TEXT NOT NULL,
        filename   TEXT NOT NULL,
        page_num   INT NOT NULL,
        metadata   JSONB DEFAULT '{}',
        embeddings bit(128)[]          -- multi-vector binario para MaxSim
    )

Referencia: https://github.com/pgvector/pgvector-python/blob/master/examples/colpali/exact.py
"""
from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector, Bit
from loguru import logger

from docqa.config import settings
from docqa.kernel.contracts import VectorStore
from docqa.kernel.model import EmbeddedPage, SearchResult


# ------------------------------------------------------------------ #
# SQL                                                                  #
# ------------------------------------------------------------------ #

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS documents (
    id         UUID PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    filename   TEXT NOT NULL,
    page_num   INT  NOT NULL,
    metadata   JSONB DEFAULT '{}'::jsonb,
    embeddings bit(128)[],
    viz_x      DOUBLE PRECISION,
    viz_y      DOUBLE PRECISION,
    viz_z      DOUBLE PRECISION,
    cluster_id INT
);

CREATE INDEX IF NOT EXISTS idx_documents_doc_id   ON documents (doc_id);
CREATE INDEX IF NOT EXISTS idx_documents_secciones
    ON documents USING gin ((metadata -> 'secciones'));
"""

_CREATE_MAX_SIM = """
CREATE OR REPLACE FUNCTION max_sim(document bit[], query bit[]) RETURNS double precision AS $$
    WITH queries AS (
        SELECT row_number() OVER () AS query_number, * FROM (SELECT unnest(query) AS query)
    ),
    documents AS (
        SELECT unnest(document) AS document
    ),
    similarities AS (
        SELECT query_number, 1 - ((document <~> query) / bit_length(query)) AS similarity
        FROM queries CROSS JOIN documents
    ),
    max_similarities AS (
        SELECT MAX(similarity) AS max_similarity FROM similarities GROUP BY query_number
    )
    SELECT SUM(max_similarity) FROM max_similarities
$$ LANGUAGE SQL
"""

_UPSERT = """
INSERT INTO documents (id, doc_id, filename, page_num, metadata, embeddings)
VALUES (%s, %s, %s, %s, %s::jsonb, %s)
ON CONFLICT (id) DO UPDATE SET
    doc_id     = EXCLUDED.doc_id,
    filename   = EXCLUDED.filename,
    page_num   = EXCLUDED.page_num,
    metadata   = EXCLUDED.metadata,
    embeddings = EXCLUDED.embeddings
"""

_SEARCH = """
SELECT doc_id, filename, page_num, metadata,
       max_sim(embeddings, %s) AS score
FROM documents
ORDER BY score DESC
LIMIT %s
"""

_SEARCH_FILTERED = """
SELECT doc_id, filename, page_num, metadata,
       max_sim(embeddings, %s) AS score
FROM documents
WHERE metadata -> 'secciones' ? %s
ORDER BY score DESC
LIMIT %s
"""

_GET_SECTIONS = """
SELECT DISTINCT sec
FROM documents, jsonb_array_elements_text(metadata -> 'secciones') AS sec
WHERE sec IS NOT NULL AND sec != ''
ORDER BY sec
"""

_GET_PAGES_BY_SECTION = """
SELECT doc_id, filename, page_num, metadata
FROM documents
WHERE metadata -> 'secciones' ? %s
ORDER BY page_num
"""

_DELETE_BY_DOC = """
DELETE FROM documents WHERE doc_id = %s
"""

_SCROLL_VECTORS = """
SELECT doc_id, page_num, embeddings
FROM documents
ORDER BY id
"""


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _binary_quantize(embedding: list[float]) -> Bit:
    """float vector → bit(128) via sign quantization."""
    return Bit(np.array(embedding) > 0)


def _binary_quantize_multi(vectors: list[list[float]]) -> list[Bit]:
    """Multi-vector float → list[bit(128)]."""
    return [_binary_quantize(v) for v in vectors]


def _bit_to_float(bit_vec: Bit) -> list[float]:
    """Convierte bit(128) de vuelta a floats ±1 (para mean-pool en visualización)."""
    return [1.0 if b == '1' else -1.0 for b in str(bit_vec)]


# ------------------------------------------------------------------ #
# Adaptador                                                            #
# ------------------------------------------------------------------ #


class PgVectorStore(VectorStore):
    """
    Implementación de VectorStore sobre PostgreSQL + pgvector.

    Soporta MaxSim (Late Interaction) via binary quantization,
    siguiendo el patrón oficial de pgvector para ColPali/ColQwen2.

    Compatible con PostgreSQL, AlloyDB, Aurora PostgreSQL, y cualquier
    fork que soporte la extensión pgvector.
    """

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or settings.postgres_dsn
        self._conn = psycopg.connect(self._dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        logger.info("PgVectorStore conectado a {}", self._dsn.split("@")[-1])

    def ensure_collection(self) -> None:
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._conn.execute(_CREATE_TABLE)
        self._conn.execute(_CREATE_MAX_SIM)
        # Migración: añadir columnas de visualización si no existen
        for col, dtype in [("viz_x", "DOUBLE PRECISION"), ("viz_y", "DOUBLE PRECISION"),
                           ("viz_z", "DOUBLE PRECISION"), ("cluster_id", "INT")]:
            self._conn.execute(f"""
                DO $$ BEGIN
                    ALTER TABLE documents ADD COLUMN {col} {dtype};
                EXCEPTION WHEN duplicate_column THEN NULL;
                END $$
            """)
        logger.info("Tabla 'documents' y función max_sim() verificadas.")

    def upsert(self, pages: list[EmbeddedPage]) -> None:
        with self._conn.cursor() as cur:
            for page in pages:
                point_id = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"{page.doc_id}:{page.page_num}")
                )
                embeddings = _binary_quantize_multi(page.vectors)
                import json
                cur.execute(
                    _UPSERT,
                    (
                        point_id,
                        page.doc_id,
                        page.filename,
                        page.page_num,
                        json.dumps(page.metadata),
                        embeddings,
                    ),
                )
        logger.info("Upserted {} páginas en PostgreSQL.", len(pages))

    def search(
        self,
        query_vectors: list[list[float]],
        k: int,
        section_filter: str | None = None,
    ) -> list[SearchResult]:
        query_bits = _binary_quantize_multi(query_vectors)

        if section_filter:
            rows = self._conn.execute(
                _SEARCH_FILTERED, (query_bits, section_filter, k)
            ).fetchall()
        else:
            rows = self._conn.execute(_SEARCH, (query_bits, k)).fetchall()

        return [
            SearchResult(
                doc_id=row[0],
                filename=row[1],
                page_num=row[2],
                score=float(row[4]) if row[4] is not None else 0.0,
                metadata=row[3] if isinstance(row[3], dict) else {},
            )
            for row in rows
        ]

    def get_unique_sections(self) -> list[str]:
        rows = self._conn.execute(_GET_SECTIONS).fetchall()
        return [row[0] for row in rows]

    def get_pages_by_section(self, section_path: str) -> list[SearchResult]:
        rows = self._conn.execute(_GET_PAGES_BY_SECTION, (section_path,)).fetchall()
        return [
            SearchResult(
                doc_id=row[0],
                filename=row[1],
                page_num=row[2],
                score=0.0,
                metadata=row[3] if isinstance(row[3], dict) else {},
            )
            for row in rows
        ]

    def get_page_embeddings(self, doc_id: str, page_num: int) -> list:
        """Devuelve los bit-embeddings (bit(128)[]) de una página concreta."""
        row = self._conn.execute(
            "SELECT embeddings FROM documents WHERE doc_id = %s AND page_num = %s",
            (doc_id, page_num),
        ).fetchone()
        return row[0] if row else []

    def list_documents(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT doc_id, filename, COUNT(*) AS page_count FROM documents GROUP BY doc_id, filename ORDER BY doc_id"
        ).fetchall()
        return [{"doc_id": r[0], "filename": r[1], "page_count": r[2]} for r in rows]

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._conn.execute(_DELETE_BY_DOC, (doc_id,))
        logger.info("Documento '{}' eliminado de PostgreSQL.", doc_id)

    def stream_vectors(
        self,
        batch_size: int = 500,
    ) -> Iterator[tuple[list[str], np.ndarray]]:
        """
        Scroll paginado para el pipeline de visualización.

        Como almacenamos bit(128)[], convertimos a ±1.0 floats
        y hacemos mean-pool para obtener un vector [128] por página.
        """
        with self._conn.cursor(name="stream_vectors") as cur:
            cur.execute(_SCROLL_VECTORS)
            while True:
                rows = cur.fetchmany(batch_size)
                if not rows:
                    break
                ids: list[str] = []
                vecs: list[list[float]] = []
                for row in rows:
                    doc_id, page_num, embeddings = row
                    ids.append(f"{doc_id}:{page_num}")
                    # multi-vector bit(128)[] → mean pool → [128]
                    float_vecs = [_bit_to_float(e) for e in embeddings]
                    mean_vec = np.mean(float_vecs, axis=0).tolist()
                    vecs.append(mean_vec)
                yield ids, np.array(vecs, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Visualización — persistencia en DB                                   #
    # ------------------------------------------------------------------ #

    def save_viz(
        self,
        ids: list[str],
        coords: np.ndarray,
        clusters: np.ndarray,
    ) -> None:
        """
        Persiste coordenadas 3D y cluster_id en la tabla documents.
        ids: lista de "doc_id:page_num" en el mismo orden que coords/clusters.
        """
        with self._conn.cursor() as cur:
            for i, page_id in enumerate(ids):
                doc_id, page_num = page_id.rsplit(":", 1)
                cur.execute(
                    """
                    UPDATE documents
                    SET viz_x = %s, viz_y = %s, viz_z = %s, cluster_id = %s
                    WHERE doc_id = %s AND page_num = %s
                    """,
                    (
                        float(coords[i, 0]),
                        float(coords[i, 1]),
                        float(coords[i, 2]) if coords.shape[1] > 2 else 0.0,
                        int(clusters[i]),
                        doc_id,
                        int(page_num),
                    ),
                )
        logger.info("Coordenadas 3D guardadas para {} páginas.", len(ids))

    def get_viz_coords(self) -> list[dict] | None:
        """
        Devuelve las coordenadas de visualización de todas las páginas.
        Returns None si no hay datos de visualización calculados.
        """
        rows = self._conn.execute(
            """
            SELECT doc_id, page_num, viz_x, viz_y, viz_z, cluster_id,
                   metadata -> 'secciones' AS secciones
            FROM documents
            WHERE viz_x IS NOT NULL
            ORDER BY doc_id, page_num
            """
        ).fetchall()

        if not rows:
            return None

        return [
            {
                "doc_id": row[0],
                "page_num": row[1],
                "x": row[2],
                "y": row[3],
                "z": row[4] or 0.0,
                "cluster": row[5],
                "secciones": row[6] if isinstance(row[6], list) else [],
            }
            for row in rows
        ]

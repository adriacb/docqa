"""
Migración de datos: Qdrant → PostgreSQL + pgvector.

Lee todos los vectores + metadata del store Qdrant existente y los
inserta en PostgreSQL con binary quantization.

Uso:
    uv run python scripts/migrate_to_pgvector.py
"""
from __future__ import annotations

import json
import uuid

import numpy as np
import psycopg
from pgvector.psycopg import register_vector, Bit

from docqa.adapters.stores.qdrant import QdrantVectorStore
from docqa.adapters.stores.pgvector import PgVectorStore
from docqa.config import settings


def binary_quantize(embedding: list[float]) -> Bit:
    return Bit(np.array(embedding) > 0)


def main() -> None:
    # --- Source: Qdrant ---
    print(f"Conectando a Qdrant en {settings.qdrant_path}...")
    qdrant = QdrantVectorStore()

    # --- Target: PostgreSQL ---
    print(f"Conectando a PostgreSQL...")
    pg = PgVectorStore()
    pg.ensure_collection()

    # --- Migración ---
    total = 0
    offset = None
    while True:
        points, offset = qdrant._client.scroll(
            collection_name=qdrant._collection,
            limit=100,
            offset=offset,
            with_vectors=True,
            with_payload=True,
        )
        if not points:
            break

        with pg._conn.cursor() as cur:
            for p in points:
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{p.payload['doc_id']}:{p.payload['page_num']}",
                    )
                )
                # Multi-vector float → bit(128)[]
                embeddings = [binary_quantize(v) for v in p.vector]

                metadata = {
                    k: v
                    for k, v in p.payload.items()
                    if k not in ("doc_id", "filename", "page_num")
                }

                cur.execute(
                    """
                    INSERT INTO documents (id, doc_id, filename, page_num, metadata, embeddings)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        doc_id     = EXCLUDED.doc_id,
                        filename   = EXCLUDED.filename,
                        page_num   = EXCLUDED.page_num,
                        metadata   = EXCLUDED.metadata,
                        embeddings = EXCLUDED.embeddings
                    """,
                    (
                        point_id,
                        p.payload["doc_id"],
                        p.payload["filename"],
                        p.payload["page_num"],
                        json.dumps(metadata),
                        embeddings,
                    ),
                )
                total += 1

        print(f"  Migrados {total} páginas...")

        if offset is None:
            break

    # --- Verificación ---
    pg_count = pg._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    print(f"\n✅ Migración completada: {total} páginas transferidas.")
    print(f"   PostgreSQL tiene {pg_count} registros.")

    # Cerrar Qdrant
    qdrant._client.close()


if __name__ == "__main__":
    main()

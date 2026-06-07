import uuid
from collections.abc import Iterator

import numpy as np
from qdrant_client import QdrantClient, models

from docqa.config import settings
from docqa.kernel.contracts import VectorStore
from docqa.kernel.model import EmbeddedPage, SearchResult


class QdrantVectorStore(VectorStore):
    """
    Implementación de VectorStore sobre Qdrant con soporte nativo
    para Late Interaction (MaxSim multi-vector), ejecutado en Rust.
    """

    def __init__(self) -> None:
        self._path = settings.qdrant_path
        self._collection = settings.collection_name
        self._client = QdrantClient(path=self._path)

    def _reconnect(self) -> None:
        """Reabre la conexión SQLite liberando primero el portalocker.
        Necesario tras operaciones de larga duración (ej: phase 1 de
        StructuredIngestPipeline) donde la conexión puede quedarse en
        mal estado por inactividad."""
        self._client.close()
        self._client = QdrantClient(path=self._path)

    def ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            return

        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=settings.embedding_dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )
        print(f"Colección '{self._collection}' creada en Qdrant.")

    def upsert(self, pages: list[EmbeddedPage]) -> None:
        self._reconnect()  # Garantiza conexión fresca tras phase 1 larga
        points = [
            models.PointStruct(
                # UUID determinista: mismos doc_id + page_num → mismo ID.
                # Los reintentos sobreescriben en lugar de duplicar (idempotencia).
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{page.doc_id}:{page.page_num}")),
                vector=page.vectors,
                payload={
                    "doc_id": page.doc_id,
                    "filename": page.filename,
                    "page_num": page.page_num,
                    **page.metadata,
                },
            )
            for page in pages
        ]
        self._client.upsert(collection_name=self._collection, points=points)
        print(f"Ingestadas {len(points)} páginas en Qdrant.")

    def search(
        self,
        query_vectors: list[list[float]],
        k: int,
        section_filter: str | None = None,
    ) -> list[SearchResult]:
        query_filter = None
        if section_filter:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="secciones",
                        match=models.MatchAny(any=[section_filter]),
                    )
                ]
            )

        hits = self._client.query_points(
            collection_name=self._collection,
            query=query_vectors,
            limit=k,
            query_filter=query_filter,
        ).points

        return [
            SearchResult(
                doc_id=hit.payload["doc_id"],
                filename=hit.payload["filename"],
                page_num=hit.payload["page_num"],
                score=hit.score,
                metadata={
                    key: val
                    for key, val in hit.payload.items()
                    if key not in ("doc_id", "filename", "page_num")
                },
            )
            for hit in hits
        ]

    def get_pages_by_section(self, section_path: str) -> list[SearchResult]:
        """
        Scroll por metadato: devuelve todas las páginas donde "secciones" contiene section_path.
        No usa vectores — O(matches) en red, ideal para Context Expansion.
        """
        hits, _ = self._client.scroll(
            collection_name=self._collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="secciones",
                        match=models.MatchAny(any=[section_path]),
                    )
                ]
            ),
            limit=200,
            with_payload=True,
            with_vectors=False,
        )
        return [
            SearchResult(
                doc_id=hit.payload["doc_id"],
                filename=hit.payload["filename"],
                page_num=hit.payload["page_num"],
                score=0.0,
                metadata={
                    key: val
                    for key, val in hit.payload.items()
                    if key not in ("doc_id", "filename", "page_num")
                },
            )
            for hit in hits
        ]

    def get_unique_sections(self) -> list[str]:
        """
        Extrae todas las rutas de sección únicas usando la Facet API de Qdrant.
        Opera sobre el índice invertido — no descarga documentos, O(1) en red.
        """
        try:
            response = self._client.facet(
                collection_name=self._collection,
                key="secciones",
                limit=1000,
            )
            return [
                hit.value
                for hit in response.hits
                if isinstance(hit.value, str) and hit.value.strip()
            ]
        except Exception as exc:
            print(f"[qdrant] Error en Facet API: {exc}")
            return []

    def stream_vectors(
        self,
        batch_size: int = 500,
    ) -> Iterator[tuple[list[str], np.ndarray]]:
        """
        Scroll paginado por toda la colección devolviendo vectores mean-pooled.

        ColQwen2 almacena multi-vectores [num_patches, 128] por página.
        Aquí los reducimos a un único vector [128] por media aritmética,
        que es la representación que necesita el pipeline de visualización.

        Yields:
            (ids, vecs) donde:
                ids  — lista de strings "doc_id:page_num"
                vecs — np.ndarray float32 de shape [batch, 128]
        """
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                limit=batch_size,
                offset=offset,
                with_vectors=True,
                with_payload=True,
            )
            if not points:
                break
            ids = [
                f"{p.payload['doc_id']}:{p.payload['page_num']}"
                for p in points
            ]
            # multi-vector [num_patches, 128] → mean pool → [128]
            vecs = np.array(
                [np.mean(p.vector, axis=0) for p in points],
                dtype=np.float32,
            )
            yield ids, vecs
            if offset is None:
                break

    def list_documents(self) -> list[dict]:
        """Devuelve [{doc_id, filename, page_count}] para todos los documentos."""
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                limit=500,
                offset=offset,
                with_vectors=False,
                with_payload=True,
            )
            for p in points:
                doc_id = p.payload["doc_id"]
                if doc_id not in docs:
                    docs[doc_id] = {
                        "doc_id": doc_id,
                        "filename": p.payload.get("filename", ""),
                        "page_count": 0,
                    }
                docs[doc_id]["page_count"] += 1
            if offset is None:
                break
        return list(docs.values())

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
        )
        print(f"Documento '{doc_id}' eliminado de Qdrant.")

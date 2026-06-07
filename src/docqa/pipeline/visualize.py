"""
Pipeline de visualización espacial del corpus (HiSemRAG Visual).

Flujo: Qdrant scroll → mean-pool multi-vectors → IncrementalPCA →
       KNN graph → Leiden clustering → UMAP 3D.

Diseñado para dos modos:
  - fit()        : entrena el mapa completo sobre el corpus (tarea batch/cron).
  - transform()  : proyecta una query en tiempo real (<10 ms) sobre el mapa ya
                   entrenado, sin reentrenar nada.
  - save()/load(): persiste y carga los artefactos entre reinicios.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
from loguru import logger
from sklearn.decomposition import IncrementalPCA

if TYPE_CHECKING:
    from docqa.adapters.stores.qdrant import QdrantVectorStore


class SpatialRAGPipeline:
    """
    Reduce el corpus de embeddings a coordenadas 3D con clustering Leiden.

    Args:
        pca_components: Dimensiones de salida de PCA. Debe ser < dimensión
                        de los embeddings de entrada (128 para ColQwen2).
        umap_components: Dimensiones del espacio final (3 para visualización).
        n_neighbors:    Vecinos para KNN graph y UMAP.
    """

    def __init__(
        self,
        pca_components: int = 50,
        umap_components: int = 3,
        n_neighbors: int = 15,
    ) -> None:
        self.pca_components = pca_components
        self.umap_components = umap_components
        self.n_neighbors = n_neighbors

        self._pca = IncrementalPCA(n_components=pca_components)
        self._umap = None          # se construye en fit() para evitar import pesado en startup
        self._is_fitted = False

        self.coords: np.ndarray | None = None     # [n_docs, 3]
        self.clusters: np.ndarray | None = None   # [n_docs] int labels
        self.ids: list[str] = []                  # "doc_id:page_num" por fila

    # ------------------------------------------------------------------ #
    # Entrenamiento                                                        #
    # ------------------------------------------------------------------ #

    def fit(self, store: QdrantVectorStore) -> dict:
        """
        Entrena el mapa completo sobre todos los vectores almacenados en Qdrant.

        Requiere dos pasadas por los datos:
          1ª pasada: IncrementalPCA aprende la varianza global.
          2ª pasada: transforma y acumula los vectores reducidos.

        Returns:
            {"coords": np.ndarray, "clusters": np.ndarray, "ids": list[str]}
        """
        logger.info("SpatialRAGPipeline.fit — fase 1: entrenando IncrementalPCA…")
        first_batch = True
        for _, vecs in store.stream_vectors():
            if first_batch:
                n = vecs.shape[0]
                if n < 2:
                    raise ValueError(
                        f"El corpus tiene {n} página(s). Se necesitan al menos 2 "
                        "para entrenar el mapa. Ingesta más documentos primero."
                    )
                effective = max(1, min(self.pca_components, n - 1))
                if effective < self.pca_components:
                    logger.warning(
                        "pca_components={} > n_samples={}, ajustando a {}.",
                        self.pca_components, n, effective,
                    )
                    self.pca_components = effective
                    self._pca = IncrementalPCA(n_components=effective)
                first_batch = False
            self._pca.partial_fit(vecs)

        logger.info("SpatialRAGPipeline.fit — fase 2: reduciendo a {}D…", self.pca_components)
        all_ids: list[str] = []
        reduced_chunks: list[np.ndarray] = []
        for ids, vecs in store.stream_vectors():
            all_ids.extend(ids)
            reduced_chunks.append(self._pca.transform(vecs))

        if not reduced_chunks:
            raise ValueError("No hay vectores en la colección. Ingesta documentos primero.")

        X = np.vstack(reduced_chunks)
        self.ids = all_ids

        logger.info("SpatialRAGPipeline.fit — fase 3: KNN graph + Leiden clustering…")
        self.clusters = self._leiden_clusters(X)

        logger.info("SpatialRAGPipeline.fit — fase 4: UMAP {}D…", self.umap_components)
        self.coords = self._fit_umap(X)
        self._is_fitted = True

        logger.info(
            "Fit completado — {} páginas, {} clústeres Leiden.",
            len(self.ids),
            len(np.unique(self.clusters)),
        )
        return {"coords": self.coords, "clusters": self.clusters, "ids": self.ids}

    # ------------------------------------------------------------------ #
    # Inferencia en tiempo real                                            #
    # ------------------------------------------------------------------ #

    def transform(self, query_vectors: list[list[float]]) -> np.ndarray | None:
        """
        Proyecta un multi-vector de query en el espacio 3D ya entrenado.

        Args:
            query_vectors: Multi-vector ColQwen2 de la query [num_tokens, 128].

        Returns:
            Coordenadas 3D, shape [1, 3], o None si falla por bug de Numba en Python 3.12.
        """
        if not self._is_fitted:
            raise RuntimeError("Llama a fit() o load() antes de transform().")

        # multi-vector → mean pool → [1, 128]
        vec = np.mean(query_vectors, axis=0, keepdims=True).astype(np.float32)
        reduced = self._pca.transform(vec)
        
        try:
            return self._umap.transform(reduced)
        except IndexError as e:
            if "pop from empty list" in str(e):
                logger.warning("UMAP transform falló por un bug conocido de Numba en Python 3.12. Ignorando proyección 3D.")
                return None
            raise

    # ------------------------------------------------------------------ #
    # Persistencia                                                         #
    # ------------------------------------------------------------------ #

    def save(self, path_prefix: str = "rag_vis") -> None:
        if not self._is_fitted:
            raise RuntimeError("Nada que guardar — fit() no se ha ejecutado.")
        prefix = Path(path_prefix)
        joblib.dump(self._pca, f"{prefix}_pca.joblib")
        joblib.dump(self._umap, f"{prefix}_umap.joblib")
        np.save(f"{prefix}_coords.npy", self.coords)
        np.save(f"{prefix}_clusters.npy", self.clusters)
        # ids como texto, una línea por entrada
        Path(f"{prefix}_ids.txt").write_text("\n".join(self.ids), encoding="utf-8")
        logger.info("Artefactos guardados con prefijo '{}'.", path_prefix)

    def load(self, path_prefix: str = "rag_vis") -> None:
        prefix = Path(path_prefix)
        self._pca = joblib.load(f"{prefix}_pca.joblib")
        self._umap = joblib.load(f"{prefix}_umap.joblib")
        self.coords = np.load(f"{prefix}_coords.npy")
        self.clusters = np.load(f"{prefix}_clusters.npy")
        self.ids = Path(f"{prefix}_ids.txt").read_text(encoding="utf-8").splitlines()
        self._is_fitted = True
        logger.info(
            "Artefactos cargados — {} páginas, {} clústeres.",
            len(self.ids),
            len(np.unique(self.clusters)),
        )

    # ------------------------------------------------------------------ #
    # Helpers privados                                                     #
    # ------------------------------------------------------------------ #

    def _leiden_clusters(self, X: np.ndarray) -> np.ndarray:
        from sklearn.neighbors import kneighbors_graph
        import igraph as ig
        import leidenalg

        effective_k = min(self.n_neighbors, X.shape[0] - 1)
        if effective_k < self.n_neighbors:
            logger.warning(
                "n_neighbors={} >= n_samples={}, ajustando a {}.",
                self.n_neighbors, X.shape[0], effective_k,
            )
        knn = kneighbors_graph(
            X, effective_k, mode="connectivity",
            include_self=False, n_jobs=-1,
        )
        sources, targets = knn.nonzero()
        g = ig.Graph(directed=False)
        g.add_vertices(X.shape[0])
        g.add_edges(list(zip(sources.tolist(), targets.tolist())))
        partition = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition)
        return np.array(partition.membership)

    def _fit_umap(self, X: np.ndarray) -> np.ndarray:
        import umap

        n = X.shape[0]
        effective_k = min(self.n_neighbors, n - 1)
        effective_components = min(self.umap_components, n - 1)
        if effective_components < self.umap_components:
            logger.warning(
                "umap_components={} >= n_samples={}, ajustando a {}.",
                self.umap_components, n, effective_components,
            )
        # Con corpus pequeño (<20 puntos) la inicialización espectral de UMAP
        # falla en la descomposición eigen. 'random' no tiene ese requisito.
        init = "spectral" if n >= 20 else "random"
        self._umap = umap.UMAP(
            n_components=effective_components,
            n_neighbors=effective_k,
            metric="cosine",
            init=init,
            random_state=42,
        )
        return self._umap.fit_transform(X)

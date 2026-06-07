import asyncio
import threading
import time
from pathlib import Path

from loguru import logger

from docqa.kernel.contracts import (
    DocumentLoader,
    EmbeddingModel,
    PdfRenderer,
    StructureExtractor,
    VectorStore,
)
from docqa.kernel.model import EmbeddedPage, FileIngestResult, IngestResult, Page


class IngestPipeline:
    """
    Orquesta la ingesta de PDFs.

    Métodos sync  → para la CLI (main.py).
    Métodos async → para la API; encapsulan asyncio.to_thread internamente
                    para que las rutas no necesiten saber nada de threading.
    """

    def __init__(
        self,
        loader: DocumentLoader,
        model: EmbeddingModel,
        store: VectorStore,
    ) -> None:
        self._loader = loader
        self._model = model
        self._store = store

    # ------------------------------------------------------------------ #
    # CLI — contrato original intacto                                      #
    # ------------------------------------------------------------------ #

    def execute(self, pdf_path: str | Path, doc_id: str | None = None) -> int:
        """Ingesta un PDF. Devuelve el número de páginas ingestadas."""
        path = Path(pdf_path)
        pages = self._loader.load(path)
        if doc_id:
            for page in pages:
                page.doc_id = doc_id
        embedded = self._model.embed_pages(pages)
        self._store.upsert(embedded)
        return len(embedded)

    # ------------------------------------------------------------------ #
    # API — async, GPU/IO en thread pool                                   #
    # ------------------------------------------------------------------ #

    async def execute_many(
        self,
        pdf_paths: list[tuple[str | Path, str | None]],
    ) -> IngestResult:
        """Ingesta múltiples PDFs desde rutas, con error isolation por fichero."""
        return await asyncio.to_thread(self._execute_many_sync, pdf_paths)

    async def execute_upload(
        self,
        files: list[tuple[bytes, str, str | None]],
    ) -> IngestResult:
        """
        Ingesta PDFs desde bytes en memoria.
        Sin ficheros temporales: los bytes del upload se pasan directamente
        a convert_from_bytes de pdf2image.

        Args:
            files: Lista de (content, filename, doc_id). doc_id puede ser None.
        """
        return await asyncio.to_thread(self._execute_upload_sync, files)

    async def delete_document(self, doc_id: str) -> None:
        """Elimina todos los embeddings de un documento."""
        await asyncio.to_thread(self._store.delete_by_doc_id, doc_id)

    # ------------------------------------------------------------------ #
    # Implementaciones sync privadas (llamadas desde el thread pool)       #
    # ------------------------------------------------------------------ #

    def _execute_many_sync(
        self,
        pdf_paths: list[tuple[str | Path, str | None]],
    ) -> IngestResult:
        result = IngestResult()
        t0 = time.monotonic()

        for raw_path, doc_id in pdf_paths:
            path = Path(raw_path)
            effective_doc_id = doc_id or path.stem
            try:
                pages = self._loader.load(path)
                for page in pages:
                    page.doc_id = effective_doc_id
                embedded = self._model.embed_pages(pages)
                self._store.upsert(embedded)
                result.files.append(
                    FileIngestResult(
                        pdf_path=str(path),
                        doc_id=effective_doc_id,
                        pages_ingested=len(embedded),
                    )
                )
                result.total_pages += len(embedded)
            except Exception as exc:  # noqa: BLE001
                result.files.append(
                    FileIngestResult(
                        pdf_path=str(path),
                        doc_id=effective_doc_id,
                        pages_ingested=0,
                        error=str(exc),
                    )
                )

        result.duration_s = time.monotonic() - t0
        return result

    def _execute_upload_sync(
        self,
        files: list[tuple[bytes, str, str | None]],
    ) -> IngestResult:
        result = IngestResult()
        t0 = time.monotonic()

        for content, filename, doc_id in files:
            effective_doc_id = doc_id or Path(filename).stem
            try:
                pages = self._loader.load_bytes(content, filename)
                for page in pages:
                    page.doc_id = effective_doc_id
                embedded = self._model.embed_pages(pages)
                self._store.upsert(embedded)
                result.files.append(
                    FileIngestResult(
                        pdf_path=filename,
                        doc_id=effective_doc_id,
                        pages_ingested=len(embedded),
                    )
                )
                result.total_pages += len(embedded)
            except Exception as exc:  # noqa: BLE001
                result.files.append(
                    FileIngestResult(
                        pdf_path=filename,
                        doc_id=effective_doc_id,
                        pages_ingested=0,
                        error=str(exc),
                    )
                )

        result.duration_s = time.monotonic() - t0
        return result


class StructuredIngestPipeline:
    """
    Pipeline de ingesta en dos fases con carga/descarga de modelos por fase.

    Fase 1 — Mapa de estructura:
        Qwen VL carga → analiza cada página → extrae sección activa → descarga.

    Fase 2 — Embeddings:
        ColQwen2 carga → vectoriza en batches con metadata enriquecida → descarga.

    El patrón load/unload permite que ambos modelos (~7 GB cada uno) convivan
    en una sola GPU 4090 sin OOM. Si solo se necesita ingesta simple (sin
    extracción de estructura), usar IngestPipeline.
    """

    def __init__(
        self,
        renderer: PdfRenderer,
        extractor: StructureExtractor,
        model: EmbeddingModel,
        store: VectorStore,
        batch_size: int = 4,
        default_section: str = "Preámbulo",
    ) -> None:
        self._renderer = renderer
        self._extractor = extractor
        self._model = model
        self._store = store
        self._batch_size = batch_size
        self._default_section = default_section
        # La VRAM es un recurso exclusivo: un solo documento a la vez.
        self._gpu_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Punto de entrada público                                             #
    # ------------------------------------------------------------------ #

    def execute(self, file_path: str, doc_id: str, max_pages: int | None = None) -> int:
        """
        Ingesta un PDF con extracción de estructura.

        Args:
            max_pages: Si se especifica, procesa solo las primeras N páginas.
                       Útil para pruebas rápidas sin ingestar el documento completo.

        Returns:
            Número de páginas ingestadas.
        """
        with self._gpu_lock:
            structure_map = self._build_structure_map(file_path, max_pages)
            return self._generate_and_store_vectors(file_path, doc_id, structure_map, max_pages)

    async def execute_async(self, file_path: str, doc_id: str, max_pages: int | None = None) -> int:
        """Versión async para la API — delega en thread pool."""
        return await asyncio.to_thread(lambda: self.execute(file_path, doc_id, max_pages))  # type: ignore[arg-type]

    # ------------------------------------------------------------------ #
    # Fase 1 — Mapa de secciones                                           #
    # ------------------------------------------------------------------ #

    def _build_structure_map(self, file_path: str, max_pages: int | None = None) -> dict[int, list[str]]:
        """
        Carga Qwen, recorre cada página manteniendo un árbol de linaje jerárquico
        (HiSemRAG), descarga Qwen.

        Estructura interna — active_lineage: dict[level, title]
            Ejemplo: {1: "PART I", 2: "BACKGROUND OF THE DECISION"}

        Por cada página:
          1. Se hereda el linaje completo → ruta "PART I > BACKGROUND" como contexto.
          2. Por cada nodo detectado: se actualiza su nivel en el árbol y se PODAN
             todos los niveles inferiores (un nuevo Lvl-1 borra los Lvl-2 y Lvl-3
             previos que ya no aplican).
          3. Cada nueva ruta acumulada se añade al set de la página actual.

        Returns:
            Mapa {page_num: [ruta_heredada, ruta_nueva1, ruta_nueva2, ...]} (1-indexed).
        """
        total = self._renderer.get_page_count(file_path)
        if max_pages is not None:
            total = min(total, max_pages)
        self._extractor.load_model()
        try:
            mapa: dict[int, list[str]] = {}
            # Linaje vivo: {nivel: título}. Inicializado con la sección por defecto en Lvl 1.
            active_lineage: dict[int, str] = {1: self._default_section}

            for page_num in range(1, total + 1):
                # Construimos la ruta heredada y la añadimos como primer elemento
                inherited_path = " > ".join(
                    active_lineage[k] for k in sorted(active_lineage)
                )
                # OrderedSet via dict: preserva orden de inserción, evita duplicados
                page_paths: dict[str, None] = {inherited_path: None}

                if self._renderer.is_structurally_relevant(file_path, page_num):
                    img = self._renderer.render_batch(file_path, page_num, page_num)[0]
                    try:
                        tpath = [active_lineage[k] for k in sorted(active_lineage)]
                        detected_nodes = self._extractor.extract_sections(img, current_tpath=tpath)
                        logger.info("pág.{} → nodos detectados: {}", page_num, detected_nodes)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Error extrayendo estructura en pág.{}: {} — "
                            "se mantiene el linaje anterior ({}).",
                            page_num, exc, inherited_path,
                        )
                        detected_nodes = []

                    for node in detected_nodes:
                        lvl: int = int(node.get("level", 1))
                        title: str = str(node.get("title", "")).strip()
                        if not title:
                            continue

                        # Actualizar rama + podar niveles inferiores obsoletos
                        active_lineage[lvl] = title
                        for k in [k for k in active_lineage if k > lvl]:
                            del active_lineage[k]

                        # Registrar la nueva ruta en la página actual
                        current_path = " > ".join(
                            active_lineage[k] for k in sorted(active_lineage)
                        )
                        page_paths[current_path] = None

                mapa[page_num] = list(page_paths)
        finally:
            self._extractor.unload_model()

        return mapa

    # ------------------------------------------------------------------ #
    # Fase 2 — Embeddings con metadata enriquecida                         #
    # ------------------------------------------------------------------ #

    def _generate_and_store_vectors(
        self,
        file_path: str,
        doc_id: str,
        structure_map: dict[int, list[str]],
        max_pages: int | None = None,
    ) -> int:
        """
        Carga ColQwen2, vectoriza en batches inyectando la estructura previa,
        almacena en Qdrant y descarga ColQwen2.

        Returns:
            Número de páginas ingestadas.
        """
        total = self._renderer.get_page_count(file_path)
        if max_pages is not None:
            total = min(total, max_pages)
        total_ingested = 0

        self._model.load_model()
        try:
            for start in range(1, total + 1, self._batch_size):
                end = min(start + self._batch_size - 1, total)
                images = self._renderer.render_batch(file_path, start, end)

                pages: list[Page] = [
                    Page(
                        doc_id=doc_id,
                        filename=Path(file_path).name,
                        page_num=start + i,
                        image=img,
                        metadata={"secciones": structure_map[start + i]},
                    )
                    for i, img in enumerate(images)
                ]

                embedded: list[EmbeddedPage] = self._model.embed_pages(pages)
                self._store.upsert(embedded)
                total_ingested += len(embedded)
        finally:
            self._model.unload_model()

        return total_ingested

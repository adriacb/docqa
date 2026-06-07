# docqa

Sistema de Retrieval-Augmented Generation (RAG) multimodal para análisis semántico de documentos complejos (contratos, manuales, informes). Combina embeddings visuales de páginas PDF con extracción jerárquica de estructura para devolver capítulos completos en lugar de fragmentos sueltos.

## Arquitectura

```
PDF
 │
 ├── StructuredIngestPipeline (ingesta con estructura)
 │    ├── Fase 1 — Qwen2.5-VL-3B   → mapa de secciones jerárquico {página: [rutas]}
 │    └── Fase 2 — ColQwen2         → vectores multi-patch → Qdrant (MaxSim)
 │
 └── IngestPipeline (ingesta simple, sin estructura)
      └── ColQwen2 → Qdrant

Query
 │
 └── SearchPipeline
      ├── GeminiRouter   → (semantic_query, section_filter) vía LLM
      ├── ColQwen2       → multi-vector de la query
      ├── Qdrant search  → MaxSim + filtro de payload opcional
      └── Context Expansion → scroll de todas las páginas del capítulo
```

### Principios de diseño

- **Clean Architecture**: el kernel (`contracts.py`, `model.py`) no depende de ningún framework externo. Los adaptadores implementan los contratos.
- **VRAM bajo demanda**: Qwen VL (~7 GB) y ColQwen2 (~7 GB) nunca coexisten en memoria. `load_model()` / `unload_model()` explícitos en cada fase.
- **Thread-safety**: `threading.Lock` serializa el acceso a la GPU en el thread pool de FastAPI.
- **Idempotencia**: UUIDs deterministas (`uuid.uuid5(doc_id:page_num)`) — reintentar una ingesta sobreescribe en lugar de duplicar.
- **Multi-linaje**: una página puente entre dos secciones lleva ambas rutas en su payload, apareciendo en las expansiones de las dos.

---

## Estructura del proyecto

```
src/docqa/
├── kernel/
│   ├── contracts.py      # Interfaces abstractas (DocumentLoader, EmbeddingModel, VectorStore, PdfRenderer, StructureExtractor)
│   └── model.py          # Dataclasses del dominio (Page, EmbeddedPage, SearchResult, IngestResult)
├── adapters/
│   ├── embedders/
│   │   └── colqwen2.py   # ColQwen2: embeddings visuales multi-vector (128-dim)
│   ├── extractors/
│   │   └── qwen.py       # Qwen2.5-VL-3B: extracción de secciones jerárquicas
│   ├── loaders/
│   │   └── pdf.py        # PDF → PIL Images (Poppler) + conteo de páginas
│   ├── routers/
│   │   └── gemini.py     # Gemini Flash: self-querying router
│   └── stores/
│       └── qdrant.py     # Qdrant: upsert, MaxSim search, scroll, Facet API
├── pipeline/
│   ├── ingest.py         # IngestPipeline + StructuredIngestPipeline
│   └── search.py         # SearchPipeline con router opcional y Context Expansion
├── api/
│   ├── app.py            # FastAPI app factory + lifespan (carga/descarga VRAM)
│   ├── deps.py           # Dependency injection (get_ingest, get_search, get_job_store)
│   ├── jobs.py           # JobStore: seguimiento async de tareas en background
│   ├── schemas.py        # Pydantic v2: request/response models
│   └── routes/
│       ├── documents.py  # POST /documents/upload, POST /documents/path, GET /jobs/{id}, DELETE /{doc_id}
│       └── search.py     # POST /search
├── config.py             # Settings desde .env (HF_TOKEN, GEMINI_API_KEY, rutas)
└── main.py               # CLI: ingestar directorio + búsqueda de prueba
```

---

## Requisitos

- Python 3.13
- NVIDIA GPU con ≥ 10 GB VRAM (RTX 3080 / 4090 recomendada)
- [Poppler](https://github.com/oschwartz10612/poppler-windows/releases/) para Windows (`C:\poppler-bin\poppler-25.12.0\Library\bin`)
- [uv](https://github.com/astral-sh/uv) como gestor de paquetes

---

## Instalación

```bash
git clone <repo>
cd docqa
uv sync
```

Crea un archivo `.env` en la raíz:

```env
HF_TOKEN=hf_...
GEMINI_API_KEY=AIza...
```

---

## Uso

### API HTTP

```bash
uv run uvicorn docqa.api.app:app --host 0.0.0.0 --port 8000
```

#### Ingestar un PDF (subida directa)

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "files=@contrato.pdf"
# → {"job_id": "abc123"}
```

#### Ingestar desde ruta del servidor

```bash
curl -X POST http://localhost:8000/documents/path \
  -H "Content-Type: application/json" \
  -d '{"pdf_paths": ["/data/contrato.pdf"], "doc_ids": ["contrato_2024"]}'
```

#### Consultar estado del job

```bash
curl http://localhost:8000/documents/jobs/abc123
# → {"status": "DONE", "result": {"total_pages": 42, ...}}
```

#### Búsqueda semántica

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "cláusulas de penalización por impago", "k": 5}'
```

#### Eliminar un documento

```bash
curl -X DELETE http://localhost:8000/documents/contrato_2024
```

### CLI

```bash
# Ingestar todos los PDFs de docs_path y hacer una búsqueda de prueba
uv run python -m docqa.main
```

### Playground (desarrollo)

```bash
# Ingestar un PDF concreto (primeras 20 páginas)
uv run python playground/test_structured_ingest.py ruta/al/doc.pdf --max-pages 20

# Solo buscar (sin reingestar)
uv run python playground/test_structured_ingest.py --skip-ingest \
  --query "psychological warfare as communication"

# Limpiar datos anteriores y reingestar desde cero
uv run python playground/test_structured_ingest.py \
  --delete-first --max-pages 30

# Inspeccionar el payload raw de páginas concretas
uv run python playground/test_structured_ingest.py --skip-ingest \
  --query "communication" --debug-pages 13 14 15
```

---

## Pipelines

### `IngestPipeline` — ingesta simple

Procesa un PDF directamente con ColQwen2 sin extraer estructura.
Útil para colecciones donde la jerarquía no es relevante.

```python
from docqa.adapters.embedders.colqwen2 import ColQwen2Embedder
from docqa.adapters.loaders.pdf import PdfLoader
from docqa.adapters.stores.qdrant import QdrantVectorStore
from docqa.pipeline.ingest import IngestPipeline

pipeline = IngestPipeline(
    loader=PdfLoader(),
    model=ColQwen2Embedder(),
    store=QdrantVectorStore(),
)
result = pipeline.execute_many([Path("doc.pdf")])
```

### `StructuredIngestPipeline` — ingesta jerárquica (HiSemRAG)

**Fase 1 — Mapa de secciones** (Qwen VL en VRAM):
Recorre cada página detectando títulos de sección. Mantiene un árbol de linaje activo `{nivel: título}`. Una página que contiene el inicio de una nueva sección hereda tanto la sección anterior como la nueva en su metadata.

**Fase 2 — Embeddings** (ColQwen2 en VRAM):
Vectoriza las páginas inyectando el mapa de secciones como metadata en Qdrant.

```python
from docqa.adapters.extractors.qwen import QwenLocalExtractor
from docqa.pipeline.ingest import StructuredIngestPipeline

pipeline = StructuredIngestPipeline(
    renderer=PdfLoader(),
    extractor=QwenLocalExtractor(),
    model=embedder,
    store=store,
    batch_size=4,
    default_section="Preámbulo",  # sección inicial cuando no se detecta ninguna
)
pages = pipeline.execute("doc.pdf", doc_id="contrato_2024")
# o asíncrono:
pages = await pipeline.execute_async("doc.pdf", doc_id="contrato_2024")
```

### `SearchPipeline` — búsqueda HiSemRAG

1. **Self-Querying Router** (opcional): el LLM extrae `(semantic_query, section_filter)` de la query del usuario mapeando al menú real de secciones de Qdrant. Previene alucinaciones de filtros.
2. **Embedding**: ColQwen2 produce el multi-vector de la query.
3. **Búsqueda MaxSim**: Qdrant devuelve los `k` resultados más relevantes con filtro opcional de payload.
4. **Context Expansion**: por cada sección única de los hits, recupera **todas las páginas del capítulo** ordenadas. Las páginas puente (que pertenecen a dos secciones) aparecen en ambas expansiones sin duplicarse.

```python
from docqa.adapters.routers.gemini import GeminiRouter
from docqa.pipeline.search import SearchPipeline

search = SearchPipeline(
    model=embedder,
    store=store,
    llm_client=GeminiRouter(),  # None para búsqueda sin router
)
results = await search.execute("cláusula de rescisión", k=5)
```

---

## Contratos del kernel

Todos los componentes implementan contratos abstractos. Para sustituir cualquier pieza (otro modelo, otro vector store, otro LLM) basta con implementar la interfaz correspondiente:

| Contrato | Descripción |
|---|---|
| `DocumentLoader` | `load(path)` / `load_bytes(content, filename)` → `list[Page]` |
| `EmbeddingModel` | `embed_pages(pages)` / `embed_query(query)` + `load_model()` / `unload_model()` |
| `VectorStore` | `upsert` / `search` / `get_pages_by_section` / `get_unique_sections` / `delete_by_doc_id` |
| `PdfRenderer` | `get_page_count` / `render_batch` / `is_structurally_relevant` |
| `StructureExtractor` | `extract_sections(image)` → `list[{"level": int, "title": str}]` + `load_model()` / `unload_model()` |

---

## Variables de entorno

| Variable | Descripción |
|---|---|
| `HF_TOKEN` | Token de Hugging Face (descarga de ColQwen2 y Qwen VL) |
| `GEMINI_API_KEY` | Clave de la API de Google Gemini (self-querying router) |

Configuración adicional en `src/docqa/config.py`:

| Parámetro | Valor por defecto | Descripción |
|---|---|---|
| `model_name` | `vidore/colqwen2-v1.0` | Modelo de embeddings |
| `embedding_dim` | `128` | Dimensión del vector |
| `qdrant_path` | `./qdrant_banco_prod` | Ruta de la base de datos local |
| `collection_name` | `contratos_bancarios` | Nombre de la colección en Qdrant |
| `docs_path` | — | Directorio de PDFs para el CLI |

---

## Dependencias principales

| Paquete | Uso |
|---|---|
| `colpali-engine` | Wrapper de ColQwen2 (embeddings visuales) |
| `transformers` + `torch` | Qwen2.5-VL (extracción de estructura) |
| `qdrant-client` | Vector store con MaxSim late interaction |
| `pdf2image` | Renderizado de PDFs via Poppler |
| `fastapi` | Framework HTTP asíncrono |
| `google-genai` | Cliente de Gemini Flash |
| `loguru` | Logging estructurado |
| `python-dotenv` | Carga de variables de entorno |

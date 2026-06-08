# Guía Operativa — DocQA (HiSemRAG)

> Sistema RAG multimodal con Late Interaction (MaxSim) para documentos bancarios.
> Backend: PostgreSQL + pgvector (compatible AlloyDB / Aurora).
> Última revisión: 2026-05.

---

## Tabla de Contenidos

1. [Quickstart](#1-quickstart)
2. [Configuración](#2-configuración)
3. [Pipeline de Ingesta](#3-pipeline-de-ingesta)
4. [Pipeline de Retrieval (Búsqueda)](#4-pipeline-de-retrieval)
5. [API REST (FastAPI)](#5-api-rest-fastapi)
6. [Agentic Tool](#6-agentic-tool)
7. [Visualización Semántica 3D](#7-visualización-semántica-3d)
8. [Contratos I/O Completos](#8-contratos-io-completos)
9. [Cómo Extender el Sistema](#9-cómo-extender-el-sistema)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Quickstart

### Requisitos previos

| Requisito | Versión | Notas |
|-----------|---------|-------|
| Python | 3.12.x | Pinned en `.python-version` |
| CUDA | 12.4+ | Para ColQwen2 en GPU |
| PostgreSQL | 15+ | Con extensión pgvector. Compatible con AlloyDB. |
| Poppler | 25.x | Renderizado de PDF a imagen |
| uv | >= 0.4 | Gestor de dependencias |

### Instalación

```bash
# Clonar e instalar dependencias
git clone <repo-url> && cd docqa
uv sync

# PostgreSQL con pgvector (Docker)
docker run -d --name pgvector -p 5432:5432 \
  -e POSTGRES_PASSWORD=docqa -e POSTGRES_DB=docqa \
  pgvector/pgvector:pg17

# Variables de entorno (.env)
echo "HF_TOKEN=hf_..."        > .env
echo "GEMINI_API_KEY=AIza..." >> .env
echo "POSTGRES_DSN=postgresql://postgres:docqa@localhost:5432/docqa" >> .env
```

### Ejecución rápida

```bash
# 1. API REST (carga ColQwen2 una sola vez, ~7 GB VRAM)
uv run uvicorn docqa.api.app:app --host 0.0.0.0 --port 8000

# 2. Streamlit — Chat interactivo (thin client, sin GPU)
uv run streamlit run playground/app_hisemrag.py

# CLI — ingesta + búsqueda de ejemplo
uv run python -m docqa.main

# CLI — Agente Q&A con tool de RAG
uv run python qa_agent.py "¿cómo es el proceso de selección?"
```

### Arquitectura de despliegue

```
┌─────────────────────────────────────────────────┐
│  Streamlit (thin client, :8501)                 │
│  → HTTP calls a la API                          │
│  → Gemini Vision para respuestas                │
│  → Renderiza mapa 3D, páginas PDF               │
│  → 0 MB VRAM                                    │
├─────────────────────────────────────────────────┤
│  FastAPI (API, :8000)                           │
│  → ColQwen2 embeddings (7 GB VRAM)              │
│  → SearchPipeline + IngestPipeline              │
│  → Visualización (fit/coords)                   │
├─────────────────────────────────────────────────┤
│  PostgreSQL + pgvector                          │
│  → Tabla documents (embeddings bit(128)[])      │
│  → MaxSim via función SQL                       │
│  → Coordenadas 3D y clusters                    │
│  → Concurrencia ilimitada (adiós file locks)    │
└─────────────────────────────────────────────────┘
```

---

## 2. Configuración

Toda la configuración vive en `src/docqa/config.py` como un **dataclass frozen**:

```python
@dataclass(frozen=True)
class Settings:
    hf_token: str          # HuggingFace token (modelo ColQwen2)
    gemini_api_key: str    # Gemini API key (Router + Vision Q&A)
    model_name: str        # "vidore/colqwen2-v1.0"
    embedding_dim: int     # 128 (dimensión multi-vector)
    batch_size: int        # 4 (páginas por batch de embedding)
    postgres_dsn: str      # "postgresql://postgres:docqa@localhost:5432/docqa"
    docs_path: str         # Directorio con PDFs a ingestar
```

Los valores sensibles (`HF_TOKEN`, `GEMINI_API_KEY`, `POSTGRES_DSN`) se leen de `.env` vía `python-dotenv`.

> **Poppler**: El path a Poppler (`C:\poppler-bin\...`) se inyecta automáticamente en `PATH` al importar `config.py`. Sin Poppler, `pdf2image` no puede renderizar PDFs.

> **AlloyDB**: Para conectar a AlloyDB simplemente cambia el `POSTGRES_DSN`:
> ```
> POSTGRES_DSN=postgresql://user:pass@alloydb-ip:5432/docqa
> ```
> El adaptador `PgVectorStore` es 100% compatible — AlloyDB soporta pgvector nativamente.

---

## 3. Pipeline de Ingesta

### 3.1 Ingesta Simple (`IngestPipeline`)

Para documentos sin extracción de estructura jerárquica.

```
PDF → PdfLoader → [Page, Page, ...] → ColQwen2Embedder → [EmbeddedPage, ...] → PgVectorStore
```

**Uso directo (CLI):**
```python
from docqa.pipeline.ingest import IngestPipeline

pipeline = IngestPipeline(loader=PdfLoader(), model=ColQwen2Embedder(), store=PgVectorStore())
n_pages = pipeline.execute("documento.pdf", doc_id="MI_DOC")
```

**Uso async (API):**
```python
result: IngestResult = await pipeline.execute_many([
    ("ruta/doc1.pdf", "DOC_1"),
    ("ruta/doc2.pdf", None),      # doc_id = stem del fichero
])
```

#### Contratos I/O

| Método | Input | Output |
|--------|-------|--------|
| `execute(pdf_path, doc_id?)` | `str \| Path`, `str \| None` | `int` (páginas ingestadas) |
| `execute_many(paths)` | `list[tuple[Path, str\|None]]` | `IngestResult` |
| `execute_upload(files)` | `list[tuple[bytes, str, str\|None]]` | `IngestResult` |
| `delete_document(doc_id)` | `str` | `None` |

---

### 3.2 Ingesta Estructurada (`StructuredIngestPipeline`)

Pipeline de dos fases para documentos con estructura jerárquica (capítulos, secciones, sub-secciones). Esto es el core de **HiSemRAG**.

```
┌─────────────────────────────────────────────────────────────────┐
│  FASE 1 — Mapa de Estructura                                   │
│  Qwen VL carga → analiza cada página → extrae secciones →      │
│  construye árbol de linaje jerárquico → descarga Qwen VL        │
│                                                                 │
│  Output: dict[page_num, list[str]]                              │
│    Ej: {1: ["Preámbulo"],                                       │
│         2: ["1 DESCRIPCIÓN DEL PUESTO"],                        │
│         3: ["1 DESCRIPCIÓN > 1.1 Funciones"]}                   │
├─────────────────────────────────────────────────────────────────┤
│  FASE 2 — Embedding + Almacenamiento                            │
│  ColQwen2 carga → vectoriza en batches con metadata →           │
│  upsert en PostgreSQL con payload "secciones" → descarga ColQwen│
│                                                                 │
│  Output: int (páginas ingestadas)                               │
└─────────────────────────────────────────────────────────────────┘
```

**El patrón load/unload** permite que Qwen VL (~7 GB) y ColQwen2 (~7 GB) convivan en una sola GPU de 24 GB sin OOM. Nunca están cargados simultáneamente.

---

## 4. Pipeline de Retrieval

### 4.1 Búsqueda con Self-Querying Router

```
Query del usuario
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  SELF-QUERYING ROUTER (Gemini Flash)                 │
│  "¿Qué dice la sección de protección de datos?"     │
│         ▼                                            │
│  {"semantic_query": "protección de datos",           │
│   "exact_section_filter": "12 PROTECCIÓN DE DATOS"}  │
└──────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  ColQwen2 Embedding (GPU, protegido por Lock)        │
│  semantic_query → multi-vector [num_tokens, 128]     │
└──────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  PgVector MaxSim Search (Binary Quantization)        │
│  bit(128)[] query + JSONB filter → top-k hits        │
│  MaxSim = SUM(MAX(1 - hamming(q_i, d_j)))            │
└──────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  CONTEXT EXPANSION                                   │
│  Por cada sección única en los hits:                 │
│    → query por metadato JSONB "secciones"            │
│    → recuperar TODAS las páginas de esa sección      │
│    → deduplicar por (doc_id, page_num)               │
│    → preservar scores originales                     │
└──────────────────────────────────────────────────────┘
       │
       ▼
  list[SearchResult]
```

### 4.2 Binary Quantization (MaxSim en PostgreSQL)

Los multi-vectores `float32` de ColQwen2 se cuantizan a `bit(128)` vía signo:

```python
bit_vector = Bit(np.array(float_vector) > 0)  # float → 1 bit por dimensión
```

MaxSim se implementa como una función SQL nativa que opera con distancia Hamming bitwise:

```sql
CREATE FUNCTION max_sim(document bit[], query bit[]) RETURNS double precision AS $$
    -- Para cada token de la query:
    --   encontrar MAX(similarity) con cualquier token del documento
    -- Sumar todos esos máximos
    SELECT SUM(max_similarity) FROM max_similarities
$$ LANGUAGE SQL
```

**Ventajas**: ~32x menos storage, Hamming en C nativo de PostgreSQL, concurrencia ilimitada.

---

## 5. API REST (FastAPI)

### Arranque

```bash
uv run uvicorn docqa.api.app:app --host 0.0.0.0 --port 8000
```

### Lifespan (Composition Root)

`app.py` es el **único fichero** de la capa API que importa de `adapters/`:

```python
# Startup
model  = ColQwen2Embedder()       # ~7 GB VRAM (una sola vez)
store  = PgVectorStore()          # conexión a PostgreSQL
router = GeminiRouter()

app.state.ingest = IngestPipeline(loader, model, store)
app.state.search = SearchPipeline(model, store, llm_client=router)
app.state.store  = store           # para endpoints de visualización

# Shutdown
torch.cuda.empty_cache()
```

### Endpoints

#### `GET /health`
```json
{"status": "ok", "model": "vidore/colqwen2-v1.0"}
```

---

#### `POST /search`
Búsqueda semántica síncrona.

**Request:**
```json
{"query": "¿cuáles son los requisitos del puesto?", "k": 3}
```

**Response:** `200 OK`
```json
[
    {
        "doc_id": "BASES_2026",
        "filename": "bases.pdf",
        "page_num": 3,
        "score": 0.8723,
        "metadata": {"secciones": ["1 DESCRIPCIÓN DEL PUESTO"]}
    }
]
```

---

#### `POST /documents/upload`
Sube PDFs via multipart. La ingesta corre en background.

**Response:** `202 Accepted`
```json
{"job_id": "550e8400-e29b-41d4-a716-446655440000", "status": "queued"}
```

---

#### `POST /documents/path`
Ingesta desde rutas del servidor.

**Request:**
```json
{
    "pdf_paths": ["/data/docs/contrato_A.pdf"],
    "doc_ids": ["CONTRATO_A"]
}
```

---

#### `GET /documents/jobs/{job_id}`
Estado de un job de ingesta.

**Estados:** `queued` → `running` → `done` | `failed`

---

#### `DELETE /documents/{doc_id}`
Elimina todos los embeddings de un documento.

---

#### `POST /visualize/fit`
Entrena el mapa semántico 3D (PCA → Leiden → UMAP) y persiste coordenadas + clusters en PostgreSQL.

**Response:**
```json
{"pages": 32, "clusters": 4, "status": "ok"}
```

---

#### `GET /visualize/coords`
Devuelve coordenadas 3D y metadata de todas las páginas para el mapa.

**Response:**
```json
{
    "status": "ok",
    "points": [
        {"doc_id": "BASES_2026", "page_num": 1, "x": 1.23, "y": -0.45, "z": 0.78,
         "cluster": 0, "secciones": ["PARTE I > PREÁMBULO"]}
    ]
}
```

---

### Inyección de Dependencias

```python
# deps.py
IngestDep  = Annotated[IngestPipeline,  Depends(get_ingest)]
SearchDep  = Annotated[SearchPipeline,  Depends(get_search)]
StoreDep   = Annotated[VectorStore,     Depends(get_store)]
JobStoreDep = Annotated[JobStore,       Depends(get_job_store)]
```

---

## 6. Agentic Tool

El agente en `qa_agent.py` usa pydantic-ai con el retrieval como **tool**:

```python
agent = Agent("google-gla:gemini-2.5-pro", ...)

@agent.tool_plain
async def rag_search(query: str) -> str:
    """Busca información relevante en el corpus de documentos indexados."""
    results = await pipeline.execute(query, k=top_k)
    ...
```

El agente decide autónomamente **cuándo buscar y con qué query**. El JSON Schema se auto-genera desde los type hints de pydantic-ai.

---

## 7. Visualización Semántica 3D

### Flujo

```
PostgreSQL (stream embeddings bit(128)[])
       │
       ▼  mean-pool ±1.0 → [128] por página
  IncrementalPCA (128 → 50)
       │
       ▼
  KNN Graph (scikit-learn)
       │
       ▼
  Leiden Clustering (igraph + leidenalg)
       │
       ▼
  UMAP (50 → 3D)
       │
       ▼
  UPDATE documents SET viz_x, viz_y, viz_z, cluster_id
```

### Uso (via API)

```bash
# Entrenar mapa semántico (una sola vez o tras re-ingesta)
curl -X POST http://localhost:8000/visualize/fit

# Las coordenadas se guardan en PostgreSQL (columnas viz_x/y/z, cluster_id)
# Streamlit las lee via GET /visualize/coords — sin ficheros locales
```

> **Nota**: `UMAP.transform()` puede fallar en Python 3.12 por un bug de Numba. El sistema lo maneja gracefully.

---

## 8. Contratos I/O Completos

### Modelos de Dominio (`kernel/model.py`)

```python
@dataclass
class Page:
    doc_id: str, filename: str, page_num: int, image: Any, metadata: dict

@dataclass
class EmbeddedPage:
    doc_id: str, filename: str, page_num: int
    vectors: list[list[float]]  # [num_patches, 128]
    metadata: dict

@dataclass
class SearchResult:
    doc_id: str, filename: str, page_num: int
    score: float    # MaxSim score (0.0 para context expansion)
    metadata: dict

@dataclass
class IngestResult:
    files: list[FileIngestResult]
    total_pages: int, duration_s: float
    has_errors: bool   # @property
```

### Contratos Abstractos (`kernel/contracts.py`)

| Contrato | Métodos clave | Implementaciones |
|----------|---------------|------------------|
| `DocumentLoader` | `load()`, `load_bytes()` | `PdfLoader` |
| `EmbeddingModel` | `embed_pages()`, `embed_query()`, `load/unload_model()` | `ColQwen2Embedder` |
| `VectorStore` | `upsert()`, `search()`, `get_unique_sections()`, `delete_by_doc_id()` | `PgVectorStore` (prod), `QdrantVectorStore` (legacy) |
| `LLMRouter` | `generate(str) → str` | `GeminiRouter` |

### Esquema PostgreSQL

```sql
documents (
    id         UUID PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    filename   TEXT NOT NULL,
    page_num   INT NOT NULL,
    metadata   JSONB DEFAULT '{}',
    embeddings bit(128)[],          -- multi-vector MaxSim
    viz_x      DOUBLE PRECISION,    -- UMAP coord X
    viz_y      DOUBLE PRECISION,    -- UMAP coord Y
    viz_z      DOUBLE PRECISION,    -- UMAP coord Z
    cluster_id INT                  -- Leiden cluster
)
```

---

## 9. Cómo Extender el Sistema

### Cambiar a AlloyDB

Solo cambia la variable de entorno:
```bash
POSTGRES_DSN=postgresql://user:pass@alloydb-instance:5432/docqa
```
**0 cambios de código** — el adaptador `PgVectorStore` es 100% compatible.

### Añadir un Reranker

1. Añadir contrato en `kernel/contracts.py`
2. Crear adaptador en `adapters/rerankers/`
3. Inyectar en `SearchPipeline.__init__` y aplicar tras Context Expansion

### Cambiar de modelo de embedding

1. Crear `adapters/embedders/nuevo.py` implementando `EmbeddingModel`
2. Cablear en `app.py` (Composition Root)

---

## 10. Troubleshooting

### `vector type not found in the database`

**Causa**: La extensión pgvector no existe todavía en la DB.
**Fix**: El adaptador ejecuta `CREATE EXTENSION IF NOT EXISTS vector` automáticamente al conectar. Si falla, instala pgvector manualmente.

### `pop from empty list` en Streamlit

**Causa**: Bug de Numba con Python 3.12 al llamar `umap.transform()`.
**Fix**: Ya parcheado — `transform()` devuelve `None` y el mapa se renderiza sin el punto de la query.

### `PDFInfoNotInstalledError`

**Causa**: Poppler no está en PATH.
**Fix**: Instalar Poppler y verificar que `config.py` apunta al path correcto.

### `CUDA out of memory`

**Causa**: Ambos modelos (Qwen VL + ColQwen2) cargados simultáneamente (~14 GB).
**Fix**: Usar `StructuredIngestPipeline` que hace load/unload secuencial. En modo API, solo ColQwen2 está cargado (~7 GB).

### `Connection refused` en Streamlit

**Causa**: La API FastAPI no está corriendo.
**Fix**: Arranca la API primero: `uv run uvicorn docqa.api.app:app --host 0.0.0.0 --port 8000`

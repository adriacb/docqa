# DocQA — Arquitectura y Funcionamiento

Sistema de RAG multimodal sobre documentos PDF usando recuperación visual late-interaction
(ColQwen2/ColPali), reranking con Argus, y generación con Claude (Anthropic).

---

## Índice

1. [Visión general](#1-visión-general)
2. [Stack tecnológico](#2-stack-tecnológico)
3. [Arquitectura de capas](#3-arquitectura-de-capas)
4. [Pipeline de ingesta](#4-pipeline-de-ingesta)
   - 4.1 [IngestPipeline — simple](#41-ingestpipeline--simple)
   - 4.2 [StructuredIngestPipeline — con estructura jerárquica](#42-structuredingestpipeline--con-estructura-jerárquica)
5. [Pipeline de búsqueda](#5-pipeline-de-búsqueda)
   - 5.1 [Embedding de la query](#51-embedding-de-la-query)
   - 5.2 [MaxSim en pgvector](#52-maxsim-en-pgvector)
   - 5.3 [Context Expansion](#53-context-expansion)
   - 5.4 [Argus Reranker](#54-argus-reranker)
6. [Agente de chat](#6-agente-de-chat)
7. [Almacenamiento](#7-almacenamiento)
8. [Gestión de VRAM](#8-gestión-de-vram)
9. [API REST](#9-api-rest)
10. [Bugs conocidos y fixes aplicados](#10-bugs-conocidos-y-fixes-aplicados)

---

## 1. Visión general

```
PDF
 │
 ▼
PdfLoader ──────────────────────────────── imágenes PIL por página
 │
 ├─── IngestPipeline (simple)
 │         └── ColQwen2.embed_pages()
 │              └── pgvector upsert (bit(128)[] por página)
 │
 └─── StructuredIngestPipeline (con jerarquía)
           ├── Fase 1: VLM (Claude Vision / Qwen local)
           │          → extrae títulos de sección por página
           │          → construye árbol jerárquico HiSemRAG
           │          → metadata.secciones por página
           │
           └── Fase 2: ColQwen2.embed_pages()
                        → pgvector upsert con metadata enriquecida


QUERY
 │
 ▼
ColQwen2.embed_query()          multi-vector float [T, 128]
 │
 ▼
pgvector MaxSim                 top-K páginas por similitud visual
 │
 ├─── Context Expansion         trae todas las páginas de la misma sección
 │
 ├─── (opcional) Argus rerank   reordena con modelo más potente
 │
 └─── PyMuPDF                   extrae texto nativo de cada página
           │
           ▼
        Claude Sonnet            sintetiza respuesta con citas
```

---

## 2. Stack tecnológico

| Componente | Tecnología | Notas |
|---|---|---|
| Embedding visual | ColQwen2 (`vidore/colqwen2-v1.0`) | Multi-vector late-interaction, 128 dim, bfloat16 |
| Extractor de estructura | Claude Vision (`claude-sonnet-4-6`) o Qwen2.5-VL-3B local | Detecta títulos de sección página por página |
| Reranker | Argus (`DataScience-UIBK/Argus-Colqwen3.5-4b-v0`) | Qwen3.5-VL-4B MoE, MaxSim visual |
| Vector store | PostgreSQL + pgvector | `bit(128)[]` por página, función `max_sim` en SQL |
| Renderizado PDF | Poppler vía pdf2image | Produce PIL Images por página |
| Extracción de texto | PyMuPDF (fitz) | Texto nativo en momento de búsqueda, sin OCR |
| LLM generativo | Claude Sonnet 4.6 (Anthropic API) | Agente ReAct con PydanticAI |
| API | FastAPI + SSE streaming | Endpoints REST + chat en tiempo real |
| Frontend | Next.js | React, Tailwind, react-markdown |

---

## 3. Arquitectura de capas

```
┌─────────────────────────────────────────────────────────┐
│  API / Frontend                                         │
│  FastAPI (routes/chat, routes/documents, routes/search) │
│  Next.js (app/chat, app/documents)                      │
├─────────────────────────────────────────────────────────┤
│  Pipelines (orquestación)                               │
│  IngestPipeline · StructuredIngestPipeline              │
│  SearchPipeline                                         │
├─────────────────────────────────────────────────────────┤
│  Kernel (contratos abstractos)                          │
│  DocumentLoader · EmbeddingModel · VectorStore          │
│  PdfRenderer · Reranker · StructureExtractor            │
├─────────────────────────────────────────────────────────┤
│  Adapters (implementaciones concretas)                  │
│  PdfLoader · ColQwen2Embedder · PgVectorStore           │
│  ArgusReranker · AnthropicExtractor · QwenLocalExtractor│
└─────────────────────────────────────────────────────────┘
```

Toda la lógica de negocio depende de los contratos del **Kernel**, no de implementaciones concretas.
Cambiar de pgvector a Qdrant, o de ColQwen2 a otro modelo, solo requiere un nuevo adaptador.

---

## 4. Pipeline de ingesta

### 4.1 IngestPipeline — simple

**Cuándo usarlo**: subida rápida sin extracción de estructura. El documento no tendrá
expansión de contexto por sección en la búsqueda.

```
PDF path / bytes
      │
      ▼
PdfLoader.load() / load_bytes()
      │  Poppler convierte cada página en PIL Image (72 DPI por defecto)
      │  Resultado: list[Page(doc_id, filename, page_num, image)]
      │
      ▼
ColQwen2Embedder.embed_pages(pages)
      │  Procesado en batches (batch_size=4)
      │  processor.process_images(images) → tensors CUDA
      │  ColQwen2(**inputs) → embeddings [batch, num_patches, 128]
      │  Resultado: list[EmbeddedPage(vectors=[[float]*128]*N_patches)]
      │
      ▼
PgVectorStore.upsert(embedded_pages)
      │  Por cada página:
      │    id = UUID5(doc_id:page_num)  ← determinista, permite re-ingesta
      │    embeddings = [sign_quantize(v) for v in vectors]  → list[bit(128)]
      │    metadata = {}  ← sin estructura jerárquica
      │  SQL: INSERT ... ON CONFLICT DO UPDATE
```

**Sign quantization** (float → bit):
```python
Bit(np.array(embedding) > 0)
# float  0.3  → 1
# float -0.1  → 0
```
Reduce ~32x el almacenamiento y permite MaxSim vía distancia Hamming en C nativo de PostgreSQL.

---

### 4.2 StructuredIngestPipeline — con estructura jerárquica

**Cuándo usarlo**: cuando el documento tiene secciones/capítulos y se quiere Context Expansion
en la búsqueda. Requiere más tiempo de ingesta (una llamada al extractor por página).

#### Fase 1 — Mapa de secciones

El pipeline mantiene un **árbol de linaje activo** `{nivel: título}` que se actualiza
página por página. Cada página hereda el árbol completo y puede añadir nuevos nodos.

```
Inicio: active_lineage = {1: "Preámbulo"}

Página 1 (índice, sin headings detectados):
  inherited_path = "Preámbulo"
  detected_nodes = []
  mapa[1] = ["Preámbulo"]
  active_lineage = {1: "Preámbulo"}  ← sin cambios

Página 5 (cabecera "3. Requisitos"):
  inherited_path = "Preámbulo"
  detected_nodes = [{"level": 1, "title": "3. Requisitos"}]
  → actualiza nivel 1, poda >1
  active_lineage = {1: "3. Requisitos"}
  nueva_path = "3. Requisitos"
  mapa[5] = ["Preámbulo", "3. Requisitos"]

Página 7 (cabecera "3.2 Funciones y competencias"):
  inherited_path = "3. Requisitos"
  detected_nodes = [{"level": 2, "title": "3.2 Funciones y competencias"}]
  → actualiza nivel 2, poda >2
  active_lineage = {1: "3. Requisitos", 2: "3.2 Funciones y competencias"}
  nueva_path = "3. Requisitos > 3.2 Funciones y competencias"
  mapa[7] = ["3. Requisitos", "3. Requisitos > 3.2 Funciones y competencias"]

Página 8 (solo cuerpo de texto):
  inherited_path = "3. Requisitos > 3.2 Funciones y competencias"
  detected_nodes = []
  mapa[8] = ["3. Requisitos > 3.2 Funciones y competencias"]  ← heredado
```

**Prompt al extractor** (por página):
```
[DOCUMENT_STRUCTURE_SO_FAR]
Current active hierarchy: 3. Requisitos > 3.2 Funciones y competencias
[END CONTEXT]

Analyze the document layout to identify the structural hierarchy.
Extract ONLY structural headings as JSON:
{"sections": [{"level": <int>, "title": "<str>"}]}
```

El contexto previo se inyecta para que el modelo resuelva títulos ambiguos sin re-extraer
secciones anteriores.

**Implementaciones del extractor**:

| Clase | Modelo | VRAM | Coste |
|---|---|---|---|
| `AnthropicExtractor` | Claude Sonnet 4.6 | Ninguna (API) | Por página (~0.001$) |
| `QwenLocalExtractor` | Qwen2.5-VL-3B-Instruct | ~6 GB | Gratuito, más lento |

#### Fase 2 — Embeddings con metadata

```
Para cada batch de páginas (batch_size=4):
  images = PdfRenderer.render_batch(start, end)
  pages = [Page(metadata={"secciones": mapa[page_num]}) for each image]
  embedded = ColQwen2Embedder.embed_pages(pages)
  PgVectorStore.upsert(embedded)
  # metadata.secciones se almacena como JSONB en PostgreSQL
```

Los dos modelos (extractor VL + ColQwen2) se cargan/descargan explícitamente entre fases
para no saturar los ~24 GB de VRAM de la RTX 4090.

---

## 5. Pipeline de búsqueda

`SearchPipeline.execute(raw_query, k)` orquesta todos los pasos:

### 5.1 Embedding de la query

```python
# ColQwen2Embedder.embed_query(query)

inputs = processor.process_queries([query])
# Elimina claves de visión: pixel_values, image_grid_thw, etc.
# Mantiene mm_token_type_ids (=0 para texto puro) — necesario para
# que Qwen2VL distinga tokens de texto vs imagen en la atención.

self._model.rope_deltas = None  # reset crítico (ver §10)

embedding = model(**text_inputs)  # [1, num_tokens, 128]
# Devuelve: list[list[float]]  shape [T, 128]
```

La query se representa como **múltiples vectores** (uno por token), no un único vector.
Esto permite la comparación late-interaction (MaxSim) con los patches de cada página.

### 5.2 MaxSim en pgvector

```sql
-- Función max_sim definida en PostgreSQL:
WITH queries AS (
    SELECT row_number() OVER () AS query_number,
           unnest(query) AS query         -- un bit(128) por token de query
),
documents AS (
    SELECT unnest(document) AS document   -- un bit(128) por patch de página
),
similarities AS (
    -- distancia Hamming normalizada → similitud
    SELECT query_number,
           1 - ((document <~> query) / bit_length(query)) AS similarity
    FROM queries CROSS JOIN documents
),
max_similarities AS (
    -- para cada token de query, el patch más similar
    SELECT MAX(similarity) AS max_similarity
    FROM similarities
    GROUP BY query_number
)
SELECT SUM(max_similarity)  -- suma de máximos = MaxSim score
FROM max_similarities
```

**Intuición**: cada token de la query "vota" por el patch de página que más se le parece.
El score final es la suma de todos los votos. Una página que responde bien a varios tokens
de la query obtiene un score alto.

Con `section_filter`, se añade:
```sql
WHERE metadata -> 'secciones' ? 'ruta_exacta'
```
El operador `?` de JSONB comprueba si el string existe como elemento del array.

### 5.3 Context Expansion

Una vez obtenidos los top-K hits visuales, se expande cada resultado a su sección completa:

```python
for hit in initial_hits:
    section_path = hit.metadata["secciones"][-1]   # ruta más específica
    if section_path in seen_sections:
        continue                                     # evita duplicados
    seen_sections.add(section_path)

    # Trae TODAS las páginas de esa sección (sin búsqueda vectorial)
    pages = store.get_pages_by_section(section_path)
    # SQL: WHERE metadata->'secciones' ? section_path
```

**Por qué `secciones[-1]`**: es la ruta más específica (p.ej. `"3. Requisitos > 3.2 Funciones"`
en vez de solo `"3. Requisitos"`). Expansión al nivel más profundo evita traer
secciones enormes completas cuando solo se necesita un subapartado.

**Limitación**: si la página no tiene `secciones` (ingesta simple), no hay expansión.
Cada hit devuelve solo esa página.

### 5.4 Argus Reranker

Argus (Qwen3.5-VL-4B MoE) reordena los candidatos expandidos usando embeddings visuales
de mayor calidad:

```
candidatos expandidos (hasta fetch_k=10 páginas)
      │
      ▼
ArgusReranker.rerank(query, candidates, k)
      │
      ├── _get_images(): renderiza cada página con Poppler
      │
      ├── _embed_pages(): Argus.process_images() → tensors [N_patches, dim]
      │     (en batches de 2, conservador por VRAM)
      │
      ├── _embed_query(): Argus.process_queries() → tensor [T, dim]
      │     self._model.rope_deltas = None  ← reset crítico (ver §10)
      │
      └── _maxsim(query_vecs, page_vecs):
            [T, dim] × [dim, N] → [T, N] → max por fila → sum
            score escalar por página
      │
      ▼
ordenados por score desc → top-k
```

**Por qué dos etapas (ColQwen2 + Argus)**:
- ColQwen2 opera sobre embeddings binarios (bit128) → muy rápido, baja precisión
- Argus usa embeddings float completos y ve la imagen real → mayor calidad, más lento
- La combinación permite escalar a miles de páginas con ColQwen2 y refinar con Argus

---

## 6. Agente de chat

El agente ReAct (PydanticAI + Claude Sonnet 4.6) recibe el mensaje del usuario y decide
cuántas búsquedas hacer y cómo sintetizar la respuesta.

```
Usuario: "¿Cuántas funciones tiene el tribunal?"
      │
      ▼
Agent.run_stream_events(message, history)
      │
      ├── Claude decide llamar a search_documents(query="3.2 Funciones y competencias")
      │     │
      │     ▼
      │   SearchPipeline.execute(query, fetch_k=10)
      │     │  → ColQwen2 embed → MaxSim → Context Expansion → Argus rerank
      │     │
      │   PyMuPDF extrae texto de cada página resultado
      │     │  fitz.open(pdf) → page.get_text("text")
      │     │
      │   Devuelve a Claude:
      │     "[1] archivo.pdf (pág. 7, score=0.901)
      │      [texto completo de la página 7...]
      │      ---
      │      [2] archivo.pdf (pág. 8, score=0.854)
      │      [texto completo de la página 8...]"
      │
      ├── (opcional) Claude decide hacer una segunda búsqueda
      │
      └── Claude sintetiza respuesta en Markdown con citas

Streaming SSE al frontend:
  {"type": "tool_call",   "tool": "search_documents", "args": {...}, "call_id": "..."}
  {"type": "tool_result", "content": "...", "call_id": "...", "elapsed_s": 9.5}
  {"type": "text",        "content": "Según el documento..."}
  {"type": "done",        "history": "[...]", "total_s": 41.2}
```

**Nota**: el texto extraído por PyMuPDF se pasa al LLM en el resultado de la tool,
pero no se muestra en el UI (el frontend parsea solo los metadatos del header `[N] filename (pág. X, score=Y)`).

---

## 7. Almacenamiento

### Esquema PostgreSQL

```sql
CREATE TABLE documents (
    id         UUID PRIMARY KEY,           -- UUID5(doc_id:page_num) — determinista
    doc_id     TEXT NOT NULL,              -- nombre del PDF sin extensión
    filename   TEXT NOT NULL,              -- nombre del PDF con extensión
    page_num   INT  NOT NULL,              -- 1-indexed
    metadata   JSONB DEFAULT '{}',         -- {"secciones": ["ruta1", "ruta2", ...]}
    embeddings bit(128)[],                 -- multi-vector binario (N patches por página)
    viz_x      DOUBLE PRECISION,           -- coordenadas UMAP (visualización)
    viz_y      DOUBLE PRECISION,
    viz_z      DOUBLE PRECISION,
    cluster_id INT                         -- cluster Leiden (visualización)
);

CREATE INDEX idx_documents_secciones
    ON documents USING gin ((metadata -> 'secciones'));
-- Permite el operador ? eficientemente sobre arrays JSONB
```

### Por qué `bit(128)[]` en vez de `vector(128)`

ColQwen2 genera embeddings float de 128 dimensiones **por patch** (un documento tiene ~200-1000 patches).
Almacenar todos en float32 sería 4 bytes × 128 dims × 500 patches = 256 KB por página.

La **sign quantization** (float → bit según signo) convierte cada vector en 128 bits = 16 bytes,
reduciendo ~32x el almacenamiento y acelerando la búsqueda con Hamming distance en C nativo.
La pérdida de información es mínima para el caso de uso (similitud visual aproximada).

---

## 8. Gestión de VRAM

La RTX 4090 (24 GB) gestiona hasta 3 modelos:

| Modelo | VRAM | Carga |
|---|---|---|
| ColQwen2 (bfloat16) | ~4 GB | Siempre cargado (API activa) |
| Argus-4B (bfloat16) | ~9.4 GB | Siempre cargado si reranker=True |
| QwenLocalExtractor (bfloat16) | ~6 GB | Solo durante ingesta, load/unload explícito |
| AnthropicExtractor | 0 GB | API-based, sin VRAM local |

ColQwen2 y Argus coexisten (~13.4 GB) con margen para activaciones.
El extractor local Qwen se descarga antes de cargar ColQwen2 en la Fase 2.

**`gpu_lock` (threading.Lock)**: protege los forward passes concurrentes en la GPU.
La API es async pero los modelos son síncronos — `asyncio.to_thread` + Lock garantiza
que solo un modelo hace inferencia a la vez.

---

## 9. API REST

```
POST /documents/upload          Subir PDFs (ingesta en background)
POST /documents/path            Ingestar PDFs desde rutas del servidor
GET  /documents                 Listar documentos ingestados
GET  /documents/{id}/pages/{n}/image    Imagen JPEG de una página
GET  /documents/{id}/pages/{n}/heatmap Similitud por patch (ColPali MaxSim)
DELETE /documents/{id}          Eliminar documento

POST /search                    Búsqueda directa (sin agente)
POST /chat/stream               Chat streaming SSE con agente ReAct

GET  /jobs/{job_id}             Estado de un job de ingesta
GET  /health                    Estado del servidor
```

### Heatmap

El endpoint `/heatmap` calcula la similitud visual patch por patch para visualizar qué
zonas de la página son más relevantes para una query:

```python
# 1. Patch bits de la página (bit(128)[]) → convertir a ±1
patch_matrix = np.stack([±1 per bit for each patch])  # [N, 128]

# 2. Query vectors float (sin los primeros tokens de prefijo)
query_np = np.array(query_vecs[n//7:])                # [T, 128]

# 3. Similitud: dot product float × ±1 ≈ cosine similarity real
sim = query_np @ patch_matrix.T                        # [T, N]
patch_scores = sim.max(axis=0)                         # MaxSim [N]

# 4. Normalización percentil para evitar outliers
p_low, p_high = percentile(scores, 20), percentile(scores, 98)
scores_norm = clip((scores - p_low) / (p_high - p_low), 0, 1)
```

---

## 10. Bugs conocidos y fixes aplicados

### rope_deltas state corruption (Qwen2VL / Qwen3.5VL)

**Síntoma**:
```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (27x0 and 1536x1536)
# o
RuntimeError: Sizes of tensors must match except in dimension 3. Expected size 0 but got size 1
```

**Causa**: los modelos Qwen VL cachean `rope_deltas` en la instancia del modelo durante el
procesado de imágenes. Las llamadas posteriores de texto puro encuentran `rope_deltas != None`
y aplican offsets de posición de imagen a tokens de texto, produciendo `seq_len=0`.

**Fix** (aplicado en `ColQwen2Embedder.embed_query` y `ArgusReranker._embed_query`):
```python
self._model.rope_deltas = None  # antes de cada llamada text-only
```

**Tests de regresión**: `tests/gpu/test_colqwen2_rope.py`, `tests/gpu/test_argus_rope.py`
```bash
pytest -m gpu   # requiere CUDA + modelos descargados
```

### mm_token_type_ids

Qwen2VL y Qwen3.5VL usan `mm_token_type_ids` para distinguir tokens de texto (0) de tokens
de imagen (1) en la atención. Si se elimina esta clave en las queries de texto, la atención
calcula dimensiones 0 y lanza RuntimeError.

**Fix**: no incluir `mm_token_type_ids` en `_DROP_KEYS` — el procesador genera `mm_token_type_ids=0`
(todo texto) para queries, que es correcto.

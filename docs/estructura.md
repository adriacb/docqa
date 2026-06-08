# Arquitectura del Proyecto `docqa`

> Sistema RAG multimodal para banca. Última revisión: 2026-03.

---

## Filosofía

El proyecto sigue los principios de **Clean Architecture** (Robert C. Martin), adaptados
al vocabulario de un sistema RAG/ML. La idea central es que el núcleo del sistema —los
modelos de datos y los contratos entre capas— no debe depender de ninguna biblioteca
externa ni de ningún detalle de implementación.

Esto significa que si mañana se cambia Qdrant por Vespa, o ColQwen2 por un modelo
propietario del banco, **ninguna línea del `kernel/` ni del `pipeline/` necesita
modificarse**. Solo cambia el adaptador concreto.

Se han elegido los siguientes nombres de capa en lugar de los clásicos
(`domain` / `application` / `infrastructure`) porque comunican de forma inmediata
qué papel cumple cada carpeta en un sistema RAG:

| Capa clásica     | Nombre en este proyecto | Pregunta que responde                                                        |
|------------------|-------------------------|------------------------------------------------------------------------------|
| `domain`         | `kernel`                | ¿Cuáles son las estructuras de datos y los contratos de este sistema?        |
| `application`    | `pipeline`              | ¿En qué orden se ejecutan las operaciones de ingesta y búsqueda?             |
| `infrastructure` | `adapters`              | ¿Qué tecnologías concretas implementan esos contratos?                       |

---

## Regla de Dependencia

Las dependencias solo pueden apuntar **hacia adentro**. Nunca hacia afuera.

```
  ┌─────────────────────────────────────────┐
  │               adapters/                 │  depende de ↓
  │  ┌───────────────────────────────────┐  │
  │  │            pipeline/              │  │  depende de ↓
  │  │  ┌─────────────────────────────┐  │  │
  │  │  │          kernel/            │  │  │  sin dependencias internas
  │  │  └─────────────────────────────┘  │  │
  │  └───────────────────────────────────┘  │
  └─────────────────────────────────────────┘
```

Tabla de permisos de importación:

| Módulo que importa | Puede importar de `kernel/` | Puede importar de `pipeline/` | Puede importar de `adapters/` |
|---|:---:|:---:|:---:|
| `kernel/`    | —  | NO | NO |
| `pipeline/`  | SI | —  | NO |
| `adapters/`  | SI | NO | —  |
| `main.py`    | SI | SI | SI |
| `config.py`  | NO | NO | NO |

`main.py` es la única excepción: es el **Composition Root**. Su única responsabilidad
es instanciar adaptadores y pasarlos a los pipelines. No contiene lógica de negocio.

`config.py` es una hoja: lee variables de entorno y no importa nada del proyecto.

---

## Qué va en cada capa

### `kernel/` — El núcleo inmutable

Contiene exclusivamente:

- **`model.py`**: Los *dataclasses* que representan las entidades del dominio.
  - `Page`: Una página de documento, con su imagen PIL y metadatos.
  - `EmbeddedPage`: Una página ya embebida, con sus vectores multi-patch.
  - `SearchResult`: El resultado de una búsqueda semántica.

- **`contracts.py`**: Las clases abstractas (interfaces) que definen los contratos
  entre capas.
  - `DocumentLoader`: Carga un fichero y devuelve `list[Page]`.
  - `EmbeddingModel`: Convierte páginas en `list[EmbeddedPage]` y queries en vectores.
  - `VectorStore`: Almacena y recupera `EmbeddedPage` con búsqueda por similitud.
  - *(futuro)* `Reranker`: Reordena resultados de búsqueda.
  - *(futuro)* `QueryRouter`: Clasifica la complejidad de una query.

**Regla de oro**: este directorio no tiene ningún `import` de bibliotecas externas
(ni `torch`, ni `qdrant_client`, ni `pdf2image`). Solo `abc`, `dataclasses` y `typing`.

---

### `pipeline/` — La orquestación

Contiene la lógica de coordinación de los flujos principales. Cada fichero describe
un flujo de datos completo, usando únicamente los contratos del `kernel/`.

- **`ingest.py`** — `IngestPipeline`:
  Recibe un `DocumentLoader`, un `EmbeddingModel` y un `VectorStore`.
  Ejecuta: cargar páginas → generar embeddings → persistir en el store.

- **`search.py`** — `SearchPipeline`:
  Recibe un `EmbeddingModel` y un `VectorStore`.
  Ejecuta: embeber la query → buscar por MaxSim → devolver resultados.

- *(futuro)* **`router.py`** — `RoutedSearchPipeline`:
  Añadirá un `QueryRouter` para decidir la estrategia y un `Reranker` opcional.

**Regla de oro**: este directorio nunca importa de `adapters/`. Trabaja solo con
abstracciones. Si un pipeline necesita algo nuevo, se añade un contrato en `kernel/`.

---

### `adapters/` — Los detalles tecnológicos

Cada subdirectorio agrupa adaptadores por tipo de tecnología:

- **`loaders/`**: Implementaciones de `DocumentLoader`.
  - `pdf.py` → `PdfLoader`: Usa `pdf2image` + Poppler para convertir PDFs en imágenes.

- **`embedders/`**: Implementaciones de `EmbeddingModel`.
  - `colqwen2.py` → `ColQwen2Embedder`: Usa `colpali_engine` con bfloat16 en CUDA.
    Implementa tanto `embed_pages` (imágenes) como `embed_query` (texto). Esta es la
    razón por la que el embedder no pertenece ni a ingesta ni a búsqueda: implementa
    un contrato transversal (`EmbeddingModel`) que ambos pipelines consumen.

- **`stores/`**: Implementaciones de `VectorStore`.
  - `qdrant.py` → `QdrantVectorStore`: Usa `qdrant_client` con Late Interaction
    (MaxSim multi-vector) ejecutado en Rust nativo.

---

## Diagrama de flujo de datos

```
                    main.py (Composition Root)
                         │
           ┌─────────────┼──────────────┐
           │             │              │
      PdfLoader   ColQwen2Embedder  QdrantVectorStore
           │             │              │
           └─────────────┼──────────────┘
                         │
              ┌──────────┴──────────┐
              │                     │
       IngestPipeline         SearchPipeline
              │                     │
              └──────────┬──────────┘
                         │
                    kernel/contracts.py
                    kernel/model.py
```

---

## Cómo añadir un nuevo adaptador

### Ejemplo: añadir un segundo store (Vespa)

1. Crea `src/docqa/adapters/stores/vespa.py`.
2. Implementa el contrato: la clase debe heredar de `VectorStore`
   (importado de `docqa.kernel.contracts`) e implementar los cuatro métodos abstractos:
   `ensure_collection`, `upsert`, `search`, `delete_by_doc_id`.
3. Cablea en `main.py`: sustituye `QdrantVectorStore()` por `VespaVectorStore()`.
   Los pipelines no cambian ni una línea.

### Ejemplo: añadir un re-ranker (BGE-Reranker)

1. Añade el contrato en `kernel/contracts.py`:
   ```python
   class Reranker(ABC):
       @abstractmethod
       def rerank(self, query: str, results: list[SearchResult], k: int) -> list[SearchResult]: ...
   ```
2. Crea el adaptador `src/docqa/adapters/rerankers/bge_reranker.py`
   implementando `Reranker`.
3. Actualiza `pipeline/search.py`: añade `reranker: Reranker | None = None`
   al `__init__` y aplícalo opcionalmente al final del `execute`.
4. Cablea en `main.py`.

### Ejemplo: añadir un query router (SLM)

1. Añade en `kernel/contracts.py`:
   ```python
   class QueryRouter(ABC):
       @abstractmethod
       def route(self, query: str) -> RoutingDecision: ...
   ```
   donde `RoutingDecision` es un nuevo dataclass en `kernel/model.py`.
2. Crea `src/docqa/adapters/routers/complexity_router.py`.
3. Crea `src/docqa/pipeline/router.py` con `RoutedSearchPipeline` que coordina
   router → pipeline adecuado → reranker.

---

## Verificación de la regla de dependencia

```bash
# No debe haber ninguna salida:
grep -r "from docqa.adapters" src/docqa/kernel/ src/docqa/pipeline/
grep -r "from docqa.pipeline" src/docqa/kernel/
```

---

## Árbol de ficheros de referencia

```
src/docqa/
├── __init__.py
├── main.py
├── config.py
├── kernel/
│   ├── __init__.py
│   ├── model.py
│   └── contracts.py
├── pipeline/
│   ├── __init__.py
│   ├── ingest.py
│   └── search.py
└── adapters/
    ├── __init__.py
    ├── loaders/
    │   ├── __init__.py
    │   └── pdf.py
    ├── embedders/
    │   ├── __init__.py
    │   └── colqwen2.py
    └── stores/
        ├── __init__.py
        └── qdrant.py

docs/
└── estructura.md
```

---

## Decisiones de nomenclatura

**`kernel/` y no `core/` o `domain/`**
`core/` es genérico. `domain/` tiene connotaciones de DDD (agregados, value objects,
eventos de dominio) que aquí no existen. `kernel/` transmite: centro inmutable del
sistema, la parte que no puede depender de nada más.

**`pipeline/` y no `services/` o `usecases/`**
`services/` es ambiguo (el embedder también podría ser un "servicio"). `usecases/`
es jerga de Clean Architecture. `pipeline/` describe con precisión lo que ocurre:
hay un flujo ordenado de transformaciones. En ML, el concepto de pipeline es universal.

**`adapters/` y no `infrastructure/`**
`infrastructure/` hace pensar en servidores y redes. `adapters/` es el término correcto
de la Hexagonal Architecture y es inmediatamente claro: estos ficheros adaptan un
contrato abstracto a una tecnología concreta.

**`model.py` y no `entities.py`**
`entities.py` es jerga DDD. `model.py` es la convención Python/Pydantic para tipos
de datos y resulta natural para cualquier desarrollador Python.

**`contracts.py` y no `ports.py` o `interfaces.py`**
`ports.py` es jerga hexagonal. `interfaces.py` es jerga Java. `contracts.py` describe
el propósito: acuerdos formales entre capas.

**El embedder compartido no es un problema**
`ColQwen2Embedder` implementa el contrato `EmbeddingModel` de `kernel/contracts.py`.
Tanto `IngestPipeline` como `SearchPipeline` reciben ese contrato por inyección de
dependencias. En `main.py` se crea una única instancia y se pasa a ambos. La propiedad
de compartición es un detalle de instanciación (Composition Root), no un problema de
diseño de capas.

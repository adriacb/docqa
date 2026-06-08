"""
Chat endpoint con agente ReAct (PydanticAI + Anthropic).

El agente decide cuándo buscar, con qué query, y sintetiza la respuesta
citando documentos y páginas concretas.

Streaming via SSE:
  {"type": "text",       "content": "..."}
  {"type": "tool_call",  "query": "...", "k": 3}
  {"type": "tool_result","results": [...]}
  {"type": "done",       "history": "<json>"}
  {"type": "error",      "detail": "..."}
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pydantic_ai import Agent, AgentRunResultEvent, FunctionToolCallEvent, FunctionToolResultEvent, PartDeltaEvent, PartStartEvent, TextPartDelta
from pydantic_ai.messages import TextPart
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from docqa.config import settings

router = APIRouter(prefix="/chat", tags=["chat"])

# ------------------------------------------------------------------ #
# Agent definition                                                     #
# ------------------------------------------------------------------ #

_SYSTEM = """\
Eres un asistente experto en análisis de documentos.
Tienes acceso a una herramienta de búsqueda semántica sobre los documentos ingestados.

REGLAS:
1. Antes de responder preguntas factuales, busca siempre en los documentos.
2. Si la primera búsqueda no encuentra información relevante, intenta con una query alternativa.
3. Cita explícitamente el documento y el número de página cuando uses información de un resultado.
4. Si no encuentras información relevante, dilo claramente.
5. Responde en el mismo idioma que el usuario.
"""


@dataclass
class _Deps:
    pipeline: Any  # SearchPipeline — importado tarde para evitar ciclos


_agent: Agent[_Deps, str] | None = None


def get_agent() -> "Agent[_Deps, str]":
    global _agent
    if _agent is not None:
        return _agent

    _agent = Agent(
        model=AnthropicModel(
            "claude-sonnet-4-6",
            provider=AnthropicProvider(api_key=settings.anthropic_api_key),
        ),
        deps_type=_Deps,
        output_type=str,
        system_prompt=_SYSTEM,
        retries=2,
    )

    @_agent.tool_plain(retries=1)
    async def search_documents(query: str, k: int = 4) -> str:
        """Busca en los documentos ingestados usando búsqueda semántica.

        Args:
            query: Consulta en lenguaje natural.
            k: Número máximo de resultados (1-10).
        """
        # Se inyecta via contexto en el endpoint
        raise NotImplementedError("needs ctx injection")

    return _agent


# ------------------------------------------------------------------ #
# Request / Response schemas                                           #
# ------------------------------------------------------------------ #

class ChatRequest(BaseModel):
    message: str
    history_json: str | None = None  # serialized ModelMessages
    use_reranker: bool = False
    use_context_exp: bool = True
    k: int = 4


# ------------------------------------------------------------------ #
# SSE helpers                                                          #
# ------------------------------------------------------------------ #

def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ------------------------------------------------------------------ #
# Streaming endpoint                                                   #
# ------------------------------------------------------------------ #

@router.post("/stream", summary="Chat con agente ReAct (streaming SSE)")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelMessagesTypeAdapter
    from docqa.pipeline.search import SearchPipeline

    pipeline: SearchPipeline = _build_pipeline(request, body)

    history = (
        ModelMessagesTypeAdapter.validate_json(body.history_json)
        if body.history_json
        else []
    )

    async def generate():
        # Build agent dynamically so the tool has access to pipeline + settings
        agent = Agent(
            model=AnthropicModel(
                "claude-sonnet-4-6",
                provider=AnthropicProvider(api_key=settings.anthropic_api_key),
            ),
            deps_type=_Deps,
            output_type=str,
            system_prompt=_SYSTEM,
            retries=2,
        )

        k = body.k
        use_reranker = body.use_reranker
        docs_path = request.app.state.docs_path  # pathlib.Path al directorio de PDFs

        @agent.tool_plain(retries=1)
        async def search_documents(query: str, k: int = k) -> str:  # type: ignore[misc]
            """Busca en los documentos ingestados usando búsqueda semántica.
            Devuelve el texto completo de cada página relevante para que puedas
            responder con el contenido real del documento.

            Args:
                query: Consulta en lenguaje natural.
                k: Número máximo de resultados (1-10).
            """
            import fitz  # pymupdf — extracción de texto nativa

            fetch_k = max(k, 10) if use_reranker else k
            results = await pipeline.execute(query, fetch_k)
            display = results[:k]

            if not display:
                return "No se encontraron resultados relevantes para esa búsqueda."

            blocks = []
            for i, r in enumerate(display, 1):
                secciones = r.metadata.get("secciones", [])
                sec = secciones[-1] if secciones else ""
                # Formato compatible con el parser del frontend:
                # "[N] filename (pág. X, score=Y.YYY)"
                header = (
                    f"[{i}] {r.filename} (pág. {r.page_num}, score={r.score:.3f})"
                )
                if sec:
                    header += f"\n    Sección: {sec}"

                # Extraer texto nativo con PyMuPDF (rápido, sin OCR)
                page_text = ""
                try:
                    pdf_path = docs_path / r.filename
                    with fitz.open(str(pdf_path)) as doc:
                        page_text = doc[r.page_num - 1].get_text("text").strip()
                except Exception as exc:
                    logger.warning(
                        "No se pudo extraer texto de %s pág %s: %s",
                        r.filename, r.page_num, exc,
                    )

                blocks.append(
                    header + "\n" + (page_text if page_text else "[Sin texto extraíble en esta página]")
                )

            return "\n\n---\n\n".join(blocks)

        try:
            run_result = None
            t_start = time.perf_counter()
            tool_call_times: dict[str, float] = {}  # tool_call_id → start time

            async with agent.run_stream_events(
                body.message,
                message_history=history,
                deps=_Deps(pipeline=pipeline),
            ) as stream:
                async for event in stream:
                    if isinstance(event, AgentRunResultEvent):
                        run_result = event.result

                    elif isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                        if event.part.content:
                            yield _sse({"type": "text", "content": event.part.content})

                    elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                        if event.delta.content_delta:
                            yield _sse({"type": "text", "content": event.delta.content_delta})

                    elif isinstance(event, FunctionToolCallEvent):
                        call_id = event.part.tool_call_id
                        tool_call_times[call_id] = time.perf_counter()
                        args = event.part.args
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {"query": args}
                        yield _sse({
                            "type": "tool_call",
                            "tool": event.part.tool_name,
                            "args": args,
                            "call_id": call_id,
                        })

                    elif isinstance(event, FunctionToolResultEvent):
                        call_id = event.tool_call_id  # vía event.part.tool_call_id
                        elapsed = time.perf_counter() - tool_call_times.get(call_id, t_start)
                        content = event.result.content
                        if not isinstance(content, str):
                            content = str(content)
                        yield _sse({
                            "type": "tool_result",
                            "content": content,
                            "call_id": call_id,
                            "elapsed_s": round(elapsed, 2),
                        })

            total_s = round(time.perf_counter() - t_start, 2)
            if run_result is not None:
                new_messages = run_result.all_messages()
                yield _sse({
                    "type": "done",
                    "history": ModelMessagesTypeAdapter.dump_json(new_messages).decode(),
                    "total_s": total_s,
                })
            else:
                yield _sse({"type": "done", "history": "[]", "total_s": total_s})

        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("Error en chat/stream:\n%s", tb)
            yield _sse({"type": "error", "detail": str(exc), "traceback": tb})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _build_pipeline(request: Request, body: ChatRequest):
    from docqa.pipeline.search import SearchPipeline

    reranker = request.app.state.reranker if body.use_reranker else None
    llm_router = None  # el agente ya hace el routing semántico

    return SearchPipeline(
        model=request.app.state.embedder,
        store=request.app.state.store,
        reranker=reranker,
        context_expansion=body.use_context_exp,
        gpu_lock=request.app.state.gpu_lock,
    )

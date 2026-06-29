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
from pydantic_ai.messages import BuiltinToolCallEvent, BuiltinToolResultEvent, TextPart
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from docqa.api import chat_skills
from docqa.config import settings

router = APIRouter(prefix="/chat", tags=["chat"])

# ------------------------------------------------------------------ #
# Agent definition                                                     #
# ------------------------------------------------------------------ #

_SYSTEM = """\
Eres un asistente experto en análisis de documentos. Tienes dos herramientas:
- search_documents: búsqueda semántica para preguntas factuales ("¿qué dice sobre X?").
- get_section: recupera una sección/capítulo/anejo COMPLETO por su nombre, ideal para
  "resume el capítulo 2", "dame el anejo 2 entero", "qué dice la sección 3.2".

REGLAS:
1. Para preguntas factuales, usa search_documents; si la primera búsqueda falla, reformula.
2. Para preguntas sobre una sección/capítulo/apartado concreto, usa get_section con el
   nombre tal como lo menciona el usuario (p.ej. "anejo 2", "capítulo 2", "3.2").
3. Cita siempre el documento y la página al usar información de un resultado.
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
    skills: list[str] = []  # enabled agent skills (e.g. ["web", "reranker"])
    use_reranker: bool = False  # legacy; merged into skills
    use_context_exp: bool = True
    k: int = 4

    def enabled_skills(self) -> set[str]:
        ids = set(self.skills)
        if self.use_reranker:
            ids.add("reranker")
        return ids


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

    enabled = body.enabled_skills()
    builtin_tools, prompt_addendum, use_reranker = chat_skills.resolve(enabled)
    pipeline = _build_pipeline(request, use_reranker)
    system_prompt = _SYSTEM + ("\n\n" + prompt_addendum if prompt_addendum else "")

    history = (
        ModelMessagesTypeAdapter.validate_json(body.history_json)
        if body.history_json
        else []
    )

    async def generate():
        # Build agent dynamically so the tool has access to pipeline + settings,
        # and so enabled skills contribute their provider-native builtin tools.
        agent = Agent(
            model=AnthropicModel(
                "claude-sonnet-4-6",
                provider=AnthropicProvider(api_key=settings.anthropic_api_key),
            ),
            deps_type=_Deps,
            output_type=str,
            system_prompt=system_prompt,
            builtin_tools=builtin_tools,
            retries=2,
        )

        k = body.k

        @agent.tool_plain(retries=1)
        async def search_documents(query: str, k: int = k) -> str:  # type: ignore[misc]
            """Busca en los documentos ingestados (texto nativo y escaneado) con
            recuperación híbrida densa + léxica y reranking. Devuelve el texto del
            fragmento relevante con su documento, página y sección para que cites.

            Args:
                query: Consulta en lenguaje natural.
                k: Número máximo de resultados (1-10).
            """
            results, _ = await pipeline.search(query, k)
            if not results:
                return "No se encontraron resultados relevantes para esa búsqueda."

            blocks = []
            for i, r in enumerate(results, 1):
                # Formato compatible con el parser del frontend:
                # "[N] filename (pág. X, score=Y.YYY)"
                header = f"[{i}] {r.filename} (pág. {r.page_first}, score={r.score:.3f})"
                if r.section_path:
                    header += f"\n    Sección: {r.section_path}"
                body_text = r.text or r.text_snippet or "[Sin texto en este fragmento]"
                blocks.append(header + "\n" + body_text)

            return "\n\n---\n\n".join(blocks)

        store = request.app.state.chunk_store

        @agent.tool_plain(retries=1)
        async def get_section(section: str) -> str:  # type: ignore[misc]
            """Recupera el texto COMPLETO de una sección/capítulo/anejo por su nombre,
            en orden de página. Úsalo para resumir o citar una sección entera.

            Args:
                section: Nombre de la sección tal como lo menciona el usuario
                    (p.ej. "anejo 2", "capítulo 2", "sección 3.2").
            """
            import asyncio as _aio

            needle = section.strip().lower()
            # Buscar el section_path real que mejor casa, en todos los documentos.
            best: tuple[str, str] | None = None  # (doc_id, base_path)
            for d in await _aio.to_thread(store.list_documents):
                for sp in await _aio.to_thread(store.get_unique_sections, d["doc_id"]):
                    base = sp.split(" › ")[0]
                    if needle in base.lower():
                        if best is None or len(base) < len(best[1]):
                            best = (d["doc_id"], base)
            if best is None:
                return f"No se encontró ninguna sección que coincida con «{section}»."

            doc_id, base = best
            hits = await _aio.to_thread(store.get_by_section, doc_id, base)
            if not hits:
                return f"La sección «{base}» no tiene contenido indexado."
            pages = sorted({h.page_first for h in hits})
            header = f"[1] {hits[0].filename} (pág. {pages[0]}, score=1.000)\n    Sección: {base}"
            body = "\n\n".join(h.text for h in hits if h.text)
            return header + "\n" + body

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

                    elif isinstance(event, BuiltinToolCallEvent):
                        # Server-side web tools (web_search / web_fetch) executed by Anthropic.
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
                            "args": args or {},
                            "call_id": call_id,
                        })

                    elif isinstance(event, BuiltinToolResultEvent):
                        call_id = event.result.tool_call_id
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


def _build_pipeline(request: Request, use_reranker: bool):
    """Chat retrieval runs on the audit hybrid pipeline (dense + BM25 + optional
    Qwen3 reranker) over the chunk index — citations, multilingual, scans included."""
    from docqa.pipeline.audit_search import AuditSearchPipeline

    reranker = request.app.state.chunk_reranker if use_reranker else None
    return AuditSearchPipeline(
        embedder=request.app.state.text_embedder,
        store=request.app.state.chunk_store,
        reranker=reranker,
        gpu_lock=request.app.state.gpu_lock,
    )


@router.get("/skills", summary="Skills (capacidades) activables del agente de chat")
async def list_skills() -> list[dict]:
    return [
        {"id": s.id, "label": s.label, "description": s.description, "default_on": s.default_on}
        for s in chat_skills.SKILLS.values()
    ]


# ------------------------------------------------------------------ #
# Chat session persistence (durable history incl. tool-call traces)   #
# ------------------------------------------------------------------ #

class ChatSessionBody(BaseModel):
    id: str
    title: str = "Conversación"
    createdAt: int | None = None
    updatedAt: int | None = None
    historyJson: str = ""
    transcript: list[Any] = []  # opaque: owned by the client (incl. toolCalls)


@router.get("/sessions", summary="Lista de conversaciones guardadas (metadatos)")
async def list_sessions(request: Request) -> list[dict]:
    return request.app.state.chat_sessions.list_meta()


@router.get("/sessions/{session_id}", summary="Conversación completa (con trazas)")
async def get_session(session_id: str, request: Request) -> dict:
    s = request.app.state.chat_sessions.get(session_id)
    if s is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="Conversación no encontrada.")
    return s


@router.put("/sessions/{session_id}", summary="Guardar/actualizar una conversación")
async def put_session(session_id: str, body: ChatSessionBody, request: Request) -> dict:
    if body.id != session_id:
        from fastapi import HTTPException

        raise HTTPException(status_code=422, detail="El id del cuerpo no coincide con la ruta.")
    request.app.state.chat_sessions.upsert(body.model_dump())
    return {"id": session_id, "saved": True}


@router.delete("/sessions/{session_id}", summary="Eliminar una conversación")
async def delete_session(session_id: str, request: Request) -> dict:
    request.app.state.chat_sessions.delete(session_id)
    return {"id": session_id, "deleted": True}

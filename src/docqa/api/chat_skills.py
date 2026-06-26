"""
Agent skills registry — toggleable capabilities for the chat agent.

A "skill" is a capability the user can switch on/off per conversation from the
chat UI (like the Reranker toggle). Some skills contribute provider-native
builtin tools (web search/fetch, executed server-side by Anthropic); others
flip a retrieval-pipeline flag. The registry keeps this open for extension:
add a new AgentSkill here and it surfaces in the UI via GET /chat/skills.

Document retrieval (search_documents / get_section) is always on and is not a
toggleable skill — it's the agent's core competency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pydantic_ai.builtin_tools import AbstractBuiltinTool, WebFetchTool, WebSearchTool


@dataclass(frozen=True)
class AgentSkill:
    id: str
    label: str
    description: str
    default_on: bool = False
    # Factory so each agent build gets fresh tool instances.
    builtin_tools: Callable[[], list[AbstractBuiltinTool]] = field(default=lambda: [])
    # True when the skill changes retrieval config rather than adding tools.
    affects_retrieval: bool = False
    # Extra system-prompt guidance injected only when the skill is enabled.
    prompt_addendum: str = ""


WEB = AgentSkill(
    id="web",
    label="Web",
    description="Búsqueda y lectura de páginas web (Anthropic, con citas).",
    default_on=False,
    builtin_tools=lambda: [WebSearchTool(), WebFetchTool()],
    prompt_addendum=(
        "También tienes acceso a la web: web_search (buscar) y web_fetch (leer una "
        "URL concreta). Úsalo SOLO cuando la respuesta dependa de información actual "
        "o externa que no esté en los documentos ingestados (noticias, datos "
        "recientes, una URL que el usuario te pase). Prioriza siempre los documentos "
        "para lo que esté en ellos. Cita la fuente web (título y URL) de cada dato "
        "que tomes de internet."
    ),
)

RERANKER = AgentSkill(
    id="reranker",
    label="Reranker",
    description="Reordena los candidatos recuperados con un cross-encoder Qwen3.",
    default_on=False,
    affects_retrieval=True,
)

# Display order = registry order.
SKILLS: dict[str, AgentSkill] = {s.id: s for s in (WEB, RERANKER)}


def resolve(enabled_ids: set[str]) -> tuple[list[AbstractBuiltinTool], str, bool]:
    """Return (builtin_tools, prompt_addendum, reranker_enabled) for the enabled set."""
    tools: list[AbstractBuiltinTool] = []
    addenda: list[str] = []
    reranker = False
    for sid in enabled_ids:
        skill = SKILLS.get(sid)
        if skill is None:
            continue
        tools.extend(skill.builtin_tools())
        if skill.prompt_addendum:
            addenda.append(skill.prompt_addendum)
        if skill.affects_retrieval and sid == "reranker":
            reranker = True
    return tools, "\n".join(addenda), reranker

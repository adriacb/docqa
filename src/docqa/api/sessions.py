"""
Chat session persistence — durable chat history including tool-call traces.

The client owns the session shape (transcript with tool calls, results, timings);
the store persists it opaquely and indexes by id. Two adapters behind one port:

    JsonChatSessionStore   — dev: a single JSON file on disk (atomic writes)
    RedisChatSessionStore  — prod: a Redis hash (lazy `redis` import)

Selected by settings.chat_session_store ("json" | "redis").
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Protocol

from loguru import logger


# ------------------------------------------------------------------ #
# Port                                                               #
# ------------------------------------------------------------------ #

class ChatSessionStore(Protocol):
    def list_meta(self) -> list[dict[str, Any]]: ...
    def get(self, session_id: str) -> dict[str, Any] | None: ...
    def upsert(self, session: dict[str, Any]) -> None: ...
    def delete(self, session_id: str) -> None: ...


def _meta(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": s.get("id"),
        "title": s.get("title", "Conversación"),
        "createdAt": s.get("createdAt"),
        "updatedAt": s.get("updatedAt"),
    }


def _sorted_meta(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (_meta(s) for s in sessions),
        key=lambda m: m.get("updatedAt") or 0,
        reverse=True,
    )


# ------------------------------------------------------------------ #
# JSON adapter (dev)                                                 #
# ------------------------------------------------------------------ #

class JsonChatSessionStore:
    """Single JSON file: {id: session}. Thread-safe, atomic writes."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self._path.exists():
            self._write({})
        logger.info("JsonChatSessionStore en {}", self._path)

    def _read(self) -> dict[str, dict[str, Any]]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8")) or {}
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._path)  # atomic on the same filesystem

    def list_meta(self) -> list[dict[str, Any]]:
        with self._lock:
            return _sorted_meta(list(self._read().values()))

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._read().get(session_id)

    def upsert(self, session: dict[str, Any]) -> None:
        sid = session.get("id")
        if not sid:
            raise ValueError("session sin 'id'")
        with self._lock:
            data = self._read()
            data[sid] = session
            self._write(data)

    def delete(self, session_id: str) -> None:
        with self._lock:
            data = self._read()
            if data.pop(session_id, None) is not None:
                self._write(data)


# ------------------------------------------------------------------ #
# Redis adapter (prod)                                               #
# ------------------------------------------------------------------ #

class RedisChatSessionStore:
    """Redis hash `{prefix}sessions` mapping id → session JSON."""

    def __init__(self, url: str, prefix: str = "docqa:chat:") -> None:
        import redis  # lazy: only required when this backend is selected

        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._key = f"{prefix}sessions"
        self._client.ping()
        logger.info("RedisChatSessionStore en {} (key={})", url, self._key)

    def list_meta(self) -> list[dict[str, Any]]:
        raw = self._client.hgetall(self._key)
        return _sorted_meta([json.loads(v) for v in raw.values()])

    def get(self, session_id: str) -> dict[str, Any] | None:
        raw = self._client.hget(self._key, session_id)
        return json.loads(raw) if raw else None

    def upsert(self, session: dict[str, Any]) -> None:
        sid = session.get("id")
        if not sid:
            raise ValueError("session sin 'id'")
        self._client.hset(self._key, sid, json.dumps(session, ensure_ascii=False))

    def delete(self, session_id: str) -> None:
        self._client.hdel(self._key, session_id)


# ------------------------------------------------------------------ #
# Factory                                                            #
# ------------------------------------------------------------------ #

def build_session_store(settings) -> ChatSessionStore:
    backend = (settings.chat_session_store or "json").lower()
    if backend == "redis":
        try:
            return RedisChatSessionStore(settings.redis_url, settings.redis_session_prefix)
        except Exception as exc:  # noqa: BLE001 — fail soft to keep the app up
            logger.warning("Redis no disponible ({}); usando JSON.", exc)
    return JsonChatSessionStore(settings.chat_sessions_path)

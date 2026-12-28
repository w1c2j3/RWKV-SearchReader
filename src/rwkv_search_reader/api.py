from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import queue
import re
import socket
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

import anyio
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware

from . import __version__
from .agent_demo import agent_events
from .config import PROJECT_ROOT, get_settings
from .conversations import ConversationStore, new_conversation_id
from .documents import (
    MarkdownPassage,
    full_document_read_requested,
    limit_full_document_passages,
    rank_markdown_passages,
)
from .jobs import router as jobs_router
from .models import SearchHit, SearchReaderError
from .pipeline import SearchReaderPipeline
from .retrieval import fetch_page, normalize_url
from .studio import NotebookStudio
from .tracing import recent_traces, session_records

_DOCUMENT_CONTEXT_REFERENCE_RE = re.compile(
    r"^\s*(?:它|它们|这个|那个|这些|那些|这份|这篇|该(?:文档|版本|项目))|"
    r"上述|前者|后者"
)


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    session_id: str = Field(default="", max_length=128)
    conversation_id: str = Field(default="", max_length=128)
    client_id: str = Field(default="", max_length=128)
    scope_mode: str = Field(default="auto", max_length=32)
    source_ids: list[str] | None = Field(default=None, max_length=120)


class AgentDemoRequest(BaseModel):
    task: str = Field(min_length=1, max_length=8000)


class ChatMessage(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(max_length=16000)


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(default=None, max_length=256)
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    stream: bool = False


class SessionHistoryRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=128)
    limit: int = Field(default=60, ge=1, le=200)


class ConversationAccessRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)


class ConversationListRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    limit: int = Field(default=60, ge=1, le=200)


class DocumentUploadRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    filename: str = Field(min_length=1, max_length=180)
    content: str = Field(default="", max_length=30_000_000)
    content_base64: str = Field(default="", max_length=70_000_000)


class NotebookCreateRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    title: str = Field(default="新建研究本", max_length=120)
    conversation_id: str = Field(default="", max_length=128)


class ConversationRenameRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    title: str = Field(min_length=1, max_length=120)


class DocumentUrlIngestRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    url: str = Field(min_length=8, max_length=1000)
    title: str = Field(default="", max_length=240)
    content: str = Field(default="", max_length=2_000_000)


class DocumentAccessRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    document_id: str = Field(min_length=8, max_length=128)


class DocumentToggleRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    document_id: str = Field(min_length=8, max_length=128)
    enabled: bool = True


class NoteCreateRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    title: str = Field(default="", max_length=160)
    content: str = Field(min_length=1, max_length=500_000)
    kind: str = Field(default="note", max_length=32)
    structured: dict[str, Any] = Field(default_factory=dict)


class NoteUpdateRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    note_id: str = Field(min_length=8, max_length=128)
    title: str | None = Field(default=None, max_length=160)
    content: str | None = Field(default=None, max_length=500_000)


class NoteAccessRequest(BaseModel):
    client_id: str = Field(min_length=8, max_length=128)
    conversation_id: str = Field(min_length=8, max_length=128)
    note_id: str = Field(min_length=8, max_length=128)


class StudioRunRequest(BaseModel):
    client_id: str = Field(default="", max_length=128)
    conversation_id: str = Field(default="", max_length=128)
    kind: str = Field(min_length=3, max_length=32)
    focus: str = Field(default="", max_length=4000)
    draft_text: str = Field(default="", max_length=100_000)
    dimensions: list[str] = Field(default_factory=list, max_length=8)
    subjects: list[str] = Field(default_factory=list, max_length=10)
    scope_mode: str = Field(default="sources_only", max_length=32)
    source_ids: list[str] | None = Field(default=None, max_length=120)
    save_note: bool = True


@asynccontextmanager
async def _app_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        anyio.to_thread.current_default_thread_limiter().total_tokens = 512
    except Exception:  # noqa: BLE001
        pass
    yield


app = FastAPI(
    title="RWKV SearchReader",
    version=__version__,
    description="Deterministic small-talk bypass plus retrieve-then-read answers.",
    lifespan=_app_lifespan,
)
app.add_middleware(
    GZipMiddleware,
    minimum_size=1000,
    exclude_content_types=(*DEFAULT_EXCLUDED_CONTENT_TYPES, "application/x-ndjson"),
)

app.include_router(jobs_router)

_STORE_GUARD = threading.Lock()
_STORES: dict[str, ConversationStore] = {}
_REQUEST_CONDITION = threading.Condition()
_ACTIVE_REQUESTS = 0
_RATE_GUARD = threading.Lock()
_RATE_WINDOWS: dict[str, deque[float]] = defaultdict(deque)
_RESERVED_CLIENT_IDS = frozenset({"client_api_anonymous"})
_PROXY_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "forwarded", "x-real-ip")
_INTERNAL_ENDPOINT_RE = re.compile(
    r"https?://(?:127\.0\.0\.1|localhost|\[::1\]|0\.0\.0\.0|"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3})(?::\d+)?(?:/[^\s'\"<>]*)?",
    flags=re.IGNORECASE,
)


def _sanitize_error_message(message: object) -> str:
    return _INTERNAL_ENDPOINT_RE.sub("<internal-endpoint>", str(message or ""))


def _reject_reserved_client_id(client_id: str) -> str:
    clean = str(client_id or "").strip()
    if clean.casefold() in _RESERVED_CLIENT_IDS:
        raise HTTPException(status_code=403, detail="invalid client_id")
    return clean


def _require_local_request(request: Request, detail: str) -> None:
    if any(str(request.headers.get(h) or "").strip() for h in _PROXY_HEADERS):
        raise HTTPException(status_code=403, detail=detail)
    host = request.client.host if request.client else ""
    try:
        is_local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_local = False
    if not is_local:
        raise HTTPException(status_code=403, detail=detail)


def _new_pipeline() -> SearchReaderPipeline:
    return SearchReaderPipeline(get_settings())


def _conversation_store() -> ConversationStore:
    settings = get_settings()
    path = (settings.trace_directory / "conversations.sqlite3").resolve()
    key = str(path)
    with _STORE_GUARD:
        store = _STORES.get(key)
        if store is None:
            store = ConversationStore(path)
            _STORES[key] = store
        return store


def _select_document_passages(
    store: ConversationStore,
    conversation_id: str,
    client_id: str,
    question: str,
    history: list[dict[str, Any]],
    source_ids: list[str] | None = None,
    scope_mode: str = "auto",
) -> list[MarkdownPassage]:
    settings = get_settings()
    if source_ids is not None:
        passages = store.document_passages(
            conversation_id, client_id, document_ids=source_ids
        )
    else:
        passages = store.document_passages(conversation_id, client_id)
    if not passages:
        return []
    # When explicitly reading selected Notebook sources within the parallel chunk budget,
    # feed all selected chunks directly to RWKV without lexical pre-dropping.
    if (
        scope_mode in {"sources_only", "sources_and_web"}
        and len(passages) <= settings.document_full_read_max_chunks
    ):
        return passages
    if full_document_read_requested(question):
        return limit_full_document_passages(
            passages, settings.document_full_read_max_chunks
        )
    context_questions = (
        [turn["question"] for turn in history[-1:]]
        if _DOCUMENT_CONTEXT_REFERENCE_RE.search(question)
        else []
    )
    document_query = " ".join([*context_questions, question])
    chunk_limit = (
        max(settings.document_max_chunks, min(8, settings.document_full_read_max_chunks))
        if scope_mode in {"sources_only", "sources_and_web"}
        else settings.document_max_chunks
    )
    return rank_markdown_passages(document_query, passages, chunk_limit)


def _request_identity(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    trust_cf = os.environ.get("SEARCH_READER_TRUST_CLOUDFLARE_HEADER", "").strip().casefold() in {
        "1",
        "true",
        "yes",
    }
    if trust_cf:
        try:
            peer_ip = ipaddress.ip_address(peer)
            trusted_peer = peer_ip.is_loopback or peer_ip.is_private
        except ValueError:
            trusted_peer = False
        if trusted_peer:
            forwarded = str(request.headers.get("cf-connecting-ip") or "").strip()
            if forwarded:
                return forwarded
    return peer


def _enforce_rate_limit(request: Request) -> None:
    settings = get_settings()
    identity = _request_identity(request)
    now = time.monotonic()
    with _RATE_GUARD:
        if len(_RATE_WINDOWS) > 1024:
            stale = [
                key
                for key, dq in _RATE_WINDOWS.items()
                if not dq or now - dq[-1] >= 60
            ]
            for key in stale:
                del _RATE_WINDOWS[key]
        window = _RATE_WINDOWS[identity]
        while window and now - window[0] >= 60:
            window.popleft()
        if len(window) >= settings.api_rate_limit_per_minute:
            raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
        window.append(now)


def _acquire_request_slot(limit: int, timeout: int) -> bool:
    global _ACTIVE_REQUESTS
    deadline = time.monotonic() + timeout
    with _REQUEST_CONDITION:
        while _ACTIVE_REQUESTS >= limit:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _REQUEST_CONDITION.wait(timeout=remaining)
        _ACTIVE_REQUESTS += 1
        return True


def _release_request_slot() -> None:
    global _ACTIVE_REQUESTS
    with _REQUEST_CONDITION:
        _ACTIVE_REQUESTS = max(0, _ACTIVE_REQUESTS - 1)
        _REQUEST_CONDITION.notify()


def _make_slot_releaser() -> Any:
    lock = threading.Lock()
    released = False

    def release_once() -> None:
        nonlocal released
        with lock:
            if released:
                return
            released = True
        _release_request_slot()

    return release_once


async def _acquire_request_slot_async(limit: int, timeout: int) -> bool:
    state = {"cancelled": False, "acquired": False}

    def _acquire() -> bool:
        global _ACTIVE_REQUESTS
        deadline = time.monotonic() + timeout
        with _REQUEST_CONDITION:
            while _ACTIVE_REQUESTS >= limit:
                if state["cancelled"]:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                _REQUEST_CONDITION.wait(timeout=min(remaining, 0.2))
            if state["cancelled"]:
                return False
            _ACTIVE_REQUESTS += 1
            state["acquired"] = True
            return True

    try:
        return await run_in_threadpool(_acquire)
    except BaseException:
        with _REQUEST_CONDITION:
            state["cancelled"] = True
            if state["acquired"]:
                state["acquired"] = False
                global _ACTIVE_REQUESTS
                _ACTIVE_REQUESTS = max(0, _ACTIVE_REQUESTS - 1)
                _REQUEST_CONDITION.notify()
        raise


def _endpoint_reachable(base_url: str, timeout: float = 0.6) -> bool:
    parsed = urlparse(str(base_url or ""))
    if not parsed.hostname:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname, port), timeout=timeout):
            return True
    except OSError:
        return False


async def _answer(
    question: str,
    session_id: str = "",
    conversation_history: list[dict[str, Any]] | None = None,
    conversation_id: str = "",
    client_id: str = "",
    scope_mode: str = "auto",
    source_ids: list[str] | None = None,
) -> dict[str, Any]:
    clean_client = _reject_reserved_client_id(client_id)
    extra_kwargs = {"scope_mode": scope_mode} if scope_mode and scope_mode != "auto" else {}
    try:
        if not clean_client:
            identity = conversation_id or session_id or ""
            result = await run_in_threadpool(
                lambda: _new_pipeline().answer(
                    question,
                    None,
                    identity,
                    conversation_history or [],
                    **extra_kwargs,
                )
            )
            payload = result.to_dict()
            if identity:
                payload["conversation_id"] = identity
            return payload

        settings = get_settings()
        identity = conversation_id or session_id or new_conversation_id()
        owner = clean_client
        store = _conversation_store()
        legacy = (
            None
            if getattr(store, "exists", lambda _id: False)(identity)
            else session_records(settings.trace_directory, identity, 200)
        )
        store.ensure(identity, owner, legacy_records=legacy)
        history = store.history(
            identity,
            owner,
            settings.conversation_turns,
            query=question,
        )
        document_passages = (
            []
            if scope_mode == "web_only"
            else _select_document_passages(
                store,
                identity,
                owner,
                question,
                history,
                source_ids=source_ids,
                scope_mode=scope_mode,
            )
        )
        result = await run_in_threadpool(
            lambda: _new_pipeline().answer(
                question,
                None,
                identity,
                history,
                document_passages,
                **extra_kwargs,
            )
        )
        payload = result.to_dict()
        payload["conversation_id"] = identity
        store.append_turn(identity, owner, question, payload)
    except SearchReaderError as exc:
        status = 422 if exc.stage == "input" else 502
        raise HTTPException(
            status_code=status,
            detail={"stage": exc.stage, "message": _sanitize_error_message(exc)},
        ) from exc
    except (KeyError, PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return payload


def _answer_events(
    question: str,
    session_id: str = "",
    conversation_id: str = "",
    client_id: str = "",
    cancel_event: threading.Event | None = None,
    scope_mode: str = "auto",
    source_ids: list[str] | None = None,
) -> Iterator[str]:
    events: queue.Queue[dict[str, Any]] = queue.Queue()
    stream_closed = threading.Event()
    release_once = _make_slot_releaser()
    del cancel_event

    def push(payload_obj: dict[str, Any]) -> None:
        if not stream_closed.is_set():
            events.put(payload_obj)

    def progress(stage: str, detail: dict[str, object]) -> None:
        push({"type": "progress", "stage": stage, "detail": detail})

    def delta(piece: str) -> None:
        if piece:
            push({"type": "delta", "content": piece})

    def reasoning_delta(piece: str) -> None:
        if piece:
            push({"type": "reasoning_delta", "content": piece})

    def work() -> None:
        try:
            settings = get_settings()
            clean_client = str(client_id or "").strip()
            if clean_client.casefold() in _RESERVED_CLIENT_IDS:
                raise PermissionError("invalid client_id")
            if clean_client:
                identity = conversation_id or session_id or new_conversation_id()
                store = _conversation_store()
                legacy = (
                    None
                    if getattr(store, "exists", lambda _id: False)(identity)
                    else session_records(settings.trace_directory, identity, 200)
                )
                store.ensure(identity, clean_client, legacy_records=legacy)
                history = store.history(
                    identity,
                    clean_client,
                    settings.conversation_turns,
                    query=question,
                )
                document_passages = (
                    []
                    if scope_mode == "web_only"
                    else _select_document_passages(
                        store,
                        identity,
                        clean_client,
                        question,
                        history,
                        source_ids=source_ids,
                        scope_mode=scope_mode,
                    )
                )
            else:
                identity = conversation_id or session_id or ""
                store = None
                history = []
                document_passages = []
            pipeline = _new_pipeline()
            if hasattr(pipeline, "reader"):
                pipeline.reader.call_observer = lambda ev: push({"type": "call", **ev})
            extra_kwargs = {"scope_mode": scope_mode} if scope_mode and scope_mode != "auto" else {}
            result = pipeline.answer(
                question,
                on_progress=progress,
                on_delta=delta,
                on_reasoning_delta=reasoning_delta,
                session_id=identity,
                conversation_history=history,
                document_passages=document_passages,
                **extra_kwargs,
            )
            payload = result.to_dict()
            if identity:
                payload["conversation_id"] = identity
            if store is not None and clean_client:
                store.append_turn(identity, clean_client, question, payload)
            push({"type": "result", "result": payload})
        except SearchReaderError as exc:
            push(
                {
                    "type": "error",
                    "error": {
                        "stage": exc.stage,
                        "message": _sanitize_error_message(exc),
                    },
                }
            )
        except Exception:  # noqa: BLE001 - preserve the stream response contract
            push(
                {
                    "type": "error",
                    "error": {"stage": "unexpected", "message": "服务暂时不可用"},
                }
            )
        finally:
            release_once()

    try:
        threading.Thread(target=work, daemon=True).start()
    except BaseException:
        release_once()
        raise
    try:
        while True:
            try:
                event = events.get(timeout=1.0)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event["type"] in {"result", "error"}:
                break
    finally:
        stream_closed.set()


def _start_answer_events_async(
    question: str,
    session_id: str = "",
    conversation_id: str = "",
    client_id: str = "",
    release_slot: Any = None,
    scope_mode: str = "auto",
    source_ids: list[str] | None = None,
) -> AsyncIterator[str]:
    """Start the background answer worker eagerly so unconsumed streams cannot leak slots."""

    loop = asyncio.get_running_loop()
    events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    stream_closed = threading.Event()
    release_once = release_slot or _make_slot_releaser()

    def push(payload_obj: dict[str, Any]) -> None:
        if not stream_closed.is_set():
            try:
                loop.call_soon_threadsafe(events.put_nowait, payload_obj)
            except RuntimeError:
                pass

    def progress(stage: str, detail: dict[str, object]) -> None:
        push({"type": "progress", "stage": stage, "detail": detail})

    def delta(piece: str) -> None:
        if piece:
            push({"type": "delta", "content": piece})

    def reasoning_delta(piece: str) -> None:
        if piece:
            push({"type": "reasoning_delta", "content": piece})

    def work() -> None:
        try:
            settings = get_settings()
            clean_client = str(client_id or "").strip()
            if clean_client.casefold() in _RESERVED_CLIENT_IDS:
                raise PermissionError("invalid client_id")
            if clean_client:
                identity = conversation_id or session_id or new_conversation_id()
                store = _conversation_store()
                legacy = (
                    None
                    if getattr(store, "exists", lambda _id: False)(identity)
                    else session_records(settings.trace_directory, identity, 200)
                )
                store.ensure(identity, clean_client, legacy_records=legacy)
                history = store.history(
                    identity,
                    clean_client,
                    settings.conversation_turns,
                    query=question,
                )
                document_passages = (
                    []
                    if scope_mode == "web_only"
                    else _select_document_passages(
                        store,
                        identity,
                        clean_client,
                        question,
                        history,
                        source_ids=source_ids,
                        scope_mode=scope_mode,
                    )
                )
            else:
                identity = conversation_id or session_id or ""
                store = None
                history = []
                document_passages = []
            pipeline = _new_pipeline()
            if hasattr(pipeline, "reader"):
                pipeline.reader.call_observer = lambda ev: push({"type": "call", **ev})
            extra_kwargs = {"scope_mode": scope_mode} if scope_mode and scope_mode != "auto" else {}
            result = pipeline.answer(
                question,
                on_progress=progress,
                on_delta=delta,
                on_reasoning_delta=reasoning_delta,
                session_id=identity,
                conversation_history=history,
                document_passages=document_passages,
                **extra_kwargs,
            )
            payload = result.to_dict()
            if identity:
                payload["conversation_id"] = identity
            if store is not None and clean_client:
                store.append_turn(identity, clean_client, question, payload)
            push({"type": "result", "result": payload})
        except SearchReaderError as exc:
            push(
                {
                    "type": "error",
                    "error": {
                        "stage": exc.stage,
                        "message": _sanitize_error_message(exc),
                    },
                }
            )
        except Exception:  # noqa: BLE001 - preserve the stream response contract
            push(
                {
                    "type": "error",
                    "error": {"stage": "unexpected", "message": "服务暂时不可用"},
                }
            )
        finally:
            release_once()

    try:
        threading.Thread(target=work, daemon=True).start()
    except BaseException:
        release_once()
        raise

    async def iterate() -> AsyncIterator[str]:
        try:
            # 2 KB SSE comment preamble flushes Cloudflare / Nginx / browser stream buffers immediately
            yield ": " + (" " * 2048) + "\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(events.get(), timeout=1.0)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event["type"] in {"result", "error"}:
                    break
        finally:
            stream_closed.set()

    return iterate()


async def _answer_events_async(
    question: str,
    session_id: str = "",
    conversation_id: str = "",
    client_id: str = "",
    cancel_event: threading.Event | None = None,
) -> AsyncIterator[str]:
    del cancel_event
    async for chunk in _start_answer_events_async(
        question, session_id, conversation_id, client_id
    ):
        yield chunk


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "static" / "index.html")


@app.get("/agents", include_in_schema=False)
def agents_demo() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "static" / "agents.html")


@app.post("/v1/agents/stream")
async def agents_stream(body: AgentDemoRequest, request: Request) -> StreamingResponse:
    _enforce_rate_limit(request)
    settings = get_settings()
    if not body.task.strip():
        raise HTTPException(status_code=422, detail="请输入任务")
    acquired = await _acquire_request_slot_async(
        settings.api_max_concurrent_requests,
        settings.api_queue_timeout_seconds,
    )
    if not acquired:
        raise HTTPException(status_code=503, detail="当前请求较多，请稍后再试")
    release_once = _make_slot_releaser()
    stopped = threading.Event()
    try:
        iterator = agent_events(body.task.strip(), settings, stopped, release_once)
    except BaseException:
        release_once()
        raise

    async def stream():
        sentinel = object()
        try:
            while not await request.is_disconnected():
                event = await run_in_threadpool(next, iterator, sentinel)
                if event is sentinel:
                    break
                yield event
        finally:
            stopped.set()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/healthz")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "retrieval_mode": "web-or-attached-documents",
        "tool_calling": False,
    }


@app.get("/readyz")
def readiness() -> dict[str, Any]:
    settings = get_settings()
    payload = settings.readiness()
    reader_reachable = any(
        _endpoint_reachable(url) for url in settings.rwkv_base_urls
    )
    final_reachable = (
        reader_reachable
        if settings.final_base_urls == settings.rwkv_base_urls
        else any(_endpoint_reachable(url) for url in settings.final_base_urls)
    )
    payload["reader_model_reachable"] = reader_reachable
    payload["final_model_reachable"] = final_reachable
    payload["ready"] = bool(payload["ready"] and reader_reachable and final_reachable)
    return payload


@app.post("/v1/answer")
async def answer(payload: AnswerRequest, request: Request) -> dict[str, Any]:
    _enforce_rate_limit(request)
    if not payload.question.strip():
        raise HTTPException(status_code=422, detail="请输入问题")
    _reject_reserved_client_id(payload.client_id)
    settings = get_settings()
    acquired = await _acquire_request_slot_async(
        settings.api_max_concurrent_requests,
        settings.api_queue_timeout_seconds,
    )
    if not acquired:
        raise HTTPException(status_code=503, detail="当前请求较多，请稍后再试")
    try:
        return await _answer(
            payload.question,
            payload.session_id,
            conversation_id=payload.conversation_id,
            client_id=payload.client_id,
            scope_mode=payload.scope_mode,
            source_ids=payload.source_ids,
        )
    finally:
        _release_request_slot()


@app.post("/v1/answer/stream")
async def answer_stream(payload: AnswerRequest, request: Request) -> StreamingResponse:
    _enforce_rate_limit(request)
    if not payload.question.strip():
        raise HTTPException(status_code=422, detail="请输入问题")
    _reject_reserved_client_id(payload.client_id)
    settings = get_settings()
    acquired = await _acquire_request_slot_async(
        settings.api_max_concurrent_requests,
        settings.api_queue_timeout_seconds,
    )
    if not acquired:
        raise HTTPException(status_code=503, detail="当前请求较多，请稍后再试")
    release_once = _make_slot_releaser()
    try:
        stream_iter = _start_answer_events_async(
            payload.question,
            payload.session_id,
            payload.conversation_id,
            payload.client_id,
            release_slot=release_once,
            scope_mode=payload.scope_mode,
            source_ids=payload.source_ids,
        )
    except BaseException:
        release_once()
        raise
    return StreamingResponse(
        stream_iter,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Content-Encoding": "identity",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/v1/history")
def history(
    request: Request,
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    _require_local_request(request, "history is available locally only")
    settings = get_settings()
    return {
        "records": recent_traces(settings.trace_directory, limit),
    }


@app.post("/v1/session/history")
def session_history(payload: SessionHistoryRequest, request: Request) -> dict[str, Any]:
    _require_local_request(request, "session history is local only")
    settings = get_settings()
    return {
        "session_id": payload.session_id,
        "records": session_records(
            settings.trace_directory, payload.session_id, payload.limit
        ),
    }


@app.post("/v1/conversations/create")
def create_conversation(request: ConversationAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    settings = get_settings()
    store = _conversation_store()
    try:
        legacy = (
            None
            if getattr(store, "exists", lambda _id: False)(request.conversation_id)
            else session_records(settings.trace_directory, request.conversation_id, 200)
        )
        return store.ensure(
            request.conversation_id,
            request.client_id,
            legacy_records=legacy,
        )
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/v1/conversations/list")
def list_conversations(request: ConversationListRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        conversations = _conversation_store().list(request.client_id, request.limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"object": "list", "data": conversations}


@app.post("/v1/conversations/get")
def get_conversation(request: ConversationAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        return _conversation_store().get(request.conversation_id, request.client_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/v1/documents/upload")
def upload_document(
    body: DocumentUploadRequest, http_request: Request
) -> dict[str, Any]:
    _enforce_rate_limit(http_request)
    _reject_reserved_client_id(body.client_id)
    settings = get_settings()
    store = _conversation_store()
    try:
        store.ensure(body.conversation_id, body.client_id)
        return store.add_document(
            body.conversation_id,
            body.client_id,
            body.filename,
            body.content,
            max_bytes=settings.document_max_bytes,
            chunk_chars=settings.document_chunk_chars,
            content_base64=body.content_base64,
            max_pdf_bytes=settings.document_pdf_max_bytes,
            max_pdf_pages=settings.document_pdf_max_pages,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _document_upload_events(request: DocumentUploadRequest) -> Iterator[str]:
    events: queue.Queue[dict[str, Any]] = queue.Queue()
    started = time.monotonic()
    finished = threading.Event()
    current_stage = "upload_received"
    current_message = "文件已接收"

    def progress(stage: str, detail: dict[str, Any]) -> None:
        nonlocal current_stage, current_message
        current_stage = stage
        current_message = str(detail.get("message") or current_message)
        events.put(
            {
                "type": "progress",
                "stage": stage,
                "detail": {
                    **detail,
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                },
            }
        )

    def work() -> None:
        settings = get_settings()
        store = _conversation_store()
        try:
            store.ensure(request.conversation_id, request.client_id)
            document = store.add_document(
                request.conversation_id,
                request.client_id,
                request.filename,
                request.content,
                max_bytes=settings.document_max_bytes,
                chunk_chars=settings.document_chunk_chars,
                content_base64=request.content_base64,
                max_pdf_bytes=settings.document_pdf_max_bytes,
                max_pdf_pages=settings.document_pdf_max_pages,
                progress=progress,
            )
            progress(
                "document_ready",
                {
                    "message": f"已完成解析，共 {document['chunk_count']} 个分块",
                    "chunk_count": document["chunk_count"],
                },
            )
            events.put({"type": "result", "result": document})
        except (KeyError, PermissionError, RuntimeError, ValueError) as exc:
            events.put(
                {
                    "type": "error",
                    "error": {"message": str(exc) or "文档上传失败"},
                }
            )
        except Exception:  # noqa: BLE001 - ensure NDJSON stream always terminates with an error event
            events.put(
                {
                    "type": "error",
                    "error": {"message": "文档上传失败"},
                }
            )
        finally:
            finished.set()

    threading.Thread(target=work, daemon=True).start()
    yield json.dumps(
        {
            "type": "progress",
            "stage": "upload_received",
            "detail": {"message": "文件已接收", "elapsed_seconds": 0},
        },
        ensure_ascii=False,
    ) + "\n"
    while not (finished.is_set() and events.empty()):
        try:
            event = events.get(timeout=1.0)
        except queue.Empty:
            event = {
                "type": "progress",
                "stage": current_stage,
                "detail": {
                    "message": current_message,
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                },
            }
        yield json.dumps(event, ensure_ascii=False) + "\n"


@app.post("/v1/documents/upload/stream")
def upload_document_stream(
    body: DocumentUploadRequest, http_request: Request
) -> StreamingResponse:
    _enforce_rate_limit(http_request)
    _reject_reserved_client_id(body.client_id)
    return StreamingResponse(
        _document_upload_events(body),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Content-Encoding": "identity",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/documents/list")
def list_documents(request: ConversationAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        documents = _conversation_store().list_documents(
            request.conversation_id, request.client_id
        )
    except (KeyError, PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"object": "list", "data": documents}


@app.post("/v1/notebooks/create")
def create_notebook(request: NotebookCreateRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        return _conversation_store().create_notebook(
            request.client_id,
            title=request.title,
            conversation_id=request.conversation_id,
        )
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/conversations/rename")
def rename_conversation(request: ConversationRenameRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        return _conversation_store().rename_conversation(
            request.conversation_id, request.client_id, request.title
        )
    except (KeyError, PermissionError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/conversations/delete")
def delete_conversation(request: ConversationAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        deleted = _conversation_store().delete_conversation(
            request.conversation_id, request.client_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"deleted": deleted, "conversation_id": request.conversation_id}


def _ingest_url_sync(body: DocumentUrlIngestRequest) -> dict[str, Any]:
    settings = get_settings()
    store = _conversation_store()
    normalized = normalize_url(body.url)
    if not normalized:
        raise ValueError("请输入合法的 HTTP/HTTPS 公开网页链接")
    title = body.title.strip()
    content = body.content.strip()
    if not content:
        hit = fetch_page(SearchHit(title=title, url=normalized), settings)
        if hit.error and not hit.content.strip():
            raise ValueError(f"网页抓取失败：{hit.error}")
        content = hit.content.strip()
        title = title or hit.title.strip() or normalized
        normalized = hit.canonical_url or normalized
    if not content:
        raise ValueError("该链接未能提取出可读正文")
    store.ensure(body.conversation_id, body.client_id)
    return store.add_web_source(
        body.conversation_id,
        body.client_id,
        url=normalized,
        title=title or normalized,
        content=content,
        chunk_chars=settings.document_chunk_chars,
        max_bytes=settings.document_max_bytes,
    )


@app.post("/v1/documents/ingest-url")
async def ingest_document_url(
    body: DocumentUrlIngestRequest, http_request: Request
) -> dict[str, Any]:
    _enforce_rate_limit(http_request)
    _reject_reserved_client_id(body.client_id)
    try:
        return await run_in_threadpool(_ingest_url_sync, body)
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/documents/get")
def get_document(request: DocumentAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        return _conversation_store().get_document(
            request.conversation_id, request.client_id, request.document_id
        )
    except (KeyError, PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/v1/documents/toggle")
def toggle_document(request: DocumentToggleRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        return _conversation_store().set_document_enabled(
            request.conversation_id,
            request.client_id,
            request.document_id,
            request.enabled,
        )
    except (KeyError, PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/v1/documents/delete")
def delete_document(request: DocumentAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        deleted = _conversation_store().delete_document(
            request.conversation_id, request.client_id, request.document_id
        )
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": deleted, "document_id": request.document_id}


@app.post("/v1/notes/list")
def list_notes(request: ConversationAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        notes = _conversation_store().list_notes(
            request.conversation_id, request.client_id
        )
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"object": "list", "data": notes}


@app.post("/v1/notes/create")
def create_note(request: NoteCreateRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    store = _conversation_store()
    try:
        store.ensure(request.conversation_id, request.client_id)
        return store.add_note(
            request.conversation_id,
            request.client_id,
            title=request.title,
            content=request.content,
            kind=request.kind,
            structured=request.structured,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/notes/update")
def update_note(request: NoteUpdateRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        return _conversation_store().update_note(
            request.conversation_id,
            request.client_id,
            request.note_id,
            title=request.title,
            content=request.content,
        )
    except (KeyError, PermissionError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/notes/delete")
def delete_note(request: NoteAccessRequest) -> dict[str, Any]:
    _reject_reserved_client_id(request.client_id)
    try:
        deleted = _conversation_store().delete_note(
            request.conversation_id, request.client_id, request.note_id
        )
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": deleted, "note_id": request.note_id}


def _new_studio() -> NotebookStudio:
    return NotebookStudio(get_settings())


def _execute_studio_workflow(
    payload: StudioRunRequest,
    *,
    on_progress: Any = None,
    on_call: Any = None,
) -> dict[str, Any]:
    clean_kind = payload.kind.strip().casefold()
    if clean_kind not in {"briefing", "matrix", "fact_check"}:
        raise SearchReaderError("input", f"不支持的研读工坊类型：{payload.kind}")
    clean_client = str(payload.client_id or "").strip()
    if clean_client.casefold() in _RESERVED_CLIENT_IDS:
        raise PermissionError("invalid client_id")
    store = _conversation_store() if clean_client and payload.conversation_id else None
    passages: list[MarkdownPassage] = []
    if store is not None:
        store.ensure(payload.conversation_id, clean_client)
        if payload.scope_mode != "web_only":
            if payload.source_ids is not None:
                passages = store.document_passages(
                    payload.conversation_id, clean_client, document_ids=payload.source_ids
                )
            else:
                passages = store.document_passages(payload.conversation_id, clean_client)

    studio = _new_studio()
    if on_call is not None and hasattr(studio, "reader"):
        studio.reader.call_observer = on_call
    try:
        if clean_kind == "briefing":
            result = studio.run_briefing(
                passages,
                focus=payload.focus,
                scope_mode=payload.scope_mode,
                on_progress=on_progress,
            )
        elif clean_kind == "matrix":
            result = studio.run_matrix(
                passages,
                dimensions=payload.dimensions,
                subjects=payload.subjects,
                topic=payload.focus,
                scope_mode=payload.scope_mode,
                on_progress=on_progress,
            )
        else:
            result = studio.run_fact_check(
                payload.draft_text or payload.focus,
                passages,
                scope_mode=payload.scope_mode,
                on_progress=on_progress,
            )
    finally:
        studio.close()

    if store is not None and payload.save_note and result.get("answer"):
        saved_note = store.add_note(
            payload.conversation_id,
            clean_client,
            title=str(result.get("title") or "研读产物"),
            content=str(result["answer"]),
            kind=clean_kind,
            structured={
                **(result.get("structured") or {}),
                "sources": [
                    {
                        "source_id": s.get("source_id"),
                        "title": s.get("title"),
                        "url": s.get("url"),
                        "canonical_url": s.get("canonical_url") or "",
                        "excerpt": str(s.get("content") or s.get("snippet") or "")[:900],
                    }
                    for s in (result.get("sources") or [])[:24]
                ],
                "timings_ms": result.get("timings_ms") or {},
            },
        )
        result["note"] = saved_note
    if payload.conversation_id:
        result["conversation_id"] = payload.conversation_id
    return result


@app.post("/v1/studio/run")
async def studio_run(payload: StudioRunRequest, request: Request) -> dict[str, Any]:
    _enforce_rate_limit(request)
    _reject_reserved_client_id(payload.client_id)
    settings = get_settings()
    acquired = await _acquire_request_slot_async(
        settings.api_max_concurrent_requests,
        settings.api_queue_timeout_seconds,
    )
    if not acquired:
        raise HTTPException(status_code=503, detail="当前请求较多，请稍后再试")
    try:
        return await run_in_threadpool(_execute_studio_workflow, payload)
    except SearchReaderError as exc:
        status = 422 if exc.stage == "input" else 502
        raise HTTPException(
            status_code=status,
            detail={"stage": exc.stage, "message": _sanitize_error_message(exc)},
        ) from exc
    except (KeyError, PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        _release_request_slot()


@app.post("/v1/studio/stream")
async def studio_stream(payload: StudioRunRequest, request: Request) -> StreamingResponse:
    _enforce_rate_limit(request)
    _reject_reserved_client_id(payload.client_id)
    settings = get_settings()
    acquired = await _acquire_request_slot_async(
        settings.api_max_concurrent_requests,
        settings.api_queue_timeout_seconds,
    )
    if not acquired:
        raise HTTPException(status_code=503, detail="当前请求较多，请稍后再试")
    release_once = _make_slot_releaser()
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    stream_closed = threading.Event()

    def push(obj: dict[str, Any]) -> None:
        if not stream_closed.is_set():
            try:
                loop.call_soon_threadsafe(events.put_nowait, obj)
            except RuntimeError:
                pass

    def work() -> None:
        try:
            res = _execute_studio_workflow(
                payload,
                on_progress=lambda stg, det: push({"type": "progress", "stage": stg, "detail": det}),
                on_call=lambda ev: push({"type": "call", **ev}),
            )
            push({"type": "result", "result": res})
        except SearchReaderError as exc:
            push(
                {
                    "type": "error",
                    "error": {
                        "stage": exc.stage,
                        "message": _sanitize_error_message(exc),
                    },
                }
            )
        except Exception:  # noqa: BLE001
            push(
                {
                    "type": "error",
                    "error": {"stage": "unexpected", "message": "研读工坊暂时不可用"},
                }
            )
        finally:
            release_once()

    try:
        threading.Thread(target=work, daemon=True).start()
    except BaseException:
        release_once()
        raise

    async def iterate() -> AsyncIterator[str]:
        try:
            yield ": " + (" " * 2048) + "\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(events.get(), timeout=1.0)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if ev["type"] in {"result", "error"}:
                    break
        finally:
            stream_closed.set()

    return StreamingResponse(
        iterate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Content-Encoding": "identity",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest, request: Request
) -> dict[str, Any]:
    _enforce_rate_limit(request)
    if payload.stream:
        raise HTTPException(
            status_code=400, detail="streaming is not implemented in v0.1"
        )
    user_indexes = [
        index
        for index, message in enumerate(payload.messages)
        if message.role.casefold() == "user" and message.content.strip()
    ]
    question = payload.messages[user_indexes[-1]].content if user_indexes else ""
    if not question:
        raise HTTPException(
            status_code=422, detail="a non-empty user message is required"
        )
    history: list[dict[str, str]] = []
    for position, user_index in enumerate(user_indexes[:-1]):
        next_user_index = user_indexes[position + 1]
        answer = next(
            (
                message.content.strip()
                for message in payload.messages[user_index + 1 : next_user_index]
                if message.role.casefold() == "assistant" and message.content.strip()
            ),
            "",
        )
        if answer:
            history.append(
                {
                    "question": payload.messages[user_index].content.strip(),
                    "answer": answer,
                }
            )
    settings = get_settings()
    acquired = await _acquire_request_slot_async(
        settings.api_max_concurrent_requests,
        settings.api_queue_timeout_seconds,
    )
    if not acquired:
        raise HTTPException(status_code=503, detail="当前请求较多，请稍后再试")
    try:
        result = await _answer(question, conversation_history=history)
    finally:
        _release_request_slot()
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.model or get_settings().rwkv_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result["answer"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "search_reader": {
            key: result[key]
            for key in (
                "request_id",
                "queries",
                "sources",
                "evidence",
                "retrieval_mode",
                "search_provider",
                "reader_mode",
                "degraded",
                "warnings",
                "timings_ms",
            )
        },
    }


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "rwkv_search_reader.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        backlog=2048,
        timeout_keep_alive=30,
    )


if __name__ == "__main__":
    main()

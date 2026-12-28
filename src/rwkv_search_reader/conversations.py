from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .documents import (
    MarkdownPassage,
    PreparedDocument,
    prepare_document,
    rank_markdown_passages,
    split_markdown,
)

_IDENTITY_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_DOCUMENT_META_COLUMNS = (
    "id, conversation_id, filename, size_bytes, char_count, "
    "chunk_count, source_mime, source_type, source_url, enabled, created_at"
)
_NOTE_TYPES = frozenset({"note", "briefing", "matrix", "fact_check"})
_STORE_LOCKS_GUARD = threading.Lock()
_STORE_LOCKS: dict[str, threading.RLock] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _identity(value: str, label: str) -> str:
    text = str(value or "").strip()
    if not _IDENTITY_RE.fullmatch(text):
        raise ValueError(f"invalid {label}")
    return text


def new_conversation_id() -> str:
    return f"conv_{uuid.uuid4().hex}"


def _context_terms(value: str) -> set[str]:
    text = str(value or "").casefold()
    terms = set(re.findall(r"[a-z][a-z0-9_.+-]{1,}", text))
    for segment in re.findall(r"[\u3400-\u9fff]{2,}", text):
        terms.update(segment[index : index + 2] for index in range(len(segment) - 1))
    return terms


def _compact_source(source: object) -> dict[str, Any]:
    if not isinstance(source, dict):
        return {}
    return {
        key: source.get(key)
        for key in (
            "source_id",
            "title",
            "url",
            "provider",
            "score",
            "published_date",
            "error",
            "retrieval_point",
            "retrieval_query",
        )
        if source.get(key) not in (None, "")
    }


def _compact_trace(trace: object) -> list[dict[str, Any]]:
    if not isinstance(trace, list):
        return []
    compact: list[dict[str, Any]] = []
    for event in trace:
        if not isinstance(event, dict):
            continue
        row = dict(event)
        detail = row.get("detail")
        if isinstance(detail, dict):
            detail = dict(detail)
            if isinstance(detail.get("sources"), list):
                detail["sources"] = [
                    compact_source
                    for source in detail["sources"]
                    if (compact_source := _compact_source(source))
                ]
            row["detail"] = detail
        compact.append(row)
    return compact


def _compact_answer_payload(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    compact = {
        key: payload.get(key)
        for key in (
            "request_id",
            "queries",
            "retrieval_mode",
            "search_provider",
            "reader_mode",
            "degraded",
            "warnings",
            "timings_ms",
            "conversation_state",
        )
        if key in payload
    }
    compact["sources"] = [
        compact_source
        for source in payload.get("sources") or []
        if (compact_source := _compact_source(source))
    ]
    excerpts: dict[str, str] = {}
    for source in payload.get("sources") or []:
        if not isinstance(source, dict):
            continue
        sid = str(source.get("source_id") or "").strip().upper()
        text = str(source.get("snippet") or source.get("content") or "").strip()
        if sid and text:
            excerpts[sid] = text[:1600]
    if excerpts:
        compact["source_excerpts"] = excerpts
    compact["trace"] = _compact_trace(payload.get("trace"))
    return compact


def _answer_payload(result: dict[str, Any]) -> dict[str, Any]:
    return _compact_answer_payload(
        {
            key: result.get(key)
            for key in (
                "request_id",
                "sources",
                "queries",
                "retrieval_mode",
                "search_provider",
                "reader_mode",
                "degraded",
                "warnings",
                "timings_ms",
                "trace",
                "conversation_state",
            )
            if key in result
        }
    )


class ConversationStore:
    """Durable ChatGPT-style conversations with ordered message items."""

    def __init__(self, path: Path):
        self.path = path.resolve()
        lock_key = str(self.path)
        with _STORE_LOCKS_GUARD:
            self._lock = _STORE_LOCKS.setdefault(lock_key, threading.RLock())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def exists(self, conversation_id: str) -> bool:
        try:
            identity = _identity(conversation_id, "conversation id")
        except ValueError:
            return False
        with self._lock, self._session() as connection:
            row = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (identity,)
            ).fetchone()
            return row is not None

    def _initialize(self) -> None:
        with self._lock, self._session() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS conversations_client_updated
                    ON conversations(client_id, updated_at DESC);
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    request_id TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                        ON DELETE CASCADE,
                    UNIQUE(conversation_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS messages_conversation_ordinal
                    ON messages(conversation_id, ordinal);
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    source_mime TEXT NOT NULL DEFAULT 'text/markdown',
                    source_blob BLOB,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                        ON DELETE CASCADE,
                    UNIQUE(conversation_id, sha256)
                );
                CREATE INDEX IF NOT EXISTS documents_conversation_created
                    ON documents(conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    heading TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                        ON DELETE CASCADE,
                    UNIQUE(document_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS document_chunks_conversation
                    ON document_chunks(conversation_id, document_id, ordinal);
                CREATE TABLE IF NOT EXISTS notes (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'note',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    structured_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS notes_conversation_updated
                    ON notes(conversation_id, updated_at DESC);
                """
            )
            conv_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(conversations)")
            }
            if "is_notebook" not in conv_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN is_notebook "
                    "INTEGER NOT NULL DEFAULT 0"
                )
            document_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(documents)")
            }
            if "source_mime" not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN source_mime "
                    "TEXT NOT NULL DEFAULT 'text/markdown'"
                )
            if "source_blob" not in document_columns:
                connection.execute("ALTER TABLE documents ADD COLUMN source_blob BLOB")
            if "source_type" not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN source_type "
                    "TEXT NOT NULL DEFAULT 'markdown'"
                )
            if "source_url" not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN source_url "
                    "TEXT NOT NULL DEFAULT ''"
                )
            if "enabled" not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN enabled "
                    "INTEGER NOT NULL DEFAULT 1"
                )

    @staticmethod
    def _conversation(
        row: sqlite3.Row,
        message_count: int = 0,
        document_count: int = 0,
        note_count: int = 0,
        enabled_document_count: int | None = None,
    ) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "id": row["id"],
            "object": "conversation",
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": message_count,
            "document_count": document_count,
            "enabled_document_count": (
                document_count
                if enabled_document_count is None
                else enabled_document_count
            ),
            "note_count": note_count,
            "is_notebook": bool(row["is_notebook"]) if "is_notebook" in keys else False,
        }

    @staticmethod
    def _document(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        mime = row["source_mime"] or "text/markdown"
        raw_type = str(row["source_type"] or "") if "source_type" in keys else ""
        if not raw_type:
            raw_type = (
                "pdf"
                if mime == "application/pdf"
                else "web"
                if mime == "text/html"
                else "text"
                if mime == "text/plain"
                else "markdown"
            )
        return {
            "id": row["id"],
            "object": "conversation.document",
            "conversation_id": row["conversation_id"],
            "filename": row["filename"],
            "size_bytes": row["size_bytes"],
            "char_count": row["char_count"],
            "chunk_count": row["chunk_count"],
            "source_mime": mime,
            "source_type": raw_type,
            "source_url": str(row["source_url"] or "") if "source_url" in keys else "",
            "enabled": bool(row["enabled"]) if "enabled" in keys else True,
            "created_at": row["created_at"],
        }

    @staticmethod
    def _note(row: sqlite3.Row) -> dict[str, Any]:
        try:
            structured = json.loads(row["structured_json"] or "{}")
        except json.JSONDecodeError:
            structured = {}
        return {
            "id": row["id"],
            "object": "notebook.note",
            "conversation_id": row["conversation_id"],
            "kind": row["kind"] or "note",
            "title": row["title"],
            "content": row["content"],
            "structured": structured if isinstance(structured, dict) else {},
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _message(row: sqlite3.Row) -> dict[str, Any]:
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except json.JSONDecodeError:
            payload = {}
        payload = _compact_answer_payload(payload)
        return {
            "id": row["id"],
            "object": "conversation.message",
            "conversation_id": row["conversation_id"],
            "ordinal": row["ordinal"],
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
            "request_id": row["request_id"],
            "payload": payload,
        }

    def ensure(
        self,
        conversation_id: str,
        client_id: str,
        *,
        legacy_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (identity,)
            ).fetchone()
            if row is not None:
                if row["client_id"] != owner:
                    raise PermissionError("conversation belongs to another client")
                count = connection.execute(
                    "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
                    (identity,),
                ).fetchone()[0]
                document_count = connection.execute(
                    "SELECT COUNT(*) FROM documents WHERE conversation_id = ?",
                    (identity,),
                ).fetchone()[0]
                return self._conversation(row, count, document_count)

            timestamp = _now()
            ordered_legacy = list(reversed(legacy_records or []))
            first_question = next(
                (
                    str(record.get("question") or "").strip()
                    for record in ordered_legacy
                    if str(record.get("question") or "").strip()
                ),
                "",
            )
            title = first_question[:60] or "新的对话"
            connection.execute(
                """INSERT INTO conversations
                   (id, client_id, title, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (identity, owner, title, timestamp, timestamp),
            )
            ordinal = 0
            last_time = timestamp
            for record in ordered_legacy:
                question = str(record.get("question") or "").strip()
                answer = str(record.get("answer") or "").strip()
                if not question or not answer or record.get("status", "ok") != "ok":
                    continue
                created_at = str(record.get("recorded_at") or timestamp)
                request_id = str(record.get("request_id") or "")
                for role, content, payload in (
                    ("user", question, {}),
                    ("assistant", answer, _answer_payload(record)),
                ):
                    connection.execute(
                        """INSERT INTO messages
                           (id, conversation_id, ordinal, role, content, created_at,
                            request_id, payload_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            f"msg_{uuid.uuid4().hex}",
                            identity,
                            ordinal,
                            role,
                            content,
                            created_at,
                            request_id,
                            json.dumps(payload, ensure_ascii=False),
                        ),
                    )
                    ordinal += 1
                last_time = created_at
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (last_time, identity),
            )
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (identity,)
            ).fetchone()
            return self._conversation(row, ordinal, 0)

    def append_turn(
        self,
        conversation_id: str,
        client_id: str,
        question: str,
        result: dict[str, Any],
    ) -> None:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            conversation = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (identity,)
            ).fetchone()
            if conversation is None or conversation["client_id"] != owner:
                raise PermissionError("conversation is unavailable")
            ordinal = connection.execute(
                "SELECT COALESCE(MAX(ordinal), -1) + 1 FROM messages "
                "WHERE conversation_id = ?",
                (identity,),
            ).fetchone()[0]
            timestamp = _now()
            request_id = str(result.get("request_id") or "")
            answer = str(result.get("answer") or "").strip()
            for offset, role, content, payload in (
                (0, "user", question, {}),
                (1, "assistant", answer, _answer_payload(result)),
            ):
                connection.execute(
                    """INSERT INTO messages
                       (id, conversation_id, ordinal, role, content, created_at,
                        request_id, payload_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        f"msg_{uuid.uuid4().hex}",
                        identity,
                        ordinal + offset,
                        role,
                        content,
                        timestamp,
                        request_id,
                        json.dumps(payload, ensure_ascii=False),
                    ),
                )
            title = conversation["title"]
            if ordinal == 0 or title == "新的对话":
                title = question[:60]
            connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, timestamp, identity),
            )

    def list(self, client_id: str, limit: int = 60) -> list[dict[str, Any]]:
        owner = _identity(client_id, "client id")
        with self._lock, self._session() as connection:
            rows = connection.execute(
                """SELECT c.*,
                          (SELECT COUNT(*) FROM messages m
                           WHERE m.conversation_id = c.id) AS message_count,
                          (SELECT COUNT(*) FROM documents d
                           WHERE d.conversation_id = c.id) AS document_count,
                          (SELECT COUNT(*) FROM documents d
                           WHERE d.conversation_id = c.id AND d.enabled = 1) AS enabled_document_count,
                          (SELECT COUNT(*) FROM notes n
                           WHERE n.conversation_id = c.id) AS note_count
                   FROM conversations c
                   WHERE c.client_id = ?
                     AND (c.is_notebook = 1
                          OR (SELECT COUNT(*) FROM messages m
                              WHERE m.conversation_id = c.id) > 0
                          OR (SELECT COUNT(*) FROM documents d
                              WHERE d.conversation_id = c.id) > 0
                          OR (SELECT COUNT(*) FROM notes n
                              WHERE n.conversation_id = c.id) > 0)
                   ORDER BY c.updated_at DESC
                   LIMIT ?""",
                (owner, limit),
            ).fetchall()
            return [
                self._conversation(
                    row,
                    row["message_count"],
                    row["document_count"],
                    row["note_count"],
                    row["enabled_document_count"],
                )
                for row in rows
            ]

    def create_notebook(
        self,
        client_id: str,
        title: str = "未命名研究本",
        conversation_id: str = "",
    ) -> dict[str, Any]:
        identity = (
            _identity(conversation_id, "conversation id")
            if str(conversation_id or "").strip()
            else new_conversation_id()
        )
        owner = _identity(client_id, "client id")
        clean_title = " ".join(str(title or "").split()).strip()[:80] or "未命名研究本"
        timestamp = _now()
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (identity,)
            ).fetchone()
            if existing is not None:
                if existing["client_id"] != owner:
                    raise PermissionError("conversation belongs to another client")
                connection.execute(
                    "UPDATE conversations SET is_notebook = 1, title = ?, updated_at = ? WHERE id = ?",
                    (
                        clean_title if existing["title"] == "新的对话" else existing["title"],
                        timestamp,
                        identity,
                    ),
                )
            else:
                connection.execute(
                    """INSERT INTO conversations
                       (id, client_id, title, created_at, updated_at, is_notebook)
                       VALUES (?, ?, ?, ?, ?, 1)""",
                    (identity, owner, clean_title, timestamp, timestamp),
                )
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (identity,)
            ).fetchone()
            msg_count = connection.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (identity,)
            ).fetchone()[0]
            doc_count = connection.execute(
                "SELECT COUNT(*) FROM documents WHERE conversation_id = ?", (identity,)
            ).fetchone()[0]
            note_count = connection.execute(
                "SELECT COUNT(*) FROM notes WHERE conversation_id = ?", (identity,)
            ).fetchone()[0]
            return self._conversation(row, msg_count, doc_count, note_count)

    def rename_conversation(
        self, conversation_id: str, client_id: str, title: str
    ) -> dict[str, Any]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        clean_title = " ".join(str(title or "").split()).strip()[:80]
        if not clean_title:
            raise ValueError("title cannot be empty")
        timestamp = _now()
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if row is None:
                raise KeyError("conversation not found")
            connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, timestamp, identity),
            )
        return self.get(identity, owner)

    def delete_conversation(self, conversation_id: str, client_id: str) -> bool:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            )
            return cursor.rowcount > 0

    def get(self, conversation_id: str, client_id: str) -> dict[str, Any]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        with self._lock, self._session() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if row is None:
                raise KeyError("conversation not found")
            message_rows = connection.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY ordinal",
                (identity,),
            ).fetchall()
            document_rows = connection.execute(
                f"SELECT {_DOCUMENT_META_COLUMNS} FROM documents WHERE conversation_id = ? ORDER BY created_at",
                (identity,),
            ).fetchall()
            note_rows = connection.execute(
                "SELECT * FROM notes WHERE conversation_id = ? ORDER BY updated_at DESC",
                (identity,),
            ).fetchall()
            enabled_count = sum(1 for item in document_rows if bool(item["enabled"]))
            conversation = self._conversation(
                row,
                len(message_rows),
                len(document_rows),
                len(note_rows),
                enabled_count,
            )
            items = [self._message(item) for item in message_rows]
            if document_rows:
                chunk_rows = connection.execute(
                    "SELECT document_id, ordinal, content FROM document_chunks WHERE conversation_id = ?",
                    (identity,),
                ).fetchall()
                chunk_map = {
                    (str(cr["document_id"]), int(cr["ordinal"])): str(cr["content"])
                    for cr in chunk_rows
                }
                for msg in items:
                    sources = (msg.get("payload") or {}).get("sources")
                    if not isinstance(sources, list):
                        continue
                    for src in sources:
                        if not isinstance(src, dict) or src.get("content"):
                            continue
                        url = str(src.get("url") or "")
                        m = re.match(r"^document://([^#]+)#chunk-(\d+)$", url, re.IGNORECASE)
                        if m:
                            text = chunk_map.get((m.group(1), int(m.group(2)) - 1), "")
                            if text:
                                src["content"] = text[:3600]
            conversation["items"] = items
            conversation["documents"] = [self._document(item) for item in document_rows]
            conversation["notes"] = [self._note(item) for item in note_rows]
            return conversation

    def history(
        self,
        conversation_id: str,
        client_id: str,
        limit: int = 10,
        query: str = "",
    ) -> list[dict[str, Any]]:
        conversation = self.get(conversation_id, client_id)
        turns: list[dict[str, str]] = []
        pending = ""
        for item in conversation["items"]:
            if item["role"] == "user":
                pending = item["content"]
            elif item["role"] == "assistant" and pending:
                turn: dict[str, Any] = {
                    "question": pending,
                    "answer": item["content"],
                }
                state = item.get("payload", {}).get("conversation_state")
                if isinstance(state, dict) and state:
                    turn["state"] = state
                turns.append(turn)
                pending = ""
        if len(turns) <= limit:
            return turns
        recent_count = min(4, limit)
        recent_start = len(turns) - recent_count
        selected = set(range(recent_start, len(turns)))
        query_terms = _context_terms(query)
        preference_re = re.compile(r"我(?:喜欢|偏好|希望|需要|想要|不要)|我的")

        def score(index: int) -> tuple[float, int]:
            turn = turns[index]
            text = f"{turn['question']} {turn['answer']}"
            terms = _context_terms(text)
            overlap = len(query_terms & terms) / max(1, len(query_terms))
            preference = 0.2 if preference_re.search(turn["question"]) else 0.0
            return (overlap + preference, index)

        older_limit = max(0, limit - recent_count)
        ranked = sorted(range(recent_start), key=score, reverse=True)
        selected.update(ranked[:older_limit])
        return [turn for index, turn in enumerate(turns) if index in selected]

    def add_document(
        self,
        conversation_id: str,
        client_id: str,
        filename: str,
        content: str,
        *,
        max_bytes: int,
        chunk_chars: int,
        content_base64: str = "",
        max_pdf_bytes: int = 20_000_000,
        max_pdf_pages: int = 200,
        progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if (
            str(filename or "").casefold().endswith(".pdf")
            and content_base64
            and (len(content_base64) * 3) // 4 <= max_pdf_bytes + 4096
        ):
            try:
                raw_pdf = base64.b64decode(content_base64, validate=True)
            except (binascii.Error, ValueError):
                raw_pdf = b""
            if raw_pdf and len(raw_pdf) <= max_pdf_bytes:
                identity = _identity(conversation_id, "conversation id")
                owner = _identity(client_id, "client id")
                digest = hashlib.sha256(raw_pdf).hexdigest()
                with self._lock, self._session() as connection:
                    existing = connection.execute(
                        f"""SELECT d.id, d.conversation_id, d.filename, d.size_bytes,
                                   d.char_count, d.chunk_count, d.source_mime,
                                   d.source_type, d.source_url, d.enabled, d.created_at
                            FROM documents d
                            JOIN conversations c ON c.id = d.conversation_id
                            WHERE d.conversation_id = ? AND c.client_id = ?
                              AND d.sha256 = ?""",
                        (identity, owner, digest),
                    ).fetchone()
                if existing is not None:
                    if progress:
                        progress(
                            "pdf_cached",
                            {"message": "该 PDF 已经解析，直接使用已保存结果"},
                        )
                    return self._document(existing)
        prepared = prepare_document(
            filename,
            content,
            content_base64,
            max_markdown_bytes=max_bytes,
            max_pdf_bytes=max_pdf_bytes,
            max_pdf_pages=max_pdf_pages,
            progress=progress,
        )
        return self.add_prepared_document(
            conversation_id,
            client_id,
            prepared,
            chunk_chars=chunk_chars,
        )

    def add_prepared_document(
        self,
        conversation_id: str,
        client_id: str,
        prepared: PreparedDocument,
        *,
        chunk_chars: int,
        source_type: str = "",
        source_url: str = "",
    ) -> dict[str, Any]:
        """Persist a validated document that has already been converted."""

        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        clean_name = prepared.filename
        clean_content = prepared.markdown
        chunks = split_markdown(clean_content, chunk_chars)
        if not chunks:
            raise ValueError("document has no readable content")
        digest = hashlib.sha256(prepared.source_bytes).hexdigest()
        resolved_type = source_type or (
            "pdf"
            if prepared.source_mime == "application/pdf"
            else "web"
            if prepared.source_mime == "text/html"
            else "text"
            if prepared.source_mime == "text/plain"
            else "markdown"
        )
        clean_url = str(source_url or "").strip()[:1000]
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            conversation = connection.execute(
                "SELECT * FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conversation is None:
                raise PermissionError("conversation is unavailable")
            existing = connection.execute(
                f"SELECT {_DOCUMENT_META_COLUMNS} FROM documents WHERE conversation_id = ? AND sha256 = ?",
                (identity, digest),
            ).fetchone()
            if existing is not None:
                return self._document(existing)
            document_id = f"doc_{uuid.uuid4().hex}"
            timestamp = _now()
            connection.execute(
                """INSERT INTO documents
                   (id, conversation_id, filename, content, sha256, size_bytes,
                    char_count, chunk_count, source_mime, source_blob,
                    source_type, source_url, enabled, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
                (
                    document_id,
                    identity,
                    clean_name,
                    clean_content,
                    digest,
                    len(prepared.source_bytes),
                    len(clean_content),
                    len(chunks),
                    prepared.source_mime,
                    (
                        prepared.source_bytes
                        if prepared.source_mime == "application/pdf"
                        else None
                    ),
                    resolved_type,
                    clean_url,
                    timestamp,
                ),
            )
            for ordinal, (heading, chunk) in enumerate(chunks):
                connection.execute(
                    """INSERT INTO document_chunks
                       (id, document_id, conversation_id, ordinal, heading, content)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        f"chunk_{uuid.uuid4().hex}",
                        document_id,
                        identity,
                        ordinal,
                        heading,
                        chunk,
                    ),
                )
            title = conversation["title"]
            if title == "新的对话":
                title = clean_name[:60]
            connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, timestamp, identity),
            )
            row = connection.execute(
                f"SELECT {_DOCUMENT_META_COLUMNS} FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            return self._document(row)

    def add_web_source(
        self,
        conversation_id: str,
        client_id: str,
        *,
        url: str,
        title: str,
        content: str,
        chunk_chars: int,
        max_bytes: int = 2_000_000,
    ) -> dict[str, Any]:
        clean_url = str(url or "").strip()
        if not clean_url.startswith(("http://", "https://")):
            raise ValueError("invalid web source URL")
        clean_body = (
            str(content or "").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()
        )
        if not clean_body:
            raise ValueError("web source has no readable content")
        clean_title = (
            " ".join(str(title or "").replace("\x00", " ").split()).strip()[:140]
            or clean_url[:140]
        )
        safe_name = re.sub(r'[\\/\r\n\x00]+', " ", clean_title).strip().lstrip(".") or "网页资料"
        markdown = f"# {clean_title}\n\n来源链接：{clean_url}\n\n{clean_body}"
        encoded = markdown.encode("utf-8")
        if len(encoded) > max_bytes:
            markdown = markdown[: max_bytes // 3]
            encoded = markdown.encode("utf-8")
        prepared = PreparedDocument(
            filename=safe_name[:160],
            markdown=markdown,
            source_bytes=encoded,
            source_mime="text/html",
        )
        return self.add_prepared_document(
            conversation_id,
            client_id,
            prepared,
            chunk_chars=chunk_chars,
            source_type="web",
            source_url=clean_url,
        )

    def get_document(
        self, conversation_id: str, client_id: str, document_id: str
    ) -> dict[str, Any]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        doc_ident = _identity(document_id, "document id")
        with self._lock, self._session() as connection:
            conv = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conv is None:
                raise PermissionError("conversation is unavailable")
            row = connection.execute(
                f"SELECT {_DOCUMENT_META_COLUMNS}, content FROM documents WHERE id = ? AND conversation_id = ?",
                (doc_ident, identity),
            ).fetchone()
            if row is None:
                raise KeyError("document not found")
            chunks = connection.execute(
                "SELECT ordinal, heading, content FROM document_chunks WHERE document_id = ? ORDER BY ordinal",
                (doc_ident,),
            ).fetchall()
            payload = self._document(row)
            payload["content"] = str(row["content"] or "")
            payload["chunks"] = [
                {
                    "ordinal": int(c["ordinal"]),
                    "heading": str(c["heading"] or ""),
                    "content": str(c["content"] or ""),
                    "url": f"document://{doc_ident}#chunk-{int(c['ordinal']) + 1}",
                }
                for c in chunks
            ]
            return payload

    def set_document_enabled(
        self, conversation_id: str, client_id: str, document_id: str, enabled: bool
    ) -> dict[str, Any]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        doc_ident = _identity(document_id, "document id")
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            conv = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conv is None:
                raise PermissionError("conversation is unavailable")
            cursor = connection.execute(
                "UPDATE documents SET enabled = ? WHERE id = ? AND conversation_id = ?",
                (1 if enabled else 0, doc_ident, identity),
            )
            if cursor.rowcount == 0:
                raise KeyError("document not found")
            row = connection.execute(
                f"SELECT {_DOCUMENT_META_COLUMNS} FROM documents WHERE id = ?",
                (doc_ident,),
            ).fetchone()
            return self._document(row)

    def delete_document(
        self, conversation_id: str, client_id: str, document_id: str
    ) -> bool:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        doc_ident = _identity(document_id, "document id")
        timestamp = _now()
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            conv = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conv is None:
                raise PermissionError("conversation is unavailable")
            cursor = connection.execute(
                "DELETE FROM documents WHERE id = ? AND conversation_id = ?",
                (doc_ident, identity),
            )
            if cursor.rowcount > 0:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (timestamp, identity),
                )
                return True
            return False

    def add_note(
        self,
        conversation_id: str,
        client_id: str,
        *,
        title: str,
        content: str,
        kind: str = "note",
        structured: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        clean_kind = str(kind or "note").strip().casefold()
        if clean_kind not in _NOTE_TYPES:
            clean_kind = "note"
        clean_content = str(content or "").replace("\x00", "").strip()
        if not clean_content:
            raise ValueError("note content cannot be empty")
        clean_title = " ".join(str(title or "").split()).strip()[:120] or clean_content.splitlines()[0][:60]
        note_id = f"note_{uuid.uuid4().hex}"
        timestamp = _now()
        structured_text = json.dumps(structured or {}, ensure_ascii=False)
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            conv = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conv is None:
                raise PermissionError("conversation is unavailable")
            connection.execute(
                """INSERT INTO notes
                   (id, conversation_id, kind, title, content, structured_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    note_id,
                    identity,
                    clean_kind,
                    clean_title,
                    clean_content,
                    structured_text,
                    timestamp,
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, identity),
            )
            row = connection.execute(
                "SELECT * FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
            return self._note(row)

    def update_note(
        self,
        conversation_id: str,
        client_id: str,
        note_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
    ) -> dict[str, Any]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        note_ident = _identity(note_id, "note id")
        timestamp = _now()
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            conv = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conv is None:
                raise PermissionError("conversation is unavailable")
            existing = connection.execute(
                "SELECT * FROM notes WHERE id = ? AND conversation_id = ?",
                (note_ident, identity),
            ).fetchone()
            if existing is None:
                raise KeyError("note not found")
            new_title = (
                " ".join(str(title).split()).strip()[:120]
                if title is not None
                else existing["title"]
            ) or existing["title"]
            new_content = (
                str(content).replace("\x00", "").strip()
                if content is not None
                else existing["content"]
            )
            if not new_content:
                raise ValueError("note content cannot be empty")
            connection.execute(
                "UPDATE notes SET title = ?, content = ?, updated_at = ? WHERE id = ?",
                (new_title, new_content, timestamp, note_ident),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, identity),
            )
            row = connection.execute(
                "SELECT * FROM notes WHERE id = ?", (note_ident,)
            ).fetchone()
            return self._note(row)

    def list_notes(
        self, conversation_id: str, client_id: str
    ) -> list[dict[str, Any]]:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        with self._lock, self._session() as connection:
            conv = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conv is None:
                raise PermissionError("conversation is unavailable")
            rows = connection.execute(
                "SELECT * FROM notes WHERE conversation_id = ? ORDER BY updated_at DESC",
                (identity,),
            ).fetchall()
            return [self._note(row) for row in rows]

    def delete_note(
        self, conversation_id: str, client_id: str, note_id: str
    ) -> bool:
        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        note_ident = _identity(note_id, "note id")
        timestamp = _now()
        with self._lock, self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            conv = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conv is None:
                raise PermissionError("conversation is unavailable")
            cursor = connection.execute(
                "DELETE FROM notes WHERE id = ? AND conversation_id = ?",
                (note_ident, identity),
            )
            if cursor.rowcount > 0:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (timestamp, identity),
                )
                return True
            return False

    def list_documents(
        self, conversation_id: str, client_id: str
    ) -> list[dict[str, Any]]:
        conversation = self.get(conversation_id, client_id)
        return conversation["documents"]

    def search_documents(
        self,
        conversation_id: str,
        client_id: str,
        query: str,
        limit: int,
        *,
        document_ids: list[str] | None = None,
    ) -> list[MarkdownPassage]:
        passages = self.document_passages(
            conversation_id, client_id, document_ids=document_ids
        )
        return rank_markdown_passages(query, passages, limit)

    def document_passages(
        self,
        conversation_id: str,
        client_id: str,
        *,
        enabled_only: bool = True,
        document_ids: list[str] | None = None,
    ) -> list[MarkdownPassage]:
        """Load attached-document passages in document and page order."""

        identity = _identity(conversation_id, "conversation id")
        owner = _identity(client_id, "client id")
        if document_ids is not None:
            clean_ids = [
                _identity(did, "document id")
                for did in document_ids
                if str(did or "").strip()
            ]
            if not clean_ids:
                return []
        else:
            clean_ids = None
        with self._lock, self._session() as connection:
            conversation = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND client_id = ?",
                (identity, owner),
            ).fetchone()
            if conversation is None:
                raise PermissionError("conversation is unavailable")
            if clean_ids is not None:
                placeholders = ",".join("?" for _ in clean_ids)
                rows = connection.execute(
                    f"""SELECT d.id AS document_id, d.filename, d.source_url, c.ordinal,
                               c.heading, c.content
                        FROM document_chunks c
                        JOIN documents d ON d.id = c.document_id
                        WHERE c.conversation_id = ? AND d.id IN ({placeholders})
                        ORDER BY d.created_at, c.ordinal""",
                    (identity, *clean_ids),
                ).fetchall()
            elif enabled_only:
                rows = connection.execute(
                    """SELECT d.id AS document_id, d.filename, d.source_url, c.ordinal,
                              c.heading, c.content
                       FROM document_chunks c
                       JOIN documents d ON d.id = c.document_id
                       WHERE c.conversation_id = ? AND d.enabled = 1
                       ORDER BY d.created_at, c.ordinal""",
                    (identity,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT d.id AS document_id, d.filename, d.source_url, c.ordinal,
                              c.heading, c.content
                       FROM document_chunks c
                       JOIN documents d ON d.id = c.document_id
                       WHERE c.conversation_id = ?
                       ORDER BY d.created_at, c.ordinal""",
                    (identity,),
                ).fetchall()
        return [
            MarkdownPassage(
                document_id=row["document_id"],
                filename=row["filename"],
                ordinal=row["ordinal"],
                heading=row["heading"],
                content=row["content"],
                source_url=str(row["source_url"] or ""),
            )
            for row in rows
        ]

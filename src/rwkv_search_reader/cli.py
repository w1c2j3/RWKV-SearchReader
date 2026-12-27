"""Command-line interface for RWKV SearchReader & Research Notebook."""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

from .config import get_settings
from .conversations import ConversationStore
from .documents import (
    full_document_read_requested,
    limit_full_document_passages,
    rank_markdown_passages,
)
from .models import SearchHit, SearchReaderError
from .pipeline import SearchReaderPipeline
from .retrieval import fetch_page, normalize_url
from .studio import NotebookStudio

DEFAULT_CLI_CLIENT_ID = "cli_workspace"
_SUBCOMMANDS = frozenset({"ask", "notebook", "source", "studio", "note"})


def _store() -> ConversationStore:
    settings = get_settings()
    return ConversationStore((settings.trace_directory / "conversations.sqlite3").resolve())


def build_parser() -> argparse.ArgumentParser:
    """Legacy-compatible direct question parser (`rwkv-search-reader "问题"`)."""
    parser = argparse.ArgumentParser(
        prog="rwkv-search-reader",
        description="RWKV SearchReader: retrieve, verify, and synthesize grounded answers & research notebooks.",
    )
    parser.add_argument("question", nargs="*", help="question to search and answer")
    parser.add_argument(
        "--json", action="store_true", help="print the complete JSON result"
    )
    parser.add_argument(
        "--show-evidence", action="store_true", help="print sources after the answer"
    )
    parser.add_argument(
        "--notebook", default="", help="optional notebook/conversation ID (conv_...)"
    )
    parser.add_argument(
        "--client-id",
        default=DEFAULT_CLI_CLIENT_ID,
        help=f"workspace client ID (default: {DEFAULT_CLI_CLIENT_ID})",
    )
    parser.add_argument(
        "--scope",
        default="auto",
        choices=("auto", "sources_only", "sources_and_web", "web_only"),
        help="research scope mode when using a notebook",
    )
    return parser


def _build_subcommand_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rwkv-search-reader",
        description="RWKV SearchReader Notebook & Studio CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ask
    p_ask = sub.add_parser("ask", help="ask a question (optionally grounded in a notebook)")
    p_ask.add_argument("question", nargs="+", help="question text")
    p_ask.add_argument("--notebook", default="", help="notebook ID (conv_...)")
    p_ask.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_ask.add_argument(
        "--scope",
        default="auto",
        choices=("auto", "sources_only", "sources_and_web", "web_only"),
    )
    p_ask.add_argument("--json", action="store_true")
    p_ask.add_argument("--show-evidence", action="store_true")

    # notebook
    p_nb = sub.add_parser("notebook", help="create, list, or delete research notebooks")
    nb_sub = p_nb.add_subparsers(dest="nb_cmd", required=True)
    p_nb_create = nb_sub.add_parser("create", help="create a new notebook")
    p_nb_create.add_argument("title", nargs="?", default="新建研究本")
    p_nb_create.add_argument("--id", default="", help="optional custom conv_ ID")
    p_nb_create.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_nb_create.add_argument("--json", action="store_true")

    p_nb_list = nb_sub.add_parser("list", help="list notebooks")
    p_nb_list.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_nb_list.add_argument("--json", action="store_true")

    p_nb_del = nb_sub.add_parser("delete", help="delete a notebook")
    p_nb_del.add_argument("notebook_id")
    p_nb_del.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)

    # source
    p_src = sub.add_parser("source", help="manage notebook sources (PDF/MD/TXT/URL)")
    src_sub = p_src.add_subparsers(dest="src_cmd", required=True)

    p_src_file = src_sub.add_parser("add-file", help="ingest a local .md/.txt/.pdf file")
    p_src_file.add_argument("notebook_id")
    p_src_file.add_argument("file_path")
    p_src_file.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_src_file.add_argument("--json", action="store_true")

    p_src_url = src_sub.add_parser("add-url", help="fetch and ingest a public web URL")
    p_src_url.add_argument("notebook_id")
    p_src_url.add_argument("url")
    p_src_url.add_argument("--title", default="")
    p_src_url.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_src_url.add_argument("--json", action="store_true")

    p_src_list = src_sub.add_parser("list", help="list sources in a notebook")
    p_src_list.add_argument("notebook_id")
    p_src_list.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_src_list.add_argument("--json", action="store_true")

    # studio
    p_st = sub.add_parser("studio", help="run parallel Studio workflows (briefing / matrix / fact-check)")
    st_sub = p_st.add_subparsers(dest="st_cmd", required=True)

    p_st_brief = st_sub.add_parser("briefing", help="generate a multi-source executive briefing")
    p_st_brief.add_argument("notebook_id")
    p_st_brief.add_argument("--focus", default="", help="optional focus angle")
    p_st_brief.add_argument(
        "--scope",
        default="sources_only",
        choices=("sources_only", "sources_and_web", "web_only"),
    )
    p_st_brief.add_argument("--save", action="store_true", help="save result to notebook notes")
    p_st_brief.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_st_brief.add_argument("--json", action="store_true")

    p_st_mat = st_sub.add_parser("matrix", help="generate a parallel N x M comparison matrix")
    p_st_mat.add_argument("notebook_id")
    p_st_mat.add_argument("--dimensions", default="", help="comma-separated comparison dimensions")
    p_st_mat.add_argument("--subjects", default="", help="optional comma-separated subjects")
    p_st_mat.add_argument("--topic", default="", help="optional topic description")
    p_st_mat.add_argument(
        "--scope",
        default="sources_only",
        choices=("sources_only", "sources_and_web", "web_only"),
    )
    p_st_mat.add_argument("--save", action="store_true")
    p_st_mat.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_st_mat.add_argument("--json", action="store_true")

    p_st_fc = st_sub.add_parser("fact-check", help="verify claims in a draft against sources/web")
    p_st_fc.add_argument("notebook_id")
    p_st_fc.add_argument("--text", default="", help="draft text to verify")
    p_st_fc.add_argument("--file", default="", help="path to draft file to verify")
    p_st_fc.add_argument(
        "--scope",
        default="sources_only",
        choices=("sources_only", "sources_and_web", "web_only"),
    )
    p_st_fc.add_argument("--save", action="store_true")
    p_st_fc.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_st_fc.add_argument("--json", action="store_true")

    # note
    p_note = sub.add_parser("note", help="list or export saved notebook notes")
    note_sub = p_note.add_subparsers(dest="note_cmd", required=True)
    p_note_list = note_sub.add_parser("list", help="list saved notes")
    p_note_list.add_argument("notebook_id")
    p_note_list.add_argument("--export", default="", help="optional path to export all notes as Markdown")
    p_note_list.add_argument("--client-id", default=DEFAULT_CLI_CLIENT_ID)
    p_note_list.add_argument("--json", action="store_true")

    return parser


def _run_question(
    question: str,
    *,
    notebook_id: str = "",
    client_id: str = DEFAULT_CLI_CLIENT_ID,
    scope: str = "auto",
    as_json: bool = False,
    show_evidence: bool = False,
) -> None:
    settings = get_settings()
    history: list[dict[str, Any]] = []
    passages = None
    store = None
    if notebook_id:
        store = _store()
        store.ensure(notebook_id, client_id)
        history = store.history(notebook_id, client_id, settings.conversation_turns, query=question)
        if scope != "web_only":
            raw_passages = store.document_passages(notebook_id, client_id)
            if raw_passages:
                if (
                    scope in {"sources_only", "sources_and_web"}
                    and len(raw_passages) <= settings.document_full_read_max_chunks
                ):
                    passages = raw_passages
                elif full_document_read_requested(question):
                    passages = limit_full_document_passages(
                        raw_passages, settings.document_full_read_max_chunks
                    )
                else:
                    passages = rank_markdown_passages(
                        question, raw_passages, settings.document_max_chunks
                    )
    try:
        extra = {"scope_mode": scope} if scope and scope != "auto" else {}
        result = SearchReaderPipeline(settings).answer(
            question,
            session_id=notebook_id,
            conversation_history=history or None,
            document_passages=passages,
            **extra,
        )
    except SearchReaderError as exc:
        print(f"[{exc.stage}] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    payload = result.to_dict()
    if store is not None and notebook_id:
        payload["conversation_id"] = notebook_id
        store.append_turn(notebook_id, client_id, question, payload)
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(result.answer)
    if show_evidence:
        print("\n来源：")
        for source in result.sources:
            print(f"- [{source.source_id}] {source.title}: {source.url}")


def _handle_subcommand(args: argparse.Namespace) -> None:
    settings = get_settings()
    if args.cmd == "ask":
        _run_question(
            " ".join(args.question).strip(),
            notebook_id=args.notebook,
            client_id=args.client_id,
            scope=args.scope,
            as_json=args.json,
            show_evidence=args.show_evidence,
        )
        return

    store = _store()
    if args.cmd == "notebook":
        if args.nb_cmd == "create":
            nb = store.create_notebook(args.client_id, title=args.title, conversation_id=args.id)
            if args.json:
                print(json.dumps(nb, ensure_ascii=False, indent=2))
            else:
                print(f"{nb['id']}\t{nb['title']}")
        elif args.nb_cmd == "list":
            rows = store.list(args.client_id)
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, indent=2))
            else:
                for row in rows:
                    print(
                        f"{row['id']}\t{row['title']}\t资料:{row['document_count']}\t笔记:{row.get('note_count', 0)}"
                    )
        elif args.nb_cmd == "delete":
            deleted = store.delete_conversation(args.notebook_id, args.client_id)
            print("deleted" if deleted else "not_found")
        return

    if args.cmd == "source":
        if args.src_cmd == "add-file":
            path = Path(args.file_path).expanduser().resolve()
            if not path.is_file():
                raise SystemExit(f"文件不存在：{path}")
            store.ensure(args.notebook_id, args.client_id)
            if path.suffix.casefold() == ".pdf":
                b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                doc = store.add_document(
                    args.notebook_id,
                    args.client_id,
                    path.name,
                    "",
                    content_base64=b64,
                    max_bytes=settings.document_max_bytes,
                    chunk_chars=settings.document_chunk_chars,
                    max_pdf_bytes=settings.document_pdf_max_bytes,
                    max_pdf_pages=settings.document_pdf_max_pages,
                )
            else:
                doc = store.add_document(
                    args.notebook_id,
                    args.client_id,
                    path.name,
                    path.read_text(encoding="utf-8"),
                    max_bytes=settings.document_max_bytes,
                    chunk_chars=settings.document_chunk_chars,
                )
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2))
            else:
                print(f"{doc['id']}\t{doc['filename']}\t分块:{doc['chunk_count']}")
        elif args.src_cmd == "add-url":
            normalized = normalize_url(args.url)
            if not normalized:
                raise SystemExit("无效的 HTTP/HTTPS 公开链接")
            hit = fetch_page(SearchHit(title=args.title, url=normalized), settings)
            if hit.error and not hit.content.strip():
                raise SystemExit(f"网页抓取失败：{hit.error}")
            store.ensure(args.notebook_id, args.client_id)
            doc = store.add_web_source(
                args.notebook_id,
                args.client_id,
                url=hit.canonical_url or normalized,
                title=args.title or hit.title or normalized,
                content=hit.content,
                chunk_chars=settings.document_chunk_chars,
                max_bytes=settings.document_max_bytes,
            )
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2))
            else:
                print(f"{doc['id']}\t{doc['filename']}\t分块:{doc['chunk_count']}")
        elif args.src_cmd == "list":
            docs = store.list_documents(args.notebook_id, args.client_id)
            if args.json:
                print(json.dumps(docs, ensure_ascii=False, indent=2))
            else:
                for doc in docs:
                    mark = "✓" if doc.get("enabled", True) else "·"
                    print(f"[{mark}] {doc['id']}\t{doc['source_type']}\t{doc['filename']}\t({doc['chunk_count']} chunks)")
        return

    if args.cmd == "studio":
        store.ensure(args.notebook_id, args.client_id)
        passages = (
            []
            if args.scope == "web_only"
            else store.document_passages(args.notebook_id, args.client_id)
        )
        studio = NotebookStudio(settings)
        try:
            if args.st_cmd == "briefing":
                res = studio.run_briefing(passages, focus=args.focus, scope_mode=args.scope)
            elif args.st_cmd == "matrix":
                dims = [d.strip() for d in args.dimensions.split(",") if d.strip()]
                subjs = [s.strip() for s in args.subjects.split(",") if s.strip()]
                res = studio.run_matrix(
                    passages,
                    dimensions=dims or None,
                    subjects=subjs or None,
                    topic=args.topic,
                    scope_mode=args.scope,
                )
            else:
                draft = args.text
                if not draft and args.file:
                    draft = Path(args.file).expanduser().read_text(encoding="utf-8")
                res = studio.run_fact_check(draft, passages, scope_mode=args.scope)
        except SearchReaderError as exc:
            print(f"[{exc.stage}] {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        finally:
            studio.close()
        if args.save and res.get("answer"):
            res["note"] = store.add_note(
                args.notebook_id,
                args.client_id,
                title=res["title"],
                content=res["answer"],
                kind=res["kind"],
                structured=res.get("structured") or {},
            )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(res["answer"])
        return

    if args.cmd == "note" and args.note_cmd == "list":
        notes = store.list_notes(args.notebook_id, args.client_id)
        if args.export:
            out_path = Path(args.export).expanduser().resolve()
            exported = "\n\n---\n\n".join(
                f"# {n['title']}\n\n{n['content']}" for n in notes
            )
            out_path.write_text(exported + ("\n" if exported else ""), encoding="utf-8")
        if args.json:
            print(json.dumps(notes, ensure_ascii=False, indent=2))
        else:
            for n in notes:
                print(f"{n['id']}\t[{n['kind']}]\t{n['title']}\t({n['updated_at']})")


def main(argv: list[str] | None = None) -> None:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if effective_argv and effective_argv[0] in _SUBCOMMANDS:
        args = _build_subcommand_parser().parse_args(effective_argv)
        _handle_subcommand(args)
        return

    args = build_parser().parse_args(effective_argv)
    question = " ".join(args.question).strip()
    if not question:
        try:
            question = input("问题> ").strip()
        except EOFError:
            question = ""
    if not question:
        raise SystemExit("问题不能为空")
    _run_question(
        question,
        notebook_id=args.notebook,
        client_id=args.client_id,
        scope=args.scope,
        as_json=args.json,
        show_evidence=args.show_evidence,
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rwkv_search_reader import api, cli
from rwkv_search_reader.config import Settings
from rwkv_search_reader.conversations import ConversationStore
from rwkv_search_reader.documents import MarkdownPassage
from rwkv_search_reader.models import DocumentChunk, Evidence, SearchHit, SearchReaderError
from rwkv_search_reader.pipeline import SearchReaderPipeline
from rwkv_search_reader.studio import NotebookStudio, split_verifiable_claims


def test_notebook_store_sources_scoping_and_notes_lifecycle(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "notebooks.sqlite3")
    client_id = "client_nb_owner01"

    nb = store.create_notebook(client_id, title="RWKV 架构调研")
    nb_id = nb["id"]
    assert nb["is_notebook"] is True
    assert store.list(client_id)[0]["title"] == "RWKV 架构调研"

    # Add Markdown, TXT, and Web sources
    doc_md = store.add_document(
        nb_id,
        client_id,
        "arch.md",
        "# 状态演化\n\nRWKV-7 采用动态状态转移机制。\n\n# 复杂度\n\n推理空间复杂度为 O(1)。",
        max_bytes=50_000,
        chunk_chars=600,
    )
    doc_txt = store.add_document(
        nb_id,
        client_id,
        "bench.txt",
        "吞吐实测：32 并发下连续批处理达到 1622 tok/s。",
        max_bytes=50_000,
        chunk_chars=600,
    )
    doc_web = store.add_web_source(
        nb_id,
        client_id,
        url="https://example.org/rwkv-spec",
        title="官方部署规范",
        content="动态加载适配器需确保暂存预算不低于 512 MiB。",
        chunk_chars=600,
    )

    assert doc_md["source_type"] == "markdown"
    assert doc_txt["source_type"] == "text"
    assert doc_web["source_type"] == "web"
    assert doc_web["source_url"] == "https://example.org/rwkv-spec"

    # Read full chunked document for right-pane Source Reader
    full_doc = store.get_document(nb_id, client_id, doc_md["id"])
    assert len(full_doc["chunks"]) == 2
    assert full_doc["chunks"][0]["url"] == f"document://{doc_md['id']}#chunk-1"

    # Toggle enabled flag filters active passages
    assert len(store.document_passages(nb_id, client_id)) == 4
    store.set_document_enabled(nb_id, client_id, doc_md["id"], False)
    active_passages = store.document_passages(nb_id, client_id)
    assert all(p.document_id != doc_md["id"] for p in active_passages)

    # Explicit document_ids overrides checkbox state
    explicit_passages = store.document_passages(
        nb_id, client_id, document_ids=[doc_md["id"]]
    )
    assert len(explicit_passages) == 2
    assert explicit_passages[0].document_id == doc_md["id"]

    # Notes CRUD
    note = store.add_note(
        nb_id,
        client_id,
        title="核心复杂度结论",
        content="空间复杂度恒定 O(1) [S1]",
        kind="briefing",
        structured={"kind": "briefing", "cited_source_ids": ["S1"]},
    )
    assert note["kind"] == "briefing"
    updated_note = store.update_note(
        nb_id, client_id, note["id"], title="更新后的复杂度结论"
    )
    assert updated_note["title"] == "更新后的复杂度结论"

    fetched_nb = store.get(nb_id, client_id)
    assert fetched_nb["document_count"] == 3
    assert fetched_nb["enabled_document_count"] == 2
    assert fetched_nb["note_count"] == 1

    # Rename and delete document / note / notebook
    renamed = store.rename_conversation(nb_id, client_id, "RWKV-7 终版研究本")
    assert renamed["title"] == "RWKV-7 终版研究本"
    assert store.delete_note(nb_id, client_id, note["id"]) is True
    assert store.delete_document(nb_id, client_id, doc_txt["id"]) is True
    assert len(store.list_documents(nb_id, client_id)) == 2
    assert store.delete_conversation(nb_id, client_id) is True
    assert store.list(client_id) == []


def test_pipeline_scope_modes_enforce_closed_book_and_hybrid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(
        Settings(),
        trace_enabled=False,
        trace_directory=tmp_path,
        rwkv_model="test-rwkv",
        deepseek_api_key="dummy-test-key",
        research_plan_enabled=False,
        review_max_rounds=0,
    )
    pipeline = SearchReaderPipeline(settings)

    # 1) sources_only without passages raises clean input error
    with pytest.raises(SearchReaderError) as exc_info:
        pipeline.answer("总结这份文档", document_passages=[], scope_mode="sources_only")
    assert exc_info.value.stage == "input"

    # 2) sources_only with passages NEVER calls web retriever even when question says "联网查询最新官网"
    web_called = False

    def forbidden_web(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal web_called
        web_called = True
        raise AssertionError("web search must not run in sources_only mode")

    monkeypatch.setattr(pipeline.retriever, "run", forbidden_web)
    monkeypatch.setattr(pipeline.retriever, "run_queries", forbidden_web)
    monkeypatch.setattr(
        pipeline.reader,
        "summarize",
        lambda q, chunks, on_progress=None: (
            [
                Evidence(
                    source_id=c.source_id,
                    title=c.title,
                    url=c.url,
                    claim="闭卷核心参数为 65536",
                    quote=c.text,
                )
                for c in chunks
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        pipeline.reader,
        "finalize",
        lambda *_a, **_kw: ("闭卷结论：上下文长度为 65536 [S1]。", []),
    )

    passages = [
        MarkdownPassage("doc_local001", "spec.md", 0, "参数", "上下文窗口长度为 65536。")
    ]
    res_closed = pipeline.answer(
        "请联网查询官网最新的上下文参数",
        document_passages=passages,
        scope_mode="sources_only",
    )
    assert web_called is False
    assert res_closed.retrieval_mode == "document"
    assert "65536" in res_closed.answer

    # 3) sources_and_web combines live web hits AND local document passages
    monkeypatch.setattr(
        pipeline.retriever,
        "run",
        lambda q: (
            [q],
            [SearchHit(title="线上公告", url="https://example.com/news", source_id="S1", content="线上已发布 v3")],
            [DocumentChunk(source_id="S1", title="线上公告", url="https://example.com/news", text="线上已发布 v3")],
            [],
        ),
    )
    res_hybrid = pipeline.answer(
        "对比本地规范与线上发布状态",
        document_passages=passages,
        scope_mode="sources_and_web",
    )
    assert "document" in res_hybrid.retrieval_mode
    assert len(res_hybrid.sources) == 2
    assert {s.provider for s in res_hybrid.sources} == {"", "local-markdown"}


def test_studio_parallel_briefing_matrix_and_fact_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(
        Settings(),
        trace_directory=tmp_path,
        rwkv_model="test-rwkv",
        rwkv_summary_workers=4,
    )
    studio = NotebookStudio(settings)
    passages = [
        MarkdownPassage("doc_a0000001", "EngineA.md", 0, "定位", "EngineA 主打动态多适配器热切换，延迟 18ms。"),
        MarkdownPassage("doc_b0000002", "EngineB.md", 0, "定位", "EngineB 主打离线合并静态高吞吐，延迟 11ms。"),
    ]

    # Briefing
    monkeypatch.setattr(
        studio.reader,
        "summarize",
        lambda goal, chunks, on_progress=None: (
            [
                Evidence(
                    source_id=c.source_id,
                    title=c.title,
                    url=c.url,
                    claim=c.text,
                    quote=c.text,
                )
                for c in chunks
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        studio.reader,
        "_complete",
        lambda prompt, *, max_tokens, stage, observation=None: (
            "## 核心结论摘要\n\n两套引擎分别侧重热切换 [S1] 与静态吞吐 [S2]。"
            if (observation or {}).get("workflow") == "briefing"
            else '{"status":"supported","value":"支持热加载，延迟 18ms","source_ids":["S1"]}'
            if (observation or {}).get("workflow") == "matrix_cell"
            else '{"verdict":"contradicted","explanation":"原文延迟为 18ms 而非 5ms","quote":"延迟 18ms","source_ids":["S1"]}'
        ),
    )

    brief = studio.run_briefing(passages, focus="推理延迟对比")
    assert brief["kind"] == "briefing"
    assert "S1" in brief["structured"]["cited_source_ids"]

    matrix = studio.run_matrix(passages, dimensions=["定位与延迟", "部署约束"])
    assert matrix["kind"] == "matrix"
    assert len(matrix["structured"]["rows"]) == 2
    assert matrix["structured"]["stats"]["total_cells"] == 4
    assert "| **EngineA.md** |" in matrix["answer"]

    claims = split_verifiable_claims(
        "# 草稿标题\n- EngineA 的推理延迟只有 5ms。\n- EngineB 采用离线合并方案。"
    )
    assert len(claims) == 2
    fc = studio.run_fact_check(
        "- EngineA 的推理延迟只有 5ms。\n- EngineB 采用离线合并方案。",
        passages,
    )
    assert fc["kind"] == "fact_check"
    assert fc["structured"]["summary"]["contradicted"] == 2
    studio.close()


def test_api_notebook_endpoints_ssrf_guard_and_cli_subcommands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(
        Settings(),
        trace_directory=tmp_path,
        rwkv_model="test-rwkv",
        document_max_chunks=2,
        document_full_read_max_chunks=8,
    )
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    client = TestClient(api.app)
    cid = "client_api_test99"

    # Create notebook
    r_nb = client.post("/v1/notebooks/create", json={"client_id": cid, "title": "接口测试本"})
    assert r_nb.status_code == 200
    nb_id = r_nb.json()["id"]

    # Upload 3 small chunks -> in sources_only mode, all 3 chunks should pass directly without dropping to 2!
    r_up = client.post(
        "/v1/documents/upload",
        json={
            "client_id": cid,
            "conversation_id": nb_id,
            "filename": "notes.txt",
            "content": "# 第一节\n\n内容一\n\n# 第二节\n\n内容二\n\n# 第三节\n\n内容三",
        },
    )
    assert r_up.status_code == 200
    doc_id = r_up.json()["id"]

    store = api._conversation_store()
    selected_closed = api._select_document_passages(
        store, nb_id, cid, "单点问题", [], scope_mode="sources_only"
    )
    assert len(selected_closed) == 3

    # SSRF guard on /v1/documents/ingest-url must reject loopback/private URLs
    r_ssrf = client.post(
        "/v1/documents/ingest-url",
        json={
            "client_id": cid,
            "conversation_id": nb_id,
            "url": "http://127.0.0.1:8790/healthz",
        },
    )
    assert r_ssrf.status_code == 422

    # Ingest pre-fetched public web source
    r_web = client.post(
        "/v1/documents/ingest-url",
        json={
            "client_id": cid,
            "conversation_id": nb_id,
            "url": "https://example.com/article",
            "title": "外部参考文章",
            "content": "这是一段已经抓取好的公开网页正文，用于固化进研究本。",
        },
    )
    assert r_web.status_code == 200
    assert r_web.json()["source_type"] == "web"

    # Get document chunks
    r_get_doc = client.post(
        "/v1/documents/get",
        json={"client_id": cid, "conversation_id": nb_id, "document_id": doc_id},
    )
    assert r_get_doc.status_code == 200
    assert len(r_get_doc.json()["chunks"]) >= 1

    # Studio stream emits progress + result and auto-saves note
    class FakeStudio:
        def __init__(self) -> None:
            self.reader = type("R", (), {"call_observer": None})()

        def run_briefing(self, passages: Any, *, focus: str = "", scope_mode: str = "", on_progress: Any = None) -> dict[str, Any]:
            if on_progress:
                on_progress("synthesizing", {"message": "正在生成简报", "at_ms": 12})
            if self.reader.call_observer:
                self.reader.call_observer({"call_id": 1, "stage": "finalize", "state": "returned", "elapsed_ms": 25})
            return {
                "request_id": "st_1",
                "kind": "briefing",
                "title": "自动保存的简报",
                "answer": "## 核心结论摘要\n\n测试简报正文 [S1]。",
                "structured": {"kind": "briefing", "cited_source_ids": ["S1"]},
                "sources": [{"source_id": "S1", "title": "notes.txt", "url": f"document://{doc_id}#chunk-1"}],
                "timings_ms": {"total": 30},
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(api, "_new_studio", lambda: FakeStudio())
    r_stream = client.post(
        "/v1/studio/stream",
        json={
            "client_id": cid,
            "conversation_id": nb_id,
            "kind": "briefing",
            "scope_mode": "sources_only",
            "save_note": True,
        },
    )
    assert r_stream.status_code == 200
    sse_events = [
        json.loads(line[5:].strip())
        for line in r_stream.text.splitlines()
        if line.startswith("data:")
    ]
    assert any(ev["type"] == "progress" for ev in sse_events)
    assert any(ev["type"] == "call" for ev in sse_events)
    final_ev = next(ev for ev in sse_events if ev["type"] == "result")
    assert final_ev["result"]["note"]["kind"] == "briefing"

    # CLI subcommands test (create notebook, add file, export notes)
    sample_md = tmp_path / "cli_doc.md"
    sample_md.write_text("# CLI 导入\n\n命令行直接写入资料本。", encoding="utf-8")
    cli.main(["source", "add-file", nb_id, str(sample_md), "--client-id", cid])
    export_md = tmp_path / "exported_notes.md"
    cli.main(["note", "list", nb_id, "--client-id", cid, "--export", str(export_md)])
    assert "测试简报正文" in export_md.read_text(encoding="utf-8")


def test_evidence_first_studio_guards_and_in_notebook_non_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rwkv_search_reader.dsh_agent import (
        format_dsh_notebook_read_output,
        format_dsh_notebook_search_output,
        parse_dsh_output,
    )
    from rwkv_search_reader.studio import _snap_verbatim_quote

    hit_alpha = SearchHit(
        source_id="S1",
        title="Engine-Alpha.md · 规格",
        url="document://eng_a#chunk-1",
        content="# Engine-Alpha\n- 热加载 Adapter 显存开销：固定预留 128 MiB 锁页显存池。\n- 单集群最大分片数（max_shards）：48 个逻辑分片。",
        provider="local-markdown",
        retrieval_point="Engine-Alpha.md",
    )
    # 1) Near-verbatim quote snaps to exact source line & strips synthetic title prefix
    snapped, ok = _snap_verbatim_quote(
        "Engine-Alpha.md · 规格 单集群最大支持 48 个逻辑分片。",
        [hit_alpha],
    )
    assert ok is True
    assert "48 个逻辑分片" in snapped
    assert "Engine-Alpha.md · 规格" not in snapped

    # 2) Claim-echo hallucination (absent from source) is rejected
    echo_q, echo_ok = _snap_verbatim_quote(
        "WAL 默认采用 Zstd 字典压缩算法。",
        [hit_alpha],
        claim="WAL 默认采用 Zstd 字典压缩算法。",
    )
    assert echo_ok is False
    assert echo_q == ""

    # 3) Cross-entity contamination in Matrix is blocked + Claim-echo in Fact-Check is overturned
    settings = replace(
        Settings(),
        trace_enabled=False,
        trace_directory=tmp_path,
        rwkv_model="test-rwkv",
    )
    studio = NotebookStudio(settings)
    passages = [
        MarkdownPassage("eng_a", "Engine-Alpha.md", 0, "规格", "Engine-Alpha 热加载显存 128 MiB。"),
        MarkdownPassage("eng_g", "Engine-Gamma.md", 0, "规格", "Engine-Gamma 仅支持 BF16 全精度。"),
    ]
    monkeypatch.setattr(
        studio.reader,
        "_complete",
        lambda prompt, *, max_tokens, stage, observation=None, thinking_override=None: (
            # Simulate Engine-Gamma mistakenly citing S1 (Engine-Alpha's 128 MiB)
            '{"target":"Engine-Gamma","source_ids":["S1"],"quote":"Engine-Alpha 热加载显存 128 MiB。","value":"128 MiB","status":"supported"}'
            if (observation or {}).get("workflow") == "matrix_cell"
            and (observation or {}).get("subject") == "Engine-Gamma"
            else '{"target":"Engine-Alpha","source_ids":["S1"],"quote":"Engine-Alpha 热加载显存 128 MiB。","value":"128 MiB","status":"supported"}'
            if (observation or {}).get("workflow") == "matrix_cell"
            # Simulate claim-echo hallucination on unmentioned Zstd claim
            else '{"source_ids":["S1"],"quote":"Engine-Gamma 默认开启 Zstd 压缩。","explanation":"原文如此","verdict":"supported"}'
        ),
    )
    mx = studio.run_matrix(
        passages,
        dimensions=["热加载显存"],
        subjects=["Engine-Alpha", "Engine-Gamma"],
    )
    rows_by_subj = {r["subject"]: r["cells"][0] for r in mx["structured"]["rows"]}
    assert rows_by_subj["Engine-Alpha"]["status"] == "supported"
    assert rows_by_subj["Engine-Gamma"]["status"] == "missing"
    assert rows_by_subj["Engine-Gamma"]["source_ids"] == []

    fc = studio.run_fact_check("Engine-Gamma 默认开启 Zstd 压缩。", passages)
    assert fc["structured"]["claims"][0]["verdict"] == "unverified"
    assert fc["structured"]["claims"][0]["quote"] == ""
    studio.close()

    # 4) DSH tool parser recognizes notebook_search & notebook_read
    p_search = parse_dsh_output(
        '<think>check local docs</think><tool_call>{"name":"notebook_search","arguments":{"queries":["Aurora 心跳"]}}</tool_call>',
        thinking=True,
        finish_reason="stop",
        matched_stop="</tool_call>",
    )
    assert p_search["kind"] == "tool" and p_search["name"] == "notebook_search"
    p_read = parse_dsh_output(
        '<think>read S1</think><tool_call>{"name":"notebook_read","arguments":{"source_id":"S1"}}</tool_call>',
        thinking=True,
        finish_reason="stop",
        matched_stop="</tool_call>",
    )
    assert p_read["kind"] == "tool" and p_read["name"] == "notebook_read"

    nb_search_txt = format_dsh_notebook_search_output([hit_alpha])
    assert nb_search_txt.startswith("Local Notebook passages:\n\n[S1 | 本地资料: Engine-Alpha.md]")
    nb_read_txt = format_dsh_notebook_read_output([hit_alpha])
    assert nb_read_txt.startswith("[S1 | 本地资料: Engine-Alpha.md] 标题：Engine-Alpha.md · 规格")

    # 5) Pipeline non-execution translation inside an active Notebook bypasses search & document summarization
    pipe = SearchReaderPipeline(settings)
    monkeypatch.setattr(
        pipe.retriever,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not search web")),
    )
    monkeypatch.setattr(
        pipe.reader,
        "answer_direct",
        lambda q, **_kw: "Please check the latest real-time alerts of Aurora-DB.",
    )
    res_meta = pipe.answer(
        "不要检索也不要解释，只把这句话翻译成英文：请查询 Aurora-DB 最新线上集群的实时监控告警。",
        document_passages=passages,
        scope_mode="auto",
    )
    assert res_meta.retrieval_mode == "direct"
    assert res_meta.queries == []
    assert res_meta.sources == []
    assert "Aurora-DB" in res_meta.answer


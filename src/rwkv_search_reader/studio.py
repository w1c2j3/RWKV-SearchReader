"""Parallel Notebook Studio workflows: Executive Briefing, Comparison Matrix, and Claim Fact-Check."""
from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .config import Settings, get_settings
from .documents import (
    MarkdownPassage,
    limit_full_document_passages,
    rank_markdown_passages,
)
from .models import DocumentChunk, Evidence, SearchHit, SearchReaderError
from .reader import RWKVReader
from .retrieval import Retriever
from .search import create_search_provider

from urllib.parse import urlsplit

_CITATION_RE = re.compile(r"\[S(\d+)\]")
_CLAIM_SPLIT_RE = re.compile(r"(?:[\r\n]+|(?<=[。！？!?；;])\s*)")
_SENTENCE_SPLIT_RE = re.compile(r"(?:[\r\n]+|(?<=[。！？!?.；;])\s+)")
_DEFAULT_MATRIX_DIMENSIONS: tuple[str, ...] = (
    "核心定位与目标",
    "关键机制或参数指标",
    "主要优势与适用场景",
    "局限、风险或前置条件",
)


def source_provenance_tag(hit: SearchHit) -> str:
    """Return explicit provenance tag distinguishing local Notebook docs from external web pages."""

    is_local = hit.provider == "local-markdown" or str(hit.url or "").startswith("document://")
    if is_local:
        label = hit.retrieval_point or hit.title.split("·")[0].strip() or "本地文档"
        return f"{hit.source_id} | 本地资料: {label}"
    host = urlsplit(str(hit.url or "")).hostname or hit.provider or "web"
    return f"{hit.source_id} | 外部网页: {host}"


def format_provenance_sources_block(
    hits: list[SearchHit], *, max_chars_per_hit: int = 1200
) -> str:
    """Shared prefix-cache-friendly `<sources>` block for Studio and v4 dataset synthesis."""

    blocks: list[str] = []
    for h in hits:
        body = (h.content or h.snippet or "").strip()[:max_chars_per_hit]
        blocks.append(
            f"[{source_provenance_tag(h)}] 标题：{h.title}\n{body}"
        )
    return "<sources>\n" + "\n\n".join(blocks) + "\n</sources>"


def build_briefing_prompt(evidence_block: str, goal: str) -> str:
    """Shared byte-exact Executive Briefing prompt (used at serving and v4 synthesis)."""

    return (
        f"{evidence_block}\n\n"
        "任务：你是一名严谨的研究分析员。请严格依据上方 <sources> 中的资料证据，"
        "撰写一份高信息密度的《研究综述简报》。\n"
        f"研读重点：{goal}\n\n"
        "写作规范：\n"
        "1. 包括《核心结论摘要》在内的每一个章节，每一条事实、数字、结论句末都必须附上对应的方括号来源编号，如 [S1] 或 [S1][S3]；严禁漏标首段编号，严禁编造资料未提及的数据或越界编号。\n"
        "2. 注意区分 [本地资料] 与 [外部网页] 的来源属性，若新版本/新纪要覆盖了旧口径，直接写明演进变化，不要用空洞套话。\n"
        "3. 使用清晰的 Markdown 二级标题组织为四个部分：\n"
        "   - `## 核心结论摘要`（3~5 句话直击全局要点，每句句末均须附 [S#] 来源编号）\n"
        "   - `## 关键事实与指标要点`（分条列出具体机制、数字、时间或架构设计，附 [S#]）\n"
        "   - `## 资料间共识与差异`（指出不同资料/版本相互印证之处或口径变更差异，附 [S#]）\n"
        "   - `## 边界条件与待查缺口`（明确现有资料尚未覆盖或需进一步实测验证的细节，附 [S#]）\n\n"
        "请直接输出 Markdown 综述正文："
    )


def build_atomic_matrix_cell_prompt(
    sources_block: str, subject: str, dimension: str
) -> str:
    """RWKV-7 Query-Primed + Evidence-First Causal JSON prompt for parallel Matrix extraction."""

    return (
        f"任务：请严格依据下方 <sources> 中的参考资料，提取目标对象「{subject}」在维度「{dimension}」上的具体事实或参数。\n"
        "规则：\n"
        f"1. 必须核对原文主语是否确属「{subject}」；严禁把其他对象的参数张冠李戴到「{subject}」，严禁猜测或引入外部常识。\n"
        "2. 先从 <sources> 正文中逐字摘录直接证据短句填入 quote，再写出简明结论 value，最后判定 status（supported | partial | missing）。\n"
        f"3. 若 <sources> 完全未提及「{subject}」在「{dimension}」上的信息，必须输出：{{\"source_ids\":[],\"quote\":\"\",\"value\":\"资料未提及\",\"status\":\"missing\"}}；若原文明确写出“不支持/无该功能”，则属明确事实，status 填 \"supported\" 并如实写明不支持。\n\n"
        f"{sources_block}\n\n"
        f"请针对对象「{subject}」的维度「{dimension}」，按顺序只输出一行合法 JSON（键依次为 source_ids, quote, value, status）：\n"
        "JSON："
    )


def build_atomic_fact_check_prompt(sources_block: str, claim: str) -> str:
    """RWKV-7 Query-Primed + Evidence-First Causal JSON prompt for parallel atomic claim verification."""

    return (
        "任务：你是一名严谨的事实核查员。请仅依据下方 <sources> 中的参考资料正文，核查 <claim_to_verify> 中的待核查断言是否属实"
        "（注意：<claim_to_verify> 只是待核实的草稿假设，严禁将其文字当作 <sources> 原文证据）。\n"
        "<claim_to_verify>\n"
        f"{claim}\n"
        "</claim_to_verify>\n\n"
        f"{sources_block}\n\n"
        "判定标准：\n"
        '- "supported"：<sources> 原文明确支持该断言（主体、数字、日期、肯定/否定极性一致；原文额外补充的其他兄弟指标不构成矛盾）；\n'
        '- "contradicted"：<sources> 原文与该断言在同一主体、同一指标的数字、时间、版本或肯定/否定极性上存在直接冲突；\n'
        '- "unverified"：<sources> 未提及该具体事实，或证据不足以证实/证伪（此时 quote 必须填 ""，source_ids 填 []）。\n\n'
        "请按顺序只输出一行合法 JSON（必须先从 <sources> 正文中逐字摘录原句填入 quote，再写一句话比对依据 explanation，最后给出 verdict；键依次为 source_ids, quote, explanation, verdict）：\n"
        "JSON："
    )


def _norm_compact(text: str) -> str:
    return re.sub(r"[\s#*`>·•\-—:：,，。；;（）()\[\]\"']+", "", str(text or "")).casefold()


def _snap_verbatim_quote(
    quote: str, hits: list[SearchHit], *, claim: str = ""
) -> tuple[str, bool]:
    """Clean synthetic headers and snap near-verbatim quotes to exact source substrings."""

    raw_q = " ".join(str(quote or "").split()).strip()
    if not raw_q or not hits:
        return "", False

    # Strip accidental synthetic header prefix like `file.md · Heading # Title - `
    for h in hits:
        if h.title and raw_q.startswith(h.title):
            raw_q = raw_q[len(h.title) :].lstrip(" ·-#")
    raw_q = re.sub(r"^\[S\d+[^\]]*\]\s*(?:标题：[^\n]+\s*)?", "", raw_q).strip()
    if not raw_q:
        return "", False

    # 1) Direct verbatim substring check
    for h in hits:
        body = (h.content or h.snippet or "").strip()
        if raw_q in body:
            return raw_q[:240], True

    norm_q = _norm_compact(raw_q)
    if not norm_q:
        return "", False

    # 2) Line / sentence level snap by normalized character overlap
    candidate_spans: list[str] = []
    for h in hits:
        body = (h.content or h.snippet or "").strip()
        lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        candidate_spans.extend(lines)
        for i in range(len(lines) - 1):
            candidate_spans.append(f"{lines[i]} {lines[i + 1]}")
        for sent in _SENTENCE_SPLIT_RE.split(body):
            s_clean = sent.strip()
            if len(s_clean) >= 6 and not s_clean.startswith("#"):
                candidate_spans.append(s_clean)

    best_span = ""
    best_score = 0.0
    q_bigrams = {norm_q[i : i + 2] for i in range(max(0, len(norm_q) - 1))}
    for span in candidate_spans:
        n_span = _norm_compact(span)
        if not n_span:
            continue
        if norm_q in n_span or n_span in norm_q:
            ratio = min(len(norm_q), len(n_span)) / max(len(norm_q), len(n_span))
            score = 0.85 + 0.15 * ratio
        elif q_bigrams and len(n_span) >= 4:
            s_bigrams = {n_span[i : i + 2] for i in range(len(n_span) - 1)}
            inter = len(q_bigrams & s_bigrams)
            score = inter / max(1, min(len(q_bigrams), len(s_bigrams)))
        else:
            score = 0.0
        if score > best_score:
            best_score = score
            best_span = span

    # 3) Detect claim-echo hallucination: quote copies the unverified claim verbatim AND lacks strong source content match
    norm_claim = _norm_compact(claim)
    if norm_claim and (norm_q == norm_claim or norm_q in norm_claim) and best_score < 0.72:
        return "", False

    if best_span and best_score >= 0.56:
        return best_span[:240], True

    return raw_q[:240], False


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.IGNORECASE)
    if "<think>" in cleaned.casefold():
        pos = cleaned.casefold().find("<think>")
        cleaned = cleaned[:pos]
    return cleaned.strip()


def _extract_json_block(raw: str) -> Any:
    cleaned = _strip_think_tags(raw)
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else cleaned
    for opener, closer in (("{", "}"), ("[", "]")):
        start = candidate.find(opener)
        end = candidate.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1], strict=False)
            except json.JSONDecodeError:
                continue
    return None


def _passages_to_sources(
    passages: list[MarkdownPassage], query: str, start_index: int = 1
) -> tuple[list[SearchHit], list[DocumentChunk]]:
    sources: list[SearchHit] = []
    chunks: list[DocumentChunk] = []
    for offset, passage in enumerate(passages):
        sid = f"S{start_index + offset}"
        score = max(0.15, 1.0 - offset * 0.025)
        sources.append(
            SearchHit(
                source_id=sid,
                title=passage.title,
                url=passage.url,
                content=passage.content,
                snippet=passage.content[:420],
                provider="local-markdown",
                score=score,
                retrieval_point=passage.filename,
                retrieval_query=query,
                canonical_url=passage.source_url,
            )
        )
        chunks.append(
            DocumentChunk(
                source_id=sid,
                title=passage.title,
                url=passage.url,
                text=passage.content,
                score=score,
                chunk_index=passage.ordinal,
                retrieval_point=passage.filename,
                retrieval_query=query,
            )
        )
    return sources, chunks


def split_verifiable_claims(draft_text: str, max_claims: int = 8) -> list[str]:
    """Split a user draft into concrete, non-trivial factual claims for parallel verification."""

    raw = str(draft_text or "").replace("\x00", "").strip()
    if not raw:
        return []
    candidates: list[str] = []
    for part in _CLAIM_SPLIT_RE.split(raw):
        line = re.sub(r"^\s*(?:[-*•]+|\d+[.)、])\s*", "", part).strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        # Skip pure questions or ultra-short headings without factual predicate
        if line.endswith(("？", "?")) or len(line) < 8:
            continue
        if line not in candidates:
            candidates.append(line[:360])
        if len(candidates) >= max_claims:
            break
    if not candidates and len(raw) >= 6:
        candidates.append(" ".join(raw.split())[:360])
    return candidates


def _escape_md_cell(value: str) -> str:
    text = " ".join(str(value or "").replace("|", "\\|").splitlines()).strip()
    return text or "—"


class NotebookStudio:
    """Executes high-throughput parallel research workflows over Notebook sources & live web."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.provider = create_search_provider(self.settings)
        self.retriever = Retriever(self.settings, self.provider)
        self.reader = RWKVReader(self.settings)

    def close(self) -> None:
        try:
            self.provider.session.close()
        except Exception:  # noqa: BLE001
            pass

    def run_briefing(
        self,
        passages: list[MarkdownPassage],
        *,
        focus: str = "",
        scope_mode: str = "sources_only",
        on_progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        request_id = f"studio_{uuid.uuid4().hex[:16]}"
        self.reader.reset_call_records()
        trace: list[dict[str, Any]] = []

        def emit(stage: str, detail: dict[str, Any]) -> None:
            at_ms = round((time.perf_counter() - started) * 1000, 1)
            trace.append({"stage": stage, "at_ms": at_ms, "detail": detail})
            if on_progress:
                on_progress(stage, {**detail, "at_ms": at_ms})

        clean_focus = " ".join(str(focus or "").split()).strip()
        goal = clean_focus or "全面梳理所选资料的核心结论、关键数据指标、共识与分歧及待核实问题"
        sources: list[SearchHit] = []
        chunks: list[DocumentChunk] = []

        if passages and scope_mode != "web_only":
            sampled = (
                rank_markdown_passages(clean_focus, passages, max(8, self.settings.document_full_read_max_chunks))
                if clean_focus
                else limit_full_document_passages(
                    passages, max(8, self.settings.document_full_read_max_chunks)
                )
            )
            doc_sources, doc_chunks = _passages_to_sources(sampled, goal, start_index=1)
            sources.extend(doc_sources)
            chunks.extend(doc_chunks)

        if scope_mode in {"sources_and_web", "web_only"} and clean_focus:
            emit("searching", {"query": clean_focus, "message": "正在检索外部补充资料"})
            try:
                _q, web_sources, web_chunks, _w = self.retriever.run_queries(
                    [clean_focus],
                    question=goal,
                    start_index=len(sources) + 1,
                )
                sources.extend(web_sources)
                chunks.extend(web_chunks)
            except SearchReaderError:
                if not chunks:
                    raise

        if not chunks:
            raise SearchReaderError(
                "input",
                "请先在左侧添加或勾选至少一份资料，或在联网模式下输入综述主题。",
            )

        emit(
            "sources_found",
            {
                "source_count": len(chunks),
                "message": f"已锁定 {len(chunks)} 个资料片段，正在启动 RWKV 并发研读",
                "sources": [
                    {"source_id": s.source_id, "title": s.title, "url": s.url}
                    for s in sources
                ],
            },
        )
        evidence, warnings = self.reader.summarize(goal, chunks, on_progress=emit)

        emit("synthesizing", {"message": "正在汇总多源证据并生成结构化综述简报"})
        hit_by_id = {s.source_id: s for s in sources}
        evidence_lines: list[str] = []
        for ev in evidence[:18]:
            src_hit = hit_by_id.get(ev.source_id)
            tag = source_provenance_tag(src_hit) if src_hit is not None else ev.source_id
            evidence_lines.append(
                f"[{tag}] 标题：{ev.title}\n摘录要点：{ev.claim}\n原文片段：{ev.quote[:900]}"
            )
        evidence_block = "<sources>\n" + "\n\n".join(evidence_lines) + "\n</sources>"
        prompt = build_briefing_prompt(evidence_block, goal)
        raw_md = self.reader._complete(
            prompt,
            max_tokens=min(2048, max(1024, self.settings.rwkv_max_tokens)),
            stage="finalize",
            observation={"workflow": "briefing", "source_count": len(evidence)},
        )
        markdown = _strip_think_tags(raw_md)
        cited = sorted(
            {f"S{m}" for m in _CITATION_RE.findall(markdown)},
            key=lambda s: int(s[1:]),
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        emit("completed", {"duration_ms": duration_ms})
        title = f"综述简报：{clean_focus[:36]}" if clean_focus else "资料库全局综述简报"
        return {
            "request_id": request_id,
            "kind": "briefing",
            "title": title,
            "answer": markdown,
            "structured": {
                "kind": "briefing",
                "focus": goal,
                "cited_source_ids": cited,
                "document_count": len({p.document_id for p in passages}),
                "chunk_count": len(chunks),
            },
            "sources": [s.__dict__ if hasattr(s, "__dict__") else {
                "source_id": s.source_id,
                "title": s.title,
                "url": s.url,
                "content": s.content[:2400],
                "snippet": s.snippet,
                "provider": s.provider,
                "canonical_url": s.canonical_url,
            } for s in sources],
            "warnings": warnings,
            "timings_ms": {"total": duration_ms},
            "trace": trace,
            "model_calls": self.reader.call_records(),
        }

    def run_matrix(
        self,
        passages: list[MarkdownPassage],
        *,
        dimensions: list[str] | None = None,
        subjects: list[str] | None = None,
        topic: str = "",
        scope_mode: str = "sources_only",
        on_progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        request_id = f"studio_{uuid.uuid4().hex[:16]}"
        self.reader.reset_call_records()
        trace: list[dict[str, Any]] = []

        def emit(stage: str, detail: dict[str, Any]) -> None:
            at_ms = round((time.perf_counter() - started) * 1000, 1)
            trace.append({"stage": stage, "at_ms": at_ms, "detail": detail})
            if on_progress:
                on_progress(stage, {**detail, "at_ms": at_ms})

        clean_dims = [
            " ".join(str(d).split()).strip()[:48]
            for d in (dimensions or [])
            if str(d or "").strip()
        ][:6]
        if not clean_dims:
            clean_dims = list(_DEFAULT_MATRIX_DIMENSIONS)

        clean_subjects = [
            " ".join(str(s).split()).strip()[:64]
            for s in (subjects or [])
            if str(s or "").strip()
        ][:8]

        sources: list[SearchHit] = []
        subject_passages: list[tuple[str, list[SearchHit]]] = []

        if passages and scope_mode != "web_only":
            by_doc: dict[str, list[MarkdownPassage]] = {}
            doc_names: dict[str, str] = {}
            for p in passages:
                by_doc.setdefault(p.document_id, []).append(p)
                doc_names[p.document_id] = p.filename

            if clean_subjects:
                doc_hits, _ = _passages_to_sources(
                    limit_full_document_passages(passages, 18),
                    topic or "对比矩阵",
                    start_index=1,
                )
                sources.extend(doc_hits)
                for subj in clean_subjects:
                    ranked_p = rank_markdown_passages(subj, passages, 4)
                    hit_by_url = {h.url: h for h in sources}
                    subj_hits: list[SearchHit] = []
                    for rp in ranked_p:
                        existing = hit_by_url.get(rp.url)
                        if existing is None:
                            new_hits, _ = _passages_to_sources([rp], subj, start_index=len(sources) + 1)
                            sources.extend(new_hits)
                            hit_by_url[rp.url] = new_hits[0]
                            existing = new_hits[0]
                        subj_hits.append(existing)
                    subject_passages.append((subj, subj_hits))
            else:
                for doc_id, doc_rows in list(by_doc.items())[:8]:
                    sampled = limit_full_document_passages(doc_rows, 4)
                    doc_hits, _ = _passages_to_sources(
                        sampled, doc_names[doc_id], start_index=len(sources) + 1
                    )
                    sources.extend(doc_hits)
                    subject_passages.append((doc_names[doc_id], doc_hits))

        if scope_mode in {"sources_and_web", "web_only"} and (clean_subjects or topic):
            target_subjects = clean_subjects or [topic.strip()]
            queries = [f"{s} {' '.join(clean_dims[:2])}".strip()[:120] for s in target_subjects if s]
            if queries:
                emit("searching", {"queries": queries, "message": "正在检索各对比对象的外部资料"})
                _q, web_sources, _wc, _w = self.retriever.run_queries(
                    queries,
                    question=topic or "对比分析",
                    start_index=len(sources) + 1,
                )
                sources.extend(web_sources)
                if not subject_passages:
                    for subj in target_subjects:
                        matched = [
                            ws
                            for ws in web_sources
                            if subj.casefold() in f"{ws.title} {ws.content} {ws.retrieval_query}".casefold()
                        ] or web_sources[:3]
                        subject_passages.append((subj, matched[:4]))
                else:
                    subject_passages = [
                        (subj, [*hits, *web_sources[:2]])
                        for subj, hits in subject_passages
                    ]

        if not subject_passages:
            raise SearchReaderError(
                "input",
                "生成对比矩阵需要至少勾选一份本地资料，或在联网模式下指定对比对象。",
            )

        total_cells = len(subject_passages) * len(clean_dims)
        emit(
            "matrix_extracting",
            {
                "subject_count": len(subject_passages),
                "dimension_count": len(clean_dims),
                "total_cells": total_cells,
                "message": f"正在并发抽取 {len(subject_passages)} 个对象 × {len(clean_dims)} 个维度（共 {total_cells} 个单元）",
            },
        )

        all_subject_names = [s for s, _ in subject_passages]
        source_by_id = {s.source_id: s for s in sources}

        def _hit_belongs_exclusively_to_sibling(hit: SearchHit, target_subj: str) -> bool:
            if len(all_subject_names) < 2:
                return False
            hay = f"{hit.title}\n{hit.retrieval_point}\n{hit.content or hit.snippet}".casefold()
            t_low = target_subj.casefold()
            t_stem = re.sub(r"\.(?:md|txt|pdf)$", "", t_low)
            if t_low in hay or (len(t_stem) >= 3 and t_stem in hay):
                return False
            for other in all_subject_names:
                if other == target_subj:
                    continue
                o_low = other.casefold()
                o_stem = re.sub(r"\.(?:md|txt|pdf)$", "", o_low)
                if o_low in hay or (len(o_stem) >= 3 and o_stem in hay):
                    return True
            return False

        def extract_cell(subj: str, dim: str, hits: list[SearchHit]) -> dict[str, Any]:
            filtered_hits = [
                h for h in hits if not _hit_belongs_exclusively_to_sibling(h, subj)
            ] or hits[:2]
            cell_hits = filtered_hits[:4]
            valid_ids = {h.source_id for h in cell_hits}
            sources_block = format_provenance_sources_block(cell_hits, max_chars_per_hit=1100)
            prompt = build_atomic_matrix_cell_prompt(sources_block, subj, dim)
            try:
                raw = self.reader._complete(
                    prompt,
                    max_tokens=360,
                    stage="summarize",
                    observation={"workflow": "matrix_cell", "subject": subj, "dimension": dim},
                )
            except SearchReaderError:
                return {
                    "dimension": dim,
                    "status": "missing",
                    "value": "提取超时或不可用",
                    "source_ids": [],
                }
            parsed = _extract_json_block(raw)
            if isinstance(parsed, dict):
                status = str(parsed.get("status") or "missing").strip().casefold()
                if status not in {"supported", "partial", "missing"}:
                    status = "partial"
                val = " ".join(str(parsed.get("value") or "").split()).strip()[:160]
                raw_sids = parsed.get("source_ids") or []
                norm_raw_sids = [
                    str(sid).strip().upper()
                    for sid in (raw_sids if isinstance(raw_sids, list) else [])
                    if str(sid).strip()
                ]
                # Guard against cross-entity contamination (citing only a sibling entity's doc that never mentions subj)
                if norm_raw_sids and all(
                    sid in source_by_id and _hit_belongs_exclusively_to_sibling(source_by_id[sid], subj)
                    for sid in norm_raw_sids
                ):
                    return {
                        "dimension": dim,
                        "status": "missing",
                        "value": "资料未提及",
                        "source_ids": [],
                    }
                sids = [sid for sid in norm_raw_sids if sid in valid_ids]
                if status != "missing" and not sids and cell_hits:
                    inline = [f"S{m}" for m in _CITATION_RE.findall(val) if f"S{m}" in valid_ids]
                    sids = inline or ([cell_hits[0].source_id] if val and "未提及" not in val else [])
                if status == "missing" or not val or "未提及" in val:
                    status = "missing"
                    val = "资料未提及"
                    sids = []
                return {
                    "dimension": dim,
                    "status": status,
                    "value": val,
                    "source_ids": list(dict.fromkeys(sids)),
                }
            cleaned_fallback = " ".join(_strip_think_tags(raw).split()).strip()[:140]
            if not cleaned_fallback or "未提及" in cleaned_fallback:
                return {"dimension": dim, "status": "missing", "value": "资料未提及", "source_ids": []}
            return {
                "dimension": dim,
                "status": "partial",
                "value": cleaned_fallback,
                "source_ids": [hits[0].source_id] if hits else [],
            }

        workers = max(1, min(self.settings.rwkv_summary_workers, total_cells))
        cell_results: dict[tuple[int, int], dict[str, Any]] = {}
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(extract_cell, subj, dim, hits): (r_idx, d_idx, subj, dim)
                for r_idx, (subj, hits) in enumerate(subject_passages)
                for d_idx, dim in enumerate(clean_dims)
            }
            for fut in as_completed(futures):
                r_idx, d_idx, subj, dim = futures[fut]
                cell = fut.result()
                cell_results[(r_idx, d_idx)] = cell
                completed += 1
                emit(
                    "matrix_cell_ready",
                    {
                        "completed": completed,
                        "total": total_cells,
                        "subject": subj,
                        "dimension": dim,
                        "status": cell["status"],
                        "message": f"已完成单元 ({completed}/{total_cells})：{subj} · {dim}",
                    },
                )

        rows: list[dict[str, Any]] = []
        for r_idx, (subj, _hits) in enumerate(subject_passages):
            row_cells = [
                cell_results[(r_idx, d_idx)] for d_idx in range(len(clean_dims))
            ]
            rows.append({"subject": subj, "cells": row_cells})

        # Build clean Markdown table + key takeaways
        header = "| 对比对象 | " + " | ".join(_escape_md_cell(d) for d in clean_dims) + " |"
        divider = "| --- | " + " | ".join("---" for _ in clean_dims) + " |"
        table_lines = [header, divider]
        for row in rows:
            rendered_cells: list[str] = []
            for cell in row["cells"]:
                cites = "".join(f"[{sid}]" for sid in cell["source_ids"])
                val = _escape_md_cell(cell["value"])
                rendered_cells.append(f"{val} {cites}".strip() if cites else val)
            table_lines.append(
                f"| **{_escape_md_cell(row['subject'])}** | "
                + " | ".join(rendered_cells)
                + " |"
            )

        supported_count = sum(
            1 for r in rows for c in r["cells"] if c["status"] == "supported"
        )
        missing_count = sum(
            1 for r in rows for c in r["cells"] if c["status"] == "missing"
        )
        markdown = (
            f"## 多维对比矩阵\n\n"
            + "\n".join(table_lines)
            + f"\n\n> 共并发核验 **{total_cells}** 个对比单元：其中 **{supported_count}** 项获得明确原文支撑，"
            f"**{missing_count}** 项在所选资料中未直接提及。"
        )

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        emit("completed", {"duration_ms": duration_ms})
        title = (
            f"对比矩阵：{topic[:32]}"
            if topic.strip()
            else f"多源对比矩阵（{len(rows)} 项对象 × {len(clean_dims)} 维度）"
        )
        return {
            "request_id": request_id,
            "kind": "matrix",
            "title": title,
            "answer": markdown,
            "structured": {
                "kind": "matrix",
                "dimensions": clean_dims,
                "rows": rows,
                "stats": {
                    "total_cells": total_cells,
                    "supported": supported_count,
                    "missing": missing_count,
                },
            },
            "sources": [
                {
                    "source_id": s.source_id,
                    "title": s.title,
                    "url": s.url,
                    "content": (s.content or s.snippet)[:2400],
                    "snippet": s.snippet,
                    "provider": s.provider,
                    "canonical_url": s.canonical_url,
                }
                for s in sources
            ],
            "warnings": [],
            "timings_ms": {"total": duration_ms},
            "trace": trace,
            "model_calls": self.reader.call_records(),
        }

    def run_fact_check(
        self,
        draft_text: str,
        passages: list[MarkdownPassage],
        *,
        scope_mode: str = "sources_only",
        max_claims: int = 8,
        on_progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        request_id = f"studio_{uuid.uuid4().hex[:16]}"
        self.reader.reset_call_records()
        trace: list[dict[str, Any]] = []

        def emit(stage: str, detail: dict[str, Any]) -> None:
            at_ms = round((time.perf_counter() - started) * 1000, 1)
            trace.append({"stage": stage, "at_ms": at_ms, "detail": detail})
            if on_progress:
                on_progress(stage, {**detail, "at_ms": at_ms})

        claims = split_verifiable_claims(draft_text, max_claims=max(1, min(12, max_claims)))
        if not claims:
            raise SearchReaderError("input", "请输入需要核查的陈述、段落或草稿正文。")
        if scope_mode == "sources_only" and not passages:
            raise SearchReaderError(
                "input",
                "当前为「仅选中资料」闭卷核查模式，请先在左侧添加或勾选参考资料，或切换为联网核查。",
            )

        emit(
            "claims_extracted",
            {
                "claim_count": len(claims),
                "claims": claims,
                "message": f"已拆解出 {len(claims)} 条待核查断言，正在检索证据并并发核验",
            },
        )

        # Deduplicate sources across all claims with deterministic [S#] numbering
        sources: list[SearchHit] = []
        source_by_url: dict[str, SearchHit] = {}
        claim_evidence_map: list[list[SearchHit]] = []

        for claim in claims:
            matched_hits: list[SearchHit] = []
            if passages and scope_mode != "web_only":
                top_passages = rank_markdown_passages(claim, passages, 3)
                for tp in top_passages:
                    hit = source_by_url.get(tp.url)
                    if hit is None:
                        new_hits, _ = _passages_to_sources(
                            [tp], claim, start_index=len(sources) + 1
                        )
                        hit = new_hits[0]
                        sources.append(hit)
                        source_by_url[tp.url] = hit
                    matched_hits.append(hit)

            if scope_mode in {"sources_and_web", "web_only"}:
                try:
                    _q, web_hits, _wc, _w = self.retriever.run_queries(
                        [claim[:110]],
                        question=claim,
                        start_index=len(sources) + 1,
                    )
                    for wh in web_hits[:2]:
                        existing = source_by_url.get(wh.url)
                        if existing is None:
                            wh.source_id = f"S{len(sources) + 1}"
                            sources.append(wh)
                            source_by_url[wh.url] = wh
                            existing = wh
                        matched_hits.append(existing)
                except SearchReaderError:
                    pass
            claim_evidence_map.append(matched_hits)

        fc_hit_by_id = {s.source_id: s for s in sources}

        def verify_one(idx: int, claim: str, hits: list[SearchHit]) -> dict[str, Any]:
            active_hits = hits[:4] if hits else sources[:4]
            if not active_hits:
                return {
                    "index": idx + 1,
                    "claim": claim,
                    "verdict": "unverified",
                    "explanation": "未检索到与该断言相关的参考资料。",
                    "quote": "",
                    "source_ids": [],
                }
            valid_ids = {h.source_id for h in active_hits}
            sources_block = format_provenance_sources_block(active_hits, max_chars_per_hit=1100)
            prompt = build_atomic_fact_check_prompt(sources_block, claim)
            try:
                raw = self.reader._complete(
                    prompt,
                    max_tokens=768,
                    stage="branch_finalize",
                    observation={"workflow": "fact_check", "claim_index": idx + 1},
                )
            except SearchReaderError:
                return {
                    "index": idx + 1,
                    "claim": claim,
                    "verdict": "unverified",
                    "explanation": "模型核查调用超时或不可用。",
                    "quote": "",
                    "source_ids": [],
                }
            parsed = _extract_json_block(raw)
            if isinstance(parsed, dict):
                verdict = str(parsed.get("verdict") or "unverified").strip().casefold()
                if verdict not in {"supported", "contradicted", "unverified"}:
                    verdict = "unverified"
                explanation = " ".join(str(parsed.get("explanation") or "").split()).strip()[:200]
                raw_quote = " ".join(str(parsed.get("quote") or "").split()).strip()[:240]
                raw_sids = parsed.get("source_ids") or []
                sids = [
                    str(sid).strip().upper()
                    for sid in (raw_sids if isinstance(raw_sids, list) else [])
                    if str(sid).strip().upper() in valid_ids
                ]
                cited_hits = [fc_hit_by_id[sid] for sid in sids if sid in fc_hit_by_id] or active_hits
                snapped_quote, quote_verified = _snap_verbatim_quote(
                    raw_quote, cited_hits, claim=claim
                )
                # Guard against claim-echo hallucination (copying <claim_to_verify> into quote when absent from <sources>)
                if (
                    raw_quote
                    and not quote_verified
                    and not snapped_quote
                    and verdict == "supported"
                ):
                    verdict = "unverified"
                    explanation = "参考资料中未检索到支持该断言的原文依据。"
                    sids = []
                if verdict == "unverified":
                    snapped_quote = ""
                    sids = []
                elif verdict in {"supported", "contradicted"} and not sids and hits:
                    sids = [hits[0].source_id]
                return {
                    "index": idx + 1,
                    "claim": claim,
                    "verdict": verdict,
                    "explanation": explanation or "已完成证据比对。",
                    "quote": snapped_quote,
                    "source_ids": list(dict.fromkeys(sids)),
                }
            return {
                "index": idx + 1,
                "claim": claim,
                "verdict": "unverified",
                "explanation": " ".join(_strip_think_tags(raw).split()).strip()[:160] or "未能解析核查结论。",
                "quote": "",
                "source_ids": [],
            }

        workers = max(1, min(self.settings.rwkv_summary_workers, len(claims)))
        results_by_idx: dict[int, dict[str, Any]] = {}
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(verify_one, idx, claim, claim_evidence_map[idx]): (idx, claim)
                for idx, claim in enumerate(claims)
            }
            for fut in as_completed(futures):
                idx, claim = futures[fut]
                item = fut.result()
                results_by_idx[idx] = item
                completed += 1
                emit(
                    "claim_verified",
                    {
                        "completed": completed,
                        "total": len(claims),
                        "index": idx + 1,
                        "verdict": item["verdict"],
                        "claim": claim[:80],
                        "message": f"已核查 ({completed}/{len(claims)})：{claim[:42]}",
                    },
                )

        ordered = [results_by_idx[i] for i in range(len(claims))]
        counts = {
            "supported": sum(1 for item in ordered if item["verdict"] == "supported"),
            "contradicted": sum(1 for item in ordered if item["verdict"] == "contradicted"),
            "unverified": sum(1 for item in ordered if item["verdict"] == "unverified"),
        }
        badge_map = {
            "supported": "已证实",
            "contradicted": "存在偏差/矛盾",
            "unverified": "资料未提及",
        }
        md_lines = [
            "## 事实与口径核查报告",
            "",
            f"- 共核查 **{len(ordered)}** 条断言：**{counts['supported']}** 条已证实 · "
            f"**{counts['contradicted']}** 条存在矛盾 · **{counts['unverified']}** 条缺乏直接依据",
            "",
        ]
        for item in ordered:
            cites = "".join(f"[{sid}]" for sid in item["source_ids"])
            label = badge_map.get(item["verdict"], "待核实")
            md_lines.append(f"### {item['index']}. 【{label}】{item['claim']}")
            md_lines.append(f"- **核查结论**：{item['explanation']} {cites}".rstrip())
            if item["quote"]:
                md_lines.append(f"- **原文证据**：> {item['quote']} {cites}".rstrip())
            md_lines.append("")

        markdown = "\n".join(md_lines).strip()
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        emit("completed", {"duration_ms": duration_ms})
        return {
            "request_id": request_id,
            "kind": "fact_check",
            "title": f"事实核查：{claims[0][:30]}",
            "answer": markdown,
            "structured": {
                "kind": "fact_check",
                "summary": counts,
                "claims": ordered,
            },
            "sources": [
                {
                    "source_id": s.source_id,
                    "title": s.title,
                    "url": s.url,
                    "content": (s.content or s.snippet)[:2400],
                    "snippet": s.snippet,
                    "provider": s.provider,
                    "canonical_url": s.canonical_url,
                }
                for s in sources
            ],
            "warnings": [],
            "timings_ms": {"total": duration_ms},
            "trace": trace,
            "model_calls": self.reader.call_records(),
        }

from __future__ import annotations

import ipaddress
import re
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urldefrag, urljoin, urlparse

import requests
from requests.compat import chardet

from .config import Settings
from .models import DocumentChunk, SearchHit, SearchReaderError
from .search import SearchProvider

_SKIP_TAGS = {
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "template",
    "nav",
    "footer",
}


class _ReadableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._title_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        name = tag.casefold()
        if name in _SKIP_TAGS:
            self._skip_depth += 1
        if name == "title":
            self._title_depth += 1
        if not self._skip_depth and name in {
            "p",
            "div",
            "article",
            "main",
            "section",
            "li",
            "tr",
            "h1",
            "h2",
            "h3",
        }:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        name = tag.casefold()
        if name in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        if name == "title" and self._title_depth:
            self._title_depth -= 1
        if not self._skip_depth and name in {
            "p",
            "div",
            "article",
            "main",
            "section",
            "li",
            "tr",
        }:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        value = " ".join(data.split())
        if not value:
            return
        if self._title_depth:
            self.title_parts.append(value)
        self.parts.append(value + " ")

    def text(self) -> str:
        paragraphs = [
            " ".join(item.split()) for item in "".join(self.parts).splitlines()
        ]
        return "\n".join(item for item in paragraphs if len(item) >= 20)


_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_CGNAT_V4 = ipaddress.ip_network("100.64.0.0/10")


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            return _is_public_ip(ip.sixtofour)
        if ip.teredo is not None:
            return _is_public_ip(ip.teredo[1])
        if ip in _NAT64_WELL_KNOWN or ip in _NAT64_LOCAL:
            return False
    elif ip in _CGNAT_V4:
        return False
    return bool(
        ip.is_global
        and not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    )


def normalize_url(value: str) -> str:
    url, _ = urldefrag(str(value or "").strip())
    parsed = urlparse(url)
    try:
        port = parsed.port
    except ValueError:
        return ""
    if (
        parsed.scheme.casefold() not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or "@" in parsed.netloc
        or (port is not None and not (1 <= port <= 65535))
    ):
        return ""
    return parsed._replace(
        scheme=parsed.scheme.casefold(), netloc=parsed.netloc.casefold()
    ).geturl()


def assert_public_http_url(url: str) -> None:
    """Reject non-HTTP(S) schemes and local/private/NAT64/multicast destinations."""

    parsed = urlparse(str(url or "").strip())
    if parsed.scheme.casefold() not in {"http", "https"}:
        raise ValueError("only http and https URLs are allowed")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid URL port") from exc
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise ValueError("userinfo in URL is not allowed")
    host = (parsed.hostname or "").strip().casefold()
    if not host or host in {"localhost", "localhost.localdomain"} or host.endswith(
        (".local", ".internal", ".localhost")
    ):
        raise ValueError("local destinations are not allowed")
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise ValueError("private or non-global destinations are not allowed")
        return
    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(
                host, port or (443 if parsed.scheme.casefold() == "https" else 80), type=socket.SOCK_STREAM
            )
        }
    except socket.gaierror as exc:
        raise ValueError(f"cannot resolve host: {host}") from exc
    if not addresses:
        raise ValueError(f"cannot resolve host: {host}")
    for address in addresses:
        if not _is_public_ip(ipaddress.ip_address(address)):
            raise ValueError("private or non-global destinations are not allowed")


def _assert_public_destination(url: str) -> None:
    assert_public_http_url(url)


def fetch_page(hit: SearchHit, settings: Settings) -> SearchHit:
    """Fallback page fetcher for providers that only return short snippets."""

    if hit.content.strip():
        return hit
    try:
        target = hit.url
        response: requests.Response | None = None
        for _ in range(5):
            _assert_public_destination(target)
            response = requests.get(
                target,
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) RWKV-SearchReader/0.1",
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
                    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                },
                timeout=(5, settings.request_timeout_seconds),
                allow_redirects=False,
                stream=True,
                proxies={"http": None, "https": None},
            )
            if response.is_redirect or response.is_permanent_redirect:
                location = str(response.headers.get("Location") or "").strip()
                response.close()
                target = normalize_url(urljoin(target, location))
                if not target:
                    raise ValueError("redirect target is not a valid HTTP URL")
                continue
            break
        else:
            raise ValueError("too many redirects")
        if response is None:
            raise ValueError("page request did not return a response")
        with response:
            response.raise_for_status()
            content_type = str(response.headers.get("Content-Type") or "").casefold()
            if "pdf" in content_type or (
                content_type
                and not any(
                    value in content_type for value in ("text/", "html", "xml", "json")
                )
            ):
                raise ValueError(
                    f"unsupported content type: {content_type or 'unknown'}"
                )
            raw = bytearray()
            for block in response.iter_content(chunk_size=65536):
                raw.extend(block)
                if len(raw) >= 1_500_000:
                    break
            encoding = response.encoding
            if not encoding or encoding.casefold() in {"iso-8859-1", "latin-1"}:
                encoding = chardet.detect(bytes(raw)).get("encoding") or "utf-8"
            text = bytes(raw).decode(encoding, errors="replace")
            if "html" in content_type or "<html" in text[:1000].casefold():
                parser = _ReadableTextParser()
                parser.feed(text)
                hit.content = parser.text()[:120_000]
                if not hit.title and parser.title_parts:
                    hit.title = " ".join(parser.title_parts)[:300]
            else:
                hit.content = text[:120_000]
            hit.content_markdown = hit.content
            hit.content_status = "fetched" if hit.content.strip() else "snippet_only"
            hit.canonical_url = target
    except (requests.RequestException, ValueError, OSError) as exc:
        hit.error = f"{type(exc).__name__}: {exc}"[:400]
    return hit


def _terms(value: str) -> set[str]:
    lowered = str(value or "").casefold()
    terms = set(re.findall(r"[a-z][a-z0-9_+.-]{1,}", lowered))
    for segment in re.findall(r"[\u3400-\u9fff]{2,}", lowered):
        if len(segment) <= 4:
            terms.add(segment)
        terms.update(segment[index : index + 2] for index in range(len(segment) - 1))
    ignored = {
        "the",
        "and",
        "for",
        "with",
        "what",
        "which",
        "怎么",
        "什么",
        "是否",
        "如何",
    }
    return {term for term in terms if term not in ignored}


def _source_adjustment(question: str, url: str) -> float:
    host = (urlparse(url).hostname or "").casefold().removeprefix("www.")
    explicit_domains = re.findall(
        r"(?<![@\w])((?:[a-z0-9-]+\.)+[a-z]{2,})(?![\w])",
        question.casefold(),
    )
    if any(host == domain or host.endswith(f".{domain}") for domain in explicit_domains):
        return 18.0
    official_requested = any(
        marker in question.casefold()
        for marker in ("官方", "官网", "official", "原始论文", "政府")
    )
    low_authority = (
        "csdn.net",
        "juejin.cn",
        "zhihu.com",
        "medium.com",
        "reddit.com",
        "quora.com",
    )
    if official_requested and any(
        host == domain or host.endswith(f".{domain}") for domain in low_authority
    ):
        return -7.0
    if host.endswith((".gov", ".gov.cn", ".edu")):
        return 3.0
    return 0.0


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    clean = re.sub(r"\n{3,}", "\n\n", str(text or "")).strip()
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + size)
        if end < len(clean):
            boundary_floor = start + int(size * 0.6)
            boundaries = [
                clean.rfind(marker, boundary_floor, end)
                for marker in ("\n\n", "\n", "。", "！", "？", ". ", "! ", "? ")
            ]
            boundary = max(boundaries)
            if boundary >= boundary_floor:
                end = boundary + 1
        value = clean[start:end].strip()
        if value:
            chunks.append(value)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def rank_chunks(
    question: str, hits: list[SearchHit], settings: Settings
) -> list[DocumentChunk]:
    """Fallback ranking for providers whose result snippets are not reader-ready."""

    query_terms = _terms(question)
    chunks: list[DocumentChunk] = []
    for source_index, hit in enumerate(hits, start=1):
        body = hit.content.strip() or hit.snippet.strip()
        for chunk_index, text in enumerate(
            chunk_text(body, settings.chunk_chars, settings.chunk_overlap_chars)
        ):
            terms = _terms(text)
            overlap = len(query_terms & terms)
            coverage = overlap / max(1, len(query_terms))
            title_overlap = len(query_terms & _terms(hit.title))
            score = (
                coverage * 10.0
                + title_overlap * 1.5
                + float(hit.score or 0.0)
                + _source_adjustment(question, hit.url)
            )
            chunks.append(
                DocumentChunk(
                    source_id=hit.source_id or f"S{source_index}",
                    title=hit.title,
                    url=hit.url,
                    text=text,
                    score=round(score, 4),
                    chunk_index=chunk_index,
                    published_date=hit.published_date,
                    retrieval_point=hit.retrieval_point,
                    retrieval_query=hit.retrieval_query,
                    authority=hit.authority,
                )
            )
    chunks.sort(
        key=lambda item: (-item.score, int(item.source_id[1:]), item.chunk_index)
    )
    return chunks


def _focus_direct_url_content(content: str, question: str, max_chars: int) -> str:
    """Keep page overview plus the most relevant reference sections in document order."""

    if len(content) <= max_chars or max_chars < 1000:
        return content[:max_chars]
    header_budget = min(2400, max_chars // 4)
    header = content[:header_budget]
    remainder = content[header_budget:]
    block_size = 1800
    blocks: list[tuple[int, float, str]] = []
    q_terms = _terms(question)
    q_tokens = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_.()]{1,}", question.casefold()))
    for idx, start in enumerate(range(0, len(remainder), block_size)):
        piece = remainder[start : start + block_size]
        if not piece.strip():
            continue
        p_lower = piece.casefold()
        token_hits = sum(3.0 for tok in q_tokens if tok in p_lower)
        func_hits = (
            4.0
            if re.search(r"\b(?:dump|dumps|load|loads|join|joinpath)\s*\(", piece)
            else 0.0
        )
        overlap = len(q_terms & _terms(piece))
        blocks.append((idx, token_hits + func_hits + overlap, piece))
    ranked = sorted(blocks, key=lambda item: (-item[1], item[0]))
    chosen: list[tuple[int, str]] = []
    used = len(header) + 2
    for idx, _score, piece in ranked:
        if used >= max_chars:
            break
        take = piece[: max(0, max_chars - used - 2)]
        if take:
            chosen.append((idx, take))
            used += len(take) + 2
    chosen.sort(key=lambda item: item[0])
    combined = "\n\n".join([header, *(piece for _idx, piece in chosen)])
    return combined[:max_chars]


def provider_materials(hits: list[SearchHit]) -> list[DocumentChunk]:
    """Preserve a provider's query-ranked result order and material boundaries."""

    return [
        DocumentChunk(
            source_id=hit.source_id or f"S{source_index}",
            title=hit.title,
            url=hit.url,
            text=hit.content.strip() or hit.snippet.strip(),
            score=float(hit.score or 0.0),
            chunk_index=0,
            published_date=hit.published_date,
            retrieval_point=hit.retrieval_point,
            retrieval_query=hit.retrieval_query,
            authority=hit.authority,
        )
        for source_index, hit in enumerate(hits, start=1)
        if hit.content.strip() or hit.snippet.strip()
    ]


def _search_queries(question: str) -> list[str]:
    """Split only explicit multi-question utterances; never ask a model to route."""

    normalized = " ".join(str(question or "").split()).strip()
    if not normalized:
        return []
    explicit_questions = [
        match.group(0).strip()
        for match in re.finditer(r"[^?？!！]+[?？]", normalized)
        if match.group(0).strip(" ?？!！")
    ]
    if len(explicit_questions) < 2:
        return [normalized]
    return [item.strip() for item in explicit_questions[:3]]


def _explicit_named_title(question: str) -> str:
    """Return a single title the user wrote explicitly, if unambiguous."""

    titles = list(dict.fromkeys(re.findall(r"《([^》]{2,120})》", question)))
    return titles[0] if len(titles) == 1 else ""


def _compact_title(value: str) -> str:
    return re.sub(r"[^0-9a-z\u3400-\u9fff]+", "", value.casefold())


def _filter_named_title_hits(
    groups: list[list[SearchHit]], question: str
) -> tuple[list[list[SearchHit]], int]:
    """Keep pages about the named object before an LLM sees their contents."""

    title = _explicit_named_title(question)
    if not title:
        return groups, 0
    key = _compact_title(title)
    titled = [
        [hit for hit in group if key in _compact_title(hit.title)]
        for group in groups
    ]
    if any(titled):
        selected = titled
    else:
        selected = [
            [
                hit
                for hit in group
                if key in _compact_title((hit.content or hit.snippet)[:1200])
            ]
            for group in groups
        ]
    removed = sum(map(len, groups)) - sum(map(len, selected))
    return selected, removed


def _filter_subject_hits(hits: list[SearchHit], subject: str) -> list[SearchHit]:
    """Keep a planned subject's pages when its name appears in original material."""

    key = _compact_title(subject.strip("《》 "))
    if not key:
        return hits
    return [
        hit
        for hit in hits
        if key in _compact_title(hit.title)
        or key in _compact_title((hit.content or hit.snippet)[:1200])
    ]


def _filter_expired_news_hits(hits: list[SearchHit], question: str) -> list[SearchHit]:
    """Exclude search results whose publication time predates an explicit window."""

    if re.search(r"最近一周|近一周|过去一周|本周|这周", question):
        days = 7
    elif re.search(r"今天|今日", question):
        days = 1
    elif re.search(r"最近一月|近一月|本月", question):
        days = 31
    else:
        return hits
    today = datetime.now().astimezone().date()
    earliest = today - timedelta(days=days)
    selected: list[SearchHit] = []
    for hit in hits:
        raw = hit.published_date.strip()
        if not raw:
            selected.append(hit)
            continue
        try:
            published = parsedate_to_datetime(raw).date()
        except (TypeError, ValueError, IndexError):
            try:
                published = datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
            except ValueError:
                selected.append(hit)
                continue
        if earliest <= published <= today:
            selected.append(hit)
    return selected


def _balanced_hits(
    groups: list[list[SearchHit]],
    limit: int,
    excluded_urls: set[str] | None = None,
    max_content_chars: int = 12000,
) -> list[SearchHit]:
    """Preserve each query's provider rank while merging same-page section hits."""

    selected: list[SearchHit] = []
    seen = {_url_identity(url) for url in (excluded_urls or set())}
    seen.discard("")
    selected_by_identity: dict[str, SearchHit] = {}
    depth = 0
    while len(selected) < limit and any(depth < len(group) for group in groups):
        for group in groups:
            if depth >= len(group):
                continue
            hit = group[depth]
            raw_url = str(hit.url or "").strip()
            had_fragment = "#" in raw_url
            hit.url = normalize_url(raw_url)
            identity = _url_identity(hit.url)
            if not hit.url:
                continue
            if identity not in seen:
                seen.add(identity)
                selected.append(hit)
                selected_by_identity[identity] = hit
                if len(selected) >= limit:
                    break
            elif had_fragment and identity in selected_by_identity:
                existing = selected_by_identity[identity]
                extra = hit.content.strip()
                if (
                    extra
                    and extra[:160] not in existing.content
                    and len(existing.content) + 2 < max_content_chars
                ):
                    budget = max_content_chars - len(existing.content) - 2
                    existing.content = f"{existing.content}\n\n{extra[:budget]}".strip()
                    if hit.content_markdown.strip():
                        existing.content_markdown = (
                            f"{existing.content_markdown}\n\n{hit.content_markdown}".strip()
                        )
        depth += 1
    return selected


def _url_identity(url: str) -> str:
    """Treat HTTP/HTTPS and tracking-param variants of the same page as one source."""

    normalized = normalize_url(url)
    if not normalized:
        return ""
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    port = parsed.port
    if port and not (
        (parsed.scheme == "http" and port == 80)
        or (parsed.scheme == "https" and port == 443)
    ):
        host = f"{host}:{port}"
    path = parsed.path.rstrip("/") or "/"
    ignored_params = {
        "rand",
        "scm",
        "spm",
        "spm_id_from",
        "from",
        "vd_source",
    }
    clean_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.casefold().startswith("utm_")
        and k.casefold() not in ignored_params
        and not (host.endswith("ngabbs.com") and k.casefold() == "page")
    ]
    query = f"?{urlencode(clean_pairs)}" if clean_pairs else ""
    return f"{host}{path}{query}".casefold()


class Retriever:
    def __init__(self, settings: Settings, provider: SearchProvider):
        self.settings = settings
        self.provider = provider

    def run(
        self, question: str
    ) -> tuple[list[str], list[SearchHit], list[DocumentChunk], list[str]]:
        queries = _search_queries(question)
        if not queries:
            raise SearchReaderError("input", "question is empty")
        return self.run_queries(queries, question=question)

    def run_urls(
        self,
        urls: list[str],
        *,
        question: str,
        start_index: int = 1,
    ) -> tuple[list[str], list[SearchHit], list[DocumentChunk], list[str]]:
        """Read user-supplied URLs directly before considering web search."""

        normalized = list(
            dict.fromkeys(url for value in urls if (url := normalize_url(value)))
        )[:10]
        if not normalized:
            raise SearchReaderError("fetch", "no valid direct URL was supplied")
        pending = [SearchHit(title="", url=url, provider="direct-url") for url in normalized]

        def read_with_retry(hit: SearchHit) -> SearchHit:
            assert_public_http_url(hit.url)
            provider_fetched = self.provider.fetch_url(hit.url)
            if provider_fetched and provider_fetched[1].strip():
                title, content = provider_fetched
                hit.title = title or hit.title
                hit.content = content[:120_000]
                hit.content_markdown = content
                hit.content_status = "fetched"
                hit.canonical_url = hit.url
                return hit
            for _ in range(2):
                hit.error = ""
                fetched = fetch_page(hit, self.settings)
                if fetched.content.strip():
                    return fetched
            return hit

        fetched_by_url: dict[str, SearchHit] = {}
        with ThreadPoolExecutor(max_workers=min(5, len(pending))) as pool:
            futures = {
                pool.submit(read_with_retry, hit): hit.url for hit in pending
            }
            for future in as_completed(futures):
                url = futures[future]
                try:
                    fetched_by_url[url] = future.result()
                except Exception as exc:  # noqa: BLE001 - retain other direct URLs
                    failed = next(hit for hit in pending if hit.url == url)
                    failed.error = f"{type(exc).__name__}: {exc}"[:400]
                    fetched_by_url[url] = failed
        fetched = [fetched_by_url[url] for url in normalized]
        warnings = [
            f"direct URL unreadable: {hit.url}: {hit.error or 'empty content'}"[:500]
            for hit in fetched
            if not hit.content.strip()
        ]
        readable = [hit for hit in fetched if hit.content.strip()]
        if not readable:
            detail = "; ".join(warnings)
            raise SearchReaderError(
                "fetch", (f"all direct URLs were unreadable: {detail}")[:1200]
            )
        for index, hit in enumerate(readable, start=start_index):
            hit.source_id = f"S{index}"
            hit.content = _focus_direct_url_content(
                hit.content, question, self.settings.max_evidence_chars
            )
            hit.retrieval_point = hit.url
            hit.retrieval_query = question
        return normalized, readable, provider_materials(readable), warnings

    def run_queries(
        self,
        queries: list[str],
        *,
        question: str,
        excluded_urls: set[str] | None = None,
        start_index: int = 1,
        results_per_query: int | None = None,
        max_total_results: int | None = None,
        retrieval_point_by_query: dict[str, str] | None = None,
        subject_by_query: dict[str, str] | None = None,
    ) -> tuple[list[str], list[SearchHit], list[DocumentChunk], list[str]]:
        queries = list(
            dict.fromkeys(
                " ".join(str(query or "").split()).strip()
                for query in queries
                if " ".join(str(query or "").split()).strip()
            )
        )
        if not queries:
            raise SearchReaderError("input", "search query is empty")
        distinct_points = {
            str((retrieval_point_by_query or {}).get(query) or query).strip()
            for query in queries
        }
        object_count = max(1, len(distinct_points))
        per_query = max(1, min(10, results_per_query or self.settings.search_max_results))
        total_limit = max_total_results or per_query * object_count
        total_limit = max(1, min(60, total_limit))

        def run_single(query: str) -> tuple[list[SearchHit] | None, list[str]]:
            local_warnings: list[str] = []
            try:
                hits = self.provider.search_with_context(
                    query, per_query, ori_question=question
                )
                timely = _filter_expired_news_hits(hits, question)
                if len(timely) != len(hits):
                    local_warnings.append(
                        f"{query}: discarded {len(hits) - len(timely)} pages outside the requested news window"
                    )
                hits = timely
                subject = (subject_by_query or {}).get(query, "")
                if subject:
                    filtered = _filter_subject_hits(hits, subject)
                    removed = len(hits) - len(filtered)
                    if removed:
                        local_warnings.append(
                            f"{query}: discarded {removed} pages unrelated to {subject}"
                        )
                    hits = filtered
                if re.search(r"官方公告|更新公告|版本列表|release notes", query, re.IGNORECASE):
                    announcement_hits = [
                        hit
                        for hit in hits
                        if hit.authority >= 3
                        or re.search(
                            r"公告|更新|版本|发布|预告|前瞻|新闻|资讯|官网|"
                            r"release|changelog|news|download|version|doc",
                            f"{hit.title} {hit.url}",
                            re.IGNORECASE,
                        )
                    ]
                    if announcement_hits:
                        removed = len(hits) - len(announcement_hits)
                        if removed:
                            local_warnings.append(
                                f"{query}: discarded {removed} pages without an announcement title"
                            )
                        hits = announcement_hits
                retrieval_point = str(
                    (retrieval_point_by_query or {}).get(query) or query
                ).strip()
                for hit in hits:
                    hit.retrieval_point = retrieval_point
                    hit.retrieval_query = query
                return hits, local_warnings
            except SearchReaderError as exc:
                local_warnings.append(f"{query}: {exc}"[:500])
                return None, local_warnings

        groups: list[list[SearchHit]] = []
        search_warnings: list[str] = []
        if self.provider.concurrent_queries and len(queries) > 1:
            results_by_index: dict[int, tuple[list[SearchHit] | None, list[str]]] = {}
            with ThreadPoolExecutor(max_workers=min(6, len(queries))) as pool:
                futures = {
                    pool.submit(run_single, query): idx
                    for idx, query in enumerate(queries)
                }
                for future in as_completed(futures):
                    results_by_index[futures[future]] = future.result()
            for idx in range(len(queries)):
                hits_or_none, w = results_by_index[idx]
                search_warnings.extend(w)
                if hits_or_none is not None:
                    groups.append(hits_or_none)
        else:
            for query in queries:
                hits_or_none, w = run_single(query)
                search_warnings.extend(w)
                if hits_or_none is not None:
                    groups.append(hits_or_none)

        if not groups:
            detail = "; ".join(search_warnings)
            message = "all deterministic search queries failed"
            if detail:
                message = f"{message}: {detail}"
            raise SearchReaderError("search", message[:1200])
        groups, unrelated = _filter_named_title_hits(groups, question)
        if unrelated:
            search_warnings.append(
                f"discarded {unrelated} results unrelated to the explicitly named title"
            )
        if not any(groups):
            raise SearchReaderError(
                "search",
                "search results did not match the planned subjects"
                if subject_by_query
                else "search results did not mention the explicitly named title",
            )
        deduplicated = _balanced_hits(
            groups,
            total_limit,
            excluded_urls=excluded_urls,
            max_content_chars=self.settings.max_evidence_chars,
        )
        if not deduplicated:
            raise SearchReaderError("search", "search provider returned no usable results")
        for index, hit in enumerate(deduplicated, start=start_index):
            hit.source_id = f"S{index}"

        selected = (
            deduplicated[: self.settings.fetch_pages * object_count]
            if self.provider.results_are_material
            else deduplicated[: self.settings.fetch_pages]
        )
        if self.provider.results_are_material:
            chunks = provider_materials(selected)
            if not chunks:
                raise SearchReaderError("search", "search provider returned no readable material")
            return queries, deduplicated, chunks, search_warnings

        extracted = self.provider.extract(selected, question)
        for hit in selected:
            if extracted.get(hit.url):
                hit.content = extracted[hit.url][:120_000]
                hit.content_markdown = extracted[hit.url]
                hit.content_status = "fetched"
        missing = [hit for hit in selected if not hit.content.strip()]
        if missing:
            with ThreadPoolExecutor(max_workers=min(5, len(missing))) as pool:
                futures = {
                    pool.submit(fetch_page, hit, self.settings): hit for hit in missing
                }
                for future in as_completed(futures):
                    future.result()

        warnings = [
            *search_warnings,
            *(f"{hit.url}: {hit.error}" for hit in selected if hit.error),
        ]
        chunks = rank_chunks(question, selected, self.settings)
        if not chunks:
            raise SearchReaderError(
                "fetch", "no readable page text or search snippets were available"
            )
        return queries, deduplicated, chunks, warnings

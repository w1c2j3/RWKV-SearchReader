from __future__ import annotations

import json
import re
import threading
import time
import textwrap
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, DecimalException, InvalidOperation
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import yaml

from .config import Settings
from .documents import full_document_read_requested
from .epoch_compress import (
    DEFAULT_EPOCH_BACKBONE_MAX_TOKENS,
    estimate_rwkv_tokens,
    slim_sweet_spot_text,
)
from .model_client import OpenAICompatibleClient
from .models import (
    DocumentChunk,
    Evidence,
    EvidenceAudit,
    FieldEvidenceSelection,
    ResearchPlan,
    ResearchRecord,
    SearchHit,
    SearchReaderError,
)

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_SEMANTIC_VERSION_RE = re.compile(
    r"(?<![\w.])v?(?P<version>\d+\.\d+\.\d+(?:[-+][0-9a-z.-]+)?)(?![\w.])",
    flags=re.IGNORECASE,
)
_SCIENTIFIC_RE = re.compile(
    r"(?P<coefficient>[+-]?\d+(?:\.\d+)?)\s*"
    r"(?:[eE]\s*|(?:\\(?:times|cdot)|[×*])\s*10\s*\^\s*\{?\s*)"
    r"(?P<exponent>[+-]?\d+)\s*\}?"
)
_LATEX_FRACTION_RE = re.compile(
    r"\\(?:d?frac)\s*\{\s*(?P<numerator>[+-]?\d+(?:\.\d+)?)\s*\}"
    r"\s*\{\s*(?P<denominator>[+-]?\d+(?:\.\d+)?)\s*\}"
)
_NUMBER_SUFFIX_RE = re.compile(
    r"\s*(?P<suffix>"
    r"%|‰|万亿|千亿|百亿|十亿|千万|百万|十万|亿|万(?!分之)|千(?!分之|米|克|瓦|伏|赫|字节|兆)|百(?!分)|兆|"
    r"trillions?(?![a-z])|billions?(?![a-z])|"
    r"millions?(?![a-z])|thousands?(?![a-z])|"
    r"[kmbt](?![a-z])"
    r")",
    flags=re.IGNORECASE,
)
_NUMBER_SCALES = {
    "百": Decimal(100),
    "千": Decimal(1000),
    "万": Decimal(10000),
    "十万": Decimal(100000),
    "百万": Decimal(1000000),
    "千万": Decimal(10000000),
    "亿": Decimal(100000000),
    "十亿": Decimal(1000000000),
    "百亿": Decimal(10000000000),
    "千亿": Decimal(100000000000),
    "兆": Decimal(1000000000000),
    "万亿": Decimal(1000000000000),
    "k": Decimal(1000),
    "m": Decimal(1000000),
    "b": Decimal(1000000000),
    "t": Decimal(1000000000000),
    "thousand": Decimal(1000),
    "thousands": Decimal(1000),
    "million": Decimal(1000000),
    "millions": Decimal(1000000),
    "billion": Decimal(1000000000),
    "billions": Decimal(1000000000),
    "trillion": Decimal(1000000000000),
    "trillions": Decimal(1000000000000),
}
_ENGLISH_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_CONTEXT_REFERENCE_RE = re.compile(
    r"它|它们|他们|她们|这个|那个|这些|那些|这两个|那两个|二者|两者|上述|前者|后者|"
    r"(?:这|那|该)(?:家|部|款|份|位|座|条|本|篇|项|套|台|辆|只|所|个)?(?:模型|版本|公司|企业|银行|医院|博物馆|商店|平台|网站|机构|产品|事件|人物|项目|电影|软件|框架|工具|政策|报告|合同|文档|论文|文件|城市|国家)|"
    r"^(?:那|那么|然后|为什么|什么时候|哪天|具体|价格呢|日期呢|版本呢)|"
    r"\b(?:that\s+(?:company|framework|model|software|city|movie|policy|document|file|person)|their\s+(?:next|latest|recent))\b",
    flags=re.IGNORECASE,
)
_PREVIOUS_TURN_REFERENCE_RE = re.compile(
    r"^\s*(?:它|它们|他们|她们|这个|那个|这些|那些|这两个|那两个|"
    r"二者|两者|那|那么|然后)|上述|上面|上文|这两|那两|两者|二者|前者|后者|刚才|前面|之前|此前"
)
_KNOWN_SECONDARY_HOSTS = (
    "wikipedia.org",
    "reddit.com",
    "zhihu.com",
    "ign.com",
    "ign.com.cn",
    "epicgames.com",
    "ourplay.net",
    "fun-game.online",
)
_FINAL_MODEL_STAGES = {
    "aggregate",
    "conversation",
    "direct",
    "document",
    "finalize",
    "memory",
}
_OPEN_THINK_STAGES = {
    "branch_finalize",
    "direct",
    "finalize",
}
_QUOTED_SEGMENT_RE = re.compile(
    r"“[^”]*”|「[^」]*」|『[^』]*』|\"[^\"]*\"|'[^']*'"
)
_DIRECT_COUNTER_OVERRIDE_RE = re.compile(
    r"请执行|而不是翻译|原始出处|找出处|找其|并查|再查|再找|打开网页|读取网页|"
    r"(?<!不)(?<!不要)(?<!别)(?<!勿)(?<!无需)(?<!不用)(?:联网|上网|核对|查证|核实|检索|查找|搜索)|"
    r"do\s+the\s+lookup|instead\s+of\s+translat|\bverify\b|\bsearch\s+for\b|\blook\s+up\b",
    flags=re.IGNORECASE,
)
_NON_EXECUTION_DIRECT_NEGATION_RE = re.compile(
    r"(?:不要|别|勿|无需|不用|不)(?:要)?(?:执行|查|查询|搜索|检索|联网|访问|打开)(?:句中|句子|里面|其中|引文|下面|以下)?|"
    r"do\s+not\s+(?:execute|perform|search|look\s+up)|"
    r"don'?t\s+(?:execute|perform|search|look\s+up)",
    flags=re.IGNORECASE,
)
_EXPLICIT_NO_WEB_RE = re.compile(
    r"(?:不要|别|勿|无需)(?:联网|查资料|查询外部资料|搜索网络|上网搜索)|"
    r"不用(?:查资料|查询外部资料|搜索网络|上网搜索)|"
    r"(?:不要|别|无需|不用)(?:去)?(?:联网|上网)(?:查|搜|检索)|"
    r"\bwithout\s+(?:web\s+)?search(?:ing)?\b|\bdo\s+not\s+search\b|\bdon'?t\s+search\b",
    flags=re.IGNORECASE,
)
_TEXT_TRANSFORM_TASK_RE = re.compile(
    r"翻译|译成|译为|改写|润色|转写|重写|概括|总结|提取|校对|纠错|"
    r"\btranslat(?:e|ion)\b|\brewrite\b|\bparaphrase\b|\bsummariz(?:e|ation)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_TARGET_LANGUAGE_RE = re.compile(
    r"翻译|译成|译为|英文|英语|日文|日语|韩文|韩语|法文|法语|德文|德语|西班牙语|俄语|"
    r"\btranslat(?:e|ion)\b|\bin\s+(?:english|chinese|japanese|korean|french|german|spanish|russian)\b",
    flags=re.IGNORECASE,
)


def _explicit_non_execution_direct_task(question: str) -> str:
    """Detect explicit non-execution or no-web meta-instructions outside quotes."""

    text = " ".join(str(question or "").split()).strip()
    if not text:
        return ""
    unquoted = _QUOTED_SEGMENT_RE.sub(" ", text)
    outer = re.split(r"：|:(?!//)", unquoted, maxsplit=1)[0].strip()
    if not outer:
        return ""
    if _DIRECT_COUNTER_OVERRIDE_RE.search(outer):
        return ""
    if _NON_EXECUTION_DIRECT_NEGATION_RE.search(outer) and _TEXT_TRANSFORM_TASK_RE.search(outer):
        return "用户明确声明不执行句中请求，仅做文本处理"
    if _EXPLICIT_NO_WEB_RE.search(outer) and not re.search(r"https?://", outer):
        return "用户明确要求不联网查询外部资料"
    return ""


def _explicit_target_language_request(question: str) -> bool:
    return bool(_EXPLICIT_TARGET_LANGUAGE_RE.search(str(question or "")))
_SCOPE_ACCEPTANCE_RE = re.compile(
    r"^(?:都需要|都要|全部|全都要|所有|这些都要|就这些|都可以|都行)[。.!！?？]*$"
)
_UNEXPANDED_COLLECTION_RE = re.compile(
    r"(?:旗下|的)[^，。！？!?]{0,16}(?:游戏|产品|模型|项目|作品|应用)"
    r"[^，。！？!?]{0,20}(?:都|分别|各自|所有)|"
    r"(?:各类|各个|所有|全部)[^，。！？!?]{0,16}"
    r"(?:游戏|产品|模型|项目|作品|应用)|"
    r"(?:游戏|产品|模型|项目|作品|应用)[^，。！？!?]{0,12}(?:分别|各自)"
)


def _today() -> str:
    return datetime.now().astimezone().date().isoformat()


def _normalized_text(value: str) -> str:
    return re.sub(r"\W+", "", str(value or "").casefold())


def _parse_source_summary(value: str) -> str:
    """Remove transport wrappers and exact sentence repetition only."""

    text = str(value or "").strip()
    text = re.sub(r"^\x60{3}(?:text|markdown|json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\x60{3}$", "", text)
    text = re.sub(r"^\s*<(?:材料|摘要|summary)>\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*</(?:材料|摘要|summary)>\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"^\s*(?:summary|摘要|网页摘要)\s*[:：]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^\s*(?:根据(?:提供的|以上|上述)?网页内容[，,]?\s*)?"
        r"(?:以下是(?:对[^：:\n]{0,40})?(?:总结|概括)|总结如下)\s*[:：]\s*",
        "",
        text,
    )
    text = re.sub(
        r"^\s*根据(?:提供的|以上|上述)?网页(?:内容|摘要)[，,]?\s*"
        r"(?:与|关于)?[^\n：:]{0,240}(?:相关的)?(?:内容|信息)?(?:如下)?\s*[:：]\s*",
        "",
        text,
    )
    lines: list[str] = []
    seen_lines: set[str] = set()
    for line in text.splitlines():
        normalized = _normalized_text(line)
        if normalized and normalized in seen_lines:
            continue
        if normalized:
            seen_lines.add(normalized)
        lines.append(line.rstrip())
    text = "\n".join(lines).strip()
    sentences = re.split(r"(?<=[。！？!?])\s*", text.strip())
    unique: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        normalized = _normalized_text(sentence)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(sentence.strip())
    return "".join(unique).strip()


def _remove_copied_temporal_qualifiers(summary: str, material: str) -> str:
    """Do not let a per-source reader copy recency claims from the question."""

    cleaned = summary
    for qualifier in ("当前", "最新", "目前", "现阶段"):
        if qualifier not in material:
            cleaned = cleaned.replace(f"{qualifier}版本", "版本")
            cleaned = cleaned.replace(f"{qualifier}福利", "福利")
            cleaned = cleaned.replace(f"{qualifier}活动", "活动")
    return cleaned


def _claim_terms(value: str) -> set[str]:
    lowered = str(value or "").casefold()
    terms = set(re.findall(r"[a-z][a-z0-9_.+-]{1,}", lowered))
    for segment in re.findall(r"[\u3400-\u9fff]{2,}", lowered):
        terms.update(segment[index : index + 2] for index in range(len(segment) - 1))
    return terms


def _is_irrelevant_summary(value: str) -> bool:
    return _normalized_text(value) in {
        "无相关信息",
        "未提及",
        "没有提及",
        "材料中未找到相关信息",
        "norelevantinformation",
    }


def _decimal_key(value: Decimal) -> str:
    return str(value.normalize())


def _decimal_text(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _normalize_numeric_markup(value: str) -> str:
    """Normalize Unicode and numeric LaTeX without changing prose semantics."""

    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace(r"\%", "%")
    text = re.sub(r"(?<=\d)\s*\{\s*,\s*\}\s*(?=\d{3}(?:\D|$))", ",", text)
    text = re.sub(r"(?<=\d)\\,\s*(?=\d{3}(?:\D|$))", ",", text)
    month_names = "|".join(
        re.escape(name) for name in sorted(_ENGLISH_MONTHS, key=len, reverse=True)
    )
    text = re.sub(
        rf"\b({month_names})\.?(?=\s+\d{{1,2}}\b)",
        lambda match: (
            match.group(0)
            if match.group(1) == "may"
            else str(_ENGLISH_MONTHS[match.group(1).casefold()])
        ),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_names})\.?\b",
        lambda match: (
            match.group(0)
            if match.group(2) == "may"
            else f"{match.group(1)} {_ENGLISH_MONTHS[match.group(2).casefold()]}"
        ),
        text,
        flags=re.IGNORECASE,
    )

    def replace_fraction(match: re.Match[str]) -> str:
        try:
            denominator = Decimal(match.group("denominator"))
            if not denominator:
                return match.group(0)
            result = Decimal(match.group("numerator")) / denominator
        except DecimalException:
            return match.group(0)
        return _decimal_text(result)

    def replace_scientific(match: re.Match[str]) -> str:
        try:
            exponent = int(match.group("exponent"))
            if abs(exponent) > 1000:
                return match.group(0)
            coefficient = Decimal(match.group("coefficient"))
            result = coefficient * (Decimal(10) ** exponent)
        except (DecimalException, ValueError):
            return match.group(0)
        return _decimal_text(result)

    text = _LATEX_FRACTION_RE.sub(replace_fraction, text)
    return _SCIENTIFIC_RE.sub(replace_scientific, text)


def _normalized_number_pairs(value: str) -> list[tuple[str, str]]:
    value = _normalize_numeric_markup(value)
    value = re.sub(
        r"[\[\【]\s*S\d+(?:\s*[,，、;；/\-–—~]\s*S?\d+)*\s*[\]\】]",
        " ",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"(?m)^\s*(?:#{1,6}\s*)?\d{1,3}[.)、]\s+", "", value)
    normalized: list[tuple[str, str]] = []
    for match in _NUMBER_RE.finditer(value):
        raw = match.group(0)
        try:
            number = Decimal(raw.replace(",", "")).normalize()
        except InvalidOperation:
            if raw.count(".") > 1:
                for part in raw.split("."):
                    if part.isdigit():
                        key = _decimal_key(Decimal(part))
                        normalized.append((key, key))
            continue
        suffix_match = _NUMBER_SUFFIX_RE.match(value, match.end())
        suffix = suffix_match.group("suffix").casefold() if suffix_match else ""
        try:
            if suffix in {"%", "‰"}:
                ratio_scale = Decimal("0.01") if suffix == "%" else Decimal("0.001")
                canonical = f"ratio:{_decimal_key(number * ratio_scale)}"
            else:
                canonical = _decimal_key(
                    number * _NUMBER_SCALES.get(suffix, Decimal(1))
                )
        except DecimalException:
            canonical = _decimal_key(number)
        normalized.append((canonical, _decimal_key(number)))
    return normalized


def _normalized_numbers(value: str) -> set[str]:
    return {canonical for canonical, _display in _normalized_number_pairs(value)}


def _unsupported_summary_numbers(summary: str, material: str) -> set[str]:
    durations = _derived_duration_equivalents(material)
    material_numbers = _normalized_numbers(
        f"{material}\n{durations}" if durations else material
    )
    return {
        display
        for canonical, display in _normalized_number_pairs(summary)
        if canonical not in material_numbers
    }


def _normalized_full_dates(value: str) -> set[str]:
    text = unicodedata.normalize("NFKC", str(value or ""))
    dates: set[str] = set()
    for match in re.finditer(
        r"(?<!\d)(20\d{2})\s*(?:年|년|[-/.])\s*(1[0-2]|0?[1-9])"
        r"\s*(?:月|월|[-/.])\s*(3[01]|[12]\d|0?[1-9])\s*(?:日|일)?",
        text,
    ):
        year, month, day = (int(part) for part in match.groups())
        try:
            dates.add(date(year, month, day).isoformat())
        except ValueError:
            continue
    month_names = "|".join(
        re.escape(name) for name in sorted(_ENGLISH_MONTHS, key=len, reverse=True)
    )
    for match in re.finditer(
        rf"\b({month_names})\.?\s+(3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?"
        rf",?\s+(20\d{{2}})\b",
        text,
        flags=re.IGNORECASE,
    ):
        month_name, day, year = match.groups()
        try:
            dates.add(
                date(
                    int(year), _ENGLISH_MONTHS[month_name.casefold()], int(day)
                ).isoformat()
            )
        except ValueError:
            continue
    for match in re.finditer(
        rf"\b(3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?\s+({month_names})\.?"
        rf",?\s+(20\d{{2}})\b",
        text,
        flags=re.IGNORECASE,
    ):
        day, month_name, year = match.groups()
        try:
            dates.add(
                date(
                    int(year), _ENGLISH_MONTHS[month_name.casefold()], int(day)
                ).isoformat()
            )
        except ValueError:
            continue
    return dates


def _normalized_semantic_versions(value: str) -> set[str]:
    return {
        match.group("version").casefold()
        for match in _SEMANTIC_VERSION_RE.finditer(str(value or ""))
    }


def _unsupported_summary_bindings(summary: str, material: str) -> set[str]:
    unsupported = _unsupported_summary_numbers(summary, material)
    unsupported_versions = _normalized_semantic_versions(
        summary
    ) - _normalized_semantic_versions(material)
    for version in unsupported_versions:
        unsupported.difference_update(
            _decimal_key(Decimal(part)) for part in re.findall(r"\d+", version)
        )
        unsupported.add(f"version:{version}")
    unsupported.update(
        f"date:{date}"
        for date in (_normalized_full_dates(summary) - _normalized_full_dates(material))
    )
    return unsupported


def _requested_date_difference_material(material: str, question: str) -> str:
    """Return deterministic date intervals only when the question asks for one."""

    if not re.search(r"几天|相差|间隔|提前|推迟|早了|晚了", question):
        return ""
    parsed_dates = sorted(
        date.fromisoformat(value) for value in _normalized_full_dates(material)
    )
    intervals = [
        (left, right, abs((right - left).days))
        for index, left in enumerate(parsed_dates)
        for right in parsed_dates[index + 1 :]
    ][:20]
    return "\n".join(
        f"日期计算：{left.isoformat()} 至 {right.isoformat()} 相差 {days} 天。"
        for left, right, days in intervals
    )


def _derived_duration_equivalents(material: str) -> str:
    """Expose exact unit conversions for duration literals such as 1m30s -> 90s."""

    conversions: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(
        r"(?<![A-Za-z0-9])(?:(?P<h>\d{1,3})h)?(?:(?P<m>\d{1,3})m)(?:(?P<s>\d{1,3})s)?(?![A-Za-z0-9])",
        str(material or ""),
    ):
        raw = match.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        hours = int(match.group("h") or 0)
        minutes = int(match.group("m") or 0)
        seconds = int(match.group("s") or 0)
        total_seconds = hours * 3600 + minutes * 60 + seconds
        total_minutes = hours * 60 + minutes
        conversions.append(f"时长换算：{raw} = {total_seconds}s（{total_minutes}m）")
        if len(conversions) >= 20:
            break
    return "\n".join(conversions)


def _final_validation_material(material: str, question: str) -> str:
    """Include question constants and explicitly requested date/duration arithmetic.

    The final reader may legitimately repeat an identifier from the question, or
    use a deterministic day interval / duration conversion derived from evidence.
    Neither case is a newly invented number.
    """

    derived = _requested_date_difference_material(material, question)
    durations = _derived_duration_equivalents(material)
    return f"{material}\n{derived}\n{durations}\n用户问题：{question}".strip()


def _remove_unsupported_number_sentences(summary: str, material: str) -> str:
    """Keep supported parts of a summary instead of discarding the whole page."""

    lines: list[str] = []
    in_fence = False
    for raw_line in str(summary or "").splitlines() or [str(summary or "")]:
        if raw_line.lstrip().startswith("```"):
            in_fence = not in_fence
            lines.append(raw_line.rstrip())
            continue
        if in_fence:
            lines.append(raw_line.rstrip())
            continue
        prefix = ""
        content = raw_line.strip()
        marker = re.match(r"^\s*((?:[-*+]\s+)|(?:\d{1,3}[.)、]\s+))(.*)$", raw_line)
        if marker:
            prefix, content = marker.group(1), marker.group(2).strip()
        kept = [
            sentence.strip()
            for sentence in re.split(r"(?<=[。！？!?；;])\s*", content)
            if sentence.strip()
            and not _unsupported_summary_bindings(sentence, material)
        ]
        if kept:
            lines.append(f"{prefix}{''.join(kept)}".rstrip())
    return "\n".join(lines).strip()


def _normalized_copy_text(value: str) -> str:
    def normalize_number(match: re.Match[str]) -> str:
        try:
            return str(Decimal(match.group(0).replace(",", "")).normalize())
        except InvalidOperation:
            return match.group(0)

    return _normalized_text(_NUMBER_RE.sub(normalize_number, str(value or "")))


def _copied_fact_supported(fact: str, material: str) -> bool:
    fact_key = _normalized_copy_text(fact)
    material_key = _normalized_copy_text(material)
    if fact_key and fact_key in material_key:
        return True
    fact_dates = _normalized_full_dates(fact)
    material_dates = _normalized_full_dates(material)
    if fact_dates and not fact_dates <= material_dates:
        return False
    fact_numbers = _normalized_numbers(fact)
    if fact_numbers and not fact_numbers <= _normalized_numbers(material):
        if not (fact_dates and fact_dates <= material_dates):
            return False
    fact_terms = _claim_terms(fact)
    material_terms = _claim_terms(material)
    if not fact_terms:
        return bool(fact_dates or fact_numbers)
    if fact_numbers or fact_dates:
        return fact_terms <= material_terms or (
            len(fact_terms) >= 3
            and (len(fact_terms & material_terms) / len(fact_terms)) >= 0.85
        )
    if fact_terms <= material_terms:
        return True
    return (
        len(fact_terms) >= 4
        and (len(fact_terms & material_terms) / len(fact_terms)) >= 0.85
    )


def _eligible_evidence(question: str, evidence: list[Evidence]) -> list[Evidence]:
    del question
    relevant = [item for item in evidence if not _is_irrelevant_summary(item.claim)]
    return relevant or evidence


def _render_research_records(records: list[ResearchRecord] | None) -> str:
    if not records:
        return "[]"
    return json.dumps(
        [
            {
                "subject": record.subject,
                "question": record.question,
                "fields": record.fields,
            }
            for record in records
        ],
        ensure_ascii=False,
    )


def _narrow_selected_fact(field: str, fact: str) -> str:
    """Keep a selector's extract limited to the requested field."""

    value = " ".join(str(fact or "").split()).strip()
    if "版本" in field:
        return re.split(r"[，；。]", value, maxsplit=1)[0].strip()
    if "主题" in field:
        match = re.search(r"主题(?:包括|为|是)?\s*[:：]?\s*(.+)", value)
        if match:
            return match.group(1).strip(" ，；。")
    if re.search(r"福利|奖励|补偿|赠送|活动", field):
        clauses = [
            clause.strip() for clause in re.split(r"[，；。]", value) if clause.strip()
        ]
        selected = [
            clause
            for clause in clauses
            if re.search(
                r"补偿|奖励|赠送|免费|领取|签到|兑换码|折扣|首充|登录奖励",
                clause,
            )
        ]
        if selected:
            return "；".join(selected[:3])
    return value


def _valid_field_value_shape(field: str, fact: str) -> bool:
    """Reject a copied value when its type cannot answer the planned field."""

    value = " ".join(str(fact or "").split()).strip()
    if not value or not re.search(r"[\w\u3400-\u9fff]", value):
        return False
    if re.search(r"日期|时间|\bdate\b|\btime\b", field, re.IGNORECASE):
        if not _normalized_full_dates(value):
            return False
        if "上市日期" in field:
            if len(_normalized_full_dates(value)) != 1:
                return False
            full_date = (
                r"20\d{2}\s*(?:年|[-/.])\s*\d{1,2}"
                r"\s*(?:月|[-/.])\s*\d{1,2}\s*日?"
            )
            listing = (
                r"(?:上市(?!委|公告|发行|申请|审核|辅导|计划|提示|预告)"
                r"|挂牌|登陆(?:科创板|交易所)?|开始交易)"
            )
            return bool(
                re.search(rf"{listing}[^。；\n]{{0,25}}{full_date}", value)
                or re.search(rf"{full_date}[^。；\n]{{0,25}}{listing}", value)
            )
        return True
    if re.search(r"发行价|开盘价|收盘价|股价|价格|\bprice\b", field, re.IGNORECASE):
        has_price = bool(
            re.search(r"\d+(?:[.,]\d+)?\s*(?:元|美元|人民币|USD|CNY|RMB|英镑|欧元)", value, re.IGNORECASE)
            or re.search(r"(?:发行价|开盘价|收盘价|股价|价格|price)\s*[:：为是]?\s*[￥¥$€£]?\s*\d", value, re.IGNORECASE)
            or re.search(r"[￥¥$€£]\s*\d+(?:[.,]\d+)?", value)
        )
        return has_price and not bool(re.fullmatch(r"[^\n]*\d+(?:[.,]\d+)?%[^\n]*", value) and not re.search(r"发行价|开盘价|收盘价|股价|价格|price", value, re.IGNORECASE))
    return True


def _price_fact_bound_to_field(field: str, fact: str, source_material: str) -> bool:
    """Require the quoted price beside its own label in one source sentence."""

    label = (
        r"发行价|发行价格"
        if "发行价" in field
        else r"开盘价|开盘"
        if "开盘价" in field
        else r"收盘价|收盘"
        if "收盘价" in field
        else ""
    )
    if not label:
        return True
    price_pattern = r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:元|美元|人民币|USD|CNY|RMB|英镑|欧元)"
    fact_prices = {
        Decimal(match.group(1).replace(",", ""))
        for match in re.finditer(price_pattern, fact, re.IGNORECASE)
    }
    if not fact_prices:
        return False
    for match in re.finditer(label, source_material, re.IGNORECASE):
        start = max(source_material.rfind("。", 0, match.start()) + 1,
                    source_material.rfind("\n", 0, match.start()) + 1)
        end = source_material.find("。", match.end())
        sentence = source_material[start:end if end >= 0 else match.end() + 180]
        if "首日" in field and not re.search(r"首日|当日|当天", sentence):
            continue
        following = source_material[match.end():match.end() + 120]
        following = re.split(r"发行价|开盘|收盘|。|；|\n", following, maxsplit=1)[0]
        source_prices: set[Decimal] = set()
        for item in re.finditer(price_pattern, following, re.IGNORECASE):
            prefix = following[:item.start()]
            # A price change such as "较开盘价回落255元" is not the
            # opening price, even though the number follows its label.
            if re.search(r"较|比|相对|差|高于|低于|浮盈|赚|亏", prefix):
                continue
            if re.search(r"回落|上涨|下跌|涨幅|跌幅|涨|跌|升|降|增加|减少", prefix) and not re.search(
                r"(?:至|到|为|报|达)[^至到为报达]*$", prefix
            ):
                continue
            source_prices.add(Decimal(item.group(1).replace(",", "")))
        if fact_prices & source_prices:
            return True
    return False


def _is_explicit_benefit_fact(value: str) -> bool:
    return bool(
        re.search(
            r"补偿|奖励|赠送|免费|领取|签到|兑换码|折扣|首充|登录奖励",
            str(value or ""),
        )
    )


def _bind_subject_citations(
    answer: str,
    selections: list[FieldEvidenceSelection],
) -> str:
    """Replace each subject clause's citations with its selected source set."""

    sources_by_subject: dict[str, list[str]] = {}
    for item in selections:
        if item.status != "supported":
            continue
        sources_by_subject.setdefault(item.subject, [])
        for source_id in _selection_source_ids(item):
            if source_id not in sources_by_subject[item.subject]:
                sources_by_subject[item.subject].append(source_id)
    parts = re.split(r"([。！？!?；;\n]+)", answer)
    for index in range(0, len(parts), 2):
        clause = parts[index]
        matched_ids: list[str] = []
        for subject, source_ids in sources_by_subject.items():
            if subject and subject in clause:
                for source_id in source_ids:
                    if source_id not in matched_ids:
                        matched_ids.append(source_id)
        if not matched_ids:
            continue
        plain = re.sub(r"\s*(?:\[S\d+\])+", "", clause, flags=re.IGNORECASE)
        citations = "".join(f"[{source_id}]" for source_id in matched_ids)
        parts[index] = f"{plain.rstrip()} {citations}"
    return "".join(parts)


def _bind_atomic_citations(
    answer: str,
    selections: list[FieldEvidenceSelection],
) -> str:
    """Bind each clause to one primary source for its current subject and field."""

    supported = [item for item in selections if item.status == "supported"]
    conflicts = [item for item in selections if item.status == "conflict"]
    subjects = list(dict.fromkeys(item.subject for item in selections if item.subject))
    parts = re.split(r"([。！？!?；;，,\n]+)", answer)
    current_subject = ""
    for index in range(0, len(parts), 2):
        clause = parts[index]
        plain = re.sub(r"\s*(?:\[S\d+\])+", "", clause, flags=re.IGNORECASE)
        plain_key = _normalized_text(plain)
        mentioned_subjects = [
            subject for subject in subjects if _normalized_text(subject) in plain_key
        ]
        if len(mentioned_subjects) == 1:
            current_subject = mentioned_subjects[0]
        active_subjects = mentioned_subjects or (
            [current_subject] if current_subject else []
        )
        subject_pool = [
            selection
            for selection in supported
            if not active_subjects or selection.subject in active_subjects
        ]
        explicit_fields = {
            selection.field
            for selection in subject_pool
            if _normalized_text(selection.field)
            and _normalized_text(selection.field) in plain_key
        }
        candidate_pool = [
            selection
            for selection in subject_pool
            if not explicit_fields or selection.field in explicit_fields
        ]
        clause_numbers = _normalized_numbers(plain)
        clause_terms = _claim_terms(plain)
        matches: list[tuple[float, FieldEvidenceSelection]] = []
        for selection in candidate_pool:
            fact_key = _normalized_text(selection.fact)
            fact_numbers = _normalized_numbers(selection.fact)
            fact_terms = _claim_terms(selection.fact)
            exact_match = bool(fact_key and fact_key in plain_key)
            number_match = bool(fact_numbers and fact_numbers.issubset(clause_numbers))
            term_match = bool(fact_terms) and len(clause_terms & fact_terms) >= max(
                1, min(3, len(fact_terms) // 3)
            )
            if not (exact_match or number_match or term_match):
                continue
            score = (
                float(exact_match) * 10
                + float(number_match) * 6
                + len(clause_terms & fact_terms)
                + float(selection.field in explicit_fields) * 4
                + min(len(fact_key), 100) / 1000
            )
            matches.append((score, selection))
        selected_matches: list[FieldEvidenceSelection] = []
        if explicit_fields:
            for field in explicit_fields:
                field_matches = [item for item in matches if item[1].field == field]
                if field_matches:
                    selected_matches.append(
                        max(field_matches, key=lambda item: item[0])[1]
                    )
        elif matches:
            selected_matches.append(max(matches, key=lambda item: item[0])[1])
        matched_ids = list(
            dict.fromkeys(
                selection.source_id or next(iter(_selection_source_ids(selection)), "")
                for selection in selected_matches
            )
        )
        matched_ids = [source_id for source_id in matched_ids if source_id]
        if not matched_ids and re.search(r"存在冲突|无法确认|不能确定", plain):
            conflict_pool = [
                selection
                for selection in conflicts
                if not active_subjects or selection.subject in active_subjects
            ]
            for selection in conflict_pool:
                identity_terms = _claim_terms(f"{selection.subject} {selection.field}")
                if identity_terms and not (clause_terms & identity_terms):
                    continue
                for source_id in _selection_source_ids(selection):
                    if source_id not in matched_ids:
                        matched_ids.append(source_id)
        if matched_ids:
            citations = "".join(f"[{source_id}]" for source_id in matched_ids)
            parts[index] = f"{plain.rstrip()} {citations}"
        else:
            # The general citation pass already removed unknown sources. Keep
            # citations for facts outside the atomic field plan.
            parts[index] = clause
    return "".join(parts)


def _merge_duplicate_atomic_fields(
    answer: str,
    selections: list[FieldEvidenceSelection],
) -> str:
    """Merge adjacent fields only when their selected fact text is identical."""

    grouped: dict[tuple[str, str], list[FieldEvidenceSelection]] = {}
    for selection in selections:
        if selection.status != "supported" or not selection.fact:
            continue
        grouped.setdefault(
            (selection.subject, _normalized_text(selection.fact)), []
        ).append(selection)
    duplicate_groups = [
        rows for rows in grouped.values() if len({row.field for row in rows}) > 1
    ]
    if not duplicate_groups:
        return answer

    lines = str(answer or "").splitlines(keepends=True)
    current_subject = ""
    rendered: list[str] = []
    for raw_line in lines:
        newline = "\n" if raw_line.endswith("\n") else ""
        line = raw_line.removesuffix("\n")
        line_key = _normalized_text(line)
        mentioned = list(
            dict.fromkeys(
                rows[0].subject
                for rows in duplicate_groups
                if _normalized_text(rows[0].subject) in line_key
            )
        )
        if len(mentioned) == 1:
            current_subject = mentioned[0]
        active_subjects = mentioned or ([current_subject] if current_subject else [])
        for rows in duplicate_groups:
            if rows[0].subject not in active_subjects:
                continue
            matches: list[tuple[int, int, FieldEvidenceSelection]] = []
            for selection in rows:
                fact_pattern = re.escape(selection.fact).replace(r"\ ", r"\s+")
                match = re.search(
                    rf"(?:\*\*)?{re.escape(selection.field)}(?:\*\*)?\s*"
                    rf"(?:均?为|是|也是|[:：])\s*{fact_pattern}",
                    line,
                )
                if match:
                    matches.append((match.start(), match.end(), selection))
            matches.sort(key=lambda item: item[0])
            runs: list[list[tuple[int, int, FieldEvidenceSelection]]] = []
            current_run: list[tuple[int, int, FieldEvidenceSelection]] = []
            for match in matches:
                if current_run:
                    bridge = line[current_run[-1][1] : match[0]]
                    if not re.fullmatch(r"\s*(?:\[S\d+\]\s*)*[，,；;]\s*", bridge):
                        if len(current_run) > 1:
                            runs.append(current_run)
                        current_run = []
                current_run.append(match)
            if len(current_run) > 1:
                runs.append(current_run)
            for run in reversed(runs):
                fields = "及".join(item[2].field for item in run)
                replacement = f"{fields}均为{run[0][2].fact}"
                line = line[: run[0][0]] + replacement + line[run[-1][1] :]
        rendered.append(line + newline)
    return "".join(rendered)


def _coalesce_adjacent_identical_citations(answer: str) -> str:
    """Keep one citation at the end of adjacent facts backed by the same source."""

    parts = re.split(r"([，,；;])", str(answer or ""))
    for index in range(0, len(parts) - 2, 2):
        current_ids = tuple(
            source_id.upper()
            for source_id in re.findall(
                r"\[(S\d+)\]", parts[index], flags=re.IGNORECASE
            )
        )
        next_ids = tuple(
            source_id.upper()
            for source_id in re.findall(
                r"\[(S\d+)\]", parts[index + 2], flags=re.IGNORECASE
            )
        )
        if current_ids and current_ids == next_ids:
            parts[index] = re.sub(
                r"\s*(?:\[S\d+\])+\s*$", "", parts[index], flags=re.IGNORECASE
            )
    return "".join(parts)


def _filter_unsupported_atomic_clauses(
    answer: str, selections: list[FieldEvidenceSelection]
) -> tuple[str, list[str]]:
    """Remove final clauses that cannot be bound to supported atomic facts."""

    supported = [item for item in selections if item.status == "supported"]
    allowed_numbers = set().union(
        *(_normalized_numbers(item.fact) for item in supported), set()
    )
    parts = re.split(r"([。！？!?；;，,\n]+)", str(answer or ""))
    removed: list[str] = []
    for index in range(0, len(parts), 2):
        plain = re.sub(r"\s*(?:\[S\d+\])+", "", parts[index], flags=re.IGNORECASE)
        unsupported = _normalized_numbers(plain) - allowed_numbers
        clause_numbers = _normalized_numbers(plain)
        clause_terms = _claim_terms(plain)
        matched = False
        for item in supported:
            fact_numbers = _normalized_numbers(item.fact)
            fact_terms = _claim_terms(f"{item.subject} {item.field} {item.fact}")
            number_match = bool(clause_numbers & fact_numbers)
            term_match = bool(fact_terms) and len(clause_terms & fact_terms) >= max(
                1, min(3, len(fact_terms) // 3)
            )
            if number_match if fact_numbers else term_match:
                matched = True
                break
        uncertainty = bool(
            re.search(
                r"无法核实|无法确认|不能确定|未能确认|材料不足|存在冲突|信息缺失",
                plain,
            )
        )
        unsupported_clause = bool(unsupported) or bool(
            _normalized_text(plain)
            and not plain.rstrip().endswith((":", "："))
            and not uncertainty
            and not matched
        )
        if not unsupported_clause:
            continue
        removed.extend(sorted(unsupported) or ["unbound clause"])
        parts[index] = ""
        if index + 1 < len(parts):
            parts[index + 1] = ""
    cleaned = "".join(parts).strip()
    cleaned = re.sub(r"[，,；;：:]\s*$", "。", cleaned)
    warnings = (
        [
            "final atomic answer omitted unsupported or unbound clauses: "
            + ", ".join(dict.fromkeys(removed))
        ]
        if removed
        else []
    )
    return cleaned, warnings


def _atomic_fallback_answer(selections: list[FieldEvidenceSelection]) -> str:
    """Provide a source-bound safety answer only when final output is unusable."""

    display_fields = {
        "date": "日期",
        "version": "版本",
        "event": "活动",
        "version_number": "版本号",
        "version_name": "版本名称",
        "release_date": "发布日期",
        "update_time": "更新时间",
        "theme": "主题",
        "station": "站点",
        "stations": "站点",
    }
    lines: list[str] = []
    for item in selections:
        field_label = display_fields.get(item.field.casefold().strip(), item.field)
        if item.status == "supported" and item.fact:
            citations = "".join(
                f"[{source_id}]" for source_id in _selection_source_ids(item)
            )
            fact = re.sub(r"^\s*>\s*", "", item.fact).strip()
            lines.append(
                f"- {item.subject} · {field_label}：{fact} {citations}".rstrip()
            )
        elif item.status == "conflict":
            citations = "".join(
                f"[{source_id}]" for source_id in _selection_source_ids(item)
            )
            detail = (
                item.fact
                if item.fact
                and item.fact != "材料对这个字段给出了互相冲突的记录。"
                and len(item.fact) <= 120
                else "现有材料存在冲突，无法确认。"
            )
            lines.append(
                f"- {item.subject} · {field_label}：{detail}{citations}"
            )
        else:
            detail = (
                item.fact
                if item.fact
                and item.fact != "材料未给出这个字段。"
                and len(item.fact) <= 120
                else "现有材料未能确认。"
            )
            lines.append(f"- {item.subject} · {field_label}：{detail}")
    return "\n".join(lines).strip()


def _render_source_pairs(evidence: list[Evidence]) -> str:
    """Keep every RWKV summary inseparable from its source identifier."""

    return "\n".join(
        json.dumps(
            [
                item.source_id,
                {
                    "published_date": item.published_date or "unknown",
                    "url": item.url,
                    "title": item.title,
                    "source_relation": item.source_relation,
                    "summary": item.claim,
                },
            ],
            ensure_ascii=False,
        )
        for item in evidence
    )


def _bounded_audit_material(
    evidence: list[Evidence],
    max_chars: int,
    selections: list[FieldEvidenceSelection] | None = None,
) -> str:
    """Give the reviewer every source/field while enforcing a hard input bound."""

    if selections:
        return _bounded_field_material(selections, max_chars)[0]
    if not evidence:
        return ""
    overhead = sum(
        len(item.source_id) + len(item.published_date or "unknown") + 40
        for item in evidence
    )
    per_claim = max(120, (max_chars - overhead) // max(1, len(evidence)))
    rows = "\n".join(
        json.dumps(
            [
                item.source_id,
                {
                    "published_date": item.published_date or "unknown",
                    "summary": item.claim[:per_claim],
                },
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for item in evidence
    )
    if len(rows) <= max_chars:
        return rows
    return rows[:max_chars].rsplit("\n", 1)[0]


@dataclass(slots=True)
class _MaterialNode:
    source_ids: tuple[str, ...]
    summary: str
    retrieval_point: str = ""


def _branch_requirement(
    source_ids: tuple[str, ...],
    evidence_by_id: dict[str, Evidence],
    retrieval_point: str,
) -> str:
    queries = list(
        dict.fromkeys(
            evidence_by_id[source_id].retrieval_query
            for source_id in source_ids
            if source_id in evidence_by_id and evidence_by_id[source_id].retrieval_query
        )
    )
    return min(queries, key=len) if queries else retrieval_point


def _without_foreign_points(
    summary: str,
    foreign_points: set[str],
) -> str:
    """Drop foreign-branch clauses instead of discarding the useful output."""

    parts = re.split(r"([。！？!?；;\n]+)", summary)
    for index in range(0, len(parts), 2):
        clause_key = _normalized_text(parts[index])
        if any(
            _normalized_text(point) and _normalized_text(point) in clause_key
            for point in foreign_points
        ):
            parts[index] = ""
            if index + 1 < len(parts):
                parts[index + 1] = ""
    return _clean_final_answer("".join(parts)).strip()


@dataclass(slots=True)
class _FieldFactCandidate:
    subject: str
    field: str
    source_id: str
    fact: str
    relevance: float
    title: str = ""
    published_date: str = ""
    lineage: tuple[int, ...] | None = None
    url: str = ""
    quote: str = ""
    source_relation: str = "unclear"


def _render_material_nodes(nodes: list[_MaterialNode]) -> str:
    """Render each reduced summary as an inseparable lineage-summary pair."""

    return "\n".join(
        json.dumps(
            [
                list(node.source_ids),
                (
                    f"检索点：{node.retrieval_point}\n{node.summary}"
                    if node.retrieval_point
                    else node.summary
                ),
            ],
            ensure_ascii=False,
        )
        for node in nodes
    )


def _selection_source_ids(selection: FieldEvidenceSelection) -> list[str]:
    return list(
        dict.fromkeys(
            [
                *selection.source_ids,
                *([selection.source_id] if selection.source_id else []),
            ]
        )
    )


def _render_field_selections(
    selections: list[FieldEvidenceSelection], fact_chars: int | None = None
) -> str:
    """Keep a selected value bound to its subject, field, and source lineage."""

    subject_ids: dict[str, str] = {}
    for selection in selections:
        subject_ids.setdefault(selection.subject, f"R{len(subject_ids) + 1}")
    header = json.dumps(
        {
            "records": [
                [record_id, subject] for subject, record_id in subject_ids.items()
            ]
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    rows = "\n".join(
        json.dumps(
            [
                _selection_source_ids(selection),
                {
                    "record": subject_ids[selection.subject],
                    "field": selection.field,
                    "status": selection.status,
                    "fact": (
                        selection.fact[:fact_chars]
                        if fact_chars is not None
                        else selection.fact
                    ),
                },
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for selection in selections
    )
    return f"{header}\n{rows}" if rows else header


def _bounded_field_material(
    selections: list[FieldEvidenceSelection], max_chars: int
) -> tuple[str, bool]:
    """Fit every atomic field into the final context without repeating subjects."""

    rendered = _render_field_selections(selections)
    if len(rendered) <= max_chars:
        return rendered, False
    high = max((len(item.fact) for item in selections), default=0)
    low = 0
    best = _render_field_selections(selections, fact_chars=0)
    while low <= high:
        middle = (low + high) // 2
        candidate = _render_field_selections(selections, fact_chars=middle)
        if len(candidate) <= max_chars:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if len(best) > max_chars:
        # The configured budget can only be exceeded by adversarially long field
        # names; keep a syntactically complete prefix rather than a broken JSON row.
        lines = best.splitlines()
        kept: list[str] = []
        for line in lines:
            if kept and len("\n".join([*kept, line])) > max_chars:
                break
            kept.append(line)
        best = "\n".join(kept)
    return best, True


def _field_binding_applicable(
    question: str, records: list[ResearchRecord] | None
) -> bool:
    """Use atomic records for bounded facts, not open-ended or procedural tasks."""

    if not records or not all(record.fields for record in records):
        return False
    station_list_request = _station_list_records(records, question)
    current_release_question = bool(
        _recency_requested(question) and re.search(r"版本|更新", question)
    )
    if _broad_question(question) and not station_list_request and not current_release_question:
        return False
    return not bool(
        re.search(
            r"怎样|怎么|如何|示例|例子|步骤|教程|配置|代码|写法",
            re.sub(r"《[^》]+》", "", str(question or "")),
            flags=re.IGNORECASE,
        )
    )


def _is_station_field(field: str) -> bool:
    return bool(re.search(r"站点|站名|车站|stations?", str(field or ""), re.IGNORECASE))


def _route_number(text: str) -> int | None:
    match = re.search(r"(?<!\d)(\d{1,2})\s*号线", str(text or ""))
    if match:
        return int(match.group(1))
    chinese = re.search(r"([一二三四五六七八九十]{1,3})\s*号线", str(text or ""))
    if not chinese:
        return None
    digits = {character: index for index, character in enumerate("一二三四五六七八九", start=1)}
    value = chinese.group(1)
    if value == "十":
        return 10
    if "十" in value:
        tens, _, ones = value.partition("十")
        return (digits.get(tens, 1) * 10) + digits.get(ones, 0)
    return digits.get(value)


def _numeric_route_label(text: str) -> str:
    """Use the numeric line label commonly indexed by search providers."""

    return re.sub(
        r"[一二三四五六七八九十]{1,3}\s*号线",
        lambda match: (
            f"{_route_number(match.group(0))}号线"
            if _route_number(match.group(0)) is not None
            else match.group(0)
        ),
        text,
    )


def _station_list_records(
    records: list[ResearchRecord] | None, question: str
) -> bool:
    return bool(records) and all(
        record.fields
        and all(_is_station_field(field) for field in record.fields)
        and _route_number(f"{record.subject} {record.question} {question}") is not None
        for record in records
    )


def _route_station_list(record: ResearchRecord, source_material: str) -> list[str] | None:
    """Read a complete, explicitly labelled line list from its original source."""

    line_number = _route_number(f"{record.subject} {record.question}")
    if line_number is None:
        return None
    headings = list(
        re.finditer(
            r"(?<!\d)(?:\d{1,2}|[一二三四五六七八九十]{1,3})\s*号线"
            r"(?:\s*&\s*\d{1,2}\s*号线)?",
            str(source_material or ""),
        )
    )
    for index, heading in enumerate(headings):
        if _route_number(heading.group(0)) != line_number:
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(source_material)
        section = source_material[heading.end() : end]
        label = re.search(r"(?:沿途站点|沿线站点|途经站点)\s*[：:]\s*", section)
        if not label:
            continue
        listed = re.split(r"[。.!！?？\r\n]", section[label.end() :], maxsplit=1)[0]
        listed = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", listed)
        listed = re.sub(r"<[^>]*>", " ", listed)
        stations = [
            re.sub(r"站$", "", item.strip(" *#>\t\u3000"))
            for item in re.split(r"[—–−→、,，;；|]+", listed)
            if item.strip(" *#>\t\u3000")
        ]
        if len(stations) >= 5 and all(len(item) <= 16 for item in stations):
            if len(stations) == len(set(stations)):
                return stations
    return None


def _route_station_link_list(record: ResearchRecord, source: Evidence) -> list[str] | None:
    """Read a complete line-specific station table made of station links."""

    line_number = _route_number(f"{record.subject} {record.question}")
    if line_number is None or _route_number(source.title) != line_number:
        return None
    quote = source.quote
    linked = re.findall(
        r"\[([^\]]{2,30})\]\([^)]*/stations?/[^)]*\)", quote, re.IGNORECASE
    )
    stations = [" ".join(name.split()) for name in linked]
    table_complete = False
    if not stations:
        lines = quote.splitlines()
        for index, line in enumerate(lines):
            if not re.match(r"^\|.*(?:车站|站点|站名|Station).*\|\s*$", line, re.IGNORECASE):
                continue
            row_names: list[str] = []
            for following_index, following in enumerate(lines[index + 1 :], start=index + 1):
                if not following.startswith("|"):
                    table_complete = bool(row_names) and any(
                        rest.strip() for rest in lines[following_index:]
                    )
                    break
                first_cell = re.match(r"^\|\s*\[([^\]]{2,30})\]\([^)]+\)\s*\|", following)
                if first_cell:
                    row_names.append(" ".join(first_cell.group(1).split()))
            if table_complete:
                stations = row_names
                break
    if (
        len(stations) < 5
        or len(stations) > 80
        or len(stations) != len(set(stations))
        or any(not re.search(r"[\u3400-\u9fff]", name) for name in stations)
    ):
        return None
    declared_count = re.search(r"(?<!\d)(\d{1,2})\s*(?:座车站|个站点|站点)", quote)
    if declared_count and int(declared_count.group(1)) != len(stations):
        return None
    endpoints = re.search(
        r"(?m)^##\s*([^\n–—-]{2,30})\s*[–—-]\s*([^\n–—-]{2,30})\s*$",
        quote,
    )
    if endpoints:
        first, last = (" ".join(value.split()) for value in endpoints.groups())
        if (stations[0], stations[-1]) not in {(first, last), (last, first)}:
            return None
    elif not declared_count and not table_complete:
        return None
    return stations


def _source_domain(url: str) -> str:
    host = (urlparse(url).hostname or "").casefold().removeprefix("www.").removeprefix("m.")
    parts = host.split(".")
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in {
        "ac", "co", "com", "edu", "gov", "net", "org",
    }:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def _select_station_route_evidence(
    question: str,
    records: list[ResearchRecord],
    evidence: list[Evidence],
) -> tuple[list[FieldEvidenceSelection], list[str]]:
    """Prefer official lists; allow two independent agreeing route tables."""

    selections: list[FieldEvidenceSelection] = []
    warnings: list[str] = []
    for record in records:
        for field in record.fields:
            official_matches: dict[tuple[str, ...], list[Evidence]] = {}
            other_matches: dict[tuple[str, ...], list[Evidence]] = {}
            for item in evidence:
                stations = _route_station_list(record, f"{item.title}\n{item.quote}")
                if stations is None:
                    stations = _route_station_link_list(record, item)
                if stations:
                    key = min(tuple(stations), tuple(reversed(stations)))
                    target = official_matches if item.source_relation == "official" else other_matches
                    target.setdefault(key, []).append(item)
            chosen: tuple[tuple[str, ...], list[Evidence]] | None = None
            if len(official_matches) == 1:
                chosen = next(iter(official_matches.items()))
            elif not official_matches and len(other_matches) == 1:
                candidate = next(iter(other_matches.items()))
                if len({_source_domain(item.url) for item in candidate[1]}) >= 2:
                    chosen = candidate
                    warnings.append(
                        f"{record.subject}/{field}: complete route list corroborated by independent nonofficial sources"
                    )
            if chosen is not None:
                stations, sources = chosen
                sources.sort(
                    key=lambda item: (
                        item.source_relation == "official",
                        "/post_" in item.url.casefold(),
                        item.score,
                    ),
                    reverse=True,
                )
                distinct_sources: list[Evidence] = []
                seen_domains: set[str] = set()
                for source in sources:
                    domain = _source_domain(source.url)
                    if source.source_relation != "official" and domain in seen_domains:
                        continue
                    distinct_sources.append(source)
                    seen_domains.add(domain)
                source_ids = [item.source_id for item in distinct_sources[:3]]
                chosen_stations = _route_station_list(
                    record, f"{distinct_sources[0].title}\n{distinct_sources[0].quote}"
                ) or _route_station_link_list(record, distinct_sources[0])
                assert chosen_stations is not None
                selections.append(
                    FieldEvidenceSelection(
                        subject=record.subject,
                        field=field,
                        source_id=source_ids[0],
                        status="supported",
                        fact="\n".join(chosen_stations),
                        source_ids=source_ids,
                    )
                )
            else:
                reason = (
                    "official route pages disagree on the complete station list"
                    if len(official_matches) > 1
                    else "route tables disagree on the complete station list"
                    if len(other_matches) > 1
                    else "no official list or two independent route tables confirm a complete station list"
                )
                warnings.append(f"{record.subject}/{field}: {reason}"[:500])
                selections.append(
                    FieldEvidenceSelection(
                        subject=record.subject,
                        field=field,
                        source_id="",
                        status="missing",
                        fact="无法从可核对的完整线路列表中确认站点顺序。",
                    )
                )
    return selections, warnings


def _deterministic_station_answer(
    question: str,
    records: list[ResearchRecord] | None,
    selections: list[FieldEvidenceSelection] | None,
    evidence: list[Evidence],
) -> tuple[str, list[str]] | None:
    if not _station_list_records(records, question):
        return None
    station_selections = [
        item for item in (selections or []) if _is_station_field(item.field)
    ]
    if not station_selections:
        return None
    if any(item.status != "supported" for item in station_selections):
        return (
            "我没能从可靠的完整线路资料中核实站点顺序，暂时不能可靠列出。",
            [item.fact for item in station_selections if item.status != "supported"],
        )

    evidence_by_id = {item.source_id: item for item in evidence}
    answers: list[str] = []
    for selection in station_selections:
        stations = [item for item in selection.fact.splitlines() if item.strip()]
        selected_sources = [
            evidence_by_id[source_id]
            for source_id in (selection.source_ids or [selection.source_id])
            if source_id in evidence_by_id
        ]
        official_sources = [item for item in selected_sources if item.source_relation == "official"]
        source_ids = [
            source_id
            for source_id in (selection.source_ids or [selection.source_id])
            if source_id in evidence_by_id
            and (not official_sources or evidence_by_id[source_id].source_relation == "official")
        ][:2]
        if (
            len(stations) < 5
            or not source_ids
            or (not official_sources and len({_source_domain(item.url) for item in selected_sources}) < 2)
        ):
            return (
                "我没能从可靠的完整线路资料中核实站点顺序，暂时不能可靠列出。",
                ["official station evidence could not be rendered"],
            )
        citation = "".join(f"[{source_id}]" for source_id in source_ids)
        label = (
            f"{selection.subject}"
            if official_sources
            else f"根据两份独立线路站表，{selection.subject}"
        )
        answers.append(
            f"{label}共{len(stations)}站（{stations[0]}至{stations[-1]}）："
            f"{'、'.join(stations)}。{citation}"
        )
    return "\n".join(answers), []


def _deterministic_next_release_answer(
    question: str,
    selections: list[FieldEvidenceSelection] | None,
) -> str | None:
    """Do not let broad summaries replace a missing future release date."""

    if not re.search(r"下一个|下一版|后续版本", question):
        return None
    date_selections = [
        item
        for item in (selections or [])
        if re.search(
            r"日期|时间|上线|发布|update[_ ]?time|release[_ ]?date|\bdate\b|\btime\b",
            item.field,
            re.IGNORECASE,
        )
    ]
    if not date_selections:
        return None
    today = datetime.now().astimezone().date()
    for item in date_selections:
        if item.status != "supported":
            continue
        dates = _normalized_full_dates(item.fact)
        if dates and max(date.fromisoformat(value) for value in dates) > today:
            return None
    return f"截至 {_today()}，现有材料没有确认晚于当前日期的下一个版本更新时间；因此也无法可靠确认该版本主题。"


def _subject_aliases(subject: str) -> list[str]:
    aliases = [str(subject or "").strip()]
    titled = re.search(r"《[^》]{1,120}》", subject)
    if titled:
        aliases.append(titled.group(0))
    stripped = re.sub(
        r"正式服|当前|目前|最新|下一个|下一|最近一次|最新稳定版|版本|"
        r"的(?:完整)?信息$",
        " ",
        subject,
    )
    aliases.append(" ".join(stripped.split()))
    return list(
        dict.fromkeys(alias for alias in aliases if len(_normalized_text(alias)) >= 2)
    )


def _is_missing_fact_output(value: str) -> bool:
    return _normalized_text(value) in {
        "none",
        "missing",
        "无相关信息",
        "未提及",
        "没有",
        "没有提及",
    }


def _field_fact_signature(field: str, fact: str) -> str:
    """Cluster equivalent short field values without merging different fields."""

    if re.search(r"日期|时间|上线|发布|上市", field):
        full_date = re.search(
            r"(?<!\d)(\d{4})[年/.-](\d{1,2})[月/.-](\d{1,2})(?:日)?(?!\d)",
            fact,
        )
        if full_date:
            return "date:" + "-".join(str(int(value)) for value in full_date.groups())
    numbers = sorted(_normalized_numbers(fact))
    if numbers:
        return "numbers:" + ",".join(numbers)
    return "text:" + _normalized_text(fact)


def _fact_date_specificity(value: str) -> int:
    if re.search(r"(?<!\d)\d{4}[年/.-]\d{1,2}[月/.-]\d{1,2}(?:日)?(?!\d)", value):
        return 2
    if re.search(r"(?<!\d)\d{1,2}月\d{1,2}日(?!\d)", value):
        return 1
    return 0


def _version_title_fact(value: str) -> str:
    match = re.search(
        r"(?<!\d)(\d+(?:\.\d+)+)\s*版本\s*[「“\"]([^」”\"]{1,100})[」”\"]",
        str(value or ""),
    )
    if not match:
        return ""
    return f"{match.group(1)}版本「{match.group(2)}」"


def _version_order(value: str) -> tuple[int, ...] | None:
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)+)(?!\d)", str(value or ""))
    return tuple(int(part) for part in match.group(1).split(".")) if match else None


def _version_lineage(value: str) -> tuple[int, ...] | None:
    """Read a release lineage from either v24 or a dotted patch version."""

    dotted = _version_order(value)
    if dotted:
        return dotted
    plain = re.fullmatch(r"\s*(\d{1,3})\s*", str(value or ""))
    if plain:
        return (int(plain.group(1)),)
    match = re.search(r"(?<![\w.])[vV](\d+)(?![\w.])", str(value or ""))
    return (int(match.group(1)),) if match else None


def _candidate_supports_resolved_fact(
    fact: str, candidate: _FieldFactCandidate
) -> bool:
    """Validate one fact-source tuple before sources are ever combined."""

    material = f"{candidate.title} {candidate.fact}"
    return _copied_fact_supported(fact, material) and not bool(
        _unsupported_summary_bindings(fact, material)
    )


def _field_qualifier_supported(
    record: ResearchRecord,
    field: str,
    fact: str,
    source_material: str,
) -> bool:
    """Keep status qualifiers on the same local row/sentence as the fact."""

    next_release = bool(
        re.search(r"下一个|下一版|后续版本", f"{record.question} {record.subject}")
    )
    date_field = bool(
        re.search(
            r"日期|时间|上线|发布|update[_ ]?time|release[_ ]?date|\bdate\b|\btime\b",
            field,
            re.IGNORECASE,
        )
    )
    if next_release and date_field:
        dates = _normalized_full_dates(fact)
        if dates and max(
            date.fromisoformat(value) for value in dates
        ) <= datetime.now().astimezone().date():
            return False

    if not re.search(r"LTS|长期支持", f"{record.question} {field}", re.IGNORECASE):
        return True
    target = ""
    version_target = False
    if re.search(r"版本|补丁|patch|release", field, re.IGNORECASE):
        version = re.search(r"(?<!\d)v?(\d+(?:\.\d+)*)(?!\d)", fact, re.IGNORECASE)
        if version:
            target = version.group(1)
            version_target = True
    if not target:
        compact_fact = " ".join(str(fact or "").split()).strip(" ，；。:：")
        if len(compact_fact) <= 80:
            target = compact_fact
    if not target:
        return False
    target_pattern = re.compile(
        rf"(?<![\d.])v?\s*{re.escape(target)}(?![\d.])"
        if version_target
        else re.escape(target),
        re.IGNORECASE,
    )
    contexts: list[str] = []
    for line in source_material.splitlines():
        if target_pattern.search(line):
            contexts.append(line)
    if not contexts:
        for match in target_pattern.finditer(source_material):
            contexts.append(
                source_material[max(0, match.start() - 160) : match.end() + 160]
            )
    patch_field = bool(re.search(r"补丁|patch", field, re.IGNORECASE))
    conflicting_status = any(
        re.search(
            r"upcoming\s+LTS|即将(?:成为|进入)?\s*LTS|"
            r"\(\s*Current\s*\)|\|\s*Current\s*\|",
            context,
            re.IGNORECASE,
        )
        for context in contexts
    )
    if conflicting_status:
        return False
    for context in contexts:
        if re.search(
            r"\(\s*LTS\s*\)|\|\s*LTS\s*\||"
            r"\b(?:Active|Maintenance)\s+LTS\b|"
            r"\bLTS\b|活跃的?\s*LTS|维护中的?\s*LTS|长期支持",
            context,
            re.IGNORECASE,
        ):
            return True
    # A neutral patch page can inherit the already resolved LTS major lineage.
    return patch_field and bool(contexts)


def _local_fact_lineage(field: str, fact: str, source_material: str) -> tuple[int, ...] | None:
    """Recover the version lineage from the same row as a copied field value."""

    if re.search(r"版本|补丁|patch|release", field, re.IGNORECASE):
        return _version_lineage(fact) or (
            (int(match.group(1)),)
            if (match := re.search(r"(?<!\d)v?(\d{1,3})(?!\d)", fact, re.IGNORECASE))
            else None
        )
    compact_fact = " ".join(str(fact or "").split()).strip(" ，；。:：")
    if not compact_fact or len(compact_fact) > 80:
        return None
    for line in source_material.splitlines():
        if not re.search(re.escape(compact_fact), line, re.IGNORECASE):
            continue
        versions = list(
            re.finditer(
                r"(?<![\d.])v?(\d{1,3}(?:\.\d+)*)(?![\d.])",
                line,
                re.IGNORECASE,
            )
        )
        if versions:
            return tuple(int(part) for part in versions[0].group(1).split("."))
    return None


def _field_source_snippets(
    record: ResearchRecord, field: str, source_material: str, max_chars: int = 3000
) -> str:
    """Expose only compact, qualifier-bearing source rows to the field reader."""

    requires_lts = bool(
        re.search(r"LTS|长期支持", f"{record.question} {field}", re.IGNORECASE)
    )
    if not requires_lts:
        return ""
    rows: list[str] = []
    total = 0
    for raw_line in source_material.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line or not re.search(r"LTS|长期支持", line, re.IGNORECASE):
            continue
        if re.search(
            r"版本|补丁|patch|release|代号|codename", field, re.IGNORECASE
        ) and not re.search(
            r"(?<!\d)v?\d+(?:\.\d+)*(?!\d)", line, re.IGNORECASE
        ):
            continue
        if re.search(r"代号|codename", field, re.IGNORECASE) and not (
            line.count("|") >= 3
            or re.search(r"['\"“”‘’][A-Za-z][^'\"“”‘’]{1,40}['\"“”‘’]", line)
        ):
            continue
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        if re.search(r"代号|codename", field, re.IGNORECASE):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) >= 2 and cells[1] and cells[1] != "-":
                line = f"代号：{cells[1]}；版本：{cells[0]}；状态：LTS"
            elif quoted := re.search(
                r"['\"“”‘’]([A-Za-z][^'\"“”‘’]{1,40})['\"“”‘’]", line
            ):
                line = f"代号：{quoted.group(1)}；记录：{line}"
        if line in rows:
            continue
        if rows and total + len(line) > max_chars:
            break
        rows.append(line)
        total += len(line)
    selected_rows = rows[:16]
    if _recency_requested(record.question):
        selected_rows.sort(
            key=lambda item: _version_order(item)
            or _version_lineage(item)
            or ()
        )
    return "\n".join(selected_rows)


def _structured_field_candidates(
    record: ResearchRecord,
    field: str,
    evidence: Evidence,
    relevance: float,
) -> list[_FieldFactCandidate]:
    """Preserve exact release facts from titles and version tables."""

    field_key = field.casefold().strip()
    release_title = re.search(
        r"(?<!\d)(?P<version>\d+(?:\.\d+){1,3})\s*(?:全新|新)?\s*版本"
        r"(?:\s*[「“\"](?P<name>[^」”\"]{1,100})[」”\"])?",
        evidence.title,
    )
    current_release = bool(
        _recency_requested(record.question)
        and not re.search(r"下一个|下一版|后续版本", record.question)
        and re.search(r"上线|更新公告|更新说明|当前版本|最新版本", evidence.title)
        and not re.search(r"即将|将于|预下载|前瞻|预览", evidence.title)
    )
    if release_title and current_release:
        fact = ""
        if field_key == "version_number" or re.search(r"版本号|当前版本|主版本", field):
            fact = f"{release_title.group('version')}版本"
        elif field_key == "version_name" or re.search(r"版本主题|版本名称|版本名", field):
            fact = str(release_title.group("name") or "").strip()
        if fact:
            return [
                _FieldFactCandidate(
                    subject=record.subject,
                    field=field,
                    source_id=evidence.source_id,
                    fact=fact,
                    relevance=relevance,
                    title=evidence.title,
                    published_date=evidence.published_date,
                    lineage=tuple(
                        int(part)
                        for part in release_title.group("version").split(".")
                    ),
                    url=evidence.url,
                    quote=f"{evidence.title}\n{evidence.quote}"[:1200],
                    source_relation=evidence.source_relation,
                )
            ]
        if field_key == "release_date" or re.search(r"更新日期|更新时间|更新开始时间|上线日期|发布日期", field):
            dated = re.search(
                r"(?:更新开始时间|更新时间|更新日期|版本上线时间)"
                r"[^0-9]{0,20}"
                r"(?P<date>20\d{2}\s*(?:[/.-]|年)\s*\d{1,2}"
                r"\s*(?:[/.-]|月)\s*\d{1,2}\s*日?"
                r"(?:\s*\d{1,2}:\d{2})?)",
                evidence.quote[:4000],
            )
            if dated:
                fact = dated.group("date").strip()
                dates = _normalized_full_dates(fact)
                if dates and max(date.fromisoformat(value) for value in dates) <= datetime.now().astimezone().date():
                    return [
                        _FieldFactCandidate(
                            subject=record.subject,
                            field=field,
                            source_id=evidence.source_id,
                            fact=fact,
                            relevance=relevance,
                            title=evidence.title,
                            published_date=evidence.published_date,
                            lineage=tuple(
                                int(part)
                                for part in release_title.group("version").split(".")
                            ),
                            url=evidence.url,
                            quote=f"{evidence.title}\n{evidence.quote}"[:1200],
                            source_relation=evidence.source_relation,
                        )
                    ]

    if not re.search(r"代号|codename", field, re.IGNORECASE):
        return []
    source_material = f"{evidence.title}\n{evidence.quote}"
    snippets = _field_source_snippets(record, field, source_material)
    candidates: list[_FieldFactCandidate] = []
    for match in re.finditer(
        r"代号：(?P<fact>[^；\n]{1,60})；版本：v?(?P<version>\d{1,3}(?:\.\d+)*)",
        snippets,
        re.IGNORECASE,
    ):
        fact = match.group("fact").strip()
        if not fact or fact == "-" or re.search(r"\d", fact):
            continue
        candidates.append(
            _FieldFactCandidate(
                subject=record.subject,
                field=field,
                source_id=evidence.source_id,
                fact=fact,
                relevance=relevance,
                title=evidence.title,
                published_date=evidence.published_date,
                lineage=tuple(int(part) for part in match.group("version").split(".")),
                url=evidence.url, quote=source_material[:1200],
                source_relation=evidence.source_relation,
            )
        )
    return candidates


def _structured_price_candidates(
    record: ResearchRecord,
    field: str,
    evidence: Evidence,
    relevance: float,
) -> list[_FieldFactCandidate]:
    """Copy prices whose number and field label share an original source clause."""

    if not re.search(r"发行价|开盘价|收盘价", field):
        return []
    quote = evidence.quote[:12000]
    source_material = f"{evidence.title}\n{quote}"
    subject_key = _normalized_text(record.subject.strip("《》 "))
    if subject_key and subject_key not in _normalized_text(source_material[:1800]):
        return []
    price_pattern = r"(?<!\d)\d+(?:[.,]\d+)?\s*(?:元|美元|人民币|USD|CNY|RMB|英镑|欧元)(?:\s*/\s*股)?"
    candidates: list[_FieldFactCandidate] = []
    seen: set[str] = set()
    for match in re.finditer(price_pattern, quote, re.IGNORECASE):
        paragraph_start = quote.rfind("\n", 0, match.start()) + 1
        paragraph_end = quote.find("\n", match.end())
        paragraph = quote[paragraph_start:paragraph_end if paragraph_end >= 0 else len(quote)]
        if subject_key and subject_key not in _normalized_text(paragraph):
            continue
        fact = " ".join(match.group(0).split())
        if fact in seen or not _price_fact_bound_to_field(field, fact, source_material):
            continue
        seen.add(fact)
        candidates.append(
            _FieldFactCandidate(
                subject=record.subject,
                field=field,
                source_id=evidence.source_id,
                fact=fact,
                relevance=relevance,
                title=evidence.title,
                published_date=evidence.published_date,
                url=evidence.url,
                quote=source_material[:1200],
                source_relation=evidence.source_relation,
            )
        )
        if len(candidates) >= 3:
            break
    return candidates


def _chunk_material_nodes(
    nodes: list[_MaterialNode], *, max_chars: int, fan_in: int
) -> list[list[_MaterialNode]]:
    """Bound every reducer input by both lineage count and rendered size."""

    groups: list[list[_MaterialNode]] = []
    current: list[_MaterialNode] = []
    current_chars = 0
    for node in nodes:
        rendered_chars = len(_render_material_nodes([node]))
        exceeds = current and (
            len(current) >= fan_in or current_chars + rendered_chars > max_chars
        )
        if exceeds:
            groups.append(current)
            current = []
            current_chars = 0
        current.append(node)
        current_chars += rendered_chars
    if current:
        groups.append(current)
    return groups


def _chunk_material_nodes_by_retrieval_point(
    nodes: list[_MaterialNode], *, max_chars: int, fan_in: int
) -> list[list[_MaterialNode]]:
    """Finish each search point before any cross-point funnel reduction."""

    point_groups: dict[str, list[_MaterialNode]] = {}
    for node in nodes:
        point_groups.setdefault(node.retrieval_point, []).append(node)
    if not any(point and len(items) > 1 for point, items in point_groups.items()):
        return _chunk_material_nodes(nodes, max_chars=max_chars, fan_in=fan_in)
    groups: list[list[_MaterialNode]] = []
    for items in point_groups.values():
        groups.extend(_chunk_material_nodes(items, max_chars=max_chars, fan_in=fan_in))
    return groups


def _combined_retrieval_point(nodes: list[_MaterialNode]) -> str:
    return " | ".join(
        dict.fromkeys(node.retrieval_point for node in nodes if node.retrieval_point)
    )


def _retrieval_points_collapsed(nodes: list[_MaterialNode]) -> bool:
    points = [node.retrieval_point for node in nodes]
    return bool(points) and all(points) and len(set(points)) == len(points)


def _source_relevance(question: str, evidence: Evidence) -> float:
    question_terms = _claim_terms(question)
    # A model summary can contain unsupported terms. Rank with the page's
    # actual title and source text so invented claims cannot boost a hit.
    source_terms = _claim_terms(f"{evidence.title} {evidence.quote[:2000]}")
    coverage = len(question_terms & source_terms) / max(1, len(question_terms))
    raw_score = max(0.0, float(evidence.score or 0.0))
    normalized_score = min(1.0, raw_score / 3.0) if raw_score > 1.0 else raw_score
    authority_bonus = max(0, min(4, int(getattr(evidence, "authority", 0) or 0))) * 0.04
    return coverage * 0.65 + normalized_score * 0.35 + authority_bonus


def _document_answer_points(question: str) -> list[str]:
    """Recover an explicit user checklist without asking a model to plan again."""

    text = " ".join(str(question or "").split()).strip()
    if not text:
        return []
    match = re.search(r"[:：]\s*([^。！？!?]+)", text) or re.search(
        r"(?:说明|包括|涵盖)\s*([^。！？!?]+)", text
    )
    if not match:
        return []
    candidate = match.group(1)
    parts = [
        re.sub(r"^(?:说明|回答|总结|比较)\s*", "", part).strip(" ：:。；;，,")
        for part in re.split(r"\s*(?:、|，|,|；|;|以及|和)\s*", candidate)
    ]
    points = list(dict.fromkeys(part for part in parts if 2 <= len(part) <= 60))
    return points if 2 <= len(points) <= 10 else []


def _relevant_markdown_tables(question: str, material: str) -> str:
    """Preserve exact document table rows beside a lossy model summary."""

    groups: list[list[str]] = []
    current: list[str] = []
    for line in str(material or "").splitlines():
        if line.strip().startswith("|") and line.count("|") >= 2:
            current.append(line.rstrip())
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    question_terms = _claim_terms(question)
    required_overlap = min(3, max(2, len(question_terms) // 4))
    selected: list[str] = []
    total = 0
    for group in groups:
        if len(group) < 2:
            continue
        table = "\n".join(group)
        if question_terms and len(question_terms & _claim_terms(table)) < required_overlap:
            continue
        if selected and total + len(table) > 4000:
            break
        selected.append(table)
        total += len(table)
    return "\n\n".join(selected)


def _document_point_anchors(
    question: str, evidence: list[Evidence], max_anchors: int = 10
) -> list[tuple[str, Evidence]]:
    """Keep one direct map result near the final reader for every asked item."""

    points = _document_answer_points(question)
    if not points or not evidence:
        return []
    selected: list[tuple[str, Evidence]] = []
    used: set[str] = set()
    for point in points:
        point_terms = frozenset(_claim_terms(point))

        def rank(
            item: Evidence,
            selected_point: str = point,
            selected_terms: frozenset[str] = point_terms,
        ) -> tuple[float, float, float, float]:
            material = f"{item.title} {item.claim}"
            source_terms = _claim_terms(material)
            overlap = len(selected_terms & source_terms) / max(1, len(selected_terms))
            exact = float(
                _normalized_text(selected_point) in _normalized_text(material)
            )
            numeric = float(bool(_normalized_numbers(item.claim)))
            return (
                exact,
                overlap,
                numeric,
                _source_relevance(selected_point, item),
            )

        candidates = [item for item in evidence if item.source_id not in used]
        if not candidates:
            candidates = evidence
        best = max(candidates, key=rank)
        selected.append((point, best))
        used.add(best.source_id)
        if len(selected) >= max_anchors:
            break
    return selected


def _recency_requested(question: str) -> bool:
    return bool(
        re.search(
            r"今日|今天|当前|现在|最新|刚刚|本周|这周|近期|最近|本月|今年|下一个|下一版|后续版本",
            question,
        )
    )


def _preserve_news_window(question: str, queries: list[str]) -> list[str]:
    """Keep an explicit news time window in every planned search branch."""

    match = re.search(r"最近一周|近一周|过去一周|本周|这周|最近一月|近一月|本月|今天|今日", question)
    if not match:
        return queries
    window = match.group(0)
    return [
        query if window in query else f"{query} {window}"[:800]
        for query in queries
    ]


def _field_query_phrase(subject: str, field: str, question: str) -> str:
    """Render a planned field as search terms without exposing schema names."""

    chinese = bool(re.search(r"[\u3400-\u9fff]", question))
    aliases = {
        "date": "日期" if chinese else "date",
        "version": "版本" if chinese else "version",
        "event": "活动" if chinese else "event",
        "update_time": "更新时间" if chinese else "update time",
        "release_date": "发布日期" if chinese else "release date",
        "version_number": "版本号" if chinese else "version number",
        "version_name": "版本名称" if chinese else "version name",
        "theme": ("版本主题" if "版本" in question else "主题") if chinese else "theme",
        "station": "站点" if chinese else "station",
        "stations": "站点" if chinese else "stations",
    }
    label = aliases.get(field.casefold().strip(), field.strip())
    base = " ".join(str(subject or "").split()).strip()
    if label and _normalized_text(label) not in _normalized_text(base):
        base = f"{base} {label}".strip()
    return base


def _fallback_record_queries(
    question: str,
    records: list[ResearchRecord],
    limit: int,
) -> tuple[list[str], list[str]]:
    """Retain the planned object and fields if model search design is invalid."""

    queries: list[str] = []
    points: list[str] = []
    recent = _recency_requested(question)
    next_release = bool(re.search(r"下一个|下一版|后续版本", question))
    current_month = _today()[:7].replace("-", "年") + "月"
    for record in records:
        for field in record.fields or [record.question]:
            stem = _field_query_phrase(record.subject, field, question)
            qualifier = "下一个版本 预告" if next_release else ""
            if qualifier and "下一个" in stem:
                qualifier = "预告"
            suffix = (
                f"{qualifier} {current_month} 最新 官方公告"
                if recent
                else "官方资料"
            )
            query = " ".join(f"{stem} {suffix}".split())[:800]
            if query and query not in queries:
                queries.append(query)
                points.append(stem[:160])
            if len(queries) >= limit:
                return queries, points
    return queries, points


def _missing_field_queries(
    question: str,
    selections: list[FieldEvidenceSelection] | None,
    tried_queries: list[str],
    limit: int,
) -> list[str]:
    """Search unresolved fields with a fresh, answer-neutral query each round."""

    tried = [_normalized_text(query) for query in tried_queries]
    recent = _recency_requested(question)
    suffixes = (
        ("官方 更新公告 最新", "官方 新闻公告 预告", "官方 发布计划")
        if recent
        else ("官方资料", "官方文档", "权威来源")
    )
    result: list[str] = []
    unresolved = [
        selection for selection in selections or []
        if selection.status != "supported"
    ]
    unresolved.sort(
        key=lambda selection: sum(
            _normalized_text(
                _field_query_phrase(selection.subject, selection.field, question)
            ) in previous
            for previous in tried
        )
    )
    for selection in unresolved:
        stem = _field_query_phrase(selection.subject, selection.field, question)
        for suffix in suffixes:
            candidate = f"{stem} {suffix}".strip()[:800]
            key = _normalized_text(candidate)
            if key and not any(key in previous for previous in tried):
                result.append(candidate)
                tried.append(key)
                break
        if len(result) >= limit:
            break
    return result


def _freshness_review_queries(
    question: str,
    evidence: list[Evidence],
    tried_queries: list[str],
    field_selections: list[FieldEvidenceSelection] | None,
    limit: int,
) -> list[str]:
    """Require an explicit current/latest statement for release-like fields.

    A product release page proves that a release exists, but not that no newer
    release exists.  Keep the guard answer-neutral: it asks for an index/list
    and never copies the candidate version into the next search query.
    """

    if not _recency_requested(question) or not field_selections:
        return []
    evidence_by_id = {item.source_id: item for item in evidence}
    tried = {_normalized_text(item) for item in tried_queries}
    freshness_challenge_tried = any(
        re.search(r"releases?index|releaseschedule|版本列表|发布列表", item)
        for item in tried
    )
    queries: list[str] = []
    for selection in field_selections:
        if selection.status != "supported" or not re.search(
            r"版本|补丁|patch|release|日期|时间|上线|update|\bdate\b|\btime\b",
            selection.field,
            re.IGNORECASE,
        ):
            continue
        raw_support = [
            f"{item.title}\n{item.quote}"
            for source_id in _selection_source_ids(selection)
            if (item := evidence_by_id.get(source_id)) is not None
        ]
        explicitly_current = any(
            re.search(r"最新|当前|latest|current", material, re.IGNORECASE)
            and _copied_fact_supported(selection.fact, material)
            for material in raw_support
        )
        if explicitly_current and (
            freshness_challenge_tried
            or len(_selection_source_ids(selection)) >= 2
        ):
            continue
        stem = _field_query_phrase(selection.subject, selection.field, question)
        publisher_host = next(
            (
                host
                for source_id in _selection_source_ids(selection)
                if (item := evidence_by_id.get(source_id)) is not None
                if re.search(r"官网|官方网站|official\s+(?:site|website)", item.title, re.IGNORECASE)
                if (host := urlparse(item.url).hostname)
            ),
            "",
        )
        if re.search(r"[\u3400-\u9fff]", selection.subject):
            candidates = [
                f"site:{publisher_host} {selection.subject} 最新版本 上线 官方公告"
                if publisher_host else "",
                f"{stem} 官方 版本列表 更新公告 最新",
                f"{stem} 官方 更新计划 预告",
            ]
        else:
            candidates = [
                f"site:{publisher_host} {selection.subject} latest release"
                if publisher_host else "",
                f"{stem} 官方 releases index 版本列表 最新",
                f"{stem} 官方 release schedule 当前",
            ]
        query = next(
            (
                item
                for item in candidates
                if item and not any(_normalized_text(item) in previous for previous in tried)
            ),
            "",
        )
        if query and query not in queries:
            queries.append(query)
        if len(queries) >= limit:
            break
    return queries


def _broad_question(question: str) -> bool:
    return bool(
        re.search(
            r"哪些|有哪些|推荐|比较|对比|总结|综述|盘点|动态|新闻|怎么选|如何选",
            str(question or ""),
            flags=re.IGNORECASE,
        )
    )


def _valid_discovered_subject(question: str, subject: str) -> bool:
    """Reject field values and public events masquerading as set members."""

    value = " ".join(str(subject or "").split()).strip()
    if not value:
        return False
    game_set_question = bool(
        re.search(r"二游|二次元(?:游戏|手游)|游戏(?:本体|版本|主题)", question)
    )
    event_or_field = bool(
        re.search(
            r"(?:动漫|动画|游戏)(?:节|展|展会|大会)$|"
            r"(?:发布会|见面会|赛事|比赛|活动|版本|主题|排行榜|"
            r"产品|厂商|项目|品类|赛道|阵营|名单)$",
            value,
        )
    )
    return not (game_set_question and event_or_field)


def _published_timestamp(value: str) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, OverflowError):
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return parsed.timestamp()


def _latest_effective_material_timestamp(value: str) -> float:
    """Read the newest already-effective date mentioned in a source summary."""

    local_now = datetime.now().astimezone()
    today = local_now.date()
    timestamps: list[float] = []
    for match in re.finditer(
        r"(?<!\d)(20\d{2})\s*(?:年|[-/.])\s*(1[0-2]|0?[1-9])"
        r"(?:\s*(?:月|[-/.])\s*(3[01]|[12]\d|0?[1-9])\s*日?)?",
        str(value or ""),
    ):
        year, month, raw_day = match.groups()
        try:
            day = int(raw_day) if raw_day else 1
            parsed_at = datetime(int(year), int(month), day, tzinfo=local_now.tzinfo)
            parsed = parsed_at.date()
        except ValueError:
            continue
        if parsed <= today:
            timestamps.append(parsed_at.timestamp())
    return max(timestamps, default=0.0)


def _final_evidence_order(question: str, evidence: list[Evidence]) -> list[Evidence]:
    """Place the strongest pair nearest the question while retaining all pairs."""

    def order_group(group: list[Evidence]) -> list[Evidence]:
        if not _recency_requested(question):
            return sorted(
                group,
                key=lambda item: (_source_relevance(question, item), item.score),
            )
        return sorted(
            group,
            key=lambda item: (
                _published_timestamp(item.published_date) is not None,
                _published_timestamp(item.published_date) or 0.0,
                _source_relevance(question, item),
                item.score,
            ),
        )

    if not any(item.retrieval_point for item in evidence):
        return order_group(evidence)
    point_groups: dict[str, list[Evidence]] = {}
    for item in evidence:
        point_groups.setdefault(item.retrieval_point, []).append(item)
    return [item for group in point_groups.values() for item in order_group(group)]


def _verified_source_relation(url: str, model_relation: str) -> str:
    host = (urlparse(url).hostname or "").casefold().removeprefix("www.")
    if any(
        host == value or host.endswith(f".{value}") for value in _KNOWN_SECONDARY_HOSTS
    ):
        return "secondary"
    if host == "gov.cn" or host.endswith((".gov.cn", ".gov.hk", ".gov.uk", ".gov.sg")):
        return "official"
    return model_relation if model_relation in {"official", "secondary"} else "unclear"


def _yaml_example_errors(answer: str, question: str) -> list[str]:
    """Check generated YAML syntax and Compose nesting without supplying facts."""

    blocks = re.findall(
        r"^[ \t]*```(?:yaml|yml)[ \t]*\n(.*?)\n[ \t]*```[ \t]*$",
        str(answer or ""),
        flags=re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    compose_example = bool(
        re.search(r"docker[\s-]*compose", question, re.IGNORECASE)
        and re.search(r"示例|例子|example|sample", question, re.IGNORECASE)
    )
    errors: list[str] = []
    full_compose_blocks = 0
    for index, block in enumerate(blocks, start=1):
        try:
            parsed = yaml.safe_load(textwrap.dedent(block))
        except yaml.YAMLError as exc:
            errors.append(f"YAML 示例 {index} 语法无效：{type(exc).__name__}")
            continue
        if not compose_example or not isinstance(parsed, dict) or "services" not in parsed:
            continue
        full_compose_blocks += 1
        services = parsed.get("services")
        if not isinstance(services, dict) or not services:
            errors.append(f"YAML 示例 {index} 的 services 必须包含服务映射")
            continue
        if not all(isinstance(service, dict) for service in services.values()):
            errors.append(f"YAML 示例 {index} 的每个服务必须是映射")
            continue
        if "healthcheck" in question.casefold() and not any(
            isinstance(service.get("healthcheck"), dict)
            for service in services.values()
        ):
            errors.append(f"YAML 示例 {index} 缺少服务内的 healthcheck 映射")
    if compose_example and not full_compose_blocks:
        errors.append("问题要求完整 Compose 示例，但回答没有 services 代码块")
    return errors


def _clean_final_answer(value: str) -> str:
    text = str(value or "").strip()
    wrapper = re.fullmatch(
        r"\x60{3}(?:text|markdown)\s*\n([\s\S]*?)\n\x60{3}",
        text,
        flags=re.IGNORECASE,
    )
    if wrapper:
        text = wrapper.group(1).strip()
    text = re.sub(
        r"^\s*(?:最终答案|最终回答|回答|分支总结|汇总材料)\s*[:：]\s*",
        "",
        text,
    )
    text = re.sub(r"^\s*根据(?:以上|上述|提供的)?材料[，,:：]\s*", "", text)
    text = re.sub(
        r"(^|[。！？!?]\s*)材料来源\s*[:：][^。！？!?]*(?:[。！？!?]|$)",
        r"\1",
        text,
    )
    text = re.sub(
        r"(?m)^\s*[-*]?\s*[^。\n]{0,40}来源于材料\s*\d[^\n]*$",
        "",
        text,
    )
    text = re.sub(
        r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?(?:材料)?来源(?:\*\*)?\s*[:：]"
        r"(?:[、，,;；\s]*(?:\[\s*S\d+\s*\])*)*$",
        "",
        text,
    )
    text = re.sub(
        r"(?ms)\n*\s*(?:#{1,6}\s*|\*\*)?来源身份索引[^\n]*\n(?:^\s*\{[^\n]*$\n?)+",
        "",
        text,
    )
    # Salvage no_tool.arguments.reason before stripping stray <tool_call> tags
    for tc_match in re.finditer(
        r"<tool_call\b[^>]*>(.*?)</tool_call\s*>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        try:
            tc_obj = json.loads(tc_match.group(1).strip(), strict=False)
            if isinstance(tc_obj, dict) and str(tc_obj.get("name") or "").lower() == "no_tool":
                args_obj = tc_obj.get("arguments")
                if isinstance(args_obj, dict) and str(args_obj.get("reason") or "").strip():
                    text = text.replace(tc_match.group(0), str(args_obj["reason"]).strip())
        except Exception:  # noqa: BLE001
            pass
    text = re.sub(
        r"<tool_call\b[^>]*>.*?</tool_call\s*>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    text = re.sub(
        r"[\[\【]\s*s(\d+)\s*[\]\】]",
        lambda match: f"[S{match.group(1)}]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\s*[（(]\s*来源\s*[:：]\s*(S\d+(?:[、，,\s]+S\d+)*)\s*[)）]",
        lambda match: " "
        + "".join(f"[S{num}]" for num in re.findall(r"\d+", match.group(1))),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\s*[（(]\s*来源\s*S\d+\s*[)）]",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"([。！？!?；;])\s*((?:\[S\d+\])+)",
        r" \2\1",
        text,
    )
    text = _deduplicate_final_output(text).strip()
    if text.count("```") % 2:
        text = f"{text}\n```"
    return text


def _contains_prompt_leakage(value: str) -> bool:
    """Reject RWKV continuations that copy internal reducer instructions."""

    text = str(value or "")
    markers = (
        "当前检索点：",
        "检索要求：",
        "只输出合并后的材料",
        "根据以上材料直接回答问题",
        "只回答这些检索点：",
        "最终回答：",
        "用户要求总结",
        "概括这一段本身记录的信息",
        "这段属于用户要求总结的文档",
        "只有段落没有实际信息时",
        "按问题中的问项组织",
        "按问项组织，每个问项",
        "每个问项仅说明一次",
        "未提供的信息标注",
    )
    return any(marker in text for marker in markers)


def _deduplicate_final_output(value: str) -> str:
    """Remove exact generation loops without rewriting the model's answer."""

    lines: list[str] = []
    seen: set[str] = set()
    in_code = False
    raw_lines = str(value or "").splitlines()
    last_content = max(
        (index for index, line in enumerate(raw_lines) if line.strip()), default=-1
    )
    for index, raw_line in enumerate(raw_lines):
        line = raw_line.rstrip()
        if line.lstrip().startswith("```"):
            in_code = not in_code
            lines.append(line)
            continue
        if in_code:
            lines.append(line)
            continue

        line = _deduplicate_delimited_fragments(line)
        plain = re.sub(r"\[S\d+\]", "", line, flags=re.IGNORECASE)
        plain = re.sub(r"^\s*(?:[-*+]\s+|\d{1,3}[.)、]\s*)", "", plain)
        normalized = _normalized_text(plain)
        if normalized and (
            normalized in seen
            or (
                index == last_content
                and len(normalized) >= 6
                and any(previous.startswith(normalized) for previous in seen)
            )
        ):
            continue
        if normalized:
            seen.add(normalized)
        if index == last_content and _has_unbalanced_delimiters(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def _deduplicate_delimited_fragments(line: str) -> str:
    """Collapse exact repeated items in a comma- or semicolon-delimited list."""

    if sum(line.count(delimiter) for delimiter in ("、", "；", ";")) < 2:
        return line
    parts = re.split(r"([、；;])", line)
    rendered: list[str] = []
    seen: set[str] = set()
    pending_delimiter = ""
    for index, fragment in enumerate(parts):
        if index % 2:
            pending_delimiter = fragment
            continue
        if _has_unbalanced_delimiters(fragment):
            continue
        plain = re.sub(r"\[S\d+\]", "", fragment, flags=re.IGNORECASE)
        plain = re.sub(
            r"^\s*(?:[-*#]+\s*)?[^：:\n]{1,20}[:：]\s*", "", plain
        )
        normalized = _normalized_text(plain)
        duplicate = len(normalized) >= 4 and any(
            normalized == previous
            or normalized in previous
            or previous in normalized
            for previous in seen
        )
        if duplicate:
            pending_delimiter = ""
            continue
        if len(normalized) >= 4:
            seen.add(normalized)
        if rendered and pending_delimiter:
            rendered.append(pending_delimiter)
        rendered.append(fragment)
        pending_delimiter = ""
    return "".join(rendered)


def _has_unbalanced_delimiters(value: str) -> bool:
    """Drop only visibly truncated list tails produced at the token boundary."""

    text = re.sub(r"\[S\d+\]", "", value, flags=re.IGNORECASE)
    return (
        text.count("（") != text.count("）")
        or text.count("(") != text.count(")")
        or text.count("**") % 2 != 0
    )


def _clean_standalone_question(value: str, fallback: str) -> str:
    text = str(value or "").strip()
    text = re.sub(r"^\x60{3}(?:text|markdown)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\x60{3}$", "", text)
    text = re.sub(
        r"^\s*(?:独立问题|检索问题|改写后问题)\s*[:：]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first_line[:8000] or fallback


def _parse_context_resolution(value: str, fallback: str) -> tuple[str, str]:
    """Read the tiny relation + standalone-question contract leniently."""

    text = str(value or "").strip()
    relation_match = re.search(
        r"(?:关系|relation)\s*[:：]\s*(承接|独立|related|independent)",
        text,
        flags=re.IGNORECASE,
    )
    relation = ""
    if relation_match:
        relation = (
            "related"
            if relation_match.group(1).casefold() in {"承接", "related"}
            else "independent"
        )
    question_match = re.search(
        r"(?:问题|独立问题|question)\s*[:：]\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )
    candidate = question_match.group(1).strip() if question_match else text
    candidate = re.sub(
        r"^(?:关系|relation)\s*[:：].*?(?:\r?\n|$)",
        "",
        candidate,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    return relation, _clean_standalone_question(candidate, fallback)


def _needs_conversation_subject(value: str) -> bool:
    return bool(_CONTEXT_REFERENCE_RE.search(str(value or "").strip()))


def _needs_previous_turn_context(value: str) -> bool:
    return bool(_PREVIOUS_TURN_REFERENCE_RE.search(str(value or "").strip()))


def _previous_question_anchor(value: str) -> str:
    """Keep the subject phrase of the newest question for pronoun resolution."""

    first_clause = re.split(r"[？?!！。；;\n]", str(value or "").strip(), maxsplit=1)[0]
    anchor = re.sub(
        r"(?:是|为)(?:什么|多少|谁|哪(?:个|些|里|一天)?|何时|什么时候).*$",
        "",
        first_clause,
    ).strip(" ，,:：的")
    if not anchor or len(anchor) > 160 or re.match(r"^(?:总结|概括|比较|分析)", anchor):
        return ""
    return anchor


def _context_subject_anchor(value: str) -> str:
    """Prefer an explicit named entity over the full wording of an old question."""

    text = str(value or "").strip()
    titled = re.search(r"《[^》]{1,120}》", text)
    if titled:
        return titled.group(0)
    return _previous_question_anchor(text)


def _bind_previous_question_anchor(question: str, previous_question: str) -> str:
    anchor = _previous_question_anchor(previous_question)
    if not anchor:
        return ""
    return re.sub(
        r"^\s*(?:这个版本|那个版本|该版本|这个项目|那个项目|该项目|它们|它)",
        anchor,
        str(question or "").strip(),
        count=1,
    )


def _unwrap_extracted_fact(raw: str, field: str) -> str:
    """Unwrap accidental JSON or code-fenced outputs from pure continuation."""

    text = str(raw or "").strip()
    text = re.sub(r"^\x60{3}[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*\x60{3}$", "", text)
    text = re.sub(r"^json\s*(?=\{)", "", text, flags=re.IGNORECASE).strip()
    if text.startswith("{"):
        try:
            payload, _ = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            field_norm = _normalized_text(field)
            for key, val in payload.items():
                if _normalized_text(str(key)) == field_norm and isinstance(val, (str, int, float)):
                    return str(val).strip()
            for preferred in ("fact", "value", "answer", "url", "version", "version_name", "date", "theme"):
                val = payload.get(preferred)
                if isinstance(val, (str, int, float)) and str(val).strip():
                    return str(val).strip()
            for val in payload.values():
                if isinstance(val, (str, int, float)) and str(val).strip():
                    return str(val).strip()
            return "NONE"
    return _parse_source_summary(text).strip()


def _parse_audit_output(value: str, max_queries: int) -> EvidenceAudit:
    text = str(value or "").strip()
    text = re.sub(r"^\x60{3}[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*\x60{3}$", "", text)
    plain = re.sub(r"[*`]+", "", text).strip()
    if re.fullmatch(r"\s*ENOUGH[。.!！]?\s*", plain, flags=re.IGNORECASE):
        return EvidenceAudit(sufficient=True)
    if text.lstrip().startswith("{"):
        try:
            payload, _ = json.JSONDecoder().raw_decode(text.lstrip())
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            if payload.get("sufficient") is True or str(payload.get("status", "")).upper() == "ENOUGH":
                return EvidenceAudit(sufficient=True)
            raw_list = payload.get("queries") or payload.get("search") or []
            if isinstance(raw_list, list):
                parsed_q = [
                    " ".join(str(item).split()).strip(" -•")[:800]
                    for item in raw_list
                    if " ".join(str(item).split()).strip(" -•")
                ][:max_queries]
                if parsed_q:
                    return EvidenceAudit(sufficient=False, queries=parsed_q)
    queries: list[str] = []
    in_search_block = False
    for raw_line in text.splitlines():
        line = re.sub(r"[*`]+", "", raw_line).strip()
        if not line:
            continue
        if re.fullmatch(r"\s*(?:[-*•]|\d+[.)、])?\s*ENOUGH[。.!！]?\s*", line, flags=re.IGNORECASE):
            return EvidenceAudit(sufficient=True)
        if re.fullmatch(r"(?:[-*•]|\d+[.)、])?\s*SEARCH\s*[:：]?", line, flags=re.IGNORECASE):
            in_search_block = True
            continue
        match = re.match(
            r"\s*(?:[-*•]|\d+[.)、])?\s*SEARCH\s*[:：]\s*(.+?)\s*$",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            candidate = match.group(1)
        elif in_search_block and not line.startswith("```"):
            candidate = re.sub(r"^(?:[-*•]|\d+[.)、])\s*", "", line)
        else:
            continue
        query = " ".join(candidate.split()).strip(" -•")[:800]
        if query and query.casefold() not in {item.casefold() for item in queries}:
            queries.append(query)
        if len(queries) >= max_queries:
            break
    if queries:
        return EvidenceAudit(sufficient=False, queries=queries)
    first_clause = re.split(r"[。！？!?\n]", plain, maxsplit=1)[0].strip()
    if (
        re.match(
            r"^(?:审核结果\s*[:：]\s*)?(?:当前|现有)?(?:材料)?(?:已经|已)?足够(?:回答)?$",
            first_clause,
        )
        and not re.search(r"不足|不够|缺少|未包含|需要补充|SEARCH", plain, flags=re.IGNORECASE)
    ):
        return EvidenceAudit(sufficient=True)
    raise SearchReaderError("audit", "RWKV returned an invalid evidence audit")


def _json_object_from_output(value: str, stage: str) -> dict[str, object]:
    text = str(value or "").strip()
    text = re.sub(r"^\x60{3}(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\x60{3}$", "", text)
    start = text.find("{")
    if start < 0:
        raise SearchReaderError(stage, "RWKV returned no JSON object")
    try:
        payload, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise SearchReaderError(stage, "RWKV returned an invalid JSON object") from exc
    if not isinstance(payload, dict):
        raise SearchReaderError(stage, "RWKV returned a non-object plan")
    return payload


def _search_design_payload(value: str) -> dict[str, object]:
    """Accept either the requested object or a bare list of point/query pairs."""

    try:
        return _json_object_from_output(value, "search_design")
    except SearchReaderError as original:
        text = str(value or "")
        start = text.find("[")
        if start < 0:
            raise original
        try:
            rows, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            raise original from None
        if not isinstance(rows, list):
            raise original
        return {"points": rows}


def _parse_research_plan_output(
    value: str,
    fallback_question: str,
    max_queries: int,
) -> ResearchPlan:
    payload = _json_object_from_output(value, "plan")
    decision = str(payload.get("decision") or "").strip().casefold()
    if decision not in {"direct", "search", "clarify"}:
        raise SearchReaderError("plan", "RWKV returned an unknown plan decision")
    reason = " ".join(str(payload.get("reason") or "").split()).strip()[:400]
    goal = " ".join(str(payload.get("goal") or fallback_question).split()).strip()
    if decision == "direct":
        return ResearchPlan(
            decision="direct",
            goal=goal or fallback_question,
            records=[],
            queries=[],
            scope_mode="fixed",
            direct_urls=[],
            reason=reason,
        )
    scope_mode = str(payload.get("scope_mode") or "fixed").strip().casefold()
    if scope_mode not in {"fixed", "discover"}:
        scope_mode = "fixed"

    records: list[ResearchRecord] = []
    prompt_placeholders = {
        "明确对象",
        "材料中出现的具体对象",
        "该记录需要回答的问题",
        "字段",
        "用户要求的字段",
    }
    for raw in payload.get("records") or []:
        if not isinstance(raw, dict):
            continue
        subject = " ".join(str(raw.get("subject") or "").split()).strip()[:200]
        question = " ".join(str(raw.get("question") or "").split()).strip()[:800]
        if subject in prompt_placeholders:
            subject = ""
        if question in prompt_placeholders:
            question = ""
        fields: list[str] = []
        for item in raw.get("fields") or raw.get("required_fields") or []:
            if isinstance(item, dict):
                item = item.get("field") or item.get("name") or ""
            field_name = " ".join(str(item).split()).strip()[:80]
            if field_name and field_name not in prompt_placeholders:
                fields.append(field_name)
        fields = fields[:8]
        if subject or question:
            records.append(
                ResearchRecord(
                    subject=subject or question[:120],
                    question=question or fallback_question,
                    fields=list(dict.fromkeys(fields)),
                )
            )
        if len(records) >= max_queries:
            break

    # A fixed-scope question with one explicitly named title must keep that
    # title on every planned record.  A model may otherwise replace the
    # concrete subject with a generic category such as "update content".
    explicit_titles = list(
        dict.fromkeys(re.findall(r"《[^》]{1,120}》", fallback_question))
    )
    if decision == "search" and scope_mode == "fixed" and len(explicit_titles) == 1:
        title = explicit_titles[0]
        title_key = _normalized_text(title)
        if len(records) == 1 or all(
            title_key in _normalized_text(record.subject) for record in records
        ):
            for record in records:
                record.subject = title
        else:
            for record in records:
                if title_key not in _normalized_text(record.subject):
                    record.subject = f"{title} {record.subject}"[:200]

    raw_queries_val = payload.get("queries")
    if isinstance(raw_queries_val, str):
        raw_queries_list = [raw_queries_val]
    elif isinstance(raw_queries_val, list):
        raw_queries_list = raw_queries_val
    else:
        raw_queries_list = []
    queries = list(
        dict.fromkeys(
            " ".join(str(item).split()).strip()[:800]
            for item in raw_queries_list
            if " ".join(str(item).split()).strip()
        )
    )[:max_queries]
    # A single Latin product name at the start of the user's question is a
    # shorter subject than a planner's copied field description.
    if decision == "search" and scope_mode == "fixed" and len(records) == 1 and not explicit_titles:
        named = re.match(
            r"^\s*([A-Za-z][A-Za-z0-9.+#-]{1,30}(?:\s+[A-Za-z][A-Za-z0-9.+#-]{1,30})?)\s*(?=[\u3400-\u9fff])",
            fallback_question,
        )
        if named:
            anchor = named.group(1).strip()
            original = records[0].subject
            suffix = original[len(anchor):] if original.casefold().startswith(anchor.casefold()) else ""
            if suffix and re.search(r"最新|当前|稳定|版本|日期|时间|发布|价格|名称|主题|更新|什么时候|多少", suffix):
                records[0].subject = anchor
                queries = [
                    query if query.casefold() == original.casefold() else query.replace(original, anchor)
                    for query in queries
                ]
    url_queries = [
        item.split("#", 1)[0]
        for item in queries
        if re.fullmatch(r"https?://\S+", item)
    ]
    queries = [
        item
        for item in queries
        if not re.search(r"https?://|^//", item)
    ]
    explicit_question_urls = [
        match.group(0).rstrip(".,;:!?)）】》\"'")
        for match in re.finditer(r"https?://[^\s,，。；;、)）\"'<>]+", fallback_question)
    ]
    raw_urls_val = payload.get("urls")
    raw_urls_list = (
        [raw_urls_val]
        if isinstance(raw_urls_val, str)
        else list(raw_urls_val)
        if isinstance(raw_urls_val, list)
        else []
    )
    direct_urls = list(
        dict.fromkeys(
            " ".join(str(item).split()).strip()[:2000]
            for item in [*raw_urls_list, *explicit_question_urls, *url_queries]
            if " ".join(str(item).split()).strip()
        )
    )[:10]
    if (
        direct_urls
        and re.search(r"(?:阅读|打开)\s*(?:上面|上述|这两份|https?://)", fallback_question)
        and not re.search(r"其他来源|第三方|以外|补充搜索", fallback_question)
    ):
        queries = []
    clarification = " ".join(str(payload.get("clarification") or "").split()).strip()[
        :1200
    ]
    if decision == "clarify":
        if not clarification:
            raise SearchReaderError("plan", "RWKV clarification plan has no question")
        return ResearchPlan(
            decision="clarify",
            goal=goal or fallback_question,
            records=records,
            scope_mode="fixed",
            clarification=clarification,
            reason=reason,
        )
    return ResearchPlan(
        decision="search",
        goal=goal or fallback_question,
        records=records,
        queries=queries or ([] if direct_urls else [fallback_question]),
        scope_mode=scope_mode,
        direct_urls=direct_urls,
        fallback=(not queries and not direct_urls),
        reason=reason,
    )


def _unexpanded_collection_plan(question: str, plan: ResearchPlan) -> bool:
    """Keep unnamed collective requests on the search-point/funnel path."""

    if plan.scope_mode == "discover":
        return True
    return bool(_UNEXPANDED_COLLECTION_RE.search(str(question or "")))


def _support_score(claim: str, evidence: Evidence) -> float:
    material = f"{evidence.title} {evidence.claim}"
    claim_terms = _claim_terms(claim)
    material_terms = _claim_terms(material)
    term_coverage = len(claim_terms & material_terms) / max(1, len(claim_terms))
    claim_numbers = {value.replace(",", "") for value in _NUMBER_RE.findall(claim)}
    material_numbers = {
        value.replace(",", "") for value in _NUMBER_RE.findall(material)
    }
    number_coverage = (
        len(claim_numbers & material_numbers) / len(claim_numbers)
        if claim_numbers
        else term_coverage
    )
    return term_coverage * 0.35 + number_coverage * 0.6 + evidence.score * 0.05


def _attach_missing_citations(answer: str, evidence: list[Evidence]) -> str:
    """Bind uncited answer clauses to summaries without rewriting model prose."""

    if not answer or not evidence:
        return answer
    segments = re.split(r"(```[\s\S]*?```)", answer)
    if len(segments) > 1:
        return "".join(
            re.sub(r"\s*\[S\d+\]", "", segment, flags=re.IGNORECASE)
            if segment.lstrip().startswith("```")
            else _attach_missing_citations(segment, evidence)
            for segment in segments
        )
    allowed = {item.source_id for item in evidence}
    parts = re.split(r"([。！？!?；;\n]+)", answer)
    for index in range(0, len(parts), 2):
        clause = parts[index]
        if not _normalized_text(clause):
            continue
        # Strip unknown/out-of-bounds [S99] or 【S99】 citations unconditionally first.
        def _keep_valid_cit(m: re.Match[str]) -> str:
            sid = f"S{m.group(1)}"
            return f"[{sid}]" if sid in allowed else ""

        clause = re.sub(r"[\[\【]\s*s(\d+)\s*[\]\】]", _keep_valid_cit, clause, flags=re.IGNORECASE)
        parts[index] = clause
        if clause.rstrip().endswith((":", "：")):
            continue
        referenced = [
            item.upper()
            for item in re.findall(r"\[(S\d+)\]", clause, flags=re.IGNORECASE)
            if item.upper() in allowed
        ]
        plain_clause = re.sub(r"\s*(?:\[S\d+\])+", "", clause, flags=re.IGNORECASE)
        if re.search(
            r"无法核实|无法确认|不能确定|尚未(?:提供|明确|写出)|"
            r"未(?:提供|明确|写出|找到|核实)|材料不足|存在冲突|信息缺失",
            plain_clause,
        ):
            continue
        clause_terms = _claim_terms(plain_clause)
        selected = [item for item in evidence if item.source_id in set(referenced)]
        covered_terms = set().union(
            *(
                clause_terms & _claim_terms(f"{item.title} {item.claim}")
                for item in selected
            ),
            set(),
        )
        ranked = sorted(
            evidence,
            key=lambda item: (_support_score(plain_clause, item), item.score),
            reverse=True,
        )
        for candidate in ranked:
            if candidate.source_id in {item.source_id for item in selected}:
                continue
            support = _support_score(plain_clause, candidate)
            candidate_terms = clause_terms & _claim_terms(
                f"{candidate.title} {candidate.claim}"
            )
            new_terms = candidate_terms - covered_terms
            clause_numbers = _normalized_numbers(plain_clause)
            candidate_numbers = _normalized_numbers(candidate.claim)
            covered_numbers = set().union(
                *(_normalized_numbers(item.claim) for item in selected), set()
            )
            adds_number = bool((clause_numbers & candidate_numbers) - covered_numbers)
            if not selected:
                if support < 0.08:
                    break
            elif not adds_number and len(new_terms) < max(
                2, round(len(clause_terms) * 0.12)
            ):
                continue
            selected.append(candidate)
            covered_terms.update(candidate_terms)
            if len(selected) >= 2:
                break
        if selected:
            source_ids = sorted(
                {item.source_id for item in selected},
                key=lambda value: int(value[1:]),
            )
            citations = "".join(f"[{source_id}]" for source_id in source_ids)
            parts[index] = f"{plain_clause.rstrip()} {citations}"
    return "".join(parts)


def _bind_retrieval_point_citations(
    answer: str,
    evidence: list[Evidence],
) -> tuple[str, bool]:
    """Keep each answer branch bound to sources from the same retrieval point."""

    points: list[str] = []
    evidence_by_point: dict[str, list[Evidence]] = {}
    for item in evidence:
        point = " ".join(str(item.retrieval_point or "").split()).strip()
        if not point:
            continue
        if point not in evidence_by_point:
            points.append(point)
            evidence_by_point[point] = []
        evidence_by_point[point].append(item)
    if len(points) < 2:
        return _attach_missing_citations(answer, evidence), False

    source_point = {
        item.source_id.upper(): point
        for point, rows in evidence_by_point.items()
        for item in rows
    }
    parts = re.split(r"(```[\s\S]*?```)", answer)
    rebound = False
    rendered: list[str] = []
    current_point = ""
    for block in parts:
        if block.lstrip().startswith("```"):
            cleaned = re.sub(r"\s*\[S\d+\]", "", block, flags=re.IGNORECASE)
            rebound = rebound or cleaned != block
            rendered.append(cleaned)
            continue
        clauses = re.split(r"([。！？!?；;\n]+)", block)
        for index in range(0, len(clauses), 2):
            clause = clauses[index]
            clause_key = _normalized_text(
                re.sub(r"\[(?:S\d+)\]", "", clause, flags=re.IGNORECASE)
            )
            mentioned = [
                point
                for point in points
                if _normalized_text(point) and _normalized_text(point) in clause_key
            ]
            if len(mentioned) == 1:
                current_point = mentioned[0]
            applicable_points = mentioned or ([current_point] if current_point else [])
            if not applicable_points:
                clauses[index] = _attach_missing_citations(clause, evidence)
                continue
            allowed_rows = [
                item
                for point in applicable_points
                for item in evidence_by_point.get(point, [])
            ]
            allowed_ids = {item.source_id.upper() for item in allowed_rows}
            cited_ids = {
                source_id.upper()
                for source_id in re.findall(r"\[(S\d+)\]", clause, flags=re.IGNORECASE)
            }
            if any(
                source_id in source_point and source_id not in allowed_ids
                for source_id in cited_ids
            ):
                rebound = True
            filtered = re.sub(
                r"\s*\[(S\d+)\]",
                lambda match, allowed_ids=allowed_ids: (
                    f" [{match.group(1).upper()}]"
                    if match.group(1).upper() in allowed_ids
                    else ""
                ),
                clause,
                flags=re.IGNORECASE,
            )
            clauses[index] = _attach_missing_citations(filtered, allowed_rows)
        rendered.append("".join(clauses))
    return "".join(rendered), rebound


def _context_retry_tokens(error: str, requested: int) -> int | None:
    """Recover when a compatible endpoint rejects input + requested output."""

    text = str(error or "")
    match = re.search(
        r"maximum context length is\s+(\d+).*?requested\s+(\d+)\s+output tokens"
        r".*?at least\s+(\d+)\s+input tokens",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        context_tokens = int(match.group(1))
        input_tokens = int(match.group(3))
        available = context_tokens - input_tokens - 256
        conservative = requested // 2
        retry = min(available, conservative)
        if retry < 128 or retry >= requested:
            return None
        return retry
    if re.search(
        r"context[_\s-]*(?:length|window|size)|exceeds the available context|n_ctx|"
        r"max_tokens.*(?:exceed|large|limit|maximum|greater|too\s+(?:high|big|many))|"
        r"(?:exceed|too\s+many).*tokens",
        text,
        flags=re.IGNORECASE,
    ):
        conservative = requested // 2
        if 128 <= conservative < requested:
            return conservative
    return None


def _bind_query_subjects(queries: list[str], points: list[str], records: list[ResearchRecord]) -> list[str]:
    """A planned field-only query must keep its own research subject."""
    subjects = list(dict.fromkeys(record.subject.strip() for record in records if record.subject.strip()))
    bound = []
    for index, query in enumerate(queries):
        point = points[index] if index < len(points) else ""
        combined = _normalized_text(_numeric_route_label(f"{query} {point}"))
        matched = [
            record.subject.strip()
            for record in records
            if record.subject.strip()
            and _normalized_text(_numeric_route_label(record.subject)) in combined
        ]
        if not matched:
            field_matches = [
                record.subject.strip()
                for record in records
                if record.subject.strip()
                and any(
                    _normalized_text(field)
                    and _normalized_text(field) in combined
                    for field in record.fields
                )
            ]
            if len(field_matches) == 1:
                matched = field_matches
        if not matched and len(subjects) == 1:
            matched = subjects
        missing: list[str] = []
        query_key = _normalized_text(query)
        for subject in matched:
            subject_key = _normalized_text(subject)
            route_subject_key = _normalized_text(_numeric_route_label(subject))
            route_query_key = _normalized_text(_numeric_route_label(query))
            if not subject_key or route_subject_key in route_query_key:
                continue
            prefix = subject
            titled = re.match(r"^(《[^》]{1,120}》)", subject)
            if titled:
                prefix = titled.group(1)
            elif query_key:
                for overlap in range(min(len(subject_key), len(query_key)), 0, -1):
                    if subject_key.endswith(query_key[:overlap]):
                        prefix = subject[: len(subject_key) - overlap].strip()
                        break
            if prefix and _normalized_text(prefix) not in query_key:
                missing.append(prefix)
        candidate = " ".join([*missing, query]).strip()
        for title in set(re.findall(r"《[^》]{1,120}》", candidate)):
            candidate = re.sub(
                rf"{re.escape(title)}(?:\s+{re.escape(title)})+",
                title,
                candidate,
            )
        bound.append(candidate[:800])
    return bound


def _query_contains_unasked_number(query: str, question: str) -> bool:
    """Reject model-invented dates or version numbers from search branches."""

    allowed = {value.replace(",", "") for value in _NUMBER_RE.findall(question)}
    allowed.update(_NUMBER_RE.findall(_today()))
    return any(
        value.replace(",", "") not in allowed
        for value in _NUMBER_RE.findall(query)
    )


class RWKVReader:
    """Parallel page reading, chunk-bounded funnel reduction, then final summary."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.output_locale = ""
        self._call_lock = threading.Lock()
        self._call_sequence = 0
        self._rr_cursor = 0
        self._inflight_by_url: dict[str, int] = {}
        self.call_observer = None
        self._call_records: list[dict[str, object]] = []
        self._field_candidate_cache: dict[
            tuple[str, str, str], _FieldFactCandidate | None
        ] = {}

    def reset_call_records(self) -> None:
        with self._call_lock:
            self._call_sequence = 0
            self._call_records = []
            self._field_candidate_cache = {}

    @staticmethod
    def clarification_required(question: str) -> bool:
        return _needs_conversation_subject(question)

    @staticmethod
    def contextualization_required(question: str) -> bool:
        text = str(question or "").strip()
        # Chinese follow-ups commonly omit the subject altogether (for example,
        # "售后在哪里？").  A pronoun-only gate therefore loses genuine
        # continuations.  The resolver itself returns an explicit related /
        # independent decision and is guarded against dropping current terms.
        return bool(text)

    def call_records(self) -> list[dict[str, object]]:
        with self._call_lock:
            return [dict(record) for record in self._call_records]

    def _next_call_id(self) -> int:
        with self._call_lock:
            if self._call_sequence >= self.settings.rwkv_max_calls_per_request:
                raise SearchReaderError(
                    "budget",
                    "request exceeded the configured RWKV call budget",
                )
            self._call_sequence += 1
            return self._call_sequence

    def _record_call(self, record: dict[str, object]) -> None:
        with self._call_lock:
            self._call_records.append(record)

    def _select_base_url(self, urls: tuple[str, ...], fallback: str) -> str:
        if not urls:
            return fallback
        if len(urls) == 1:
            return urls[0]
        with self._call_lock:
            start = self._rr_cursor % len(urls)
            self._rr_cursor += 1
            ordered = [urls[(start + offset) % len(urls)] for offset in range(len(urls))]
            return min(ordered, key=lambda url: self._inflight_by_url.get(url, 0))

    def _model_profile(self, stage: str) -> tuple[str, str, str]:
        if stage in _FINAL_MODEL_STAGES:
            return (
                self._select_base_url(
                    self.settings.final_base_urls, self.settings.final_base_url
                ),
                self.settings.final_api_key,
                self.settings.final_model,
            )
        return (
            self._select_base_url(
                self.settings.rwkv_base_urls, self.settings.rwkv_base_url
            ),
            self.settings.rwkv_api_key,
            self.settings.rwkv_model,
        )

    def _thinking_for_stage(self, stage: str) -> bool:
        mode = getattr(self.settings, "rwkv_thinking_mode", "auto")
        if mode == "on":
            return True
        if mode == "off":
            return False
        return stage in _OPEN_THINK_STAGES

    def _adapter_config(self) -> dict[str, object]:
        cfg: dict[str, object] = {}
        if self.settings.rwkv_adapter_id:
            cfg["adapter_id"] = self.settings.rwkv_adapter_id
            if self.settings.rwkv_adapter_version:
                cfg["adapter_version"] = self.settings.rwkv_adapter_version
            cfg["adapter_scale"] = self.settings.rwkv_adapter_scale
        if self.settings.rwkv_state_id:
            cfg["state_id"] = self.settings.rwkv_state_id
        return cfg

    def _client(self, stage: str) -> OpenAICompatibleClient:
        base_url, api_key, model = self._model_profile(stage)
        return OpenAICompatibleClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=self.settings.model_timeout_seconds,
            extra_headers=(
                self.settings.final_access_headers
                if stage in _FINAL_MODEL_STAGES
                else self.settings.rwkv_access_headers
            ),
            context_window=self.settings.rwkv_context_window,
            adapter_config=self._adapter_config(),
        )

    def _observe_call(self, event: dict[str, object]) -> None:
        if self.call_observer is not None:
            try:
                self.call_observer(event)
            except Exception:
                pass  # Observing a call must not affect its result or fallbacks.

    def _complete(self, user: str, *, max_tokens: int, stage: str,
                  observation: dict[str, object] | None = None,
                  thinking_override: bool | None = None) -> str:
        if self.output_locale and stage in _FINAL_MODEL_STAGES and stage != "direct":
            user += f"\n\n回答语言要求：使用 {self.output_locale} 回答正文。"
        call_id = self._next_call_id()
        started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        started = time.perf_counter()
        protocol = (
            self.settings.final_protocol
            if stage in _FINAL_MODEL_STAGES
            else self.settings.rwkv_protocol
        )
        client = self._client(stage)
        base_url = getattr(client, "base_url", "") or self._model_profile(stage)[0]
        model = getattr(client, "model", "") or self._model_profile(stage)[2]
        context = {"call_id": call_id, "stage": stage, "model": model,
                   "max_tokens": max_tokens, **(observation or {})}
        self._observe_call({**context, "state": "queued",
                            "input_preview": user if len(user) <= 1600 else user[:700] + "\n…\n" + user[-900:]})
        client.on_request = lambda event: self._observe_call({**context, **event})
        use_thinking = (
            self._thinking_for_stage(stage)
            if thinking_override is None
            else bool(thinking_override)
        )
        with self._call_lock:
            self._inflight_by_url[base_url] = self._inflight_by_url.get(base_url, 0) + 1
        try:
            if protocol == "chat":
                output = client.chat(
                    system="",
                    user=user,
                    max_tokens=max_tokens,
                    temperature=self.settings.rwkv_temperature,
                    stage=stage,
                )
            elif protocol in {"lightning", "batch_completions"} and hasattr(
                client, "lightning_completion"
            ):
                output = client.lightning_completion(
                    system="",
                    user=user,
                    max_tokens=max_tokens,
                    temperature=self.settings.rwkv_temperature,
                    stage=stage,
                    thinking=use_thinking,
                )
            else:
                try:
                    output = client.completion(
                        system="",
                        user=user,
                        max_tokens=max_tokens,
                        temperature=self.settings.rwkv_temperature,
                        stage=stage,
                        thinking=use_thinking,
                    )
                except TypeError:
                    output = client.completion(
                        system="",
                        user=user,
                        max_tokens=max_tokens,
                        temperature=self.settings.rwkv_temperature,
                        stage=stage,
                    )
            value = output.strip()
            if not value:
                raise SearchReaderError(stage, "RWKV returned an empty answer")
            self._record_call(
                {
                    "call_id": call_id,
                    "stage": stage,
                    "status": "ok",
                    "started_at": started_at,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                    "model": model,
                    "base_url": base_url,
                    "protocol": protocol,
                    "max_tokens": max_tokens,
                    "temperature": self.settings.rwkv_temperature,
                    "system": "",
                    "input": user,
                    "output": value,
                }
            )
            self._observe_call({**context, "state": "returned", "output": value,
                                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1)})
            return value
        except Exception as exc:
            self._observe_call({**context, "state": "error",
                                "error": f"模型请求失败：{type(exc).__name__}"})
            self._record_call(
                {
                    "call_id": call_id,
                    "stage": stage,
                    "status": "error",
                    "started_at": started_at,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                    "model": model,
                    "base_url": base_url,
                    "protocol": protocol,
                    "max_tokens": max_tokens,
                    "temperature": self.settings.rwkv_temperature,
                    "system": "",
                    "input": user,
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                }
            )
            raise
        finally:
            with self._call_lock:
                self._inflight_by_url[base_url] = max(
                    0, self._inflight_by_url.get(base_url, 1) - 1
                )
            session = getattr(client, "session", None)
            if session is not None:
                session.close()

    def _stream_complete(
        self,
        user: str,
        *,
        max_tokens: int,
        stage: str,
        on_delta: Callable[[str], None],
        on_reasoning_delta: Callable[[str], None] | None = None,
        thinking_override: bool | None = None,
    ) -> tuple[str, int]:
        """Stream a final/direct answer with pre-first-delta context retry and full call tracing."""

        protocol = (
            self.settings.final_protocol
            if stage in _FINAL_MODEL_STAGES
            else self.settings.rwkv_protocol
        )
        use_thinking = (
            self._thinking_for_stage(stage)
            if thinking_override is None
            else bool(thinking_override)
        )
        output_tokens = max_tokens
        for attempt in range(4):
            call_id = self._next_call_id()
            started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
            stream_started = time.perf_counter()
            client = self._client(stage)
            base_url = getattr(client, "base_url", "") or self._model_profile(stage)[0]
            model = getattr(client, "model", "") or self._model_profile(stage)[2]
            parts: list[str] = []
            with self._call_lock:
                self._inflight_by_url[base_url] = self._inflight_by_url.get(base_url, 0) + 1
            try:
                stream_kwargs: dict[str, object] = {
                    "user": user,
                    "max_tokens": output_tokens,
                    "temperature": self.settings.rwkv_temperature,
                    "stage": stage,
                    "protocol": protocol,
                    "thinking": use_thinking,
                }
                if on_reasoning_delta is not None:
                    stream_kwargs["on_reasoning_delta"] = on_reasoning_delta
                try:
                    stream = client.stream_answer(**stream_kwargs)
                except TypeError:
                    stream_kwargs.pop("on_reasoning_delta", None)
                    stream = client.stream_answer(**stream_kwargs)
                for delta in stream:
                    parts.append(delta)
                    on_delta(delta)
                answer = "".join(parts)
                self._record_call(
                    {
                        "call_id": call_id,
                        "stage": stage,
                        "status": "ok",
                        "started_at": started_at,
                        "model": model,
                        "base_url": base_url,
                        "protocol": protocol,
                        "stream": True,
                        "elapsed_ms": round((time.perf_counter() - stream_started) * 1000, 1),
                        "max_tokens": output_tokens,
                        "temperature": self.settings.rwkv_temperature,
                        "input": user,
                        "output": answer,
                    }
                )
                return answer, output_tokens
            except Exception as exc:
                self._record_call(
                    {
                        "call_id": call_id,
                        "stage": stage,
                        "status": "error",
                        "started_at": started_at,
                        "model": model,
                        "base_url": base_url,
                        "protocol": protocol,
                        "stream": True,
                        "elapsed_ms": round((time.perf_counter() - stream_started) * 1000, 1),
                        "max_tokens": output_tokens,
                        "temperature": self.settings.rwkv_temperature,
                        "input": user,
                        "error": f"{type(exc).__name__}: {exc}"[:2000],
                    }
                )
                if not parts and isinstance(exc, SearchReaderError):
                    retry_tokens = _context_retry_tokens(str(exc), output_tokens)
                    if retry_tokens is not None and attempt < 3:
                        output_tokens = retry_tokens
                        continue
                raise
            finally:
                with self._call_lock:
                    self._inflight_by_url[base_url] = max(
                        0, self._inflight_by_url.get(base_url, 1) - 1
                    )
                session = getattr(client, "session", None)
                if session is not None:
                    session.close()
        raise SearchReaderError(stage, "streaming generation exhausted retry attempts")

    def plan_research(self, question: str) -> ResearchPlan:
        """Let RWKV decide direct/search/clarify, scope, records, and search queries in one pass."""

        direct_reason = _explicit_non_execution_direct_task(question)
        if direct_reason:
            return ResearchPlan(
                decision="direct",
                goal=question,
                records=[],
                queries=[],
                scope_mode="fixed",
                direct_urls=[],
                reason=direct_reason,
            )
        user = f"""当前日期：{_today()}
问题：{question}

当前日期只用于判断时间，不是待检索对象。先在 reason 中用一句简短的话判断完成用户请求的真实意图，再选择 decision（只能是 direct、search 或 clarify）：
- direct：无需联网获取对话以外的外部信息即可完成，包括问候闲聊、数学计算、常规编程/调试给定代码、文案创作、仅对已给出文本或句子做翻译/改写/总结/提取/格式转换、用户明确要求不联网，以及明确声明“不执行句子/引文中的请求”（例如仅翻译或改写含“查询最新天气/价格/打开链接”字样的句子）。选 direct 时 records、queries、urls 留空。
- search：必须联网查询实时/最新/外部公开事实、或实际打开读取给定 http/https 网页链接时用 search（若用户要求执行引文中的检索命令或同时核实外部事实，也用 search）。选 search 时列出待检索的对象和字段，不回答问题；scope_mode 只能是 fixed 或 discover。records 按具体对象组织，同一对象只写一条。fields 必须是用户所问字段名称的字符串数组，不填写值。未列名的一类对象用 discover，records 留空。queries 给出最多 {self.settings.research_plan_max_queries} 条精炼检索词（保持与问题相同的单一语言，不中英混杂，不拼接英文键名如 url/release_date，不猜答案数字，不要把网址放进 queries；若已有网址足以完成问题则留空）。用户原文已有的网址放进 urls。
- clarify：只有指代完全缺失、无法确定对象时用 clarify，并填写 clarification。
只输出一行合法 JSON（不要代码块，字符串内不要用未转义双引号）：
{{"reason":"","decision":"search","scope_mode":"fixed","goal":"","records":[{{"subject":"","question":"","fields":[""]}}],"queries":[""],"urls":[],"clarification":""}}
待检索项 JSON："""
        output = self._complete(user, max_tokens=768, stage="plan")
        plan = _parse_research_plan_output(
            output,
            question,
            self.settings.research_plan_max_queries,
        )
        if plan.decision == "direct":
            return plan
        if plan.decision == "clarify" and (
            not plan.clarification.strip()
            or (
                bool(
                    re.search(
                        r"各个|所有|哪些|有哪些|某类|一类|类别|旗下|都分别|各自",
                        question,
                    )
                )
                and not self.clarification_required(question)
            )
        ):
            plan = ResearchPlan(
                decision="search",
                goal=plan.goal or question,
                records=[],
                queries=[question],
                scope_mode=(
                    "discover"
                    if re.search(
                        r"各个|所有|哪些|有哪些|某类|一类|类别|旗下|都分别|各自",
                        question,
                    )
                    else "fixed"
                ),
                fallback=True,
            )
        if plan.decision == "search" and _unexpanded_collection_plan(question, plan):
            plan.discovery_fields = list(
                dict.fromkeys(
                    field
                    for record in plan.records
                    for field in record.fields
                    if field
                )
            )
            suggested_points = list(
                dict.fromkeys(
                    record.subject for record in plan.records if record.subject
                )
            )
            suggested_requirements = {
                record.subject: record.question
                for record in plan.records
                if record.subject and record.question
            }
            if len(suggested_points) < 2:
                category_hint = suggested_points[0] if suggested_points else ""
                try:
                    scope_query = self.design_scope_discovery_query(
                        question, category_hint
                    )
                except SearchReaderError:
                    scope_query = f"{category_hint or question} 代表对象 名单"[:800]
                    plan.fallback = True
                plan.queries = [scope_query]
                plan.retrieval_points = ["候选对象范围"]
                plan.scope_mode = "discover"
                plan.records = []
                return plan
            planned_by_point = {
                point: next(
                    (
                        query
                        for query in plan.queries
                        if _normalized_text(point) in _normalized_text(query)
                    ),
                    "",
                )
                for point in suggested_points
            }
            if suggested_points and all(planned_by_point.values()):
                plan.retrieval_points = suggested_points
                plan.queries = [
                    " ".join(
                        (
                            f"{planned_by_point[point]} "
                            f"{suggested_requirements.get(point, '')}"
                        ).split()
                    )[:800]
                    for point in suggested_points
                ]
            else:
                try:
                    plan.queries, plan.retrieval_points = self.design_search_points(
                        question,
                        suggested_points=suggested_points,
                        suggested_requirements=suggested_requirements,
                    )
                except SearchReaderError:
                    plan.queries = plan.queries or [question]
                    plan.retrieval_points = list(plan.queries)
                    plan.fallback = True
            plan.scope_mode = "discover"
            plan.records = []
        elif plan.decision == "search" and plan.fallback and plan.records:
            try:
                designed_queries, designed_points = self.design_record_queries(
                    question,
                    plan.records,
                    plan.direct_urls,
                )
            except SearchReaderError:
                if not plan.direct_urls:
                    plan.queries, plan.retrieval_points = _fallback_record_queries(
                        question,
                        plan.records,
                        self.settings.research_plan_max_queries,
                    )
                    if not plan.queries:
                        plan.queries = [question]
            else:
                if designed_queries or plan.direct_urls:
                    plan.queries = designed_queries
                    plan.retrieval_points = designed_points
                    plan.fallback = False
                elif plan.records:
                    plan.queries, plan.retrieval_points = _fallback_record_queries(
                        question,
                        plan.records,
                        self.settings.research_plan_max_queries,
                    )
        plan.queries = _bind_query_subjects(plan.queries, plan.retrieval_points, plan.records)
        plan.queries = _preserve_news_window(question, plan.queries)
        return plan

    def design_scope_discovery_query(self, question: str, category_hint: str = "") -> str:
        """Find members of an unnamed collection before researching their facts."""

        user = f"""当前日期：{_today()}
用户问题：{question}
类别提示：{category_hint or '从用户问题识别'}

当前只查这一类有哪些具体对象，不查每个对象的版本、主题或其他字段，也不要直接列举对象。设计一个能找到仍在运营的代表对象名单的检索词，保留类别名称。不要猜测未来日期或事实。
只输出 JSON：{{"category":"类别名称","query":"检索词"}}
检索设计 JSON："""
        output = self._complete(user, max_tokens=256, stage="search_design")
        payload = _search_design_payload(output)
        query = " ".join(str(payload.get("query") or "").split()).strip()
        if not query:
            for row in payload.get("points") or []:
                if isinstance(row, list) and len(row) >= 2:
                    query = " ".join(str(row[1]).split()).strip()
                    break
        category = " ".join(str(payload.get("category") or "").split()).strip()
        if not query or _query_contains_unasked_number(query, question):
            raise SearchReaderError(
                "search_design", "RWKV returned no grounded scope query"
            )
        if category and _normalized_text(category) not in _normalized_text(query):
            query = f"{category} {query}"
        if not re.search(r"名单|列表|代表|主流|热门|排行|运营|有哪些", query):
            query = f"{query} 代表对象 列表"
        if _recency_requested(question):
            current_month = _today()[:7].replace("-", "年") + "月"
            if current_month not in query:
                query = f"{query} {current_month}"
        return query[:800]

    def design_record_queries(
        self,
        question: str,
        records: list[ResearchRecord],
        direct_urls: list[str],
    ) -> tuple[list[str], list[str]]:
        """Give RWKV one job: turn planned records into retrieval branches."""

        material = json.dumps(
            [
                {
                    "subject": record.subject,
                    "question": record.question,
                    "fields": list(record.fields),
                }
                for record in records
            ],
            ensure_ascii=False,
        )
        url_note = (
            f"\n已有网址：{json.dumps(direct_urls, ensure_ascii=False)}"
            if direct_urls
            else ""
        )
        if direct_urls:
            assessment_user = f"""{material}{url_note}

问题：{question}
只判断用户是否还明确要求搜索、核实或比较这个网址以外的其他来源。明确要求了只输出 YES，否则只输出 NO。不要回答问题，不判断网页内容。
判断："""
            assessment = self._complete(
                assessment_user,
                max_tokens=64,
                stage="search_design",
            )
            if _normalized_text(assessment) in {"no", "urlonly", "url_only"}:
                return [], []
        requests = [
            "每个 fields 字段分别设计一个检索分支。每个检索词都保留对象名称以及问题中的当前、最新和日期等限定词。",
            "覆盖所有 fields，为每一个不同待查点写检索词；保留对象名和用户的限定词。",
            "逐项设计检索词，一个字段一个分支，不删除对象名称、当前或最新。",
        ]
        prompts = [
            f"""{material}{url_note}

当前日期：{_today()}
问题：{question}
{request}涉及“当前”“最新”或“下一个”时，查询必须保留这些时间限定并指向当前有效版本列表或未来公告；不得猜测日期或版本号。不要把“release_date”“update_time”这类字段名直接当作检索词。若已有网址足以完成要求，points 输出空数组。最多 {self.settings.research_plan_max_queries} 个分支。
只输出 JSON：{{"points":[["检索点","检索词"]]}}
检索分支 JSON："""
            for request in requests
        ]

        def design(user: str) -> list[tuple[str, str]]:
            output = self._complete(user, max_tokens=512, stage="search_design")
            payload = _search_design_payload(output)
            rows: list[tuple[str, str]] = []
            for item in payload.get("points") or []:
                if isinstance(item, dict):
                    point = " ".join(str(item.get("name") or "").split()).strip()
                    query = " ".join(str(item.get("query") or "").split()).strip()
                elif isinstance(item, list) and len(item) >= 2:
                    point = " ".join(str(item[0]).split()).strip()
                    query = " ".join(str(item[1]).split()).strip()
                else:
                    continue
                if (
                    point
                    and query
                    and point not in {"检索点", "名称"}
                    and query not in {"检索词", "查询"}
                ):
                    rows.append((point[:160], query[:800]))
            return list(dict.fromkeys(rows))[: self.settings.research_plan_max_queries]

        candidates: dict[int, list[tuple[str, str]]] = {}
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futures = {
                pool.submit(design, prompt): index
                for index, prompt in enumerate(prompts)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    candidates[index] = future.result()
                except SearchReaderError:
                    continue
        if not candidates:
            raise SearchReaderError(
                "search_design", "RWKV returned no usable search design"
            )
        if direct_urls and any(not rows for rows in candidates.values()):
            designed: list[tuple[str, str]] = []
        else:
            selected_index = max(
                candidates,
                key=lambda index: (
                    len({point for point, _query in candidates[index]}),
                    len(candidates[index]),
                    -index,
                ),
            )
            designed = candidates[selected_index]
        if designed and records:
            record_terms: list[set[str]] = []
            for record in records:
                terms = _claim_terms(
                    f"{record.question} {' '.join(record.fields)}"
                ) - _claim_terms(record.subject)
                record_terms.append(terms)

            def covers(row: tuple[str, str], record_index: int) -> bool:
                terms = record_terms[record_index]
                return bool(terms and terms & _claim_terms(f"{row[0]} {row[1]}"))

            for index, record in enumerate(records):
                if any(covers(row, index) for row in designed):
                    continue
                point = (record.fields[0] if record.fields else record.question)[:160]
                subject = (
                    ""
                    if _normalized_text(record.subject) in _normalized_text(record.question)
                    else record.subject
                )
                query = " ".join(
                    f"{subject} {record.question} {' '.join(record.fields)}".split()
                )[:800]
                designed.append((point, query))

            while len(designed) > self.settings.research_plan_max_queries:
                removable = next(
                    (
                        index
                        for index in range(len(designed) - 1, -1, -1)
                        if all(
                            not covers(designed[index], record_index)
                            or any(
                                other != index and covers(row, record_index)
                                for other, row in enumerate(designed)
                            )
                            for record_index in range(len(records))
                        )
                    ),
                    None,
                )
                if removable is None:
                    break
                designed.pop(removable)
            designed = designed[: self.settings.research_plan_max_queries]
        if records:
            grounded: list[tuple[str, str]] = []
            for point, query in designed:
                query = re.sub(
                    r"\b(?:release_date|update_time)\b",
                    "更新时间",
                    query,
                    flags=re.IGNORECASE,
                )
                if re.search(r"[\u3400-\u9fff]", question):
                    query = re.sub(r"\bstations?\b", "站点", query, flags=re.IGNORECASE)
                if _query_contains_unasked_number(query, question):
                    record = max(
                        records,
                        key=lambda item: len(
                            _claim_terms(point)
                            & _claim_terms(" ".join(item.fields))
                        ),
                    )
                    field = max(
                        record.fields,
                        key=lambda item: len(_claim_terms(point) & _claim_terms(item)),
                        default=point,
                    )
                    subject = (
                        ""
                        if _normalized_text(record.subject) in _normalized_text(record.question)
                        else record.subject
                    )
                    query = " ".join(
                        f"{subject} {record.question} {field}".split()
                    )[:800]
                    if re.search(r"下一个|下一版|后续版本", question):
                        current = _today()[:7].replace("-", "年") + "月"
                        query = f"{query} {current} 最新 官方公告"[:800]
                if _recency_requested(question):
                    current = _today()[:7].replace("-", "年") + "月"
                    anchor = f"{current} 最新 官方公告"
                    if _normalized_text(anchor) not in _normalized_text(query):
                        query = f"{query} {anchor}"[:800]
                grounded.append((point, query))
            designed = grounded
        if _station_list_records(records, question):
            route_queries = [
                (
                    record.fields[0],
                    _field_query_phrase(
                        _numeric_route_label(record.subject), "站点", question
                    ),
                )
                for record in records
            ]
            station_queries = route_queries + [
                (point, _numeric_route_label(query)) for point, query in designed
            ]
            seen_queries: set[str] = set()
            designed = []
            for point, query in station_queries:
                if query not in seen_queries:
                    designed.append((point, query))
                    seen_queries.add(query)
                if len(designed) >= self.settings.research_plan_max_queries:
                    break
        return (
            [query for _point, query in designed],
            [point for point, _query in designed],
        )

    def design_search_points(
        self,
        question: str,
        *,
        suggested_points: list[str] | None = None,
        suggested_requirements: dict[str, str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Give one RWKV call the single job of designing retrieval queries."""

        suggested_points = list(
            dict.fromkeys(
                " ".join(str(point).split()).strip()[:120]
                for point in (suggested_points or [])
                if " ".join(str(point).split()).strip()
            )
        )[: self.settings.research_plan_max_queries]
        requirements = {
            point: " ".join(
                str((suggested_requirements or {}).get(point) or "").split()
            ).strip()[:500]
            for point in suggested_points
        }
        point_hint = (
            "\n对象及检索要求："
            + "；".join(
                f"{point}（{requirements[point] or '覆盖用户所问信息'}）"
                for point in suggested_points
            )
            + "。逐个设计，不要增加公司名或信息类型作为检索点。"
            if suggested_points
            else ""
        )
        user = f"""当前日期：{_today()}
问题：{question}

设计最多 {self.settings.research_plan_max_queries} 个彼此不同的联网检索点。每个点给出一个简短对象名称和一个检索词；一个检索点只负责一个对象，检索词覆盖该对象所需信息。不要回答问题。
检索词必须包含该对象名称。涉及当前状态时优先设计能找到官方公告的检索词。{point_hint}
只输出 JSON：
{{"points":[["名称","检索词"]]}}
检索点 JSON："""
        output = self._complete(user, max_tokens=512, stage="search_design")
        payload = _search_design_payload(output)
        designed: list[tuple[str, str]] = []
        for item in payload.get("points") or []:
            if isinstance(item, dict):
                name = " ".join(str(item.get("name") or "").split()).strip()
                query = " ".join(str(item.get("query") or "").split()).strip()
            elif isinstance(item, list) and len(item) >= 2:
                name = " ".join(str(item[0]).split()).strip()
                query = " ".join(str(item[1]).split()).strip()
            else:
                continue
            if name and query:
                if suggested_points:
                    matched = next(
                        (
                            point
                            for point in suggested_points
                            if _normalized_text(point) in _normalized_text(name)
                            or _normalized_text(point) in _normalized_text(query)
                        ),
                        "",
                    )
                    if not matched:
                        continue
                    name = matched
                if _normalized_text(name) not in _normalized_text(query):
                    query = f"{name} {query}"
                requirement = requirements.get(name, "")
                if requirement:
                    query = f"{query} {requirement}"
                designed.append((name[:120], query[:800]))
        if not designed:
            fallback_queries = list(
                dict.fromkeys(
                    " ".join(str(item).split()).strip()[:800]
                    for item in (payload.get("queries") or [])
                    if " ".join(str(item).split()).strip()
                )
            )
            if suggested_points:
                designed = [
                    (
                        point,
                        next(
                            (
                                query
                                for query in fallback_queries
                                if _normalized_text(point) in _normalized_text(query)
                            ),
                            f"{point} {question}"[:800],
                        ),
                    )
                    for point in suggested_points
                ]
            else:
                designed = [(query, query) for query in fallback_queries]
        if suggested_points:
            designed_by_name: dict[str, tuple[str, str]] = {}
            for name, query in designed:
                designed_by_name.setdefault(name, (name, query))
            designed = list(designed_by_name.values())
            present = {name for name, _ in designed}
            designed.extend(
                (
                    point,
                    f"{point} {requirements.get(point) or question}"[:800],
                )
                for point in suggested_points
                if point not in present
            )

        def complete_query(name: str, query: str) -> str:
            value = query
            if _normalized_text(name) not in _normalized_text(value):
                value = f"{name} {value}"
            requirement = requirements.get(name, "")
            if requirement and _normalized_text(requirement) not in _normalized_text(
                value
            ):
                value = f"{value} {requirement}"
            return " ".join(value.split())[:800]

        designed = [(name, complete_query(name, query)) for name, query in designed]
        designed = designed[: self.settings.research_plan_max_queries]
        queries = list(dict.fromkeys(query for _, query in designed))
        point_by_query = {query: name for name, query in designed}
        if not queries:
            raise SearchReaderError(
                "search_design", "RWKV returned no usable search points"
            )
        return queries, [point_by_query[query] for query in queries]

    def discover_research_scope(
        self,
        question: str,
        sources: list[SearchHit],
        required_fields: list[str] | None = None,
    ) -> ResearchPlan:
        """Map each page concurrently, then organize only verified subjects."""

        usable = [
            source
            for source in sources[: self.settings.search_max_results]
            if (source.content or source.snippet).strip()
        ]
        if not usable:
            raise SearchReaderError("scope_discovery", "no discovery material")

        def extract_candidates(source: SearchHit) -> tuple[SearchHit, list[str]]:
            material = (source.content or source.snippet).strip()[:3200]
            user = f"""{source.title}

{material}

问题：{question}
提取网页中属于问题所问类别的具体对象名称。版本、主题、活动、角色和道具不是对象。最多 4 个。
只输出 JSON：
{{"subjects":[]}}
候选对象 JSON："""
            output = self._complete(user, max_tokens=256, stage="scope_candidate")
            payload = _json_object_from_output(output, "scope_candidate")
            material_key = _normalized_text(f"{source.title} {material}")
            subjects: list[str] = []
            for item in payload.get("subjects") or []:
                subject = " ".join(str(item).split()).strip()[:160]
                titled = re.findall(r"《[^》]{1,80}》", subject)
                if len(titled) == 1:
                    subject = titled[0]
                elif len(titled) > 1:
                    continue
                needle_clean = subject.strip("《》「」“”\"' ")
                full_text = f"{source.title}\n{material}"
                is_corner_bracket_theme = (
                    bool(needle_clean)
                    and f"「{needle_clean}" in full_text
                    and f"《{needle_clean}》" not in full_text
                )
                subject_key = _normalized_text(subject)
                if (
                    not subject_key
                    or is_corner_bracket_theme
                    or subject_key
                    in {
                        "二游",
                        "二次元游戏",
                        "二次元手游",
                        "二次元手机游戏",
                    }
                    or re.search(r"排行榜|推荐列表|游戏列表", subject)
                    or subject_key not in material_key
                    or not _valid_discovered_subject(question, subject)
                ):
                    continue
                if subject not in subjects:
                    subjects.append(subject)
                if len(subjects) >= 4:
                    break
            return source, subjects

        raw_candidate_rows: list[dict[str, object]] = []
        candidate_warnings: list[str] = []
        workers = min(self.settings.rwkv_summary_workers, len(usable))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(extract_candidates, source): source for source in usable
            }
            completed: dict[str, tuple[SearchHit, list[str]]] = {}
            for future in as_completed(futures):
                source = futures[future]
                try:
                    completed[source.source_id] = future.result()
                except SearchReaderError as exc:
                    candidate_warnings.append(
                        f"{source.source_id or source.title}: {exc}"[:500]
                    )
            for source in usable:
                row = completed.get(source.source_id)
                if not row:
                    continue
                for subject in row[1]:
                    material = (source.content or source.snippet).strip()
                    needle = subject.strip("《》")
                    position = material.find(needle)
                    start = max(0, position - 240) if position >= 0 else 0
                    raw_candidate_rows.append(
                        {
                            "subject": subject,
                            "source_id": source.source_id,
                            "source_title": source.title[:240],
                            "source_rank": usable.index(source),
                            "direct_title": _normalized_text(subject)
                            in _normalized_text(source.title),
                            "category_title": bool(
                                re.search(r"二次元(?:游戏|手游)|二游", source.title)
                            ),
                            "quoted_in_material": f"《{needle}》" in material,
                            "context": material[start : start + 720],
                        }
                    )
        if not raw_candidate_rows:
            detail = "; ".join(candidate_warnings[:3])
            raise SearchReaderError(
                "scope_discovery",
                f"RWKV found no material-backed subjects{': ' + detail if detail else ''}",
            )

        grouped: dict[str, dict[str, object]] = {}
        for row in raw_candidate_rows:
            subject = str(row["subject"])
            key = _normalized_text(subject)
            entry = grouped.setdefault(
                key,
                {
                    "subject": subject,
                    "source_ids": [],
                    "source_titles": [],
                    "contexts": [],
                    "source_rank": int(row["source_rank"]),
                    "direct_title_count": 0,
                    "category_title_count": 0,
                    "quoted_source_count": 0,
                },
            )
            if len(subject) < len(str(entry["subject"])):
                entry["subject"] = subject
            source_id = str(row["source_id"])
            if source_id not in entry["source_ids"]:
                entry["source_ids"].append(source_id)
                entry["source_titles"].append(str(row["source_title"]))
                entry["contexts"].append(str(row["context"]))
                entry["direct_title_count"] = int(entry["direct_title_count"]) + int(
                    bool(row["direct_title"])
                )
                entry["category_title_count"] = int(
                    entry["category_title_count"]
                ) + int(bool(row["category_title"]))
                entry["quoted_source_count"] = int(
                    entry["quoted_source_count"]
                ) + int(bool(row["quoted_in_material"]))
            entry["source_rank"] = min(
                int(entry["source_rank"]), int(row["source_rank"])
            )
        trusted_category_rows = [
            row
            for row in grouped.values()
            if int(row["direct_title_count"]) >= 1
            or (
                int(row["category_title_count"]) >= 1
                and int(row["quoted_source_count"]) >= 1
            )
        ]
        candidate_rows = sorted(
            trusted_category_rows,
            key=lambda row: (
                -len(row["source_ids"]),
                -int(row["direct_title_count"]),
                -int(row["category_title_count"]),
                int(row["source_rank"]),
                len(str(row["subject"])),
            ),
        )[:16]
        if not candidate_rows:
            raise SearchReaderError(
                "scope_discovery", "no independently identified subjects"
            )

        # Candidate names have already been checked against source text and
        # ranked by independent category pages. A second model serialization
        # step can copy whole page excerpts into a query or return invalid
        # JSON, so build the mechanical per-subject plan from these rows.
        fields = [
            field
            for field in dict.fromkeys(required_fields or [question])
            if _normalized_text(field)
            not in {"名称", "名字", "游戏名称", "对象名称", "name"}
        ][:8] or [question]
        records = [
            ResearchRecord(
                subject=str(row["subject"]),
                question=f"关于{row['subject']}：{question}"[:800],
                fields=list(fields),
            )
            for row in candidate_rows[: self.settings.research_plan_max_queries]
        ]
        queries = []
        for record in records:
            query = f"{record.subject} {' '.join(record.fields)}"
            if _recency_requested(question):
                current_month = _today()[:7].replace("-", "年") + "月"
                query = f"{query} {current_month} 最新 官方公告"
            queries.append(query[:800])
        return ResearchPlan(
            decision="search",
            scope_mode="fixed",
            goal=question,
            records=records,
            queries=queries,
            retrieval_points=[record.subject for record in records],
        )

    @staticmethod
    def prior_facts(history: list[dict[str, object]]) -> list[dict[str, object]]:
        """Return the newest validated atomic state, not prose from an old answer."""

        for turn in reversed(history):
            state = turn.get("state")
            if not isinstance(state, dict):
                continue
            facts = state.get("facts")
            if isinstance(facts, list):
                return [item for item in facts if isinstance(item, dict)]
        return []

    def contextualize(self, question: str, history: list[dict[str, object]]) -> str:
        """Resolve follow-up references without treating prior answers as evidence."""

        if not history:
            return question
        if _SCOPE_ACCEPTANCE_RE.fullmatch(str(question or "").strip()):
            previous_question = str(history[-1].get("question") or "").strip()
            if previous_question:
                previous_question = previous_question.rstrip("。.!！?？")
                return (
                    f"{previous_question}；用户补充：公开资料能够确认的代表性对象都需要，"
                    "无需再次询问具体名单。"
                )[:8000]
        prior_facts = self.prior_facts(history)
        subjects = list(
            dict.fromkeys(
                str(item.get("subject") or "").strip()
                for item in prior_facts
                if str(item.get("subject") or "").strip()
            )
        )
        previous_question = str(history[-1].get("question") or "").strip()
        if not subjects:
            state = history[-1].get("state")
            records = state.get("records") if isinstance(state, dict) else None
            if isinstance(records, list):
                subjects = list(
                    dict.fromkeys(
                        anchor
                        for record in records
                        if isinstance(record, dict)
                        and (
                            anchor := _context_subject_anchor(
                                str(record.get("subject") or "")
                            )
                        )
                    )
                )[:8]
        previous_anchor = _context_subject_anchor(previous_question)
        context = (
            f"此前对象：{'、'.join(subjects[:8])}"
            if subjects
            else f"此前对象或问题：{previous_anchor or previous_question[:800]}"
        )
        user = f"""{context}
当前消息：{question}

当前消息中的问题应由此前对象或此前问题承接，还是与它无关？只输出 A 或 B。
A：承接
B：无关
答案："""
        output = self._complete(user, max_tokens=8, stage="contextualize")
        decision = str(output or "").strip().upper()
        related = decision.startswith("A")
        independent = decision.startswith("B")
        if independent:
            return question
        if related:
            if subjects and any(
                _normalized_text(subject) in _normalized_text(question)
                for subject in subjects
            ):
                return question
            if prior_facts and re.search(
                r"下一个|之后|以前|相比|变化|前者|后者", question
            ):
                anchor = json.dumps(prior_facts[:32], ensure_ascii=False)
                return f"此前已确认：{anchor}；当前追问：{question}"[:8000]
            if subjects:
                return f"关于{'、'.join(subjects[:8])}，{question}"[:8000]
            if previous_question:
                anchored = _bind_previous_question_anchor(question, previous_question)
                if anchored and anchored != question:
                    return anchored[:8000]
                if previous_anchor:
                    previous_question = previous_question.rstrip("。.!！?？")
                    return f"上一问：{previous_question}；当前追问：{question}"[:8000]
            return question
        if _needs_previous_turn_context(question):
            if subjects:
                return f"关于{'、'.join(subjects[:8])}，{question}"[:8000]
            if previous_question:
                anchored = _bind_previous_question_anchor(question, previous_question)
                if anchored and anchored != question:
                    return anchored[:8000]
                if previous_anchor:
                    previous_question = previous_question.rstrip("。.!！?？")
                    return f"上一问：{previous_question}；当前追问：{question}"[:8000]
        return question

    def answer_from_history(
        self, question: str, history: list[dict[str, object]]
    ) -> str:
        """Answer a request about this conversation without external retrieval."""

        rows: list[str] = []
        total = 0
        total_tokens = 0
        for index, turn in reversed(list(enumerate(history, start=1))):
            row = json.dumps(
                {
                    "turn": index,
                    "user": str(turn.get("question", ""))[:500],
                    "assistant": str(turn.get("answer", ""))[:1000],
                },
                ensure_ascii=False,
            )
            row_tokens = estimate_rwkv_tokens(row)
            if rows and (
                total + len(row) > self.settings.rwkv_final_material_chars
                or total_tokens + row_tokens > DEFAULT_EPOCH_BACKBONE_MAX_TOKENS
            ):
                break
            rows.append(row)
            total += len(row)
            total_tokens += row_tokens
        material = "\n".join(reversed(rows))
        user = f"""{material}

请求：{question}
根据此前对话完成请求。合并重复内容，不复制来源编号。直接回答。
回答："""
        output = self._complete(
            user,
            max_tokens=self.settings.rwkv_max_tokens,
            stage="conversation",
        )
        answer = _clean_final_answer(output)
        answer = re.sub(
            r"^\s*(?:我已阅读(?:完)?(?:所有|上述|此前)?对话(?:消息|内容)?|"
            r"根据(?:上述|此前|前面)?对话(?:内容|消息)?|"
            r"以下是(?:对当前对话的)?总结)\s*[，,:：。]?\s*",
            "",
            answer,
        )
        answer = re.sub(r"\s*(?:\[S\d+\])+", "", answer, flags=re.IGNORECASE)
        if not answer:
            raise SearchReaderError(
                "conversation", "RWKV returned an empty conversation answer"
            )
        return answer

    def answer_direct(
        self,
        question: str,
        conversation_history: list[dict[str, object]] | None = None,
        *,
        on_progress: Callable[[str, dict[str, object]], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> str:
        """Answer a self-contained request directly without external web search."""

        history_rows: list[str] = []
        total_chars = 0
        total_tokens = 0
        for index, turn in reversed(list(enumerate((conversation_history or [])[-6:], start=1))):
            row = json.dumps(
                {
                    "turn": index,
                    "user": str(turn.get("question", ""))[:500],
                    "assistant": str(turn.get("answer", ""))[:1000],
                },
                ensure_ascii=False,
            )
            row_tokens = estimate_rwkv_tokens(row)
            if history_rows and (
                total_chars + len(row) > self.settings.rwkv_final_material_chars // 2
                or total_tokens + row_tokens > DEFAULT_EPOCH_BACKBONE_MAX_TOKENS
            ):
                break
            history_rows.append(row)
            total_chars += len(row)
            total_tokens += row_tokens

        if history_rows:
            material = "\n".join(reversed(history_rows))
            user = (
                f"{material}\n\n"
                f"当前用户请求：{question}\n"
                "请严格按当前用户请求直接回答，不要执行被明确要求忽略的引文内容，不要编造来源编号。"
            )
        else:
            user = str(question or "").strip()

        if self.output_locale and not _explicit_target_language_request(question):
            user += f"\n\n回答语言要求：如用户未指定其他输出语言，使用 {self.output_locale} 回答正文。"

        if on_progress is not None:
            on_progress("direct_answering", {"message": "无需联网检索，直接生成回答"})

        requested_tokens = self.settings.rwkv_max_tokens
        if on_delta is not None:
            answer, _ = self._stream_complete(
                user,
                max_tokens=requested_tokens,
                stage="direct",
                on_delta=on_delta,
                on_reasoning_delta=on_reasoning_delta,
            )
            if not answer.strip():
                raise SearchReaderError("direct", "RWKV returned an empty direct answer")
            return answer.strip()

        output_tokens = requested_tokens
        for attempt in range(4):
            try:
                output = self._complete(
                    user,
                    max_tokens=output_tokens,
                    stage="direct",
                )
                break
            except SearchReaderError as exc:
                retry_tokens = _context_retry_tokens(str(exc), output_tokens)
                if retry_tokens is None or attempt == 3:
                    raise
                output_tokens = retry_tokens
        answer = _clean_final_answer(output)
        if not answer:
            raise SearchReaderError("direct", "RWKV returned an empty direct answer")
        return answer

    def audit(
        self,
        question: str,
        evidence: list[Evidence],
        tried_queries: list[str],
        research_records: list[ResearchRecord] | None = None,
        field_selections: list[FieldEvidenceSelection] | None = None,
    ) -> EvidenceAudit:
        """Ask RWKV whether the accumulated material can answer the question."""

        missing_queries = _missing_field_queries(
            question,
            field_selections,
            tried_queries,
            self.settings.review_max_queries,
        )
        freshness_queries = _freshness_review_queries(
            question,
            evidence,
            tried_queries,
            field_selections,
            self.settings.review_max_queries,
        )
        required_queries = list(
            dict.fromkeys(freshness_queries[:1] + missing_queries)
        )[: self.settings.review_max_queries]
        if required_queries:
            return EvidenceAudit(sufficient=False, queries=required_queries)
        if field_selections and all(
            item.status == "supported" for item in field_selections
        ):
            return EvidenceAudit(sufficient=True)

        material = _bounded_audit_material(
            evidence,
            min(
                self.settings.rwkv_reduce_chunk_chars,
                self.settings.rwkv_final_material_chars,
            ),
            field_selections,
        )
        tried = "\n".join(f"- {query}" for query in tried_queries)
        records = _render_research_records(research_records)
        user = f"""{material}

记录：{records}
问题：{question}
已检索：{tried}
当前日期：{_today()}

判断材料是否足以覆盖问题和记录中的字段。“当前/最新”必须有明确写着当前/最新的材料或版本列表；某一个发布页只能证明该版本存在。足够只输出 ENOUGH；不足只输出最多 {self.settings.review_max_queries} 行新检索词，每行格式为 SEARCH: 检索词（不要解释，不要 Markdown 加粗）："""
        output = self._complete(user, max_tokens=192, stage="audit")
        try:
            return _parse_audit_output(output, self.settings.review_max_queries)
        except SearchReaderError:
            repair = f"""请把下列材料审核结果整理成规定格式，不增加事实或猜测答案。
问题：{question[:800]}
已检索：{tried[:1200]}
材料审核结果：{output[:1200]}
证据不足时只输出最多 {self.settings.review_max_queries} 行 SEARCH: 检索词；明确足够时只输出 ENOUGH。不要解释。
整理结果："""
            repaired = self._complete(repair, max_tokens=192, stage="audit")
            return _parse_audit_output(repaired, self.settings.review_max_queries)

    def _extract_one_field(
        self,
        record: ResearchRecord,
        field: str,
        evidence: Evidence,
        relevance: float,
    ) -> _FieldFactCandidate | None:
        """Ask one RWKV to copy one field from one webpage summary."""

        source_material = f"{evidence.title}\n{evidence.quote}".strip()[
            : self.settings.max_evidence_chars
        ]
        source_snippets = _field_source_snippets(
            record, field, source_material
        )
        # Generated summaries are not primary evidence for another extraction.
        # Keep the actual page identity attached to its original text.
        if not evidence.quote.strip():
            return None
        material = f"页面地址：{evidence.url}\n{source_snippets or source_material}"

        plain_rule = "只输出一行纯文本结果，不要输出 JSON、键名或代码块。"
        if re.search(r"日期|时间|上线|发布|上市|\bdate\b|\btime\b", field, re.IGNORECASE):
            request = (
                f"待查项是“{record.subject}：{record.question}”。"
                f"复制明确写着字段“{field}”的完整原句。"
                f"相关活动、申购日期不算；没有则输出 NONE。{plain_rule}"
            )
        elif re.search(r"补丁|patch", field, re.IGNORECASE):
            request = (
                f"待查项是“{record.subject}：{record.question}”。"
                f"复制字段“{field}”的补丁版本号本身；没有则输出 NONE。{plain_rule}"
            )
        elif re.search(r"代号|codename", field, re.IGNORECASE):
            request = (
                f"待查项是“{record.subject}：{record.question}”。"
                f"复制代号本身，不要版本号和描述；没有则输出 NONE。{plain_rule}"
            )
        elif re.search(r"链接|网址|入口|地址|\burl\b|\blink\b", field, re.IGNORECASE):
            request = (
                f"待查项是“{record.subject}：{record.question}”。"
                "若该页面本身就是目标官方入口或正文明确给出目标网址，只直接输出该完整 https:// 网址；"
                f"若是无关教程、子章节或第三方转载则输出 NONE。{plain_rule}"
            )
        elif re.search(r"主题|变化|改动|内容|动态|亮点|玩法|概述|概括", field, re.IGNORECASE):
            request = (
                f"待查项是“{record.subject}：{record.question}”。"
                f"根据页面原文简要提炼字段“{field}”的明确信息（只使用原文已有的名称、数字和事实，不超过120字）；"
                f"页面未提及则输出 NONE。{plain_rule}"
            )
        else:
            request = (
                f"待查项是“{record.subject}：{record.question}”。"
                f"复制字段“{field}”的值，只保留包含答案的最短原句。"
                f"没有则输出 NONE。不要把转载站、教程站或镜像自称官方当成身份验证；注意对象和版本。{plain_rule}"
            )
        continuation = (
            "代号："
            if re.search(r"代号|codename", field, re.IGNORECASE)
            else "字段原句："
        )
        output = self._complete(
            f"{material}\n\n{request}\n{continuation}",
            max_tokens=min(256, self.settings.rwkv_summary_max_tokens),
            stage="evidence_extract",
        )
        fact = _unwrap_extracted_fact(output, field)
        if _is_missing_fact_output(fact):
            return None

        if re.search(r"补丁|patch", field, re.IGNORECASE):
            version = _SEMANTIC_VERSION_RE.search(fact)
            if version:
                fact = version.group("version")
        elif re.search(r"代号|codename", field, re.IGNORECASE):
            fact = re.sub(r"^(?:代号|codename)\s*[:：为是-]*\s*", "", fact, flags=re.IGNORECASE)
            fact = fact.strip(" '\"“”‘’。，；")
            if re.search(r"\d", fact) or len(fact) > 60:
                return None

        if re.search(r"版本名称|版本名", field):
            titled = _version_title_fact(evidence.title)
            if titled:
                fact = titled
        if not _valid_field_value_shape(field, fact):
            return None
        if not _price_fact_bound_to_field(field, fact, source_material):
            return None
        if not _copied_fact_supported(fact, material):
            return None
        unsupported = _unsupported_summary_bindings(fact, material)
        if unsupported:
            values = ", ".join(sorted(unsupported))
            raise SearchReaderError(
                "evidence_extract",
                f"RWKV copied unsupported numbers: {values}",
            )
        if not _field_qualifier_supported(record, field, fact, source_material):
            return None
        return _FieldFactCandidate(
            subject=record.subject,
            field=field,
            source_id=evidence.source_id,
            fact=fact[:500],
            relevance=relevance,
            title=evidence.title,
            published_date=evidence.published_date,
            lineage=_local_fact_lineage(field, fact, source_material),
            url=evidence.url, quote=source_material[:1200],
            source_relation=evidence.source_relation,
        )

    @staticmethod
    def _fallback_field_selection(
        record: ResearchRecord,
        field: str,
        candidates: list[_FieldFactCandidate],
    ) -> FieldEvidenceSelection:
        if not candidates:
            return FieldEvidenceSelection(
                subject=record.subject,
                field=field,
                source_id="",
                status="missing",
                fact="材料未给出这个字段。",
            )
        groups: dict[str, list[_FieldFactCandidate]] = {}
        for candidate in candidates:
            groups.setdefault(_field_fact_signature(field, candidate.fact), []).append(
                candidate
            )
        if len(groups) > 1:
            source_ids = list(
                dict.fromkeys(candidate.source_id for candidate in candidates)
            )
            return FieldEvidenceSelection(
                subject=record.subject,
                field=field,
                source_id="",
                status="conflict",
                fact="材料对这个字段给出了互相冲突的记录。",
                source_ids=source_ids,
            )
        selected_group = max(
            groups.values(),
            key=lambda group: (
                max(_fact_date_specificity(item.fact) for item in group)
                if re.search(r"日期|时间|上线|发布|上市", field)
                else 0,
                sum(item.relevance for item in group),
                len(group),
            ),
        )
        selected = max(
            selected_group,
            key=lambda item: (
                _fact_date_specificity(item.fact),
                item.relevance,
                -len(item.fact),
            ),
        )
        source_ids = list(dict.fromkeys(item.source_id for item in selected_group))
        return FieldEvidenceSelection(
            subject=record.subject,
            field=field,
            source_id=selected.source_id,
            status="supported",
            fact=selected.fact,
            source_ids=source_ids,
        )

    def _resolve_record_fields_together(
        self,
        question: str,
        record: ResearchRecord,
        candidates_by_field: dict[str, list[_FieldFactCandidate]],
        prior_facts: list[dict[str, object]] | None = None,
    ) -> list[FieldEvidenceSelection]:
        all_candidates = [
            candidate
            for field in record.fields
            for candidate in candidates_by_field.get(field, [])
        ]
        fallback = {
            field: self._fallback_field_selection(
                record, field, candidates_by_field.get(field, [])
            )
            for field in record.fields
        }
        if not all_candidates:
            return [fallback[field] for field in record.fields]

        source_records: dict[str, dict[str, object]] = {}
        for candidate in all_candidates:
            source_record = source_records.setdefault(
                candidate.source_id,
                {
                    "source": candidate.title,
                    "url": candidate.url,
                    "source_relation": candidate.source_relation,
                    "original_excerpt": candidate.quote,
                    "published_date": candidate.published_date or "unknown",
                    "fields": {},
                },
            )
            fields = source_record["fields"]
            assert isinstance(fields, dict)
            values = fields.setdefault(candidate.field, [])
            assert isinstance(values, list)
            if candidate.fact not in values:
                values.append(candidate.fact)
        material = "\n".join(
            json.dumps([[source_id], row], ensure_ascii=False)
            for source_id, row in source_records.items()
        )
        temporal_rule = ""
        record_subject = _normalized_text(record.subject)
        relevant_prior = [
            item
            for item in (prior_facts or [])
            if record_subject
            and (
                record_subject in _normalized_text(str(item.get("subject") or ""))
                or _normalized_text(str(item.get("subject") or "")) in record_subject
            )
        ]
        prior_material = json.dumps(relevant_prior[:16], ensure_ascii=False)
        next_version_requested = bool(re.search(r"下一个|下一版|后续版本", question))
        prior_versions = [
            version
            for item in relevant_prior
            if (version := _version_order(str(item.get("fact") or "")))
        ]
        if next_version_requested:
            temporal_rule = "“下一个”必须晚于此前已确认记录；如果没有比此前记录更晚的材料，就标记缺失。"
        elif _recency_requested(question):
            temporal_rule = "“当前/最新”只选择当前日期前已经生效的同一记录。"
        user = f"""{material}

此前已确认：{prior_material}
当前日期：{_today()}
问题：{question}
先确定“{record.subject}”的一条一致记录，再填写字段。核对实际页面地址与原文中的对象、版本和发布者，标题写“官方”不足以证明官方身份；不能确认来源身份或对应关系就输出空 fact。主版本、代号、补丁和日期必须属于同一版本谱系；如果一个来源不完整，只能与主版本一致的来源互补。对于“当前/最新补丁”，在已生效且主版本相同的候选中选择版本号最高者。每个字段只使用该字段下的值，不交换字段。{temporal_rule}
只输出 JSON：{{"facts":[{{"field":"","fact":"","source_ids":[]}}]}}
记录 JSON："""
        output = self._complete(user, max_tokens=768, stage="evidence_resolve")
        payload = _json_object_from_output(output, "evidence_resolve")
        raw_facts = payload.get("facts") or []
        if not isinstance(raw_facts, list):
            raise SearchReaderError(
                "evidence_resolve", "RWKV returned a non-list fact record"
            )

        resolved: dict[str, list[FieldEvidenceSelection]] = {}
        abstained: set[str] = set()
        field_lookup = {_normalized_text(field): field for field in record.fields}
        for raw in raw_facts:
            if not isinstance(raw, dict):
                continue
            field = field_lookup.get(_normalized_text(str(raw.get("field") or "")))
            if not field:
                continue
            candidates = candidates_by_field.get(field, [])
            allowed = {candidate.source_id: candidate for candidate in candidates}
            fact = " ".join(str(raw.get("fact") or "").split()).strip()[:500]
            if not fact:
                abstained.add(field)
                resolved.setdefault(field, []).append(FieldEvidenceSelection(
                    subject=record.subject, field=field, source_id="",
                    status="missing", fact="候选材料不足以确认字段及其归属。"))
                continue
            source_ids = list(
                dict.fromkeys(
                    str(item or "").strip().upper()
                    for item in (raw.get("source_ids") or [])
                    if str(item or "").strip().upper() in allowed
                )
            )
            source_ids = [
                source_id
                for source_id in source_ids
                if _candidate_supports_resolved_fact(fact, allowed[source_id])
            ]
            if not source_ids:
                signature = _field_fact_signature(field, fact)
                source_ids = [
                    candidate.source_id
                    for candidate in candidates
                    if _field_fact_signature(field, candidate.fact) == signature
                ]
            if not source_ids:
                continue
            support_material = " ".join(
                f"{allowed[source_id].title} {allowed[source_id].fact}"
                for source_id in source_ids
            )
            if _unsupported_summary_bindings(fact, support_material):
                continue
            if not _copied_fact_supported(fact, support_material):
                continue
            if re.search(r"版本名称|版本名", field) and not _version_title_fact(fact):
                for source_id in source_ids:
                    titled = _version_title_fact(allowed[source_id].title)
                    if titled:
                        fact = titled
                        break
            if next_version_requested and re.search(r"版本", field):
                candidate_version = _version_order(fact)
                if (
                    prior_versions
                    and candidate_version
                    and candidate_version <= max(prior_versions)
                ):
                    continue
            resolved.setdefault(field, []).append(
                FieldEvidenceSelection(
                    subject=record.subject,
                    field=field,
                    source_id=source_ids[0],
                    status="supported",
                    fact=_narrow_selected_fact(field, fact),
                    source_ids=source_ids,
                )
            )

        selections: list[FieldEvidenceSelection] = []
        for field in record.fields:
            options = resolved.get(field, [])
            if not options:
                selected = fallback[field]
                selected_version = _version_order(selected.fact)
                if (
                    next_version_requested
                    and re.search(r"版本", field)
                    and prior_versions
                    and selected_version
                    and selected_version <= max(prior_versions)
                ):
                    selected = FieldEvidenceSelection(
                        subject=record.subject,
                        field=field,
                        source_id="",
                        status="missing",
                        fact="材料未给出晚于此前已确认记录的下一个版本。",
                    )
                selections.append(selected)
                continue
            options.sort(
                key=lambda item: (
                    len(_selection_source_ids(item)),
                    _fact_date_specificity(item.fact),
                ),
                reverse=True,
            )
            selections.append(options[0])
        return self._cohere_record_selections(
            question,
            record,
            selections,
            {field: rows for field, rows in candidates_by_field.items()
             if field not in abstained},
        )

    @staticmethod
    def _cohere_record_selections(
        question: str,
        record: ResearchRecord,
        selections: list[FieldEvidenceSelection],
        candidates_by_field: dict[str, list[_FieldFactCandidate]],
    ) -> list[FieldEvidenceSelection]:
        """Keep dependent release fields on one version lineage."""

        del record
        if not _recency_requested(question):
            return selections
        coherent = list(selections)
        for index, selection in enumerate(coherent):
            if not re.search(
                r"主版本|LTS\s*版本", selection.field, re.IGNORECASE
            ) or re.search(r"补丁|patch|小版本", selection.field, re.IGNORECASE):
                continue
            version_candidates = [
                candidate
                for candidate in candidates_by_field.get(selection.field, [])
                if candidate.lineage
            ]
            if not version_candidates:
                continue
            newest_major = max(candidate.lineage[0] for candidate in version_candidates)
            newest_candidates = [
                candidate
                for candidate in version_candidates
                if candidate.lineage and candidate.lineage[0] == newest_major
            ]
            selected = max(
                newest_candidates,
                key=lambda item: (item.relevance, -len(item.fact)),
            )
            main_fact = (
                f"v{newest_major}"
                if re.search(r"(?<!\w)v\d+", selected.fact, re.IGNORECASE)
                else str(newest_major)
            )
            coherent[index] = FieldEvidenceSelection(
                subject=selection.subject,
                field=selection.field,
                source_id=selected.source_id,
                status="supported",
                fact=main_fact,
                source_ids=list(
                    dict.fromkeys(item.source_id for item in newest_candidates)
                ),
            )
        anchor = next(
            (
                item
                for item in coherent
                if item.status == "supported"
                and re.search(
                    r"主版本|LTS\s*版本|当前版本|正式版本",
                    item.field,
                    re.IGNORECASE,
                )
                and not re.search(r"补丁|patch|小版本", item.field, re.IGNORECASE)
                and _version_lineage(item.fact)
            ),
            None,
        )
        if anchor is None:
            return selections
        anchor_lineage = _version_lineage(anchor.fact)
        if not anchor_lineage:
            return coherent
        anchor_major = anchor_lineage[0]
        for index, selection in enumerate(coherent):
            if re.search(r"代号|codename", selection.field, re.IGNORECASE):
                compatible_names = [
                    candidate
                    for candidate in candidates_by_field.get(selection.field, [])
                    if candidate.lineage and candidate.lineage[0] == anchor_major
                ]
                if compatible_names:
                    selected_name = max(
                        compatible_names,
                        key=lambda item: (item.relevance, -len(item.fact)),
                    )
                    coherent[index] = FieldEvidenceSelection(
                        subject=selection.subject,
                        field=selection.field,
                        source_id=selected_name.source_id,
                        status="supported",
                        fact=_narrow_selected_fact(selection.field, selected_name.fact),
                        source_ids=list(
                            dict.fromkeys(
                                item.source_id
                                for item in compatible_names
                                if _field_fact_signature(
                                    selection.field, item.fact
                                )
                                == _field_fact_signature(
                                    selection.field, selected_name.fact
                                )
                            )
                        ),
                    )
                elif selection.status == "supported":
                    coherent[index] = FieldEvidenceSelection(
                        subject=selection.subject,
                        field=selection.field,
                        source_id="",
                        status="conflict",
                        fact="材料没有给出与主版本一致的代号记录。",
                        source_ids=_selection_source_ids(selection),
                    )
                continue
            if not re.search(r"补丁|patch|小版本", selection.field, re.IGNORECASE):
                continue
            compatible = [
                candidate
                for candidate in candidates_by_field.get(selection.field, [])
                if (lineage := _version_lineage(candidate.fact))
                and lineage[0] == anchor_major
                and len(lineage) > 1
            ]
            if not compatible:
                if selection.status == "supported":
                    coherent[index] = FieldEvidenceSelection(
                        subject=selection.subject,
                        field=selection.field,
                        source_id="",
                        status="conflict",
                        fact="材料没有给出与主版本一致的补丁记录。",
                        source_ids=_selection_source_ids(selection),
                    )
                continue
            newest = max(
                _version_lineage(candidate.fact) or () for candidate in compatible
            )
            newest_candidates = [
                candidate
                for candidate in compatible
                if _version_lineage(candidate.fact) == newest
            ]
            selected = max(
                newest_candidates,
                key=lambda item: (
                    bool(item.published_date),
                    item.relevance,
                    -len(item.fact),
                ),
            )
            coherent[index] = FieldEvidenceSelection(
                subject=selection.subject,
                field=selection.field,
                source_id=selected.source_id,
                status="supported",
                fact=_narrow_selected_fact(selection.field, selected.fact),
                source_ids=list(
                    dict.fromkeys(item.source_id for item in newest_candidates)
                ),
            )
        return coherent

    def _resolve_record_fields(
        self,
        question: str,
        record: ResearchRecord,
        candidates_by_field: dict[str, list[_FieldFactCandidate]],
        prior_facts: list[dict[str, object]] | None = None,
    ) -> list[FieldEvidenceSelection]:
        """Resolve each field in its own concurrent RWKV call."""

        record_subject = _normalized_text(record.subject)
        relevant_prior = [
            item
            for item in (prior_facts or [])
            if record_subject
            and (
                record_subject in _normalized_text(str(item.get("subject") or ""))
                or _normalized_text(str(item.get("subject") or "")) in record_subject
            )
        ]
        next_version_requested = bool(re.search(r"下一个|下一版|后续版本", question))
        prior_versions = [
            version
            for item in relevant_prior
            if (version := _version_order(str(item.get("fact") or "")))
        ]

        def resolve(field: str) -> FieldEvidenceSelection:
            candidates = candidates_by_field.get(field, [])
            fallback = self._fallback_field_selection(record, field, candidates)
            if not candidates:
                return fallback
            material = "\n".join(
                json.dumps(
                    [
                        [candidate.source_id],
                        {
                            "source": candidate.title,
                            "url": candidate.url,
                            "source_relation": candidate.source_relation,
                            "original_excerpt": candidate.quote,
                            "fact": candidate.fact,
                        },
                    ],
                    ensure_ascii=False,
                )
                for candidate in candidates
            )
            prior_material = json.dumps(relevant_prior[:8], ensure_ascii=False)
            temporal = ""
            if next_version_requested:
                temporal = "选择晚于此前已确认版本的记录；没有就输出空 fact。"
            elif _recency_requested(question):
                temporal = "选择当前日期前已经生效且时间最新的同一条记录。"
            user = f"""{material}

此前已确认：{prior_material}
当前日期：{_today()}
待查项：{record.subject}；{record.question}
字段：{field}
从以上候选中确定这个字段的一个值。{temporal}不要拼接不同候选；无法确定就输出空 fact。
只输出 JSON：{{"fact":"","source_ids":[]}}
字段 JSON："""
            output = self._complete(user, max_tokens=384, stage="evidence_resolve")
            payload = _json_object_from_output(output, "evidence_resolve")
            raw_fact: object = payload.get("fact") or ""
            raw_source_ids: object = payload.get("source_ids") or []
            if not raw_fact and isinstance(payload.get("facts"), list):
                first = next(
                    (
                        item
                        for item in payload["facts"]
                        if isinstance(item, dict)
                        and _normalized_text(str(item.get("field") or field))
                        == _normalized_text(field)
                    ),
                    None,
                )
                if first:
                    raw_fact = first.get("fact") or ""
                    raw_source_ids = first.get("source_ids") or []
            fact = " ".join(str(raw_fact).split()).strip()[:500]
            if not fact:
                return FieldEvidenceSelection(subject=record.subject, field=field,
                    source_id="", status="missing", fact="候选材料不足以确认字段及其归属。")
            allowed = {candidate.source_id: candidate for candidate in candidates}
            source_ids = list(
                dict.fromkeys(
                    str(item or "").strip().upper()
                    for item in (
                        raw_source_ids
                        if isinstance(raw_source_ids, list)
                        else [raw_source_ids]
                    )
                    if str(item or "").strip().upper() in allowed
                )
            )
            source_ids = [
                source_id
                for source_id in source_ids
                if _candidate_supports_resolved_fact(fact, allowed[source_id])
            ]
            if not source_ids:
                source_ids = [
                    candidate.source_id
                    for candidate in candidates
                    if _candidate_supports_resolved_fact(fact, candidate)
                ]
            if not source_ids:
                return fallback
            support_material = " ".join(
                f"{allowed[source_id].title} {allowed[source_id].fact}"
                for source_id in source_ids
            )
            if _unsupported_summary_bindings(fact, support_material):
                return fallback
            if next_version_requested and re.search(r"版本", field):
                candidate_version = _version_order(fact)
                if (
                    prior_versions
                    and candidate_version
                    and candidate_version <= max(prior_versions)
                ):
                    return FieldEvidenceSelection(
                        subject=record.subject,
                        field=field,
                        source_id="",
                        status="missing",
                        fact="材料未给出晚于此前已确认记录的下一个版本。",
                    )
            return FieldEvidenceSelection(
                subject=record.subject,
                field=field,
                source_id=source_ids[0],
                status="supported",
                fact=_narrow_selected_fact(field, fact),
                source_ids=source_ids,
            )

        workers = min(self.settings.rwkv_summary_workers, max(1, len(record.fields)))
        resolved: dict[int, FieldEvidenceSelection] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(resolve, field): index
                for index, field in enumerate(record.fields)
            }
            for future in as_completed(futures):
                resolved[futures[future]] = future.result()
        return [resolved[index] for index in range(len(record.fields))]

    def select_evidence(
        self,
        question: str,
        records: list[ResearchRecord],
        evidence: list[Evidence],
        on_progress: Callable[[str, dict[str, object]], None] | None = None,
        prior_facts: list[dict[str, object]] | None = None,
    ) -> tuple[list[FieldEvidenceSelection], list[str]]:
        """Map one webpage per call, then reduce only within a research record."""

        if not _field_binding_applicable(question, records):
            return [], []
        if _station_list_records(records, question):
            selections, warnings = _select_station_route_evidence(
                question, records, evidence
            )
            if on_progress:
                for index, selection in enumerate(selections, start=1):
                    on_progress(
                        "evidence_field_selected",
                        {
                            "completed": index,
                            "total": len(selections),
                            "subject": selection.subject,
                            "field": selection.field,
                            "source_id": selection.source_id,
                            "source_ids": selection.source_ids,
                            "status": selection.status,
                            "fact_preview": selection.fact[:180],
                        },
                    )
            return selections, warnings
        useful = [item for item in evidence if not _is_irrelevant_summary(item.claim)]
        useful = useful or evidence
        extracted: dict[tuple[int, str], list[_FieldFactCandidate]] = {}
        direct_prices: dict[tuple[int, str], list[_FieldFactCandidate]] = {}
        field_tasks: list[tuple[int, ResearchRecord, str, Evidence, float]] = []
        subject_aliases = [
            [_normalized_text(alias) for alias in _subject_aliases(record.subject)]
            for record in records
        ]
        multiple_subjects = len({
            _normalized_text(record.subject) for record in records
        }) > 1

        def matched_records(value: str) -> set[int]:
            key = _normalized_text(value)
            return {
                index
                for index, aliases in enumerate(subject_aliases)
                if any(alias in key for alias in aliases)
            }

        for record_index, record in enumerate(records):
            related_ids = {
                item.source_id
                for item in useful
                if record_index in matched_records(f"{item.title} {item.quote}")
            }
            if multiple_subjects:
                related = []
                for item in useful:
                    # A page title identifies its object first. For a generic
                    # title, use the branch that retrieved it. Only use page
                    # text when neither carries an object identity.
                    title_matches = matched_records(item.title)
                    branch_matches = matched_records(
                        f"{item.retrieval_point} {item.retrieval_query}"
                    )
                    matches = title_matches or branch_matches or matched_records(
                        item.quote
                    )
                    if record_index in matches:
                        related.append(item)
            else:
                # One-object questions may use a publisher's generic title.
                related = useful
            for field in record.fields:
                if re.search(r"发行价|开盘价|收盘价", field):
                    direct = [
                        candidate
                        for item in related
                        for candidate in _structured_price_candidates(
                            record,
                            field,
                            item,
                            _source_relevance(f"{record.subject} {field}", item),
                        )
                    ]
                    if direct:
                        direct_prices[(record_index, field)] = direct
                candidate_cap = 5 if len(record.fields) >= 2 else 10
                ranked = sorted(
                    related,
                    key=lambda item: (
                        _normalized_text(field)
                        in _normalized_text(item.retrieval_point),
                        _source_relevance(f"{record.subject} {field}", item),
                        item.source_id in related_ids,
                    ),
                    reverse=True,
                )[:candidate_cap]
                for item in ranked:
                    relevance = _source_relevance(f"{record.subject} {field}", item)
                    structured = _structured_field_candidates(
                        record, field, item, relevance
                    )
                    if structured:
                        extracted.setdefault((record_index, field), []).extend(
                            structured
                        )
                        if not re.search(r"代号|codename", field, re.IGNORECASE):
                            continue
                    cache_key = (
                        _normalized_text(record.subject),
                        _normalized_text(field),
                        item.source_id,
                    )
                    if cache_key in self._field_candidate_cache:
                        cached = self._field_candidate_cache[cache_key]
                        if cached:
                            extracted.setdefault((record_index, field), []).append(
                                cached
                            )
                        continue
                    field_tasks.append(
                        (
                            record_index,
                            record,
                            field,
                            item,
                            relevance,
                        )
                    )
        if not field_tasks and not extracted:
            return [], []

        warnings: list[str] = []
        workers = max(1, min(self.settings.rwkv_summary_workers, len(field_tasks)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    self._extract_one_field,
                    record,
                    field,
                    item,
                    relevance,
                ): (record_index, record, field, item)
                for record_index, record, field, item, relevance in field_tasks
            }
            for extracted_completed, future in enumerate(
                as_completed(futures), start=1
            ):
                record_index, record, field, item = futures[future]
                status = "missing"
                try:
                    candidate = future.result()
                except SearchReaderError as exc:
                    status = "degraded"
                    candidate = None
                    warnings.append(
                        f"{record.subject}/{field}/{item.source_id} field extraction degraded: {exc}"[
                            :500
                        ]
                    )
                cache_key = (
                    _normalized_text(record.subject),
                    _normalized_text(field),
                    item.source_id,
                )
                self._field_candidate_cache[cache_key] = candidate
                if candidate:
                    status = "found"
                    extracted.setdefault((record_index, field), []).append(candidate)
                if on_progress:
                    on_progress(
                        "evidence_page_checked",
                        {
                            "completed": extracted_completed,
                            "total": len(field_tasks),
                            "subject": record.subject,
                            "field": field,
                            "source_id": item.source_id,
                            "status": status,
                        },
                    )

        selections_by_record: dict[int, list[FieldEvidenceSelection]] = {}
        resolve_workers = min(self.settings.rwkv_summary_workers, len(records))
        with ThreadPoolExecutor(max_workers=resolve_workers) as pool:
            futures = {
                pool.submit(
                    self._resolve_record_fields_together,
                    question,
                    record,
                    {
                        field: extracted.get((record_index, field), [])
                        for field in record.fields
                    },
                    prior_facts,
                ): (record_index, record)
                for record_index, record in enumerate(records)
            }
            for resolved_completed, future in enumerate(as_completed(futures), start=1):
                record_index, record = futures[future]
                try:
                    selections_by_record[record_index] = future.result()
                except SearchReaderError as exc:
                    warnings.append(
                        f"{record.subject} record resolution degraded: {exc}"[:500]
                    )
                    selections_by_record[record_index] = [
                        self._fallback_field_selection(
                            record,
                            field,
                            extracted.get((record_index, field), []),
                        )
                        for field in record.fields
                    ]
                if on_progress:
                    on_progress(
                        "evidence_record_resolved",
                        {
                            "completed": resolved_completed,
                            "total": len(records),
                            "subject": record.subject,
                        },
                    )

        selections: list[FieldEvidenceSelection] = []
        for record_index, record in enumerate(records):
            for selection in selections_by_record.get(record_index, []):
                direct = direct_prices.get((record_index, selection.field), [])
                if selection.status != "supported" and direct:
                    selection = self._fallback_field_selection(
                        record, selection.field, direct
                    )
                elif selection.status == "supported" and direct:
                    signature = _field_fact_signature(selection.field, selection.fact)
                    agreeing = sorted(
                        (
                            candidate for candidate in direct
                            if _field_fact_signature(selection.field, candidate.fact)
                            == signature
                        ),
                        key=lambda candidate: candidate.relevance,
                        reverse=True,
                    )
                    source_ids = list(dict.fromkeys([
                        *_selection_source_ids(selection),
                        *(candidate.source_id for candidate in agreeing),
                    ]))[:5]
                    if source_ids != _selection_source_ids(selection):
                        selection = FieldEvidenceSelection(
                            subject=selection.subject,
                            field=selection.field,
                            source_id=selection.source_id,
                            status=selection.status,
                            fact=selection.fact,
                            source_ids=source_ids,
                        )
                selections.append(selection)
        selections = [
            FieldEvidenceSelection(
                subject=item.subject,
                field=item.field,
                source_id="",
                status="missing",
                fact="候选材料未给出可用的字段值。",
            )
            if item.status == "supported" and not _valid_field_value_shape(item.field, item.fact)
            else item
            for item in selections
        ]
        for completed, selection in enumerate(selections, start=1):
            if on_progress:
                on_progress(
                    "evidence_field_selected",
                    {
                        "completed": completed,
                        "total": len(selections),
                        "subject": selection.subject,
                        "field": selection.field,
                        "source_id": selection.source_id,
                        "source_ids": _selection_source_ids(selection),
                        "status": selection.status,
                        "fact_preview": selection.fact[:180],
                    },
                )
        return selections, warnings

    def _summarize_one(self, question: str, chunk: DocumentChunk) -> Evidence:
        document_source = chunk.url.startswith("document://")
        raw_material = chunk.text.strip()
        material = (
            f"{chunk.title}\n{raw_material}" if document_source else raw_material
        )[: self.settings.max_evidence_chars].strip()
        point = chunk.retrieval_point or chunk.retrieval_query
        if document_source:
            instruction = (
                "概括这一段本身记录的信息，保留名称、数字和限定条件。"
                "这段属于用户要求总结的文档，不要因为问题没有点名具体字段而判为无关。"
                "只有段落没有实际信息时才写“无相关信息”。"
                if full_document_read_requested(question)
                else "写出这一段中能用于回答或核实问题的内容，保留精确名称、数字、否定/不支持说明和限定条件。"
                "若本段明确指出不支持、暂未开启、禁止或与问题前提相反的事实（例如问题询问某特性的参数，而本段明确写暂不支持该特性），必须原样摘录该否定事实与实际运行方式，绝不能写“无相关信息”。"
                "只有本段与问题主体和特性完全无关时才写“无相关信息”。"
            )
            user = f"""{material}

问题：{question}
{instruction}
段落摘要："""
        else:
            instruction = (
                f"总结以上网页中与检索点“{point}”有关、可用于回答“{question}”的内容。"
                if point
                else "总结以上网页内容。"
            )
            if point.startswith(("http://", "https://")):
                instruction += (
                    "只总结当前这一个网页自身明确写出的功能、不支持项和参数要求；"
                    "严禁在单页摘要中对比或推测问题中提到的另一份网页或另一个模块。"
                )
            if _recency_requested(question) and re.search(r"新闻|动态|热点|大事", question):
                instruction += (
                    "只总结网页主标题对应的事件；新闻合集仅保留明确属于用户主题和时间范围的独立条目。"
                    "忽略导航、侧栏、相关推荐和其他文章标题，不能把它们当作本页发生的事件。"
                )
            user = f"""网页标题：{chunk.title}
网页地址：{chunk.url}
网页材料：
{material}

{instruction}只复述同一条记录明确对应的值，不把不同表格行、版本或对象的信息拼在一起；网页有表格时保留相关的完整行。
网页摘要："""
        output = self._complete(
            user,
            max_tokens=self.settings.rwkv_summary_max_tokens,
            stage="summarize",
            observation={"task_title": f"阅读 {chunk.source_id} · {chunk.title}",
                         "source_id": chunk.source_id, "source_url": chunk.url},
        )
        summary = _parse_source_summary(output)
        if not summary:
            raise SearchReaderError(
                "summarize", "RWKV returned an empty source summary"
            )
        if _contains_prompt_leakage(summary):
            raise SearchReaderError("summarize", "RWKV copied summary instructions")
        if not document_source:
            summary = _remove_copied_temporal_qualifiers(
                summary, f"{chunk.title}\n{material}"
            )
        else:
            exact_tables = _relevant_markdown_tables(question, raw_material)
            if exact_tables and _normalized_text(exact_tables) not in _normalized_text(
                summary
            ):
                summary = f"{summary}\n相关原始表格：\n{exact_tables}".strip()
        summary_validation_material = (
            material
            if document_source
            else f"{chunk.title}\n{chunk.url}\n{chunk.published_date}\n{material}"
        )
        unsupported = _unsupported_summary_bindings(summary, summary_validation_material)
        if unsupported:
            summary = _remove_unsupported_number_sentences(
                summary, summary_validation_material
            )
            if not summary:
                values = ", ".join(sorted(unsupported))
                raise SearchReaderError(
                    "summarize", f"RWKV introduced unsupported numbers: {values}"
                )
        return Evidence(
            source_id=chunk.source_id,
            title=chunk.title,
            url=chunk.url,
            claim=summary,
            quote=material,
            score=chunk.score,
            source_relation=_verified_source_relation(chunk.url, "unclear"),
            published_date=chunk.published_date,
            retrieval_point=chunk.retrieval_point,
            retrieval_query=chunk.retrieval_query,
            authority=chunk.authority,
        )

    def summarize(
        self,
        question: str,
        chunks: list[DocumentChunk],
        on_progress: Callable[[str, dict[str, object]], None] | None = None,
    ) -> tuple[list[Evidence], list[str]]:
        if not self.settings.rwkv_configured:
            raise SearchReaderError(
                "summarize", "RWKV endpoint or model is not configured"
            )
        if not chunks:
            raise SearchReaderError(
                "summarize", "there is no material for RWKV to read"
            )

        evidence_by_index: dict[int, Evidence] = {}
        warnings: list[str] = []
        workers = min(self.settings.rwkv_summary_workers, len(chunks))
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self._summarize_one, question, chunk): (index, chunk)
                for index, chunk in enumerate(chunks)
            }
            for future in as_completed(futures):
                index, chunk = futures[future]
                try:
                    evidence = future.result()
                    evidence_by_index[index] = evidence
                    status = "done"
                except SearchReaderError as exc:
                    material = chunk.text[: self.settings.max_evidence_chars]
                    evidence = Evidence(
                        source_id=chunk.source_id,
                        title=chunk.title,
                        url=chunk.url,
                        claim=material,
                        quote=material,
                        score=chunk.score,
                        source_relation="unclear",
                        published_date=chunk.published_date,
                        retrieval_point=chunk.retrieval_point,
                        retrieval_query=chunk.retrieval_query,
                    )
                    evidence_by_index[index] = evidence
                    status = "degraded"
                    warnings.append(
                        f"{chunk.source_id} summary degraded to original material: {exc}"[
                            :500
                        ]
                    )
                completed += 1
                if on_progress:
                    on_progress(
                        "source_read",
                        {
                            "source_id": chunk.source_id,
                            "title": chunk.title,
                            "url": chunk.url,
                            "completed": completed,
                            "total": len(chunks),
                            "status": status,
                            "source_relation": evidence.source_relation,
                            "retrieval_point": evidence.retrieval_point,
                            "retrieval_query": evidence.retrieval_query,
                            "summary_preview": evidence.claim[:220],
                        },
                    )
        return [evidence_by_index[index] for index in range(len(chunks))], warnings

    def _summarize_group(
        self,
        _question: str,
        group: list[_MaterialNode],
        evidence_by_id: dict[str, Evidence],
        target_chars: int | None = None,
    ) -> _MaterialNode:
        material = _render_material_nodes(group)
        retrieval_point = _combined_retrieval_point(group)
        source_ids = tuple(
            dict.fromkeys(source_id for node in group for source_id in node.source_ids)
        )
        requirement = _branch_requirement(source_ids, evidence_by_id, retrieval_point)
        document_group = bool(source_ids) and all(
            evidence_by_id.get(source_id)
            and evidence_by_id[source_id].url.startswith("document://")
            for source_id in source_ids
        )
        instruction = (
            f"压缩以上同一{'文档' if document_group else '检索点'}的材料，不超过 {target_chars} 个字符"
            if target_chars
            else f"合并以上同一{'文档' if document_group else '检索点'}的材料"
        )
        if document_group:
            user = f"""{material}

问题：{requirement}
{instruction}。同一问项只写一次，合并重复说法；保留能回答问题的名称、数字、方法、实验结果、局限性、限定条件和 [S1] 来源编号。某份材料写“无相关信息”但其他材料已给出事实时，删除“无相关信息”。只输出合并后的材料。
{retrieval_point or '文档'}："""
        else:
            user = f"""{material}

当前日期：{_today()}
当前检索点：{retrieval_point or "未指定"}
检索要求：{requirement}
{instruction}。删除重复，保留名称、日期、数字和 [S1] 来源编号。只写当前检索点；当前状态只采用已生效信息，冲突则保留。只输出合并后的材料。
{retrieval_point or "分支"}："""
        output = self._complete(
            user,
            max_tokens=(
                min(
                    self.settings.rwkv_summary_max_tokens,
                    max(128, target_chars // 2),
                )
                if target_chars
                else self.settings.rwkv_summary_max_tokens
            ),
            stage="reduce",
        )
        summary = _clean_final_answer(output)
        if not summary:
            raise SearchReaderError("reduce", "RWKV returned an empty group summary")
        if _contains_prompt_leakage(summary):
            raise SearchReaderError("reduce", "RWKV copied reducer instructions")
        if summary.lstrip().startswith("[[") or summary.count("检索点：") > 1:
            raise SearchReaderError("reduce", "RWKV copied reducer input")
        if retrieval_point:
            foreign_points = {
                item.retrieval_point
                for item in evidence_by_id.values()
                if item.retrieval_point and item.retrieval_point != retrieval_point
            }
            summary = _without_foreign_points(summary, foreign_points)
            if not summary:
                raise SearchReaderError(
                    "reduce", "RWKV returned only foreign retrieval points"
                )
        validation_material = (
            material
            if document_group
            else f"{material}\n当前日期：{_today()}"
        )
        unsupported = _unsupported_summary_bindings(summary, validation_material)
        if unsupported:
            values = ", ".join(sorted(unsupported))
            raise SearchReaderError(
                "reduce", f"RWKV introduced unsupported numbers: {values}"
            )
        allowed = set(source_ids)
        summary = re.sub(
            r"\[(S\d+)\]",
            lambda match: match.group(0) if match.group(1).upper() in allowed else "",
            summary,
            flags=re.IGNORECASE,
        )
        source_evidence = [
            evidence_by_id[source_id]
            for source_id in source_ids
            if source_id in evidence_by_id
        ]
        summary = _attach_missing_citations(summary, source_evidence)
        if document_group and len(group) > 1:
            reversed_material = _render_material_nodes(list(reversed(group)))
            reversed_user = f"""{reversed_material}

问题：{requirement}
{instruction}。同一问项只写一次，合并重复说法；保留能回答问题的名称、数字、方法、实验结果、局限性、限定条件和 [S1] 来源编号。某份材料写“无相关信息”但其他材料已给出事实时，删除“无相关信息”。只输出合并后的材料。
{retrieval_point or '文档'}："""
            try:
                second_output = self._complete(
                    reversed_user,
                    max_tokens=min(
                        512,
                        self.settings.rwkv_summary_max_tokens,
                        max(128, target_chars // 4) if target_chars else 512,
                    ),
                    stage="reduce",
                )
                second_summary = _clean_final_answer(second_output)
                if second_summary and not (
                    _contains_prompt_leakage(second_summary)
                    or
                    second_summary.lstrip().startswith("[[")
                    or second_summary.count("检索点：") > 1
                    or _unsupported_summary_bindings(
                        second_summary, reversed_material
                    )
                ):
                    second_summary = re.sub(
                        r"\[(S\d+)\]",
                        lambda match: (
                            match.group(0)
                            if match.group(1).upper() in allowed
                            else ""
                        ),
                        second_summary,
                        flags=re.IGNORECASE,
                    )
                    second_summary = _attach_missing_citations(
                        second_summary, source_evidence
                    )
                    combined_lines: list[str] = []
                    seen_lines: set[str] = set()
                    for line in f"{summary}\n{second_summary}".splitlines():
                        key = _normalized_text(line)
                        if key and key in seen_lines:
                            continue
                        if key:
                            seen_lines.add(key)
                        combined_lines.append(line)
                    combined_limit = min(
                        target_chars or self.settings.rwkv_reduce_chunk_chars,
                        max(1200, self.settings.rwkv_reduce_chunk_chars // 2 - 500),
                    )
                    summary = "\n".join(combined_lines)[:combined_limit].rstrip()
            except SearchReaderError:
                pass
        return _MaterialNode(
            source_ids=source_ids,
            summary=summary,
            retrieval_point=_combined_retrieval_point(group),
        )

    def _finalize_branch(
        self,
        _question: str,
        node: _MaterialNode,
        evidence_by_id: dict[str, Evidence],
        target_chars: int,
    ) -> _MaterialNode:
        branch_sources = [
            evidence_by_id[source_id]
            for source_id in node.source_ids
            if source_id in evidence_by_id
        ]
        requirement = _branch_requirement(
            node.source_ids, evidence_by_id, node.retrieval_point
        )
        document_branch = bool(branch_sources) and all(
            item.url.startswith("document://") for item in branch_sources
        )
        direct_anchors = sorted(
            branch_sources,
            key=lambda item: (
                _source_relevance(requirement, item),
                item.source_relation == "official",
                item.score,
                _latest_effective_material_timestamp(
                    f"{item.published_date} {item.claim}"
                ),
            ),
        )[-4:]
        if document_branch:
            point_anchors = _document_point_anchors(requirement, branch_sources)
            if point_anchors:
                document_anchors = point_anchors
            else:
                document_anchors = [
                    ("原始段落", item) for item in branch_sources[:8]
                ]
            anchor_nodes = [
                _MaterialNode(
                    source_ids=(item.source_id,),
                    summary=f"问项锚点：{point}\n{item.title}\n{item.claim}"[:1400],
                    retrieval_point=node.retrieval_point,
                )
                for point, item in document_anchors
                if len(node.source_ids) > 1
            ]
        elif (
            len(node.source_ids) == 1
            and branch_sources
            and branch_sources[0].quote
            and branch_sources[0].url == node.retrieval_point
        ):
            anchor_nodes = [
                _MaterialNode(
                    source_ids=(branch_sources[0].source_id,),
                    summary=f"原文摘录：\n{branch_sources[0].quote[:4500]}",
                    retrieval_point=node.retrieval_point,
                )
            ]
        else:
            anchor_nodes = [
                _MaterialNode(
                    source_ids=(item.source_id,),
                    summary=f"{item.title}\n{item.claim}"[:1200],
                    retrieval_point=node.retrieval_point,
                )
                for item in direct_anchors
                if len(node.source_ids) > 1
            ]
        material = _render_material_nodes([node, *anchor_nodes])
        if document_branch:
            user = f"""{material}

问题：{requirement}
把以上材料总结为这份文档的最终摘要，不超过 {target_chars} 个字符。按问题中的问项组织，每个问项只写一次；将多种相近的“研究问题”说法合成一个准确表述。保留具体数据规模、实验设置、指标、主要结果和局限性；只有全部材料都没有该问项时才说材料未提供。合并重复，保留事实后的 [S1] 来源编号。
{node.retrieval_point}："""
        else:
            user = f"""{material}

当前日期：{_today()}
当前检索点：{node.retrieval_point}
检索要求：{requirement}
把以上材料总结为这个检索点的最终分支，不超过 {target_chars} 个字符。只保留直接回答检索要求的最终事实；当前状态选择已经生效且时间最晚的信息，删除旧记录、未来预告和说明。只写当前检索点并保留事实后的 [S1] 来源编号。
{node.retrieval_point}："""
        output = self._complete(
            user,
            max_tokens=min(
                self.settings.rwkv_summary_max_tokens,
                max(256, target_chars // 2),
            ),
            stage="branch_finalize",
        )
        summary = _clean_final_answer(output)
        if not summary:
            retry_branch = (
                f"{user}\n"
                "（注意：工具调用已结束，严禁输出 <tool_call> 标签，请直接用普通文本写出当前检索点的事实摘要并保留 [S#] 编号。）\n"
                f"{node.retrieval_point}："
            )
            output = self._complete(
                retry_branch,
                max_tokens=min(
                    self.settings.rwkv_summary_max_tokens,
                    max(256, target_chars // 2),
                ),
                stage="branch_finalize",
                thinking_override=False,
            )
            summary = _clean_final_answer(output)
        if not summary:
            raise SearchReaderError(
                "branch_finalize", "RWKV returned an empty branch summary"
            )
        if _contains_prompt_leakage(summary):
            raise SearchReaderError(
                "branch_finalize", "RWKV copied branch instructions"
            )
        validation_material = _final_validation_material(
            material if document_branch else f"{material}\n当前日期：{_today()}",
            requirement,
        )
        unsupported = _unsupported_summary_bindings(summary, validation_material)
        if unsupported:
            values = ", ".join(sorted(unsupported))
            raise SearchReaderError(
                "branch_finalize",
                f"RWKV introduced unsupported numbers: {values}",
            )
        foreign_points = {
            item.retrieval_point
            for item in evidence_by_id.values()
            if item.retrieval_point and item.retrieval_point != node.retrieval_point
        }
        summary = _without_foreign_points(summary, foreign_points)
        if not summary:
            raise SearchReaderError(
                "branch_finalize", "RWKV returned only foreign retrieval points"
            )
        allowed = set(node.source_ids)
        summary = re.sub(
            r"\[(S\d+)\]",
            lambda match: match.group(0) if match.group(1).upper() in allowed else "",
            summary,
            flags=re.IGNORECASE,
        )
        summary = _attach_missing_citations(
            summary,
            [
                evidence_by_id[source_id]
                for source_id in node.source_ids
                if source_id in evidence_by_id
            ],
        )
        return _MaterialNode(
            source_ids=node.source_ids,
            summary=summary,
            retrieval_point=node.retrieval_point,
        )

    def _reduce_evidence(
        self,
        question: str,
        evidence: list[Evidence],
        on_progress: Callable[[str, dict[str, object]], None] | None = None,
        max_chars: int | None = None,
    ) -> tuple[str, list[str], int]:
        material_limit = max_chars or self.settings.rwkv_final_material_chars
        evidence_by_id = {item.source_id: item for item in evidence}
        nodes = [
            _MaterialNode(
                source_ids=(item.source_id,),
                summary=(
                    f"{item.title}\n{item.claim}\n发布时间：{item.published_date}"
                    if item.published_date
                    else f"{item.title}\n{item.claim}"
                ),
                retrieval_point=item.retrieval_point,
            )
            for item in evidence
        ]
        warnings: list[str] = []
        level = 0
        final_node_target = self.settings.rwkv_reduce_fan_in + 1
        document_only = bool(evidence) and all(
            item.url.startswith("document://") for item in evidence
        )
        distinct_points = {
            node.retrieval_point for node in nodes if node.retrieval_point
        }
        single_web_branch = not document_only and len(distinct_points) <= 1
        while True:
            rendered_chars = len(_render_material_nodes(nodes))
            if single_web_branch and rendered_chars <= material_limit and len(nodes) <= 10:
                break
            points_collapsed = _retrieval_points_collapsed(nodes)
            point_bound_nodes = bool(nodes) and all(
                node.retrieval_point for node in nodes
            )
            structure_ready = (
                points_collapsed
                if point_bound_nodes
                else len(nodes) <= final_node_target
            )
            if structure_ready and (
                points_collapsed or rendered_chars <= material_limit
            ):
                break
            level += 1
            compression_target: int | None = None
            if points_collapsed:
                label_overhead = sum(
                    len(node.retrieval_point)
                    + sum(len(source_id) for source_id in node.source_ids)
                    + 80
                    for node in nodes
                )
                compression_target = max(
                    160,
                    (material_limit - label_overhead) // max(1, len(nodes)),
                )
                groups = [[node] for node in nodes]
            else:
                groups = _chunk_material_nodes_by_retrieval_point(
                    nodes,
                    max_chars=self.settings.rwkv_reduce_chunk_chars,
                    fan_in=self.settings.rwkv_reduce_fan_in,
                )
            if on_progress:
                on_progress(
                    "reviewing",
                    {
                        "level": level,
                        "source_count": len(evidence),
                        "node_count": len(nodes),
                        "group_count": len(groups),
                    },
                )
            next_nodes: dict[int, _MaterialNode] = {}
            singleton_groups = {
                index: group[0]
                for index, group in enumerate(groups)
                if len(group) == 1
                and len(group[0].summary)
                <= (
                    compression_target
                    if compression_target is not None
                    else self.settings.rwkv_reduce_chunk_chars
                )
            }
            next_nodes.update(singleton_groups)
            completed = 0
            for node in singleton_groups.values():
                completed += 1
                if on_progress:
                    on_progress(
                        "evidence_group_read",
                        {
                            "level": level,
                            "completed": completed,
                            "total": len(groups),
                            "source_ids": list(node.source_ids),
                            "retrieval_point": node.retrieval_point,
                            "status": "retained",
                            "summary_preview": node.summary[:220],
                        },
                    )
            reducible_groups = [
                (index, group)
                for index, group in enumerate(groups)
                if index not in singleton_groups
            ]
            workers = min(
                self.settings.rwkv_summary_workers, max(1, len(reducible_groups))
            )
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        self._summarize_group,
                        question,
                        group,
                        evidence_by_id,
                        compression_target,
                    ): (index, group)
                    for index, group in reducible_groups
                }
                for future in as_completed(futures):
                    index, group = futures[future]
                    source_ids = tuple(
                        dict.fromkeys(
                            source_id for node in group for source_id in node.source_ids
                        )
                    )
                    try:
                        node = future.result()
                        status = "done"
                    except SearchReaderError as exc:
                        per_node = max(
                            240,
                            self.settings.rwkv_reduce_chunk_chars // max(2, len(group))
                            - 80,
                        )
                        node = _MaterialNode(
                            source_ids=source_ids,
                            summary="\n".join(
                                item.summary[:per_node] for item in group
                            ),
                            retrieval_point=_combined_retrieval_point(group),
                        )
                        status = "degraded"
                        warnings.append(
                            f"{'/'.join(source_ids)} funnel reduction degraded: {exc}"[
                                :500
                            ]
                        )
                    next_nodes[index] = node
                    completed += 1
                    if on_progress:
                        on_progress(
                            "evidence_group_read",
                            {
                                "level": level,
                                "completed": completed,
                                "total": len(groups),
                                "source_ids": list(source_ids),
                                "retrieval_point": node.retrieval_point,
                                "status": status,
                                "summary_preview": node.summary[:220],
                            },
                        )
            nodes = [next_nodes[index] for index in range(len(groups))]
            if level >= 6:
                warnings.append("funnel reduction reached the six-level safety limit")
                break
        if _retrieval_points_collapsed(nodes) and not (single_web_branch and level == 0):
            label_overhead = sum(
                len(node.retrieval_point)
                + sum(len(source_id) for source_id in node.source_ids)
                + 80
                for node in nodes
            )
            target_chars = max(
                320,
                (material_limit - label_overhead) // max(1, len(nodes)),
            )
            if on_progress:
                on_progress(
                    "branch_finalizing",
                    {
                        "branch_count": len(nodes),
                        "retrieval_points": [node.retrieval_point for node in nodes],
                    },
                )
            finalized_nodes: dict[int, _MaterialNode] = {}
            workers = min(self.settings.rwkv_summary_workers, len(nodes))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        self._finalize_branch,
                        question,
                        node,
                        evidence_by_id,
                        target_chars,
                    ): (index, node)
                    for index, node in enumerate(nodes)
                }
                for completed, future in enumerate(as_completed(futures), start=1):
                    index, original = futures[future]
                    try:
                        finalized = future.result()
                        status = "done"
                    except SearchReaderError as exc:
                        finalized = original
                        status = "degraded"
                        warnings.append(
                            f"{original.retrieval_point} branch finalization degraded: {exc}"[
                                :500
                            ]
                        )
                    finalized_nodes[index] = finalized
                    if on_progress:
                        on_progress(
                            "branch_finalized",
                            {
                                "completed": completed,
                                "total": len(nodes),
                                "retrieval_point": original.retrieval_point,
                                "status": status,
                                "summary_preview": finalized.summary[:220],
                            },
                        )
            nodes = [finalized_nodes[index] for index in range(len(nodes))]
        return _render_material_nodes(nodes), warnings, len(nodes)

    def _aggregate_retrieval_points(
        self,
        question: str,
        material: str,
        retrieval_points: list[str],
    ) -> tuple[str, list[str]]:
        point_list = "、".join(retrieval_points)
        user = f"""{material}

问题：{question}
将以上分支总结整理成一份汇总材料。只保留这些检索点：{point_list}。每个检索点必须使用“## 原检索点名称”作为标题单独成段，只保留该分支已经给出的最终值和 [S1] 来源编号；不新增对象，不回答问题，不改变事实归属。只输出汇总材料。
汇总材料："""
        warnings: list[str] = []
        requested_tokens = min(self.settings.rwkv_max_tokens, 2048)
        output_tokens = requested_tokens
        for attempt in range(4):
            try:
                output = self._complete(
                    user,
                    max_tokens=output_tokens,
                    stage="aggregate",
                )
                break
            except SearchReaderError as exc:
                retry_tokens = _context_retry_tokens(str(exc), output_tokens)
                if retry_tokens is None or attempt == 3:
                    raise
                output_tokens = retry_tokens
        if output_tokens != requested_tokens:
            warnings.append(
                f"aggregate output budget reduced to {output_tokens} tokens to fit context"
            )
        aggregated = _clean_final_answer(output)
        if not aggregated:
            return material, [
                *warnings,
                "retrieval-point aggregation returned empty material",
            ]
        unsupported = _unsupported_summary_bindings(
            aggregated, f"{material}\n当前日期：{_today()}"
        )
        if unsupported:
            values = ", ".join(sorted(unsupported))
            return material, [
                f"retrieval-point aggregation introduced unsupported numbers: {values}"
            ]
        missing_points = [
            point
            for point in retrieval_points
            if _normalized_text(point) not in _normalized_text(aggregated)
        ]
        if missing_points:
            warnings.append(
                "retrieval-point aggregation omitted branches: "
                + ", ".join(missing_points)
            )
            return material, warnings
        headings = re.findall(r"(?m)^#{1,6}\s+(.+?)\s*$", aggregated)
        unknown_headings = [
            heading
            for heading in headings
            if _normalized_text(heading) not in {"汇总材料", "综合材料", "资料汇总"}
            and not any(
                _normalized_text(point) in _normalized_text(heading)
                for point in retrieval_points
            )
        ]
        if unknown_headings:
            warnings.append(
                "retrieval-point aggregation added branches: "
                + ", ".join(unknown_headings)
            )
            return material, warnings
        source_points: dict[str, str] = {}
        for line in material.splitlines():
            try:
                source_ids, summary = json.loads(line)
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            point_match = re.search(r"检索点：([^\n]+)", str(summary))
            if point_match:
                for source_id in source_ids:
                    source_points[str(source_id).upper()] = point_match.group(1)
        heading_matches = list(re.finditer(r"(?m)^#{1,6}\s+(.+?)\s*$", aggregated))
        for index, heading_match in enumerate(heading_matches):
            heading = heading_match.group(1)
            point = next(
                (
                    item
                    for item in retrieval_points
                    if _normalized_text(item) in _normalized_text(heading)
                ),
                "",
            )
            if not point:
                continue
            end = (
                heading_matches[index + 1].start()
                if index + 1 < len(heading_matches)
                else len(aggregated)
            )
            section = aggregated[heading_match.end() : end]
            crossed = [
                source_id
                for source_id in re.findall(r"\[(S\d+)\]", section, flags=re.IGNORECASE)
                if source_points.get(source_id.upper(), point) != point
            ]
            if crossed:
                warnings.append(
                    f"retrieval-point aggregation crossed {point} citations: "
                    + ", ".join(dict.fromkeys(crossed))
                )
                return material, warnings
        allowed_ids = set(re.findall(r"S\d+", material, flags=re.IGNORECASE))
        aggregated = re.sub(
            r"\[(S\d+)\]",
            lambda match: (
                match.group(0) if match.group(1).upper() in allowed_ids else ""
            ),
            aggregated,
            flags=re.IGNORECASE,
        )
        return aggregated, warnings

    def _aggregate_document_branches(
        self,
        question: str,
        material: str,
        document_names: list[str],
    ) -> tuple[str, list[str]]:
        """Join completed document branches losslessly before the final reader."""

        del question
        sections: list[str] = []
        seen_names: set[str] = set()
        for line in material.splitlines():
            try:
                _source_ids, summary = json.loads(line)
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            summary = str(summary or "").strip()
            point_match = re.search(r"^检索点：([^\n]+)\n?", summary)
            name = point_match.group(1).strip() if point_match else ""
            if name:
                summary = summary[point_match.end() :].strip()
                seen_names.add(name)
            sections.append(f"## {name}\n{summary}" if name else summary)
        missing = [name for name in document_names if name not in seen_names]
        if not sections or missing:
            return material, [
                "document branch join omitted documents: " + ", ".join(missing)
                if missing
                else "document branch join returned empty material"
            ]
        return "\n\n".join(sections), []

    def finalize(
        self,
        question: str,
        evidence: list[Evidence],
        on_progress: Callable[[str, dict[str, object]], None] | None = None,
        conversation_history: list[dict[str, object]] | None = None,
        current_message: str = "",
        research_records: list[ResearchRecord] | None = None,
        evidence_sufficient: bool | None = None,
        evidence_selections: list[FieldEvidenceSelection] | None = None,
        representative_scope: bool = False,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> tuple[str, list[str]]:
        if not evidence:
            raise SearchReaderError("read", "there are no source summaries to combine")
        station_answer = _deterministic_station_answer(
            question, research_records, evidence_selections, evidence
        )
        if station_answer is not None:
            if on_progress:
                on_progress(
                    "finalizing",
                    {
                        "source_count": len(evidence),
                        "group_count": 0,
                        "message": "正在按一致的官方原始站点表生成答案",
                    },
                )
            return station_answer
        next_release_answer = _deterministic_next_release_answer(
            question, evidence_selections
        )
        if next_release_answer is not None:
            if on_progress:
                on_progress(
                    "finalizing",
                    {
                        "source_count": len(evidence),
                        "group_count": 0,
                        "message": "检索材料未确认未来版本日期，停止使用旧版本信息作答",
                    },
                )
            return next_release_answer, [
                "next-release details withheld because no future update date was verified"
            ]
        only_unextracted_links = bool(evidence_selections) and all(
            item.status != "supported"
            and re.search(r"链接|网址|入口|地址|\burl\b|\blink\b", item.field, re.IGNORECASE)
            for item in evidence_selections
        )
        # Allow full LLM synthesis when research_records are present and we have
        # non-trivial source summaries (except strict representative_scope guards),
        # while keeping deterministic atomic fallback for bare missing-field checks.
        can_synthesize_with_context = (
            research_records is not None
            and not representative_scope
            and any(not _is_irrelevant_summary(item.claim) for item in evidence)
        )
        if (
            evidence_sufficient is not None
            and evidence_selections
            and not only_unextracted_links
            and not can_synthesize_with_context
            and any(item.status != "supported" for item in evidence_selections)
        ):
            if on_progress:
                on_progress(
                    "finalizing",
                    {
                        "source_count": len(evidence),
                        "group_count": 0,
                        "message": "部分字段未核实，按已绑定来源列出事实与缺口",
                    },
                )
            return _atomic_fallback_answer(evidence_selections), [
                "answer limited to verified atomic fields because field evidence is incomplete"
            ]
        if (
            evidence_sufficient is not None
            and evidence_selections
            and _field_binding_applicable(question, research_records)
            and all(
                re.search(
                    r"日期|时间|发行价|开盘价|收盘价|\bdate\b|\btime\b|\bprice\b",
                    item.field,
                    re.IGNORECASE,
                )
                for item in evidence_selections
            )
        ):
            if on_progress:
                on_progress(
                    "finalizing",
                    {
                        "source_count": len(evidence),
                        "group_count": 0,
                        "message": "按逐字段来源生成答案",
                    },
                )
            return _atomic_fallback_answer(evidence_selections), [
                "answer rendered from verified atomic fields"
            ]
        eligible = _eligible_evidence(question, evidence)
        document_only = all(item.url.startswith("document://") for item in eligible)
        ordered = (
            sorted(
                eligible,
                key=lambda item: (
                    int(item.source_id[1:])
                    if item.source_id.startswith("S")
                    and item.source_id[1:].isdigit()
                    else 0
                ),
            )
            if document_only
            else _final_evidence_order(question, eligible)
        )
        reduced_material, reduction_warnings, group_count = self._reduce_evidence(
            question,
            ordered,
            on_progress=on_progress,
        )
        retrieval_points = list(
            dict.fromkeys(
                item.retrieval_point for item in ordered if item.retrieval_point
            )
        )
        if len(retrieval_points) > 1:
            if on_progress:
                on_progress(
                    "aggregating",
                    {
                        "retrieval_points": retrieval_points,
                        "branch_count": len(retrieval_points),
                    },
                )
            if document_only:
                reduced_material, aggregate_warnings = (
                    self._aggregate_document_branches(
                        question,
                        reduced_material,
                        retrieval_points,
                    )
                )
            else:
                reduced_material, aggregate_warnings = self._aggregate_retrieval_points(
                    question,
                    reduced_material,
                    retrieval_points,
                )
            reduction_warnings.extend(aggregate_warnings)
            if on_progress:
                on_progress(
                    "aggregate_completed",
                    {
                        "retrieval_points": retrieval_points,
                        "branch_count": len(retrieval_points),
                        "status": "degraded" if aggregate_warnings else "done",
                    },
                )
        del conversation_history
        # The resolved question is for retrieval and evidence reduction.  It may
        # deliberately contain an earlier turn to disambiguate a pronoun, but
        # that earlier turn is not a second question the final reader should
        # answer again.  Keep the user's current message as the final answer
        # contract so follow-ups do not grow into cumulative checklists.
        answer_question = str(current_message or question).strip()
        scope_note = (
            "回答当轮材料能够确认的代表对象，不要声称已经穷举全部。"
            if representative_scope
            else ""
        )
        final_point_scope = (
            "检索点只是内部资料标签，不是用户要求逐项回答的问题。"
            "只保留直接回答本轮用户问题的事实；舍弃关键词相似但主题无关的分支，"
            "不要复述检索点标题或重复同一事实。"
            if not document_only and any(item.retrieval_point for item in ordered)
            else ""
        )
        derived_material = _requested_date_difference_material(
            reduced_material, question
        )
        answer_material = (
            f"{reduced_material}\n{derived_material}"
            if derived_material
            else reduced_material
        )
        verified_rows = (
            [
                json.dumps(
                    [
                        list(
                            item.source_ids
                            or ([item.source_id] if item.source_id else [])
                        ),
                        {
                            "subject": item.subject,
                            "field": item.field,
                            "fact": item.fact,
                        },
                    ],
                    ensure_ascii=False,
                )
                for item in (evidence_selections or [])
                if item.status == "supported" and item.fact
            ]
            if _field_binding_applicable(question, research_records or [])
            else []
        )
        verified_material = ""
        if verified_rows:
            verified_budget = max(1000, self.settings.rwkv_final_material_chars // 2)
            bounded_verified: list[str] = []
            verified_chars = 0
            for row in verified_rows:
                if bounded_verified and verified_chars + len(row) + 1 > verified_budget:
                    break
                if len(row) > verified_budget:
                    continue
                bounded_verified.append(row)
                verified_chars += len(row) + 1
            verified_material = "\n".join(bounded_verified)
            base_budget = max(
                0,
                self.settings.rwkv_final_material_chars - len(verified_material) - 1,
            )
            answer_material = answer_material[:base_budget].rstrip()
            if verified_material:
                answer_material += "\n" + verified_material
        all_fields_verified = bool(evidence_selections) and all(
            item.status == "supported" for item in evidence_selections
        )
        # “supported” means a candidate value has textual support; it does not
        # certify publisher identity, version attribution, or resolve conflicts.
        # Never discard the independently reduced material in its favour.
        verified_instruction = (
            "末尾对象字段记录是候选提取，不代表官方身份或版本归属已核实。"
            "与原文或其他来源冲突时重新核对；不能确认就说明不足，不强行采用候选。"
            if verified_rows else ""
        )
        example_instruction = (
            "代码或配置示例必须保持来源中的语法和层级缩进；"
            "示例使用的命令须能在所选镜像或环境中执行。"
            "解释时使用示例中的实际字段名，按单位准确换算时长。"
            "不能从材料确认的默认值不要写成确定事实。"
            if re.search(r"示例|例子|代码|配置|example|sample|code|config", question, re.IGNORECASE)
            else ""
        )
        identity_header = "来源身份索引（unclear 表示未核实，网页自称官方不算核实）：\n"
        identity_budget = max(0, self.settings.rwkv_final_material_chars // 2 - len(identity_header))
        identity_rows = []
        identity_chars = 0
        for item in ordered:
            row = json.dumps({"id": item.source_id, "url": item.url,
                              "title": item.title[:160],
                              "source_relation": item.source_relation}, ensure_ascii=False)
            if identity_chars + len(row) + 1 > identity_budget:
                reduction_warnings.append("source identity index limited by final material budget")
                continue
            identity_rows.append(row)
            identity_chars += len(row) + 1
        user_source_index = identity_header + "\n".join(identity_rows)
        base_budget = max(0, self.settings.rwkv_final_material_chars - len(user_source_index) - 2)
        if len(answer_material) > base_budget and base_budget >= 800:
            head_len = int(base_budget * 0.75)
            tail_len = max(0, base_budget - head_len - 72)
            answer_material = (
                f"{answer_material[:head_len]}\n"
                "[... middle content omitted to preserve context sweet spot ...]\n"
                f"{answer_material[-tail_len:] if tail_len else ''}"
            ).rstrip()
        else:
            answer_material = answer_material[:base_budget].rstrip()
        sweet_spot = getattr(self.settings, "rwkv_sweet_spot_tokens", 9600)
        overhead_tokens = estimate_rwkv_tokens(user_source_index) + estimate_rwkv_tokens(answer_question) + 280
        material_token_budget = max(1200, sweet_spot - overhead_tokens)
        if estimate_rwkv_tokens(answer_material) > material_token_budget:
            answer_material = slim_sweet_spot_text(
                answer_material, material_token_budget, estimate_rwkv_tokens
            ).rstrip()
        if document_only:
            user = f"""{answer_material}

{user_source_index}

问题：{answer_question}
根据以上文档材料直接回答。覆盖问题的每个问项，合并重复内容，不混用不同文档的事实；不补充材料没有的信息。{example_instruction}每个独立事实保留一个最直接的 [S1] 来源编号。
最终回答："""
        else:
            user = f"""{answer_material}

{user_source_index}

问题：{answer_question}
根据以上材料直接回答。{verified_instruction}{example_instruction}覆盖每个问项，合并重复，只使用材料已有事实；核对来源实际地址、对象及版本，第三方页面不能称为该项目官方原文，无法确认则说明。除非问题询问时间，不要单独附带网页抓取或发布时间戳。每个事实保留一个最直接的 [S1] 来源编号。材料没有的信息就说明。{final_point_scope}{scope_note}
最终回答："""
        if on_progress:
            on_progress(
                "finalizing",
                {"source_count": len(ordered), "group_count": group_count},
            )
        requested_tokens = (
            min(self.settings.rwkv_max_tokens, 2048)
            if document_only and len(ordered) <= 30
            else self.settings.rwkv_max_tokens
        )
        if on_delta is not None:
            # Evidence reduction/auditing happens before any public text. Streaming
            # output is append-only; failed validation fails the job, never rewrites it.
            use_thinking = self._thinking_for_stage("finalize")
            if self.output_locale:
                user += f"\n\n回答语言要求：使用 {self.output_locale} 回答正文。"
            if use_thinking:
                user += "\n先核对各对象支持与明确不支持的能力、计划日期与实际发生日期；在思考结束后的正文中只输出答案正文，来源冲突时优先采用直接官方记录，不能确认时说明不确定。"
            else:
                user += "\n只输出答案正文，不输出思考过程、材料或提示词。区分计划日期和实际发生日期，来源冲突时优先采用直接官方记录，不能确认时说明不确定。"
            answer, used_tokens = self._stream_complete(
                user,
                max_tokens=requested_tokens,
                stage="finalize",
                on_delta=on_delta,
                on_reasoning_delta=on_reasoning_delta,
            )
            if used_tokens != requested_tokens:
                reduction_warnings.append(
                    f"final output budget reduced to {used_tokens} tokens to fit context"
                )
            if not answer.strip() or _contains_prompt_leakage(answer):
                raise SearchReaderError("finalize", "streamed answer failed content validation")
            validation_material = _final_validation_material(
                f"{answer_material}\n{user_source_index}\n当前日期：{_today()}", answer_question)
            if _unsupported_summary_bindings(answer, validation_material):
                raise SearchReaderError("finalize", "streamed answer introduced unsupported facts")
            if any("unknown source" in warning for warning in citation_warnings(answer, ordered)):
                raise SearchReaderError("finalize", "streamed answer referenced an unknown source")
            return answer, reduction_warnings

        output_tokens = requested_tokens
        for attempt in range(4):
            try:
                output = self._complete(
                    user,
                    max_tokens=output_tokens,
                    stage="finalize",
                )
                break
            except SearchReaderError as exc:
                retry_tokens = _context_retry_tokens(str(exc), output_tokens)
                if retry_tokens is None or attempt == 3:
                    raise
                output_tokens = retry_tokens
        if output_tokens != requested_tokens:
            reduction_warnings.append(
                f"final output budget reduced to {output_tokens} tokens to fit context"
            )
        answer = _clean_final_answer(output)
        if not answer:
            closeout_user = (
                f"{answer_material}\n\n{user_source_index}\n\n问题：{answer_question}\n"
                "注意：所有检索与工具调用均已结束，严禁输出 <tool_call> 标签。"
                "请严格依据上方材料直接用 Markdown 正文作答，保留每条事实后的 [S#] 编号；"
                "若材料与问题前提冲突，请直接引用 [S#] 指出错误前提；若某字段未提及，请如实说明材料未提及。\n回答："
            )
            output = self._complete(
                closeout_user,
                max_tokens=min(output_tokens, 2048),
                stage="finalize",
                thinking_override=False,
            )
            answer = _clean_final_answer(output)
        if not answer:
            raise SearchReaderError("read", "RWKV returned an empty final answer")
        if _contains_prompt_leakage(answer):
            retry_user = f"""{answer_material}

{user_source_index}

问题：{answer_question}
只给出答案，不复述材料和要求。合并重复，保留事实后的 [S1]。
回答："""
            retried = _clean_final_answer(
                self._complete(
                    retry_user,
                    max_tokens=min(output_tokens, 2048),
                    stage="finalize",
                )
            )
            if not retried or _contains_prompt_leakage(retried):
                raise SearchReaderError("read", "RWKV copied the final prompt")
            answer = retried
            reduction_warnings.append(
                "final answer was regenerated after copying prompt instructions"
            )
        for _attempt in range(2):
            yaml_errors = _yaml_example_errors(answer, question)
            if not yaml_errors:
                break
            repair_user = f"""{answer_material}

{user_source_index}

问题：{answer_question}
待修正回答：{answer}
格式问题：{'；'.join(yaml_errors)}
只修正示例的 YAML 语法及层级结构，保留已有证据支持的事实与引用；不要补充材料没有的默认值或命令。输出完整回答。
最终回答："""
            answer = _clean_final_answer(
                self._complete(
                    repair_user,
                    max_tokens=output_tokens,
                    stage="finalize",
                )
            )
            reduction_warnings.append("invalid YAML example was regenerated")
        if (yaml_errors := _yaml_example_errors(answer, question)):
            raise SearchReaderError(
                "read", "RWKV returned invalid YAML example: " + "; ".join(yaml_errors)
            )
        validation_material = _final_validation_material(
            f"{answer_material}\n{user_source_index}\n当前日期：{_today()}", answer_question
        )
        document_coverage_names = (
            retrieval_points
            if document_only
            and len(retrieval_points) > 1
            and full_document_read_requested(answer_question)
            and bool(re.search(r"分别|每份|各份|不要混", answer_question))
            else []
        )
        missing_document_names = [
            name
            for name in document_coverage_names
            if _normalized_text(name) not in _normalized_text(answer)
        ]
        if document_only and not all_fields_verified and missing_document_names:
            review_user = f"""{answer_material}

初稿：{answer}

问题：{answer_question}
核对初稿是否完整回答了问题中的每个对象、字段和值。表格条件查询先筛选符合条件的行，再只在这些行中比较目标列，并从同一行复制对象名和全部所问数值。材料标题和表格单元格也是事实；如果缺少问项，只补齐缺少项，不得删除初稿已有事实。不要增加未问内容，不要解释核对过程，不要使用表格，保留事实后的 [S1] 来源编号。
最终回答："""
            try:
                reviewed = _clean_final_answer(
                    self._complete(
                        review_user,
                        max_tokens=output_tokens,
                        stage="finalize",
                    )
                )
            except SearchReaderError as exc:
                reduction_warnings.append(
                    f"final completeness review degraded: {exc}"[:500]
                )
            else:
                keeps_terms = _claim_terms(answer) <= _claim_terms(reviewed)
                keeps_numbers = _normalized_numbers(answer) <= _normalized_numbers(
                    reviewed
                )
                introduces_numbers = bool(
                    _unsupported_summary_bindings(reviewed, validation_material)
                )
                if (
                    reviewed
                    and keeps_terms
                    and keeps_numbers
                    and not introduces_numbers
                ):
                    answer = reviewed
                elif reviewed:
                    reduction_warnings.append(
                        "final completeness review was discarded because it removed or introduced facts"
                    )
        missing_document_names = [
            name
            for name in document_coverage_names
            if _normalized_text(name) not in _normalized_text(answer)
        ]
        if missing_document_names:
            answer = _clean_final_answer(answer_material)
            reduction_warnings.append(
                "final answer fell back to completed document branches after omitting: "
                + ", ".join(missing_document_names)
            )
        for correction_attempt in range(2):
            unsupported = _unsupported_summary_bindings(answer, validation_material)
            if not unsupported:
                break
            correction_user = f"""{answer_material}

待修正回答：{answer}

问题：{answer_question}
重新回答问题。完整覆盖每个问项；表格查询同时写对象名和数值，比较变化同时写变化前和变化后。[S1] 只是来源编号，不是事实值。只使用以上材料中的事实与数字，合并重复内容，并保留对应的 [S1] 来源；不要解释修改过程。
最终回答："""
            corrected = self._complete(
                correction_user,
                max_tokens=output_tokens,
                stage="finalize",
            )
            answer = _clean_final_answer(corrected)
            if not answer:
                raise SearchReaderError(
                    "read", "RWKV returned an empty corrected final answer"
                )
            if correction_attempt == 0:
                reduction_warnings.append(
                    "final answer was regenerated after introducing unsupported numbers"
                )
        remaining_unsupported = _unsupported_summary_bindings(
            answer, validation_material
        )
        if remaining_unsupported:
            recovery_user = f"""{answer_material}

{user_source_index}

问题：{answer_question}
独立重新回答问题，不参考此前生成内容。完整覆盖每个问项，只使用以上材料中的事实与数字，合并重复内容，并保留事实后的 [S1] 来源编号；不要解释修改过程。
最终回答："""
            for _attempt in range(2):
                recovered = _clean_final_answer(
                    self._complete(
                        recovery_user,
                        max_tokens=output_tokens,
                        stage="finalize",
                    )
                )
                if recovered and not _unsupported_summary_bindings(
                    recovered, validation_material
                ):
                    answer = recovered
                    remaining_unsupported = set()
                    reduction_warnings.append(
                        "final answer was independently regenerated after repeated numeric mismatch"
                    )
                    break
        if remaining_unsupported:
            cleaned = _remove_unsupported_number_sentences(answer, validation_material)
            if cleaned and not _unsupported_summary_bindings(
                cleaned, validation_material
            ):
                answer = cleaned
                remaining_unsupported = set()
                reduction_warnings.append(
                    "unsupported numeric clauses were removed from the final answer"
                )
        if remaining_unsupported and evidence_selections:
            fallback = _atomic_fallback_answer(evidence_selections)
            if fallback and not _unsupported_summary_bindings(
                fallback, validation_material
            ):
                answer = fallback
                remaining_unsupported = set()
                reduction_warnings.append(
                    "final answer fell back to verified atomic fields after repeated numeric mismatch"
                )
        if remaining_unsupported:
            values = ", ".join(sorted(remaining_unsupported))
            raise SearchReaderError(
                "read", f"RWKV final answer introduced unsupported numbers: {values}"
            )
        answer, citations_rebound = _bind_retrieval_point_citations(answer, ordered)
        if citations_rebound:
            reduction_warnings.append("final answer cross-point citations were rebound")
        if evidence_selections:
            answer = _bind_atomic_citations(answer, evidence_selections)
            answer = _coalesce_adjacent_identical_citations(answer)
        if (yaml_errors := _yaml_example_errors(answer, question)):
            raise SearchReaderError(
                "read", "RWKV final corrections broke YAML example: " + "; ".join(yaml_errors)
            )
        return answer, reduction_warnings


def citation_warnings(answer: str, evidence: list[Evidence]) -> list[str]:
    allowed = {item.source_id for item in evidence}
    referenced: set[str] = set()
    for group in re.findall(
        r"[\[\【]\s*(S\d+(?:\s*[,，、;；/\-–—~]\s*S?\d+)*)\s*[\]\】]",
        str(answer or ""),
        flags=re.IGNORECASE,
    ):
        for num in re.findall(r"\d+", group):
            referenced.add(f"S{num}")
    invalid = sorted(referenced - allowed)
    warnings: list[str] = []
    if invalid:
        warnings.append(f"RWKV referenced unknown source ids: {', '.join(invalid)}")
    if allowed and not referenced:
        warnings.append("RWKV answer contains no [S1]-style source citations")
    return warnings

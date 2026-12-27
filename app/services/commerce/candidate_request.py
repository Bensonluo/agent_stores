"""A display request applies to this search turn only, never to cart quantities."""

import re
from dataclasses import dataclass
from unicodedata import normalize

from app.services.intent.multi_intent import visible_text


@dataclass(frozen=True)
class CandidateRequest:
    count: int
    distinct_models: bool


_COUNTS = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}
_COMMAND = re.compile(
    r"(?:推荐|挑选?|选择?|找|列出?|展示|给我|看看?|来|改成|改为|只要|想要|对比|比较)\s*(?:给我|一下|前|最多|只要)?\s*$"
    r"|\b(?:show|give|suggest|recommend|find|list|pick|choose|compare|shortlist|want|need|display|see|like)"
    r"(?:\s+me)?(?:\s+(?:only|just|exactly|up to|the best))?\s+$",
    re.I,
)
_OPTIONS = re.compile(
    r"(?<![第这那同每各上后\d.一二两三四五六七八九十百])"
    r"(?P<zh>[1-5一二两三四五])\s*"
    r"(?P<kind>款|(?:个|种)?\s*(?:不同的?)?(?:候选|备选|选项|选择|型号|推荐)|种(?=[，。！？,;、\s]|$))"
    r"|(?<![\d.])\b(?P<en>one|two|three|four|five|[1-5])\s+"
    r"(?P<noun>(?:(?:more|other|different|distinct|best|alternative)\s+){0,2}"
    r"(?:options?|choices?|candidates?|recommendations?|alternatives?|models?|suggestions?|picks?|results?))\b"
    r"|\btop\s*(?P<top>[1-5]|one|two|three|four|five)\b(?![.-]\d)",
    re.I,
)
_DECLINED = re.compile(
    r"(?:不要|不想|不用|不需要|别|不必|不再|不是|至少|不)(?:再|给我|帮我)?\s*$"
    r"|\b(?:not|don't|never|at least|buy|order|pay|return|refund|add to cart)(?: the)?\s*$",
    re.I,
)


def requested_candidates(message: str | None) -> CandidateRequest | None:
    """Abstain on ambiguous counts, references, purchases, ranges and quoted examples."""
    if not message:
        return None
    text = normalize("NFKC", visible_text(message)).casefold()
    requests: set[CandidateRequest] = set()
    for clause in re.split(r"[,;。!?！？\n]|(?<!\d)\.|\.(?!\d)", text, maxsplit=24):
        for match in _OPTIONS.finditer(clause):
            prefix = clause[max(0, match.start() - 64) : match.start()]
            command = _COMMAND.search(prefix)
            if not command and not match["top"] and prefix.strip() not in {"", "给", "最多", "请"}:
                continue
            if _DECLINED.search(prefix[: command.start()] if command else prefix):
                continue
            token = match["zh"] or match["en"] or match["top"]
            count = int(token) if token.isdecimal() else _COUNTS[token]
            kind = match["kind"] or match["noun"] or ""
            requests.add(CandidateRequest(count, kind == "款" or "型号" in kind or "model" in kind))
    counts = {request.count for request in requests}
    if len(counts) != 1:
        return None
    return CandidateRequest(counts.pop(), any(r.distinct_models for r in requests))

"""Conservative request boundaries and safety guards for opt-in multi detection.

These heuristics deliberately abstain on ambiguous syntax. They are not a
semantic parser and do not authorize commerce operations.
"""

import re
from collections.abc import Iterator

from app.models.enums.intent import Intent

# Mask quotes without changing offsets. Apostrophes in contractions are not quotes.
_QUOTES = re.compile(r'"[^"\n]*"|“[^”\n]*”|「[^」\n]*」|(?<!\w)\'[^\'\n]*\'')
_CORRECTION = re.compile(
    r"\b(?:actually|instead|i mean|rather than|no[, ]+i mean)\b|"
    r"[,，]\s*no\s*[,，]|不对[，,\s]*|改为|改成|不是.{0,20}而是",
    re.IGNORECASE,
)
_REQUEST_START = (
    r"(?:(?:please\s+)?(?:i\s+(?:want|would|need)|refund\b|return\b|cancel\b|"
    r"track\b|check\b|query\b|tell\b|what\b|how\b|where\b|can\s+you\b|connect\b)|"
    r"(?:我要|我想|帮我|请|退货|退款|查订单|查物流|转人工|运费|怎么|如何|什么))"
)
# A lookup opens with its verb right before the order ("查一下 ORD1001",
# "看一下 ORD1002", "check ORD1004", "look up ORD1005", "where is
# ORD1006"), or names the order and asks where it is ("ORD1003 在哪").
# Politeness before the verb does not change it; "查到的订单号是 ORD1002"
# reports an answer and opens nothing. The three are clause starts: they
# open a request after a comma, and _LOOKUP_OPENER anchors them.
_ZH_LOOKUP_START = r"(?:请问|请|麻烦|帮我|帮忙|劳驾)?(?:查(?:一下|一查|查|询|看)?|看(?:一下|下|看)?)\s*(?=[A-Za-z]*\d)"
_EN_LOOKUP_START = (
    r"(?:(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:check|query|look\s+up|track)\s+"
    r"|where\s+(?:is\s+)?)(?=[A-Za-z]*\d)"
)
_ORDER_LOOKUP_START = r"(?:请问\s+)?(?=[A-Za-z]*\d)\S+\s*(?:在哪|到哪了?|哪里)"
# A write the customer disavows in favour of another one ("不是退款，是退货
# ORD1001"). The alternatives are of equal length, which keeps the look-behind
# of _BOUNDARY fixed in width.
_ZH_DISAVOWED = r"(?:退货|退款|退钱|换货)"
# After a comma a sequencing conjunction or a contrastive "just" may precede
# the request cue ("无需退款，只查物流", "No refund, just track it"). The
# conjunction belongs to the boundary, not to either request.
_COMMA_JOINER = r"(?:and\s+then|and\s+also|and|also|plus|but|then|just)\s+"
# The same in Chinese, from a closed list: a restrictive "只" and the
# sequencing words that introduce the next request ("退货 ORD1001，再退款
# ORD1002", "，接着退款", "，还要退款"). One frame over both took the first
# order for every write: the return was lost behind a refund for ORD1001. A
# request cue must still open what follows, so "，再说" is no boundary.
_ZH_COMMA_JOINER = r"(?:只(?:是)?|再|接着|还要|也要|也想|还得|而且(?:要|想)?)"
# The replacement of a disavowed write reads as a request: a request cue after
# 是, or the write followed by an order reference that is no description
# ("是退货 ORD1001 的问题" stays with the disavowal).
_ZH_REPLACEMENT = (
    r"是(?:我要|帮我|请|" + _ZH_DISAVOWED + r"(?=\s*(?:订单|[a-z#]*\d)(?![^，,。；;]*的)))"
)
_TERMINATOR = r"[;；。\n!?！？]"
_STANDALONE_JOINER = r"另外|顺便|同时|还有|以及|然后|并且"
# A write the customer refuses: a negator, a closed list of words that may
# stand between it and the write, and the write itself. The write needs its
# object ("不退款", "不换货"), so 不能退款怎么办 keeps its meaning.
_ZH_WRITE = r"(?:退货|退款|退钱|退费|退换|换货|换(?:货)?了|取消)"
# 别 only as a prohibitive imperative ("别退款/别再退/别帮我退");
# 特别/级别/区别/别人 embed the character without negating anything.
_ZH_NEGATOR = r"不要|不想|不需要|无需|不用|不必|甭|别(?=[再要退换取消办做投申给帮跟])"
_ZH_REFUSAL_PREFIX = (
    r"(?<!再)不(?:(?:打算|准备|计划|愿意?|会|希望|考虑))?再?(?:申请|办理)?"
    r"|没(?:有)?(?:打算|准备|计划)(?:再)?(?:申请|办理)?"
)
# Two forms state a demand rather than a refusal: "再不退款我就投诉",
# "不退款就投诉".
_ZH_WRITE_REFUSED = r"(?:" + _ZH_REFUSAL_PREFIX + r")" + _ZH_WRITE + r"(?!我?就|的话)"
# The same write behind any negator ("不要换货").
_ZH_ANY_WRITE_REFUSED = (
    r"(?:" + _ZH_NEGATOR + r"|" + _ZH_REFUSAL_PREFIX + r")" + _ZH_WRITE + r"(?!我?就|的话)"
)
# What may follow 不是 when the negation comes after the write ("退款不是我要的").
_ZH_NOT_WANTED = r"(?:想要?的?|要的|的意思|需要(?:的)?|打算(?:的)?)"
_ZH_REFUSED_WRITE = (
    _ZH_WRITE_REFUSED
    + r"|"
    + _ZH_WRITE
    + r"不是我?"
    + _ZH_NOT_WANTED
    # A disavowed write ("不是退款"). A question or a description keeps it
    # unblocked: "不是退款了吗", "不是退款的".
    # "是不是退货" asks; the disavowal needs a plain 不是.
    + r"|(?<!是)不是"
    + _ZH_DISAVOWED
    + r"(?![了吗呢吧啊的])"
)
# A refused write is a clause of its own whatever separates it from the
# request after it: a comma, a space or nothing at all ("不换货退款 ORD1001",
# "不退货，可以退款吗"). In one span the refusal blocked that request as
# well. The boundary consumes the refusal alone and leaves the request its
# opening word, out of a closed list. A bare modal closed by a question
# particle ("不换货可以吗") asks for an answer, not for a write, so it does
# not open a request.
_ZH_REQUEST_OPENERS = (
    r"(?:(?:那(?:么)?)?(?:"
    r"(?:可以|能|可不可以|能不能|能否|可否|行不行)(?![吗呢吧啊嘛么])"
    r"|只是?|想要?|麻烦|请|帮我|申请|办理|给|直接"
    r"|我(?:只要?|想|要|能|可以|会|需要|希望|打算)"
    r"|" + _ZH_WRITE + r"))"
)
_ZH_REFUSAL_THEN_REQUEST = re.compile(
    _ZH_ANY_WRITE_REFUSED + r"(?=\s*[,，]?\s*" + _ZH_REQUEST_OPENERS + r")"
)
# A bare 查 opens a request only right after a comma. Elsewhere it stays out
# of _REQUEST_START, so a descriptive clause that merely contains the
# character is still a lead-in and not a request of its own. A lookup clause
# and a request cue open a request after a comma in the same way.
_BOUNDARY = re.compile(
    _TERMINATOR + r"+|\.(?=\s+[A-Z])|"
    r"\b(?:and\s+then|and\s+also|and\s+just|and|also|plus|but)\s+(?=" + _REQUEST_START + r")|"
    r"(?:" + _STANDALONE_JOINER + r")|"
    r"[,，]\s*(?:"
    + _COMMA_JOINER
    + r"|"
    + _ZH_COMMA_JOINER
    + r")?(?=(?:"
    + _ZH_LOOKUP_START
    + r"|"
    + _EN_LOOKUP_START
    + r"|"
    + _ORDER_LOOKUP_START
    + r")|查|"
    + _REQUEST_START
    + r")|"
    # "不是退款，是退货 ORD1001": the disavowed write is a span of its own, and
    # so is the request before it. A correction marker would drop that text,
    # a condition included.
    r"(?<=不是" + _ZH_DISAVOWED + r")[,，]\s*(?=" + _ZH_REPLACEMENT + r")|"
    r"[,，]\s*(?=不是" + _ZH_DISAVOWED + r"[,，]\s*" + _ZH_REPLACEMENT + r")|"
    # A refused write, when a request opens right after it. It is consumed:
    # the text before it is a span of its own, and so is the request.
    r"(?:" + _ZH_REFUSAL_THEN_REQUEST.pattern + r")",
    re.IGNORECASE,
)
# The refusal alone, to tell its boundary apart in request_ranges.
_ZH_REFUSAL_ALONE = re.compile(_ZH_ANY_WRITE_REFUSED)
# Sentence ends that leave a condition waiting for its consequent. An
# exclamation mark ends no more than a full stop does ("万一 ORD1001 坏了！
# 退款 ORD1001"). A question mark closes its clause instead: what follows is
# then a request of its own, such as a refund after the question 还能退吗.
_NEUTRAL_END = frozenset(";；。\n.!！")
_STANDALONE_JOINERS = frozenset(_STANDALONE_JOINER.split("|"))
_CLAUSE_END = re.compile(_TERMINATOR + r"|\.(?=\s+[A-Z])")
# A request cue, a question marker or an order-tracking phrase makes a
# clause a request of its own rather than a bare condition.
_REQUEST_CUE = re.compile(_REQUEST_START + r"|[?？]|到哪|多久|几天|什么时候|何时", re.IGNORECASE)
# A clause boundary inside one request span. The full stop serves English;
# "no." and the like leave one half without an order, so the span then stays
# whole.
_CLAUSE_SPLIT = re.compile(r"[，,。；;.]")
# The ways of asking in Chinese, a longer word before the word it begins with
# ("请问一下" before "请问"). A clause that is only one of them states nothing of
# its own: it opens the question, the request or the answer after it. The
# dialogue layer takes its lead words from this list too.
WAYS_OF_ASKING: tuple[str, ...] = (
    "麻烦请问一下",
    "麻烦你问一下",
    "麻烦问一下",
    "麻烦问下",
    "想请教一下",
    "请教一下",
    "不好意思",
    "打扰一下",
    "打扰了",
    "我想问一下",
    "我想问下",
    "请问一下",
    "请问下",
    "顺便问一下",
    "想问一下",
    "想问下",
    "请问",
    "问一下",
    "问下",
)
# The ways of asking whose word holds a request cue ("请" in "请问", "我想" in
# "我想问一下"). Read alone, the cue made the word a request of its own.
_WAY_OF_ASKING_WITH_CUE = frozenset(word for word in WAYS_OF_ASKING if _REQUEST_CUE.search(word))
# A skipped write is a refused one ("Skip the refund, just track it"). A
# contrastive "just" splits the clause before it, so the skipped write then
# stands alone and needs the refusal of its own clause.
_EN_SKIPPED_WRITE = r"skip(?:ping|ped)?\s+(?:(?:the|my|a|an)\s+)?(?:refund|return|exchange)"
_EN_REFUSED_WRITE = (
    r"\b(?:(?:do\s+not|don['’]t|dont|never)\b[^,.;]{0,24}?\b(?:refund|return|exchange|cancel)"
    r"|no\s+(?:refund|return)\b"
    r"|" + _EN_SKIPPED_WRITE + r"\b)"
)
# A clause that refuses something ("不需要发票", "Do not exchange it") is a
# clause of its own; a description of the request after it is not.
_REFUSAL_CLAUSE = re.compile(
    _ZH_NEGATOR + "|" + _ZH_REFUSED_WRITE + "|" + _EN_REFUSED_WRITE, re.IGNORECASE
)
_BLOCKED = re.compile(
    r"\b(?:do\s+not|don't|dont|never|not\s+now|maybe|later|tomorrow|if|"
    r"not\s+(?:asking|requesting|seeking|wanting|looking|going|planning|interested)\b|"
    r"unless|provided\s+(?:that|it)|assuming|on\s+condition\s+that|in\s+case|"
    r"not\s+(?:to\s+)?(?:refund|return|cancel)|no\s+(?:refund|return)|"
    r"no\s+need(?:\s+to)?)\b|"
    # A write the customer refuses, in a closed list of English forms. The
    # negation may follow the write ("Refund order ORD1001 is not what I want").
    r"\b(?:not\s+(?:necessary|needed|required)|unnecessary|no\s+longer|neither|"
    r"forget\s+(?:(?:about\s+)?(?:the|my)\s+)?(?:refund|return)|"
    r"not\s+an?\s+(?:refund|return|exchange)|"
    r"(?:refund|return(?:ing)?|exchang(?:e|ing))\b[^,.;]{0,24}?\bis\s+not\s+what\s+i\s+"
    r"(?:want|need)|" + _EN_SKIPPED_WRITE + r")\b|" + _ZH_NEGATOR + r"|"
    r"暂时|稍后|以后|明天|如果|万一|假设|倘若|除非|先不|再说"
    r"|" + _ZH_REFUSED_WRITE,
    re.IGNORECASE,
)
_ZH_MARKER = r"如果|假如|要是|若是|万一|假设|倘若"
# 除非 ("unless") states a condition, as English "unless" does. It stays out
# of _ZH_MARKER, which also opens a softener clause ("如果需要"): the write
# after 除非 waits for the status check.
_ZH_UNLESS = "除非"
# A softener clause states no condition of the goods: it only softens the
# request that follows ("if possible", "如果方便的话"). It is a lead-in of
# that request, so it takes no consequent and makes no span conditional. A
# clause that is not listed keeps its conditional reading, the safe side
# for a write. "Unless" is such a clause: "Unless it is necessary" states a
# condition, and the write after it waits for the status check.
# A bare 方便 / 需要 / 可以 is an answer, such as a confirmation of a pending
# write. The clause softens only behind a marker ("如果方便") or when 的话
# closes it ("方便的话").
# The English list holds conditions on the assistant's convenience only. A
# condition on policy or on the outcome ("if it is allowed", "if it works")
# keeps its conditional reading, so the write waits for the status check.
_ZH_SOFTENER = r"(?:(?:你|您)们?)?(?:方便|需要|可以|有空|有时间|不(?:太|大)?麻烦)"
_EN_SOFTENER = (
    r"(?:needed?|possible|convenient|practical|fine|ok(?:ay)?|"
    r"alright|easier|acceptable|"
    r"no\s+(?:trouble|problem|bother)|not\s+too\s+(?:much\s+)?(?:trouble|hard|difficult))"
    r"|you\s+(?:can|could|would|are\s+(?:able|free|available|willing)|"
    r"have\s+(?:time|a\s+(?:moment|minute|second))|(?:do\s+not|don['’]t)\s+mind)"
    r"|there\s+(?:is|was)\s+(?:time|a\s+way)"
)
_SOFTENER_CLAUSE = re.compile(
    r"^\s*(?:" + _ZH_MARKER + r")" + _ZH_SOFTENER + r"(?:的话)?\s*$"
    r"|^\s*" + _ZH_SOFTENER + r"的话\s*$"
    r"|^\s*(?:even\s+)?(?:if|provided\s+that|as\s+long\s+as|in\s+case)\s+"
    r"(?:(?:it|that)(?:\s+(?:is|was)|['’]s)?\s+)?(?:" + _EN_SOFTENER + r")\s*$",
    re.IGNORECASE,
)


# A reason stated with the request: the clause a reason marker opens is the
# text the reason slot takes ("原因是颜色不对", "because I don't like it"). A
# negation or correction cue inside it describes the goods, not the request,
# so the clause is hidden from the two guards that read such cues. What is
# hidden is the reason the slot extractor takes, and nothing else: the
# clause ends where the extractor ends the reason, and a reason that runs
# into a cue of its own hides nothing (a change of mind, a refused write
# and its negator, a condition or a deferral, a request cue).
_REASON_MARK = re.compile(
    r"原因[是为：:\s]+|因为\s*|由于\s*"
    r"|\bbecause\s+|\bsince\s+|\breason(?:\s+is)?(?:[：:]\s*|\s+)",
    re.IGNORECASE,
)
_REASON_STOP = re.compile(
    r"\b(?:actually|instead|i\s+mean|rather\s+than|not\s+now|maybe|later|tomorrow|if|unless|"
    r"provided\s+(?:that|it)|assuming|on\s+condition\s+that|in\s+case)\b"
    r"|改为|改成|暂时|稍后|以后|明天|如果|万一|假设|倘若|除非|先不|再说"
    r"|" + _REQUEST_START + r"|" + _ZH_ANY_WRITE_REFUSED + r"|" + _EN_REFUSED_WRITE,
    re.IGNORECASE,
)


def visible_text(text: str) -> str:
    """Hide quoted content while preserving the original character offsets."""
    return _QUOTES.sub(lambda match: " " * len(match.group()), text)


def mask_reason_clauses(text: str) -> str:
    """Hide the reason clauses of ``text`` while preserving the offsets."""
    from app.services.slot_filling.slot_types import clip_free_text

    chars = list(text)
    position = 0
    while marker := _REASON_MARK.search(text, position):
        # The slot extractor's own cap: 20 characters after a Chinese cue,
        # 40 after an English one.
        cjk = any("\u4e00" <= char <= "\u9fff" for char in marker.group())
        tail = text[marker.end() : marker.end() + (20 if cjk else 40)]
        # The reason of a request ends before a clause that declines what
        # waited before it (clip_free_text). The clause stays hidden here: it
        # states no request, and shown to the request detectors it reads as a
        # refusal of the request itself.
        value = clip_free_text(tail)
        position = marker.end()
        if len(value) < 2 or _REASON_STOP.search(value):
            continue
        end = marker.end() + tail.find(value) + len(value)
        chars[marker.start() : end] = " " * (end - marker.start())
        position = end
    return "".join(chars)


def _last_clause(text: str) -> str:
    clauses = [clause for clause in _CLAUSE_SPLIT.split(text) if clause.strip()]
    return clauses[-1] if clauses else ""


def _is_softener(clause: str) -> bool:
    """A clause that only softens a request, such as "if possible"."""
    return bool(_SOFTENER_CLAUSE.fullmatch(clause.strip()))


def _without_softeners(text: str) -> str:
    """Drop the softener clauses of ``text``. Offsets are not preserved."""
    return " ".join(clause for clause in _CLAUSE_SPLIT.split(text) if not _is_softener(clause))


def _states_condition(text: str) -> bool:
    """A condition other than a softener clause such as "if possible"."""
    return bool(_CONDITIONAL_ACT.search(_without_softeners(text)))


def _blank_softeners(text: str) -> str:
    """Hide the softener clauses of ``text`` while preserving the offsets."""
    chars = list(text)
    position = 0
    for clause in _CLAUSE_SPLIT.split(text):
        if _is_softener(clause):
            chars[position : position + len(clause)] = " " * len(clause)
        position += len(clause) + 1
    return "".join(chars)


def is_blocked_request(text: str) -> bool:
    """Conservatively exclude negated, conditional and deferred clauses."""
    # The softener and reason clauses are hidden where they stand. Clauses
    # joined with a space read "no refund" in "No, refund order ORD1001",
    # and again where a negator stands before a hidden reason.
    return bool(_BLOCKED.search(mask_reason_clauses(_blank_softeners(visible_text(text)))))


def _awaits_consequent(clause: str) -> bool:
    """A condition clause that states no request or question of its own.

    Only one clause qualifies: once it holds a sentence end, the clause has
    already kept its consequent and what follows is another request. The
    condition must also be short of its consequent: in English it opens the
    clause, and in Chinese the clause does not close with a wish. A softener
    clause states no condition and waits for nothing.
    """
    if _ZH_WISH_END.search(clause) or _is_softener(_last_clause(clause)):
        return False
    return bool(
        (_OPENS_CLAUSE.search(clause) or _ZH_CONDITION.search(clause))
        and "吗" not in clause
        and not _REQUEST_CUE.search(clause)
        and not _CLAUSE_END.search(clause)
    )


def _names_no_other_order(clause: str, following: str) -> bool:
    """Tell whether the next clause can be the consequent of ``clause``.

    A request for an order other than the condition's is a request of its
    own, so it keeps its own order.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    condition_orders = {value.upper() for value in find_order_ids(clause)}
    if not condition_orders:
        return True
    following_orders = find_order_ids(following)
    return not following_orders or following_orders[0].upper() in condition_orders


def _request_apart_from_lead_in(lead_in: str, following: str) -> bool:
    """Tell whether the request after ``lead_in`` stands apart from it.

    ``lead_in`` names an order and states no request cue; the first clause of
    ``following`` holds a request cue. The request stands apart when it names
    another order ("ORD1001 arrived, refund ORD1002": glued to it, the
    lead-in's order came first and the request took it for its own), or when
    the lead-in is a lookup and the request names an order at all ("查一下
    ORD1001，退款 ORD1001": the lookup is a read of its own), or when both
    are lookups ("查一下 ORD1001，查一下 ORD1002": no cue on either side). A
    request that names no order keeps the lead-in as its context ("订单
    ORD1001 有质量问题，我要退款"): cut off, it would ask for the order the
    customer named.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    lead_orders = find_order_ids(lead_in)
    if not lead_orders:
        return False
    first = next((clause for clause in _CLAUSE_SPLIT.split(following) if clause.strip()), "")
    if opens_lookup(first.strip()) and opens_lookup(_last_clause(lead_in)):
        # Two lookups ("查一下 ORD1001，查一下 ORD1002"): each reads its own
        # order. Neither clause holds a request cue.
        return True
    if not _REQUEST_CUE.search(first):
        return False
    request_orders = find_order_ids(first)
    if not request_orders:
        return False
    return request_orders[0].upper() != lead_orders[0].upper() or opens_lookup(
        _last_clause(lead_in)
    )


def request_ranges(query: str) -> list[tuple[int, int]]:
    """Return source offsets, preserving occurrences and correction scope."""
    visible = visible_text(query)
    corrections = list(_CORRECTION.finditer(mask_reason_clauses(visible)))
    start = corrections[-1].end() if corrections else 0
    ranges = []

    def append(left: int, right: int) -> None:
        while left < right and query[left] in " ,，;；\n\t":
            left += 1
        while right > left and query[right - 1] in " ,，;；\n\t":
            right -= 1
        if left < right:
            ranges.append((left, right))

    for boundary in _BOUNDARY.finditer(visible, start):
        raw = boundary.group()
        connector = raw.strip().lower()
        # ", and then" joins two requests exactly like a bare "and then".
        conjunction = connector.lstrip(",，").strip()
        # Descriptive lead-ins belong to the following request. A
        # conjunction alone does not turn its left side into a task.
        contextual_separator = connector.startswith((",", "，")) or connector in {
            "and",
            "and also",
            "and then",
            "but",
            "plus",
            "also",
        }
        left = visible[start : boundary.start()]
        # This boundary consumes a refused write. The text before it is a
        # request of its own only when it holds a request cue; a description
        # states why the write is refused ("不满意，不换了") and goes with it. A
        # condition keeps the write in its clause, which holds on to its
        # conditional reading ("如果不换货退款 ORD1001").
        if _ZH_REFUSAL_ALONE.fullmatch(raw):
            if _states_condition(left) or _awaits_consequent(left):
                continue
            if _REQUEST_CUE.search(left):
                append(start, boundary.start())
            start = boundary.end()
            continue
        # A condition owns its consequent, including one introduced by a
        # comma or conjunction; splitting it would manufacture an action.
        if contextual_separator and _states_condition(left):
            continue
        # It also owns a consequent that opens after a sentence end or a
        # standalone conjunction, as long as the condition states no request
        # of its own and the next clause names no other order.
        if (
            not contextual_separator
            and (raw[0] in _NEUTRAL_END or conjunction in _STANDALONE_JOINERS)
            and _awaits_consequent(left)
            and _names_no_other_order(left, visible[boundary.end() :])
        ):
            continue
        # A softener clause ("if possible") is a lead-in of the request after
        # it, whether a comma or a sentence end separates the two. It joins
        # nothing when the text before it holds a request of its own: that
        # request keeps its frame, its intent and its order.
        if _is_softener(_last_clause(left)) and not _REQUEST_CUE.search(_without_softeners(left)):
            continue
        # A refusal ("不需要发票", "Do not exchange it") is a clause of its own,
        # not a description of the request after it: merging both would block
        # that request as well. A clause that closes with 的话 states a
        # condition and keeps the request after it.
        refusal = bool(_REFUSAL_CLAUSE.search(left)) and not left.rstrip().endswith("的话")
        # A stated reason that states no request is the lead-in of the request
        # after it, across a separator ("因为 ORD1002 发错货了，退款 ORD1001"):
        # the request is then the clause after the reason and keeps it as its
        # reason. A joiner or a conjunction parts the two, as does a left side
        # that states a request of its own or a refusal: glued, the refusal
        # would block the request as well.
        if (
            not conjunction.strip(" ,，;；\n\t.。！!？?")
            and _LEAD_IN_REASON.match(left)
            and not refusal
            and not states_request_after_reason(left)
        ):
            continue
        if (
            contextual_separator
            and left.strip()
            and not _REQUEST_CUE.search(without_way_of_asking(left))
            and not refusal
            and not _request_apart_from_lead_in(left, visible[boundary.end() :])
        ):
            # A lead-in without a request cue belongs to the request after it,
            # unless the request stands apart from it. Glued to the request,
            # the lead-in's order came first and the request took it for its
            # own ("查一下 ORD1001，退款 ORD1002"). A clause that is only a way
            # of asking holds no cue: read alone, its word was a request of its
            # own that cut the question off from it ("请问，怎么退货").
            continue
        if conjunction in {
            "and",
            "and also",
            "and then",
            "plus",
            "also",
            "以及",
            "同时",
            "并且",
        } and is_blocked_request(query[start : boundary.start()]):
            continue
        # Sentence terminators belong to the request; conjunctions do not.
        end = boundary.end() if connector and connector[0] in ".!?。！？" else boundary.start()
        append(start, end)
        start = boundary.end()
    append(start, len(query))
    return ranges


def request_spans(query: str) -> list[str]:
    """Return verbatim independent clauses, retaining repeated intent requests.

    A correction supersedes preceding text. Commas only split before explicit
    request cues; quoted separators and entity-description commas stay intact.
    """
    return [query[left:right] for left, right in request_ranges(query)]


def without_way_of_asking(text: str) -> str:
    """The text as it reads without a clause that is only a way of asking.

    Such a clause states nothing of its own. Everything else stays where it
    is, so the order of a lead-in and the condition of a request are kept
    ("ORD1001 坏了，请问，退款", "如果 ORD1002 坏了，请问，退款"). A text that is only
    such a clause reads as nothing.
    """
    visible = visible_text(text)
    kept: list[str] = []
    start = 0
    for found in _CLAUSE_SPLIT.finditer(visible):
        if visible[start : found.start()].strip() not in _WAY_OF_ASKING_WITH_CUE:
            kept.append(text[start : found.end()])
        start = found.end()
    if visible[start:].strip() not in _WAY_OF_ASKING_WITH_CUE:
        return "".join([*kept, text[start:]]).strip()
    # The word closes the text: the separator before it goes with it.
    return "".join([*kept[:-1], kept[-1][:-1]]).strip() if kept else ""


def after_way_of_asking(text: str) -> str:
    """The text from what a way of asking opens; the text itself when none does."""
    visible = visible_text(text)
    start = 0
    for found in _CLAUSE_SPLIT.finditer(visible):
        if visible[start : found.start()].strip() in _WAY_OF_ASKING_WITH_CUE:
            return text[found.end() :].strip()
        start = found.end()
    return text


# An example clause illustrates what was asked before it. The write it names
# is the user's illustration ("是否有用到知识图谱? 比如我要退货…"), not a request.
_EXAMPLE_OPENER = re.compile(
    r"(?:比如|例如|比如说|举例来说|打个比方|举个例子|譬如|"
    r"\b(?:for\s+example|for\s+instance|e\.g\.)\b)",
    re.IGNORECASE,
)
_CLAUSE_OPEN_BEFORE = (" ", "\t", "\n", ",", "，", ";", "；", ".", "。", "!", "！", "?", "？")
_REQUEST_SEPARATORS = " ,，;；\n\t"


def example_offset(text: str) -> int:
    """Offset of the example of ``text`` in it; -1 when it holds none.

    An example illustrates what stands before it, so the write it names is
    not a request ("是否有用到知识图谱? 比如我要退货…"). The word must open a
    clause. After a request, the same words name the request's object
    unless the example states a request of its own ("我想退货，比如昨天买
    的那双鞋" asks for the return; "查一下 ORD1001，比如我想退货" does not).
    """
    visible = visible_text(text)
    for opener in _EXAMPLE_OPENER.finditer(visible):
        before = visible[: opener.start()]
        if before and not before.rstrip().endswith(_CLAUSE_OPEN_BEFORE):
            continue
        if states_request(before) and not states_request(visible[opener.start() :]):
            return -1
        return opener.start()
    return -1


def request_pieces(query: str) -> list[tuple[int, int]]:
    """Request ranges, with an example beside a request made a range of its own.

    "查一下 ORD1001，比如我想退货" is one range by the request cues alone.
    The example is no request: it is cut off, and the request before it
    keeps its own reading.
    """
    pieces: list[tuple[int, int]] = []
    for left, right in request_ranges(query):
        offset = example_offset(query[left:right])
        if offset > 0:
            split = left + offset
            while split > left and query[split - 1] in _REQUEST_SEPARATORS:
                split -= 1
            if split > left:
                pieces.append((left, split))
        pieces.append((left + max(offset, 0), right))
    return pieces


def is_informational_action(text: str) -> bool:
    """Exclude policy/how-to language from executable refund/return/cancel spans."""
    return bool(
        re.search(
            r"\b(?:how|polic(?:y|ies)|conditions?|rules?)\b|"
            r"\bwhat\s+(?:does|do)\b.{0,80}\bmean\b|"
            r"\bwhat\s+(?:is|are)\s+(?:(?:a|an|the)\s+)?"
            r"(?:refund|return|exchange|cancellation)\b|"
            r"\b(?:explain|define|definition|meaning)\b.{0,80}"
            r"\b(?:refund|return|exchange|cancel)\w*\b|"
            r"政策|规定|规则|条件|怎么|如何|多久|几天|什么时候|何时|"
            r"什么意思|什么含义|含义|定义|解释.{0,20}(?:退|换|取消)",
            visible_text(text),
            re.IGNORECASE,
        )
    )


def has_unquoted_action(text: str) -> bool:
    """Quoted action mentions alone are not evidence of a current request."""
    visible = visible_text(text)
    if visible == text:
        return True
    return bool(
        re.search(
            r"\b(?:refund|reimburse|return|exchange|cancel|confirm|track|check|"
            r"complain|complaint|human|agent)\b|money\s+back|"
            r"退款|退钱|退费|退货|换货|取消|确认|查|投诉|人工",
            visible,
            re.IGNORECASE,
        )
    )


def plausible_mixed_request(query: str) -> bool:
    """A strong first clause must not hide a second, even unrecognized, clause."""
    return len(request_spans(query)) > 1


# Speech-act markers describe the request, not incidental order chronology.
# Conditional scope precedes completed-action evidence; "already shipped"
# inside a condition must not turn the requested refund into history.
_ALTERNATIVE_ACT = re.compile(
    r"\bshould\s+i\b.{0,40}\bor\b"
    r"|\b(?:return|refund|cancel|exchange|keep)\s+or\s+(?:return|refund|cancel|exchange|keep)\b"
    r"|\bwhich\s+(?:one\s+)?(?:is\s+)?(?:better|best|cheaper|wiser)\b"
    r"|\bbetter\s+to\s+(?:return|refund|cancel|exchange|keep)\b"
    r"|\b(?:what\s+do\s+you\s+think|do\s+you\s+think\s+i\s+should|how\s+about)\b"
    r"|还是.{0,12}(?:好|划算|合适|值得|好一点|好些)"
    r"|(?:退货|退款|换货|取消)还是|该不该(?:退|换|取消)|要不要(?:退|换|取消)"
    r"|你觉得|你建议|参谋一下",
    re.IGNORECASE,
)
# A completion question asks what has become of a write asked for before:
# whether it has arrived, succeeded or been received ("退款到账了吗", "Has my
# refund arrived yet?"). It is history, like "是不是退货了". Each of these
# opened the write flow instead.
# The aspect marker (了/完/中) before the particle is required, so that a
# request phrased as a question ("可以退款吗") stays a request.
_ZH_COMPLETION_WRITE = r"(?:退[款货钱费]?|换货?|取消)"
_ZH_COMPLETION_QUESTION = (
    _ZH_COMPLETION_WRITE + r"[^，,。；;？！?!]{0,6}?(?:了|完|中)(?:没有|没|吗|么|呢)"
    r"|" + _ZH_COMPLETION_WRITE + r"[^，,。；;？！?!]{0,6}?没有?(?=[，,。；;？！?!]|$)"
)
# "have to" states an obligation, not a completed action ("I have to return
# the item that arrived damaged").
_EN_AUXILIARY = r"\b(?:has|have(?!\s+to)|had)\b"
_EN_WRITE_NOUN = r"(?:refund|return|cancellation|exchange|replacement)"
_EN_DONE = (
    r"(?:processed|completed|approved|issued|refunded|received|cancelled|canceled|returned"
    r"|exchanged|shipped|sent|done|complete|arrived|landed|gone\s+through|come\s+through"
    r"|come\s+back|shown\s+up)"
)
_EN_COMPLETION_QUESTION = (
    _EN_AUXILIARY
    + r"[^,.?!]{0,40}?\b"
    + _EN_WRITE_NOUN
    + r"\b[^,.?!]{0,40}?\b(?:been\s+)?(?:already\s+)?"
    + _EN_DONE
    + r"\b"
    r"|\b(?:did|have|has)\s+you\s+(?:receive|get|process|approve|issue|send|ship|refund|cancel)\w*"
    r"[^,.?!]{0,40}?\b" + _EN_WRITE_NOUN + r"\b"
    r"|\b(?:did|has)\s+(?:the|my|our)\s+"
    + _EN_WRITE_NOUN
    + r"\b[^,.?!]{0,20}?\b(?:go|gone|went)\s+through\b"
    r"|\bis\s+(?:my|the)\s+"
    + _EN_WRITE_NOUN
    + r"\b[^,.?!]{0,20}?\b(?:done|complete|processed|approved|successful)\b"
    r"|\bwhere\s+is\s+(?:my|the)\s+(?:refund|return|money|reimbursement)\b"
    # A wait for the write states the same from the customer's side.
    r"|\b(?:have|has|had)\s+been\s+(?:still\s+)?waiting\s+for\b[^,.?!]{0,30}?\b"
    + _EN_WRITE_NOUN
    + r"\b"
)
_HISTORICAL_ACT = re.compile(
    r"\b(?:returned|refunded|cancelled|canceled|exchanged|complained|checked|tracked|queried)\b"
    r"|\b(?:requested|asked\s+for|applied\s+for|received|got)\b.{0,30}"
    r"\b(?:refund|return|cancellation)\b"
    r"|\b(?:refund|return|cancellation)\b.{0,40}\b(?:was|has\s+been|had\s+been)\s+"
    r"(?:already\s+)?(?:processed|completed|approved|issued)\b"
    r"|(?:退[款货钱费]?|换货?|取消|投诉|申请|查(?:询)?(?:过)?(?:订单|物流)?)过"
    r"|(?:已经|早就|之前|已)(?:退|换|取消|投诉|申请|查)"
    r"|(?:退[款货钱费]?|换货?|取消|投诉|申请|查(?:询)?(?:订单|物流)?)(?:了)"
    r"|" + _ZH_COMPLETION_QUESTION + r"|" + _EN_COMPLETION_QUESTION,
    re.IGNORECASE,
)
_CURRENT_REQUEST_ACT = re.compile(
    r"^\s*(?:(?:please|just)\s+)*(?:refund|return|exchange|cancel|track|check|query)\b"
    r"|^\s*(?:(?:can|could|would|will)\s+you\s+|"
    r"i\s+(?:want|need|would\s+like)\s+(?:to\s+)?(?:a\s+)?)"
    r"(?:please\s+)?(?:refund|return|exchange|cancel|track|check|query)\b"
    r"|(?:^|[,，])\s*(?:请|帮我|我要|我想|麻烦).{0,10}(?:退|换|取消|查)",
    re.IGNORECASE,
)
_REPORTED_ACT = re.compile(
    r"^\s*(?:(?:the|an?|my|your)\s+)?(?:email|message|letter|agent|seller|support|"
    r"representative|friend|he|she|they)\s+(?:mentions?|mentioned|says?|said|"
    r"suggests?|suggested|wrote|recommends?|recommended)\b"
    r"|^\s*(?:邮件|消息|短信|客服|卖家|他|她)(?:里|中)?(?:说|写|提到|建议|推荐)",
    re.IGNORECASE,
)
_ZH_ADVICE_WRITE = r"(?:退[款货钱费]?|换货?|取消)"
# A polite request asks the assistant to do the write and keeps its particle:
# "应该退货，帮我退好吗". 麻烦 with a verb of telling still asks a question.
_ZH_NO_REQUEST_FOR_WRITE = (
    r"(?![^。？！?!]*(?:帮我[^，,。？！?!]{0,6}?(?:退|换|取消|处理|办理|办|申请|操作)"
    r"|麻烦(?!(?:你|您)?(?:告诉|说|解答|解释|说明|回复|答复))))"
)
# A yes/no question about whether a write is advisable, required or
# possible asks for advice, not for the write: "should I return it because
# damaged". Writes only: advice about a read ("should I track it") is
# answered by doing the read. A request phrased as a question ("Can I get a
# refund?", "is it possible to get a refund") speaks of getting, not of
# advisability, and stays a request.
_ADVICE_QUESTION_ACT = re.compile(
    r"\b(?:(?:should|shall)(?:n['’]t)?\s+(?:i|we)|ought\s+(?:i|we)\s+to)\b"
    r".{0,40}?\b(?:return|refund|exchange|cancel)\w*\b"
    r"|\b(?:do|does)\s+(?:i|we)\s+(?:need|have)\s+to\b"
    r".{0,40}?\b(?:return|refund|exchange|cancel)\w*\b"
    r"|\bmust\s+(?:i|we)\b.{0,40}?\b(?:return|refund|exchange|cancel)\w*\b"
    r"|\bis\s+it\s+(?:necessary|advisable)\s+to\b"
    r".{0,40}?\b(?:return|refund|exchange|cancel)\w*\b"
    r"|\bis\s+it\s+possible\s+to\s+(?!(?:get|have|receive)\b)"
    r".{0,40}?\b(?:return|refund|exchange|cancel)\w*\b"
    # 该/应该/应当 asks for advice when the sentence is a question, whoever
    # its subject: a particle, which may follow a reason clause; a tag (对吧);
    # a final 不; an interrogative word (是否, 是不是, 有没有, 应不应该, or a
    # 请问); or an option ("A 还是 B"). Without any of these it tells the
    # assistant what to do, like "you should": "应该退款 ORD1001" and "你应该
    # 退款" stay requests. Behind no modal, an aspect particle turns the
    # interrogative into a status question ("是不是退货了"): that is history.
    r"|"
    + _ZH_NO_REQUEST_FOR_WRITE
    + r"(?:请问(?:我)?|是不是|有没有|应不应该|是否)(?:该|应该|应当|有必要|必要|需要|要)(?:要|去|再|先)?"
    + _ZH_ADVICE_WRITE
    # The lookahead holds the write to its longest form: "退货了" must not
    # read as the bare 退 followed by a free 货.
    + r"|(?:请问(?:我)?|是不是|有没有|应不应该|是否)(?=("
    + _ZH_ADVICE_WRITE
    + r"))\1(?![了着过])"
    + r"|"
    + _ZH_NO_REQUEST_FOR_WRITE
    + r"(?:有必要|(?:该|应该|应当))(?:要|去|再|先)?"
    + _ZH_ADVICE_WRITE
    + r"(?:[^。？！?!]{0,40}?(?:吗|么|呢|[？?]|对吧|不\s*$)|[^。？！?!]{0,24}还是)"
    r"|需要(?:我)?" + _ZH_ADVICE_WRITE + r"[^。？！?!]{0,12}(?:吗|么)",
    re.IGNORECASE,
)
# A condition may follow its clause as a state of the goods plus 的话
# ("ORD1001 坏了的话"). A task or topic noun before 的话 ("退货的话需要什么
# 条件", "发票的话一起寄过来") states no condition, and neither does the
# softener 可以的话 ("if possible"), so both stay out.
_ZH_POSTPOSED_CONDITION = (
    r"(?:坏了?|破损|破了|碎|瑕疵|有问题|问题|没到|未到|不到|没收到|迟到|晚到|超时|"
    r"来不及|不行|不对|不符|不合适|不喜欢|不想要|不能|发错|错发|少件|缺货|没货)了?的话"
)
_ZH_CONDITION = re.compile(_ZH_MARKER + "|" + _ZH_UNLESS + "|" + _ZH_POSTPOSED_CONDITION)
_CONDITIONAL_ACT = re.compile(
    r"\bif\b|\bunless\b|\bprovided\s+that\b|\bas\s+long\s+as\b|\bin\s+case\b|"
    + _ZH_CONDITION.pattern,
    re.IGNORECASE,
)
# A condition that still waits for its consequent opens its clause, at most
# after a short lead-in such as "Well, ". An English marker inside a
# statement ("I'm not sure if it arrived") belongs to that statement, and a
# wish ("if only it were") is complete in itself.
_OPENS_CLAUSE = re.compile(
    r"^\s*(?:[A-Za-z' ]{1,16}[,，]\s*)?(?:even\s+)?"
    r"(?:if(?!\s+only\b)|unless|provided\s+that|as\s+long\s+as|in\s+case)\b",
    re.IGNORECASE,
)
# A Chinese condition may follow its topic ("订单 ORD1001 如果坏了"), so its
# place in the clause is free. A clause that closes with a wish already
# holds its consequent ("如果可以退就好了").
_ZH_WISH_END = re.compile(r"(?:就好|就行|太好了|该多好|多好|更好了|最好了|完美了)了?\s*$")
# A clause that both carries a condition and defers the action to later is
# a deferral ("if possible, refund tomorrow"), not a request to verify a
# condition now. It stays suppressed like other non-current mentions.
_DEFERRED_ACT = re.compile(
    r"\btomorrow\b|\blater\b|\bnext\s+(?:week|month)\b|先不|再说|暂时|稍后|以后|明天",
    re.IGNORECASE,
)


def classify_speech_act(text: str) -> str:
    """Classify how a clause is meant, conservative on executable reads.

    Historical/alternative/conditional labels let the admission layer keep
    history mentions, advice questions and unverified conditions away from
    task creation without discarding the clause's information.
    """
    visible = visible_text(text)
    if _ALTERNATIVE_ACT.search(visible):
        return "alternative"
    if _states_condition(visible) and not _DEFERRED_ACT.search(visible):
        return "conditional"
    if (
        is_informational_action(visible)
        or _ADVICE_QUESTION_ACT.search(visible)
        or (_REPORTED_ACT.search(visible) and has_unquoted_action(text))
    ):
        return "informational"
    if _CURRENT_REQUEST_ACT.search(visible):
        return "action"
    if _HISTORICAL_ACT.search(visible):
        return "historical"
    return "action"


# Inside one clause, a request opens at its cue or right after the postposed
# closer 的话: "…坏了的话查一下 ORD1001", "…is damaged track order ORD1001".
_REQUEST_OPENER = re.compile(r"的话[，,。；;]*|查(?:一下|询|看)|" + _REQUEST_START, re.IGNORECASE)


def states_request(text: str) -> bool:
    """Whether a clause opens a request: a request verb, not only a question."""
    return bool(_REQUEST_OPENER.search(text))


# The clause starts of a lookup (see _ZH_LOOKUP_START): anchored, they tell
# whether a clause opens a read.
_LOOKUP_OPENER = re.compile(
    r"^\s*(?:" + _ZH_LOOKUP_START + r"|" + _EN_LOOKUP_START + r"|" + _ORDER_LOOKUP_START + r")",
    re.IGNORECASE,
)


def opens_lookup(text: str) -> bool:
    """Whether a turn opens a read: a lookup verb, then the order."""
    return bool(_LOOKUP_OPENER.search(text))


def lookup_clause(text: str) -> str:
    """Return the first clause of ``text`` that opens a lookup, else "".

    What stands before that clause is no part of the lookup: in
    ``我昨天买了东西，查一下 ORD1001`` the customer asks about ORD1001.
    """
    for clause in _CLAUSE_SPLIT.split(text):
        if opens_lookup(clause):
            return clause
    return ""


def _request_with_order(half: str) -> str:
    """Narrow a request half to the clause that holds a request and an order.

    A clause of the request half can continue the condition instead of
    stating the request (``如果 ORD1001 坏了，ORD1002 也坏了，查一下 ORD1003
    到哪了``). A clause that carries a request cue and an order is the
    request, the first such clause: a later one is a request of its own
    (``…，查一下 ORD1001 到哪了，同时查一下 ORD1003 到哪了``). Without such a
    clause the half stays whole.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    for clause in _CLAUSE_SPLIT.split(half):
        if clause.strip() and _REQUEST_CUE.search(clause) and find_order_ids(clause):
            return clause
    return half


def _clause_breaks(span: str) -> Iterator[tuple[str, str]]:
    """Split ``span`` at every boundary of a condition clause and its request."""
    splits = [
        (span[: match.start()], span[match.end() :]) for match in _CLAUSE_SPLIT.finditer(span)
    ]
    for match in _REQUEST_OPENER.finditer(span):
        left = match.end() if match.group().startswith("的话") else match.start()
        splits.append((span[:left], span[left:]))
    yield from sorted(set(splits), key=lambda split: len(split[0]))


def conditional_request_clause(span: str) -> str:
    """Return the clause of a conditional span that carries the request.

    A condition and its request can name a different order each: in
    ``如果 ORD1002 坏了，查一下 ORD1001 到哪了`` the customer asks about ORD1001.
    Slot extraction reads the first order of the span, the condition's. The
    span is split at each of its clause boundaries, punctuation first, and the
    first split is kept where the request half and the condition half name a
    different order each and exactly one of them holds the condition. Without
    punctuation the request's own cue or the postposed closer 的话 is the
    boundary. Anything else is returned as is.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    for head, tail in _clause_breaks(span):
        head_condition = bool(_CONDITIONAL_ACT.search(visible_text(head)))
        tail_condition = bool(_CONDITIONAL_ACT.search(visible_text(tail)))
        if head_condition == tail_condition:
            continue
        request, condition = (tail, head) if head_condition else (head, tail)
        request = _request_with_order(request)
        request_orders, condition_orders = find_order_ids(request), find_order_ids(condition)
        if not (request_orders and condition_orders):
            continue
        if request_orders[0].upper() == condition_orders[0].upper():
            continue
        return request.strip()
    return span


# A cancel glued to the end of a request ("退货 ORD1001，再取消 ORD1002",
# "退货 ORD1001 再取消 ORD1002", "return order ORD1001 then cancel order
# ORD1002") is dialogue control over the current operation. The order it
# names is no target of the request that precedes it.
_GLUED_CANCEL = re.compile(
    r"(?:[,，]\s*)?(?:" + _ZH_COMMA_JOINER + r")?取消[^,，]*$|\s+then\s+cancel\b[^,]*$",
    re.IGNORECASE,
)


def request_target_text(text: str) -> str:
    """Return the text that may name the orders of the request, offsets kept.

    Quoted words, a stated reason and a cancel glued to the end are blanked:
    an order named there belongs to the explanation, not to the request.
    """
    masked = mask_reason_clauses(visible_text(text))
    return _GLUED_CANCEL.sub(lambda match: " " * len(match.group()), masked)


# A stated reason can lead in to its request without a clause boundary of
# its own ("因为 ORD1002 发错货了所以退款 ORD1001"). Read whole, the span took
# its label from a noun of the reason ("因为 ORD1002 的退款一直不到账我想退货
# ORD1001"), opened a frame for the order of the reason, and bound that order
# to the request itself. The request starts at the last request cue that an
# order follows in its clause, else at the first cue after the reason. A
# clause starts of a lookup ("所以查一下 ORD1001 到哪了") is a request cue
# too, or the order of the reason is the one that gets read. A clause
# separator in front of that cue makes the whole clause the request, and so
# does an order that stands right in front of it ("…所以 ORD1001 我要
# 退货"): an order can precede its cue.
_LEAD_IN_REASON = re.compile(r"^\s*(?:" + _REASON_MARK.pattern + r")", re.IGNORECASE)
_REQUEST_CUE_START = re.compile(
    _REQUEST_START + "|" + _ZH_LOOKUP_START + "|" + _EN_LOOKUP_START, re.IGNORECASE
)


def _skip_blank(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def request_start(text: str) -> int | None:
    """Offset in the visible text where the request of a leading reason starts.

    ``None`` when no stated reason opens the text, or when the reason clause
    ends in a bare verb that is the request ("所以换货"): the text is then
    read as it is. A request that opens inside the reason clause starts at
    its opening cue. A reason clause that states no request hands over to
    what follows it: a clause with a request cue, else the clause after the
    separator. Nothing after it names no request.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    visible = visible_text(text)
    marker = _LEAD_IN_REASON.match(visible)
    if not marker:
        return None
    limit = _reason_clause_end(visible, marker.end())
    opener = _reason_opener(visible, marker.end(), limit)
    if opener >= 0:
        cues = list(_REQUEST_CUE_START.finditer(visible, opener))
    elif _reason_bare_request(visible, marker.end(), limit):
        return None
    else:
        # The reason clause states no request: the request follows it.
        cues = list(_REQUEST_CUE_START.finditer(visible, limit + 1))
        if not cues:
            after = _skip_blank(visible, limit + 1)
            return after if after < len(visible) else None
    separators = [found.end() - 1 for found in _CLAUSE_SPLIT.finditer(visible, marker.end())]

    def clause_end(position: int) -> int:
        return next((end for end in separators if end >= position), len(visible))

    with_order = [
        cue for cue in cues if find_order_ids(visible[cue.end() : clause_end(cue.start())])
    ]
    chosen = with_order[-1] if with_order else cues[0]
    start = chosen.start()
    before = [end + 1 for end in separators if end < start]
    if before:
        return _skip_blank(visible, before[-1])
    if not with_order:
        # An order that stands right in front of the cue is the request's own.
        prefix = visible[marker.end() : start]
        orders = find_order_ids(prefix)
        if orders:
            last = prefix.rfind(orders[-1]) + len(orders[-1])
            if not prefix[last:].strip():
                return marker.end() + prefix.rfind(orders[-1])
    return _skip_blank(visible, start)


def request_lead(text: str) -> int | None:
    """Offset where the request of a leading stated reason starts, bare verb included.

    ``request_start`` reads a reason clause that ends in a bare request verb
    ("所以换货") as no lead-in, so that the text is read as it is. The reason
    still ends in front of that verb, so its offset is returned here. Every
    other text reads as ``request_start`` reads it.
    """
    visible = visible_text(text)
    marker = _LEAD_IN_REASON.match(visible)
    if not marker:
        return None
    limit = _reason_clause_end(visible, marker.end())
    if _reason_opener(visible, marker.end(), limit) < 0:
        bare = _reason_bare_offset(visible, marker.end(), limit)
        if bare >= 0:
            return bare
    return request_start(text)


def request_clause(text: str) -> str:
    """Return the request of a text that opens with a stated reason, else ``text``."""
    start = request_start(text)
    return text if start is None else text[start:]


def target_order_ids(text: str) -> list[str]:
    """Return the orders the request itself names.

    ``find_order_ids`` reads the whole text. Over a span it took the order of
    a stated reason or of a trailing cancel for a further target, and the
    span opened a write for an order nobody asked about. A request that
    names no order of its own ("因为 ORD1001 和 ORD1002 坏了我想退货") keeps
    the orders of its text: they are what it is about.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    own = find_order_ids(request_target_text(request_clause(text)))
    return own or find_order_ids(visible_text(text))


# The clause a reason marker opens states what went wrong, and its write words
# can be the words of a request: read whole, "因为 ORD1002 的退款被拒绝了"
# opened a refund for ORD1002 that nobody asked for. After the reason a request
# stands as a clause of its own ("…，退款 ORD1001"), or it follows without a
# separator in a form that can only be a request. The forms are closed lists;
# anything else in the reason clause is a mention of what went wrong.
_REASON_CLAUSE_SEP = re.compile(r"[,，。；;!！？\n]|(?<!\d)\.|\.(?!\d)")
# A volitional opener, as in _REQUEST_START. A 请 of 申请 or 请求 is none.
_REASON_WISH = re.compile(
    r"\s*(?:(?:please\s+)?(?:i\s+(?:want|would|need)|can\s+you)|我要|我想|帮我|请(?!申|求))",
    re.IGNORECASE,
)
# A write or a lookup verb that ends the clause: a bare verb is no cue of
# _REQUEST_START ("所以换货", "所以查一下", "return it").
_REASON_BARE = re.compile(
    r"\s*(?:"
    r"(?:退[款货钱]?|退换|换货|取消)\s*(?:订单号?)?(?:\s*[A-Za-z]*\d+)?\s*(?:吧|啊|呀|呢|吗)?"
    r"|(?:查(?:一下|一查|查|询|看)?|看(?:一下)?|追踪|查询)\s*(?:订单号?|物流|快递|运单号?)?"
    r"\s*(?:到哪(?:里)?了?|多久了?|什么时候到?|何时到?)?\s*(?:吧|啊|呀|呢|吗)?"
    r"|(?:refund|return|exchange|cancel|track|check)(?:\s+(?:it|this|that|them|order))?"
    r"\s*(?:please\s*)?|where\s+is\s+it\s*"
    r")$",
    re.IGNORECASE,
)
# A request cue with the order right after it.
_REASON_CUE_ORDER = re.compile(
    r"\s*(?:"
    r"(?:退[款货钱]?|退换|换货|取消|查(?:一下|一查|查|询|看)?|看(?:一下)?|追踪|查询)\s*"
    r"(?:订单号?|物流|运单号?)?\s*[A-Za-z]*\d"
    r"|(?:please\s+)?(?:refund|return|exchange|cancel|track|check|query|look\s+up)\s+"
    r"(?:(?:the|my|this|that)\s+)?(?:(?:for|of|on)\s+)?(?:order\s+)?(?:no\.?\s+)?[A-Za-z]*\d"
    r")",
    re.IGNORECASE,
)
# A negator right in front of the verb states what did not happen ("还没退
# 款"), as does a reported infinitive ("they refused to refund").
_REASON_NOT_BEFORE = re.compile(
    r"(?:还没|一直没|已经?|没有|没|未|不)\s*$"
    r"|\b(?:to|not|never|already|refused|rejected|declined|failed|forgot|unable|cannot|"
    r"can['’]t|could\s+not|couldn['’]t|will\s+not|won['’]t|did\s+not|did\s*n['’]t|"
    r"does\s+not|doesn['’]t|has\s+not|hasn['’]t|have\s+not|haven['’]t)\s*$",
    re.IGNORECASE,
)
# What went wrong, stated right after the order the cue names: the cue is the
# noun of a statement ("退款 ORD1002 一直没到账").
_REASON_TROUBLE_ZH = re.compile(
    r"被拒|拒绝|驳回|没(?:有)?(?:到|退|成功|收到|处理|通过|下来)|不到|未到|不成功|失败|"
    r"一直|还没|尚未|没有|退不了|退不出|迟迟"
)
_REASON_TROUBLE_EN = re.compile(
    r"\bstill\b|\b(?:has|have|had|did|does|do|was|were|is)\s+(?:not|never)\b|"
    r"\bnot\s+(?:yet\s+)?(?:arrived|been|received|issued|refunded|processed|approved)\b|"
    r"\b(?:was|were|is|are|has\s+been|have\s+been|got|had)\s+(?:(?:not|never|still)\s+)*"
    r"(?:rejected|declined|denied|refused|failed|stuck|pending|delayed|late|cancelled|"
    r"canceled|lost|missing|blocked|returned|processed|approved|issued)\b"
    r"|\bfailed\b",
    re.IGNORECASE,
)
# What follows the order ends at the next clause or reason. The window is
# capped: six characters of Chinese, forty of English.
_REASON_COMPLEMENT_END = re.compile(r"[,，。；;!！？\n.]|" + _REASON_MARK.pattern, re.IGNORECASE)


def _reason_clause_end(visible: str, marker_end: int) -> int:
    """Offset of the separator that ends the reason clause, else the text's end."""
    found = _REASON_CLAUSE_SEP.search(visible, marker_end)
    return found.start() if found else len(visible)


def _reason_states_trouble(text: str) -> bool:
    """Whether what stands right after the order of a reason tells what went wrong."""
    cjk = any("\u4e00" <= char <= "\u9fff" for char in text)
    complement = _REASON_COMPLEMENT_END.split(text, maxsplit=1)[0]
    trouble = _REASON_TROUBLE_ZH if cjk else _REASON_TROUBLE_EN
    return bool(trouble.search(complement[:6] if cjk else complement[:40]))


def _reason_request_form(visible: str, start: int, limit: int) -> bool:
    """Whether ``visible[start:limit]`` states a request in one of the closed forms."""
    from app.services.slot_filling.slot_types import find_order_ids

    request = visible[start:limit]
    if (
        _REASON_WISH.match(request)
        or opens_lookup(request)
        or _REASON_BARE.fullmatch(request.strip())
    ):
        return True
    if not _REASON_CUE_ORDER.match(request):
        return False
    orders = find_order_ids(request)
    return bool(orders) and not _reason_states_trouble(
        request[request.find(orders[0]) + len(orders[0]) :]
    )


def _reason_opener(visible: str, marker_end: int, limit: int) -> int:
    """Offset where a request opens inside a stated reason clause, else ``-1``.

    The clause is ``visible[marker_end:limit]``. Its cues are read in order
    and the first one that opens a request form is the request. A 请 of
    申请 or 请求 is no opener.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    for cue in _REQUEST_CUE_START.finditer(visible, marker_end, limit):
        if cue.group() == "请" and (
            visible[cue.start() - 1 : cue.start()] == "申"
            or visible[cue.end() : cue.end() + 1] == "求"
        ):
            continue
        before = visible[marker_end : cue.start()]
        if _REASON_NOT_BEFORE.search(before):
            continue
        if find_order_ids(visible[cue.end() : limit]):
            if _reason_request_form(visible, cue.start(), limit):
                return cue.start()
            continue
        # An order that stands right in front of the cue is the request's own.
        orders = find_order_ids(before)
        if orders and not before[before.rfind(orders[-1]) + len(orders[-1]) :].strip():
            order_start = marker_end + before.rfind(orders[-1])
            if _reason_request_form(visible, order_start, limit):
                return order_start
        if _reason_request_form(visible, cue.start(), limit):
            return cue.start()
    return -1


def _reason_bare_offset(visible: str, marker_end: int, limit: int) -> int:
    """Offset of a bare write or lookup verb that ends the reason clause, else ``-1``.

    The clause is ``visible[marker_end:limit]``. A negator in front of the verb
    states what did not happen ("还没退款"), which is no request.
    """
    clause = visible[marker_end:limit]
    bare = _REASON_BARE.search(clause.rstrip())
    if bare is None or _REASON_NOT_BEFORE.search(clause[: bare.start()]):
        return -1
    return marker_end + bare.start()


def _reason_bare_request(visible: str, marker_end: int, limit: int) -> bool:
    """Whether a bare write or lookup verb that ends the reason clause is its request."""
    return _reason_bare_offset(visible, marker_end, limit) >= 0


def states_request_after_reason(text: str) -> bool:
    """Whether a text that opens with a stated reason also states a request.

    A text that opens with no stated reason states its request as it is.
    After the reason, a request opens inside the reason clause in one of the
    forms ``_reason_opener`` reads, or in a bare write or lookup verb that
    ends the clause; or it is a clause of its own after the reason
    ("…，退款 ORD1001"). A reason clause without either states no request:
    its write words name what went wrong ("因为 ORD1002 的退款被拒绝了").
    """
    visible = visible_text(text)
    marker = _LEAD_IN_REASON.match(visible)
    if not marker:
        return True
    limit = _reason_clause_end(visible, marker.end())
    if _reason_opener(visible, marker.end(), limit) >= 0:
        return True
    if _reason_bare_request(visible, marker.end(), limit):
        return True
    return limit < len(visible) and bool(visible[limit + 1 :].strip())


def shared_target_count(intent: Intent, text: str, speech_act: str) -> int:
    """Expand only current per-order tasks, never topics or meta cancellation.

    The model emits one evidence frame; both detectors assign entity indices
    here exactly once. Complaints and handoffs can mention multiple orders
    without requesting multiple independent operations. A span opens as many
    frames as the orders the request itself names.
    """
    if speech_act == "action" and intent in {
        Intent.REFUND,
        Intent.RETURN,
        Intent.QUERY_ORDER,
        Intent.TRACK_SHIPPING,
    }:
        return max(1, len(target_order_ids(text)))
    return 1

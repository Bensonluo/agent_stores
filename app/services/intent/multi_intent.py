"""Conservative request boundaries and safety guards for opt-in multi detection.

These heuristics deliberately abstain on ambiguous syntax. They are not a
semantic parser and do not authorize commerce operations.
"""

import re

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
# After a comma a sequencing conjunction may precede the request cue. The
# conjunction belongs to the boundary, not to either request.
_COMMA_JOINER = r"(?:and\s+then|and\s+also|and|also|plus|but|then)\s+"
_TERMINATOR = r"[;；。\n!?！？]"
_STANDALONE_JOINER = r"另外|顺便|同时|还有|以及|然后|并且"
# A bare 查 opens a request only right after a comma. Elsewhere it stays out
# of _REQUEST_START, so a descriptive clause that merely contains the
# character is still a lead-in and not a request of its own.
_BOUNDARY = re.compile(
    _TERMINATOR + r"+|\.(?=\s+[A-Z])|"
    r"\b(?:and\s+then|and\s+also|and|also|plus|but)\s+(?=" + _REQUEST_START + r")|"
    r"(?:" + _STANDALONE_JOINER + r")|"
    r"[,，]\s*(?:" + _COMMA_JOINER + r")?(?=查|" + _REQUEST_START + r")",
    re.IGNORECASE,
)
# Sentence ends that leave a condition waiting for its consequent. A question
# or exclamation mark closes its clause instead: what follows is then a
# request of its own, such as a refund after the question 还能退吗.
_NEUTRAL_END = frozenset(";；。\n.")
_STANDALONE_JOINERS = frozenset(_STANDALONE_JOINER.split("|"))
_CLAUSE_END = re.compile(_TERMINATOR + r"|\.(?=\s+[A-Z])")
# A request cue, a question marker or an order-tracking phrase makes a
# clause a request of its own rather than a bare condition.
_REQUEST_CUE = re.compile(_REQUEST_START + r"|[?？]|到哪|多久|几天|什么时候|何时", re.IGNORECASE)
_BLOCKED = re.compile(
    r"\b(?:do\s+not|don't|dont|never|not\s+now|maybe|later|tomorrow|if|"
    r"not\s+(?:asking|requesting|seeking|wanting|looking|going|planning|interested)\b|"
    r"unless|provided\s+(?:that|it)|assuming|on\s+condition\s+that|in\s+case|"
    r"not\s+(?:to\s+)?(?:refund|return|cancel)|no\s+(?:refund|return)|"
    r"no\s+need(?:\s+to)?)\b|"
    # 别 only as a prohibitive imperative ("别退款/别再退/别帮我退");
    # 特别/级别/区别/别人 embed the character without negating anything.
    r"不要|不想|不需要|无需|不用|不必|甭|"
    r"别(?=[再要退换取消办做投申给帮跟])|"
    r"暂时|稍后|以后|明天|如果|万一|假设|倘若|先不|再说",
    re.IGNORECASE,
)


def visible_text(text: str) -> str:
    """Hide quoted content while preserving the original character offsets."""
    return _QUOTES.sub(lambda match: " " * len(match.group()), text)


def is_blocked_request(text: str) -> bool:
    """Conservatively exclude negated, conditional and deferred clauses."""
    return bool(_BLOCKED.search(visible_text(text)))


def _awaits_consequent(clause: str) -> bool:
    """A condition clause that states no request or question of its own.

    Only one clause qualifies: once it holds a sentence end, the clause has
    already kept its consequent and what follows is another request. The
    condition must also be short of its consequent: in English it opens the
    clause, and in Chinese the clause does not close with a wish.
    """
    if _ZH_WISH_END.search(clause):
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


def request_ranges(query: str) -> list[tuple[int, int]]:
    """Return source offsets, preserving occurrences and correction scope."""
    visible = visible_text(query)
    corrections = list(_CORRECTION.finditer(visible))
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
        # A condition owns its consequent, including one introduced by a
        # comma or conjunction; splitting it would manufacture an action.
        if contextual_separator and _CONDITIONAL_ACT.search(left):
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
        if contextual_separator and left.strip() and not _REQUEST_CUE.search(left):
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
_HISTORICAL_ACT = re.compile(
    r"\b(?:returned|refunded|cancelled|canceled|exchanged|complained|checked|tracked|queried)\b"
    r"|\b(?:requested|asked\s+for|applied\s+for|received|got)\b.{0,30}"
    r"\b(?:refund|return|cancellation)\b"
    r"|\b(?:refund|return|cancellation)\b.{0,40}\b(?:was|has\s+been|had\s+been)\s+"
    r"(?:already\s+)?(?:processed|completed|approved|issued)\b"
    r"|(?:退[款货钱费]?|换货?|取消|投诉|申请|查(?:询)?(?:过)?(?:订单|物流)?)过"
    r"|(?:已经|早就|之前|已)(?:退|换|取消|投诉|申请|查)"
    r"|(?:退[款货钱费]?|换货?|取消|投诉|申请|查(?:询)?(?:订单|物流)?)(?:了)",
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
    # 该/应该 with no second-person subject in front: "你应该退款" tells
    # the assistant what to do and stays a request.
    r"|(?<!你们)(?<![你您应])(?:该|应该|应当)(?:要|去|再|先)?(?:退[款货钱费]?|换货?|取消)"
    r"|有必要(?:退[款货钱费]?|换货?|取消)"
    r"|需要(?:我)?(?:退[款货钱费]?|换货?|取消)[^。？！?!]{0,12}(?:吗|么)",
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
_ZH_CONDITION = re.compile(r"如果|假如|要是|若是|万一|假设|倘若|" + _ZH_POSTPOSED_CONDITION)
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
    if _CONDITIONAL_ACT.search(visible) and not _DEFERRED_ACT.search(visible):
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


# A clause boundary inside one conditional span. The full stop serves
# English; "no." and the like leave one half without an order, so the span
# then stays whole.
_CLAUSE_SPLIT = re.compile(r"[，,。；;.]")


def _request_with_order(half: str) -> str:
    """Narrow a request half to the clause that holds a request and an order.

    The clause after a condition's first boundary can continue the condition
    instead of stating the request (``如果 ORD1001 坏了，ORD1002 也坏了，查一下
    ORD1003 到哪了``). A later clause that carries a request cue and an order
    is the request. Without such a clause the half stays whole.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    for clause in _CLAUSE_SPLIT.split(half)[1:]:
        if _REQUEST_CUE.search(clause) and find_order_ids(clause):
            return clause
    return half


def conditional_request_clause(span: str) -> str:
    """Return the clause of a conditional span that carries the request.

    A condition and its request can name a different order each: in
    ``如果 ORD1002 坏了，查一下 ORD1001 到哪了`` the customer asks about ORD1001.
    Slot extraction reads the first order of the span, the condition's. The
    span is split at its first clause boundary, and only when the request
    half and the condition half name a different order each and exactly one
    of them holds the condition. Anything else is returned as is.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    boundary = _CLAUSE_SPLIT.search(span)
    if not boundary:
        return span
    head, tail = span[: boundary.start()], span[boundary.end() :]
    head_condition = bool(_CONDITIONAL_ACT.search(visible_text(head)))
    tail_condition = bool(_CONDITIONAL_ACT.search(visible_text(tail)))
    if head_condition == tail_condition:
        return span
    request, condition = (tail, head) if head_condition else (head, tail)
    request = _request_with_order(request)
    request_orders, condition_orders = find_order_ids(request), find_order_ids(condition)
    if not (request_orders and condition_orders):
        return span
    if request_orders[0].upper() == condition_orders[0].upper():
        return span
    return request.strip()


def shared_target_count(intent: Intent, text: str, speech_act: str) -> int:
    """Expand only current per-order tasks, never topics or meta cancellation.

    The model emits one evidence frame; both detectors assign entity indices
    here exactly once. Complaints and handoffs can mention multiple orders
    without requesting multiple independent operations.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    if speech_act == "action" and intent in {
        Intent.REFUND,
        Intent.RETURN,
        Intent.QUERY_ORDER,
        Intent.TRACK_SHIPPING,
    }:
        return max(1, len(find_order_ids(text)))
    return 1

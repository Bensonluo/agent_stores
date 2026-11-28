"""
Slot schemas per business intent.

Defines required/optional slots for each task-oriented intent,
with extraction prompts for missing slot values.
"""

import re
from typing import Any

# Per-intent slot definitions for task-oriented flows
INTENT_SLOT_SCHEMAS: dict[str, dict[str, Any]] = {
    "refund": {
        "required": ["order_id", "reason"],
        "optional": ["amount"],
        "slots": {
            "order_id": {
                "type": "string",
                "prompt": "请提供您的订单号",
                "prompt_en": "Please provide your order number",
                "patterns": [
                    r"订单号[：:]?\s*([A-Za-z0-9]+)",
                    r"(?:order|订单)\s*(?:no\.?|number|#)?\s*([A-Za-z0-9]*\d[A-Za-z0-9]*)",
                    # Bare order code (ORD1001): digit-requiring with a
                    # letter floor, ASCII-lookaround boundaries so CJK
                    # adjacency ("ORD1001订单") still extracts and a
                    # letterless digit run never qualifies.
                    r"(?<![A-Za-z0-9])([A-Za-z]+\d{3,}[A-Za-z0-9]*)(?![A-Za-z0-9])",
                ],
            },
            "reason": {
                "type": "string",
                "prompt": "请问退款原因是什么？",
                "prompt_en": "May I ask the reason for the refund?",
                # The value ends with the reason, not with the character cap.
                "clip_free_text": True,
                "patterns": [
                    r"原因[是为：:\s]+(.{2,20})",
                    r"因为\s*(.{2,20})",
                    r"由于\s*(.{2,20})",
                    r"(质量(?:问题|缺陷|有瑕疵)?)",
                    # English reason phrasings — without these, an English
                    # "because it arrived broken" could only be filled by
                    # the LLM extractor (same outage loop as complaint
                    # category, 2026-09-30).
                    r"(?:because|since)\s+(.{2,40})",
                    r"reason(?:\s+is)?[：:]?\s*(.{2,40})",
                    r"(?:damaged|broken|defective|faulty|wrong\s+item|never\s+arrived|didn'?t\s+arrive)",
                ],
            },
            "amount": {
                "type": "number",
                "prompt": "请问退款金额是多少？",
                "prompt_en": "What is the refund amount?",
            },
        },
    },
    "return": {
        "required": ["order_id", "reason"],
        "optional": [],
        "slots": {
            "order_id": {
                "type": "string",
                "prompt": "请提供您的订单号",
                "prompt_en": "Please provide your order number",
                "patterns": [
                    r"订单号[：:]?\s*([A-Za-z0-9]+)",
                    r"(?:order|订单)\s*(?:no\.?|number|#)?\s*([A-Za-z0-9]*\d[A-Za-z0-9]*)",
                    # Bare order code (ORD1001): digit-requiring with a
                    # letter floor, ASCII-lookaround boundaries so CJK
                    # adjacency ("ORD1001订单") still extracts and a
                    # letterless digit run never qualifies.
                    r"(?<![A-Za-z0-9])([A-Za-z]+\d{3,}[A-Za-z0-9]*)(?![A-Za-z0-9])",
                ],
            },
            "reason": {
                "type": "string",
                "prompt": "请问退货原因是什么？",
                "prompt_en": "May I ask the reason for the return?",
                "clip_free_text": True,
                "patterns": [
                    r"原因[是为：:\s]+(.{2,20})",
                    r"因为\s*(.{2,20})",
                    r"由于\s*(.{2,20})",
                    r"(质量(?:问题|缺陷|有瑕疵)?)",
                    # English reason phrasings — without these, an English
                    # "because it arrived broken" could only be filled by
                    # the LLM extractor (same outage loop as complaint
                    # category, 2026-09-30).
                    r"(?:because|since)\s+(.{2,40})",
                    r"reason(?:\s+is)?[：:]?\s*(.{2,40})",
                    r"(?:damaged|broken|defective|faulty|wrong\s+item|never\s+arrived|didn'?t\s+arrive)",
                ],
            },
        },
    },
    "query_order": {
        "required": ["order_id"],
        "optional": [],
        "slots": {
            "order_id": {
                "type": "string",
                "prompt": "请提供您的订单号",
                "prompt_en": "Please provide your order number",
                "patterns": [
                    r"订单号[：:]?\s*([A-Za-z0-9]+)",
                    r"(?:order|订单)\s*(?:no\.?|number|#)?\s*([A-Za-z0-9]*\d[A-Za-z0-9]*)",
                    # Bare order code (ORD1001): digit-requiring with a
                    # letter floor, ASCII-lookaround boundaries so CJK
                    # adjacency ("ORD1001订单") still extracts and a
                    # letterless digit run never qualifies.
                    r"(?<![A-Za-z0-9])([A-Za-z]+\d{3,}[A-Za-z0-9]*)(?![A-Za-z0-9])",
                ],
            },
        },
    },
    "track_shipping": {
        "required": ["order_id"],
        "optional": [],
        "slots": {
            "order_id": {
                "type": "string",
                "prompt": "请提供您的订单号",
                "prompt_en": "Please provide your order number",
                "patterns": [
                    r"订单号[：:]?\s*([A-Za-z0-9]+)",
                    r"(?:order|订单)\s*(?:no\.?|number|#)?\s*([A-Za-z0-9]*\d[A-Za-z0-9]*)",
                    # Bare order code (ORD1001): digit-requiring with a
                    # letter floor, ASCII-lookaround boundaries so CJK
                    # adjacency ("ORD1001订单") still extracts and a
                    # letterless digit run never qualifies.
                    r"(?<![A-Za-z0-9])([A-Za-z]+\d{3,}[A-Za-z0-9]*)(?![A-Za-z0-9])",
                ],
            },
        },
    },
    "complaint": {
        "required": ["category", "description"],
        "optional": ["order_id"],
        "slots": {
            # Keyword taxonomy, not free-form capture: a pattern-less
            # category meant the slot could ONLY be filled by the LLM
            # extractor — during a provider outage (GLM 429 storm,
            # 2026-09-30) the complaint flow re-prompted forever. The
            # patterns have no capture group, so the slot value is the
            # canonical keyword itself (group(0)), not the sentence.
            #
            # canonical_only: this slot accepts ONLY values matching one
            # of its patterns — at every fill layer, not just regex
            # extraction. The whole-message fallback (collect_slots_node)
            # and the LLM extractor (parse_slot_json) both consult the
            # flag so gibberish ("Yeah19 NormaYeah", live 2026-10-22)
            # can never become a filed complaint category; the LLM may
            # still canonize a fuzzy answer ("质量"→"商品质量") but it
            # lands on a taxonomy value, never on free text.
            "category": {
                "type": "string",
                "canonical_only": True,
                "prompt": "请问您要投诉哪个方面？（如：商品质量、服务态度、物流配送等）",
                "prompt_en": "What would you like to complain about? (e.g. product quality, service attitude, delivery)",
                "patterns": [
                    r"(商品质量|质量问题|假冒|假货|虚假宣传|破损|损坏|坏了|有瑕疵)",
                    r"(服务态度|态度差|客服态度|服务差|客服不专业)",
                    r"(物流|快递|配送|发货|送货|到货)",
                    r"(售后|维修|退换|三包)",
                    r"(价格|收费|乱扣费|虚假发货)",
                    r"(product\s+quality|quality\s+issue|damaged|broken|defective|faulty|counterfeit|fake)",
                    r"(service\s+attitude|rude|unhelpful|unprofessional)",
                    r"(delivery|shipping|logistics|courier|packaging|late\s+arrival)",
                    r"(after.?sale|customer\s+service|overcharg\w+|pricing|wrong\s+charge)",
                ],
            },
            "description": {
                "type": "string",
                "prompt": "请详细描述您的问题",
                "prompt_en": "Please describe the problem in detail",
            },
            # Digit-requiring: the shared "(?:order)\s*([A-Za-z0-9]{3,})"
            # pattern captures the word after "order" ("...my ORD1001
            # order arrived..." → "arrived") — an English sentence's
            # verb must not become an order id.
            "order_id": {
                "type": "string",
                "prompt": "请提供相关订单号（如有）",
                "prompt_en": "Please provide the relevant order number, if any",
                "patterns": [
                    r"订单号[：:]?\s*([A-Za-z0-9]+)",
                    r"(?:order|订单)\s*(?:no\.?|number|#)?\s*([A-Za-z0-9]*\d[A-Za-z0-9]*)",
                    # ASCII-only boundaries: \b counts CJK as word chars,
                    # so "ORD1001订单" has no \b between them.
                    r"(?<![A-Za-z0-9])([A-Za-z]+\d{3,}[A-Za-z0-9]*)(?![A-Za-z0-9])",
                ],
            },
        },
    },
}


def get_missing_slots(intent: str, filled: dict[str, Any]) -> list[str]:
    """Return list of required slot names not yet filled."""
    schema = INTENT_SLOT_SCHEMAS.get(intent, {})
    required = schema.get("required", [])
    return [s for s in required if s not in filled]


def get_next_prompt(intent: str, filled: dict[str, Any], lang: str = "zh") -> str | None:
    """Get the prompt for the next missing required slot.

    ``lang`` selects the asking language ("en" picks ``prompt_en``;
    everything else falls back to the zh template — a zh ask beats no
    ask for a slot definition shipped without an EN prompt).
    """
    schema = INTENT_SLOT_SCHEMAS.get(intent, {})
    missing = get_missing_slots(intent, filled)
    if not missing:
        return None
    slots = schema.get("slots", {})
    slot_def = slots.get(missing[0], {})
    prompt = slot_def.get("prompt", f"请提供{missing[0]}")
    if lang == "en":
        prompt = slot_def.get("prompt_en") or prompt
    return str(prompt)


# A reason pattern takes up to its cap of whatever follows the cue
# ("原因是" then 2-20 characters). The value ends earlier: at the end of
# the sentence; at a clause that is not a continuation of the reason (a
# softener, a politeness note, a thanks, the next request); before a
# closing question tag. The terminator is dropped. A clause that continues
# the reason stays, so "尺寸不合适，穿着不合身" keeps both halves while
# "损坏，可以的话" keeps "损坏". "e.g." and a decimal ("3.5 米") do not end
# a sentence. The reason of a request also ends before a clause that
# declines at every prompt ("原因是损坏，我不用了": the clause declines what
# waited before the request, not the request it stands in).
_REASON_SENTENCE_END = re.compile(r"(?<![eE]\.[gG])(?<![iI]\.[eE])(?<!etc)(?:[。！？!?；;]|\.\s)")
_REASON_FOREIGN_CLAUSE = re.compile(
    r"[,，]\s*(?:"
    r"如果|要是|万一|假如|倘若|若|可以的话|方便的话|需要的话|有空的话|行的话|麻烦的话"
    r"|不急|尽快|谢谢|感谢|多谢"
    r"|(?:再|然后|另外|顺便|也)?(?:请|麻烦|劳驾|帮我)"
    r"|退款|退货|换货|取消|查|追踪|查看|查询|告诉我"
    r"|\b(?:if|when|should|in\s+case|provided|whenever|please|kindly"
    r"|no\s+rush|thanks?|thx|refund|return|exchange|cancel|track|check"
    r"|let\s+me\s+know)\b)",
    re.IGNORECASE,
)
_REASON_CLOSING_TAG = re.compile(
    r"[,，]\s*(?:对吗|对吧|对不对|可以吗|好吗|行吗|是吗|行不行|吗|么|嘛"
    r"|\b(?:right|ok|okay)\b)\s*[？?]?\s*$",
    re.IGNORECASE,
)
_REASON_TRIM = " \t\r\n.,，。;；!！?？:：、"
# A cut can expose the next one ("对吗？如果…" → "对吗" is then the closing
# tag); three passes cover the three cut kinds.
_REASON_PASSES = 3
_COMMA = re.compile(r"[,，]")


def _decline_clause_start(value: str) -> int | None:
    """Offset of the comma before a clause that declines at every prompt, or
    ``None`` ("损坏，不用了", "it broke, never mind").

    Such a clause states no reason of the item, unlike the words the reason
    prompt takes as its answer ("不想要了"): it declines what waited before
    the request the reason stands in. The words are the dialogue's, so that
    the reason ends where the dialogue stops reading it. The module is
    imported here: it imports this one.
    """
    from app.services.dialogue.multi_intent import answers_reason_prompt, decline_only

    for match in _COMMA.finditer(value):
        clause = value[match.end() :]
        if decline_only(clause) and not answers_reason_prompt(clause):
            return match.start()
    return None


def _reason_of_a_request(text: str) -> bool:
    """Whether the text states a request the reason can belong to.

    The request detectors decide, on the text without its reason clauses:
    "退款 ORD1002，原因是损坏" states one; "原因是尺寸不合适，不换了" is an
    answer. The module is imported here: it imports this one.
    """
    from app.services.intent.multi_intent import mask_reason_clauses, states_request

    return states_request(mask_reason_clauses(text))


def clip_free_text(value: str, *, decline_ends_it: bool = False) -> str:
    """Keep the reason inside a captured free-text value (the rules above).

    ``decline_ends_it`` ends the reason before a clause that declines at
    every prompt. It holds for the reason of a request ("退款 ORD1002，原因是
    损坏，我不用了" → "损坏"). The words the reason prompt takes as its answer
    stay ("尺寸不合适，不想要了"), as they do in an answer ("尺寸不合适，
    不换了"). The request detectors hide the whole clause: shown to them, the
    decline reads as a refusal of the request itself.
    """
    for _ in range(_REASON_PASSES):
        cut = len(value)
        for pattern in (_REASON_SENTENCE_END, _REASON_FOREIGN_CLAUSE, _REASON_CLOSING_TAG):
            match = pattern.search(value)
            if match:
                cut = min(cut, match.start())
        if decline_ends_it:
            decline = _decline_clause_start(value)
            if decline is not None:
                cut = min(cut, decline)
        clipped = value[:cut].strip(_REASON_TRIM)
        if clipped == value:
            break
        value = clipped
    return value


def _slot_value(slot_def: dict[str, Any], text: str) -> str | None:
    """The first value the patterns of a slot find in the text, else ``None``."""
    for pattern in slot_def.get("patterns", []):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                value = match.group(1)
            except IndexError:
                value = match.group(0)
            if slot_def.get("clip_free_text"):
                value = clip_free_text(value, decline_ends_it=_reason_of_a_request(text))
                # Nothing is left after the cue ("原因是，可以的话"):
                # a later pattern may still find the reason.
                if len(value) < 2:
                    continue
            return value
    return None


def extract_slots_from_message(
    intent: str, message: str, existing: dict[str, Any]
) -> dict[str, Any]:
    """Extract slot values from user message using regex patterns."""
    schema = INTENT_SLOT_SCHEMAS.get(intent, {})
    slots = schema.get("slots", {})
    extracted = dict(existing)

    for slot_name, slot_def in slots.items():
        if slot_name in extracted:
            continue
        value = _slot_value(slot_def, message)
        if value is not None:
            extracted[slot_name] = value

    return extracted


def _plausible_bare_order_id(value: str) -> bool:
    """Reject quantity/ordinal captures from the bare 'order X' pattern.

    "order 3 items" captures "3": a positional count is not an order
    reference, yet shared-target expansion would mint a second
    confirmation-gated frame from it. A bare capture must mix letters
    with digits, or be at least four digits for purely numeric ids;
    the explicit 订单号 marker pattern keeps accepting any form.
    """
    if any(char.isalpha() for char in value):
        return any(char.isdigit() for char in value)
    return len(value) >= 4


def find_order_ids(message: str) -> list[str]:
    """Return every distinct order reference in the message, in order.

    Shared-target expansion ("refund orders A and B") uses this to build one
    request frame per target instead of silently keeping only the first.
    """
    seen: list[str] = []
    for pattern, bare in (
        (r"订单号[：:]?\s*([A-Za-z0-9]+)", False),
        (r"(?:order|订单)\s*(?:no\.?|number|#)?\s*([A-Za-z0-9]*\d[A-Za-z0-9]*)", True),
        (r"(?<![A-Za-z0-9])([A-Za-z]+\d{3,}[A-Za-z0-9]*)(?![A-Za-z0-9])", False),
    ):
        for match in re.finditer(pattern, message, re.IGNORECASE):
            value = match.group(1)
            if not value or value in seen:
                continue
            if bare and not _plausible_bare_order_id(value):
                continue
            seen.append(value)
    return seen


# Words that lead from a stated reason into its request: a connective, a
# modal, the subject of a modal, a politeness word. The value of the reason
# ends in front of them ("…发错货了所以退款" → "…发错货了"). Closed lists, a
# longer word before the word it ends in.
_REASON_CONNECTIVES_ZH = (
    "所以",
    "因此",
    "于是",
    "那就",
    "还是",
    "但是",
    "可是",
    "不过",
    "就",
    "但",
)
_REASON_MODALS_ZH = ("想要", "想", "打算", "准备", "需要", "可以", "要", "能")
_REASON_POLITENESS_ZH = ("麻烦", "劳驾", "帮忙", "帮我", "请")
_REASON_CONNECTORS_EN = (
    "i would like to",
    "i'd like to",
    "i want to",
    "i need to",
    "can you",
    "could you",
    "would you",
    "therefore",
    "please",
    "kindly",
    "thus",
    "and",
    "but",
    "so",
)
_REASON_SUBJECT_ZH = "我"
_REASON_NEGATOR_ZH = ("不", "没", "别", "未")
# One word goes per pass, so a chain comes off whole ("所以我要").
_REASON_CONNECTOR_PASSES = 6
_REASON_WORDS_ZH = (
    _REASON_CONNECTIVES_ZH + _REASON_MODALS_ZH + _REASON_POLITENESS_ZH + (_REASON_SUBJECT_ZH,)
)
_REASON_MODAL_HEADS_ZH = frozenset(word[0] for word in _REASON_MODALS_ZH)


def _connector_at_end(word: str) -> str | None:
    """The word that leads into the request at the end of ``word``, else ``None``."""
    for connector in _REASON_WORDS_ZH:
        if word.endswith(connector):
            return connector
    lowered = word.lower()
    for connector in _REASON_CONNECTORS_EN:
        start = len(lowered) - len(connector)
        if lowered.endswith(connector) and (start == 0 or not lowered[start - 1].isalpha()):
            return connector
    return None


def _drop_request_connectors(value: str, request: str) -> str:
    """Drop the words at the end of a reason that lead into its request.

    The words come off one per pass, from the request backwards. A modal is
    the request's while no connective parts it from the request; behind one
    it is the reason's own ("不是我想要所以退货"). The subject goes when the
    request takes it: its modal came off right before ("所以我想请" in
    front of "帮我退款") or opens the request ("所以我" in front of "要退货").
    A negator in front of a modal builds a word of the reason ("没想要").
    """
    removed = False
    behind_connective = False
    behind_modal = False
    for _ in range(_REASON_CONNECTOR_PASSES):
        word = value.rstrip(_REASON_TRIM)
        found = _connector_at_end(word)
        if found is None:
            break
        rest = word[: len(word) - len(found)]
        modal = found in _REASON_MODALS_ZH
        if modal and (behind_connective or rest.endswith(_REASON_NEGATOR_ZH)):
            break
        subject = found == _REASON_SUBJECT_ZH
        if subject and not (
            behind_modal or (not removed and request[:1] in _REASON_MODAL_HEADS_ZH)
        ):
            break
        value = rest
        removed = True
        behind_connective = behind_connective or found in _REASON_CONNECTIVES_ZH
        behind_modal = modal
    return value.strip(_REASON_TRIM)


def _reason_in_front_of_request(
    intent: str, message: str, extracted: dict[str, Any], given: bool
) -> dict[str, Any]:
    """The reason of a request that a stated reason leads in to.

    The reason patterns read the whole message, so the value ran into the
    request when no separator parted the two ("…发错货了所以退款 ORD1001" →
    "…发错货了所以退款 ORD"). The request starts at a known offset: the same
    patterns, read on the text in front of it, find the reason alone. A
    reason given before is kept, and so is the reading of the whole message
    when nothing is left in front of the request.
    """
    definition = INTENT_SLOT_SCHEMAS.get(intent, {}).get("slots", {}).get("reason")
    if given or not definition:
        return extracted
    from app.services.intent.multi_intent import request_lead

    lead = request_lead(message)
    if lead is None:
        return extracted
    value = _slot_value(definition, message[:lead])
    if value is not None:
        value = _drop_request_connectors(value, message[lead:])
    if value is None or len(value) < 2:
        return extracted
    return {**extracted, "reason": value}


def extract_slots_for_frame(
    intent: str, message: str, existing: dict[str, Any], entity_index: int = 0
) -> dict[str, Any]:
    """Extract slots for one request frame of a possibly shared span.

    Shared-target expansion binds each frame to the entity_index-th order the
    request itself names, so the second frame ("refund orders A and B") never
    inherits the first frame's order and no frame takes the order of a stated
    reason or of a cancel glued to the end. The first frame keeps the reading
    of the message's own rules, unless a stated reason leads in to the
    request: that order is then the request's as well, and the reason is what
    stands in front of the request.
    """
    extracted = _reason_in_front_of_request(
        intent, message, extract_slots_from_message(intent, message, existing), "reason" in existing
    )
    if "order_id" not in extracted:
        return extracted
    from app.services.intent.multi_intent import request_start, target_order_ids

    if not entity_index and request_start(message) is None:
        return extracted
    orders = target_order_ids(message)
    if len(orders) <= entity_index:
        return extracted
    return {**extracted, "order_id": orders[entity_index]}


def slot_accepts_value(intent: str, slot_name: str, value: str) -> bool:
    """Admission check for the whole-message fallback (collect_slots_node).

    The fallback exists so bare answers that carry no pattern cues still
    fill a slot — the refund reason「不好吃」is the canonical case. But
    not every slot may accept any short reply: ``canonical_only`` slots
    (keyword taxonomies like complaint.category) accept only values
    matching one of their own patterns, and the complaint description
    holds its free-form contract to the same ≥10-char /
    not-an-order-reference floor as the terminator in
    collect_slots_node — so a gibberish reply ("Yeah19 NormaYeah") or a
    bare acknowledgment ("Okay okay") re-prompts instead of filing a
    garbage ticket (live stress test, 2026-10-22).
    """
    schema = INTENT_SLOT_SCHEMAS.get(intent, {})
    definition = schema.get("slots", {}).get(slot_name, {})
    if definition.get("canonical_only"):
        return any(
            re.search(pattern, value, re.IGNORECASE) for pattern in definition.get("patterns", [])
        )
    if intent == "complaint" and slot_name == "description":
        return len(value) >= 10 and not is_order_reference_only(value)
    return True


def slot_value_is_canonical(intent: str, slot_name: str, value: str) -> bool:
    """True unless the slot is canonical_only with a non-matching value.

    Used by the LLM-extraction validator (parse_slot_json): the model
    may canonize a fuzzy answer ("质量"→"商品质量"), but the accepted
    value must land on the taxonomy — the model echoing a gibberish
    turn as the category is the same garbage ticket, one layer later.
    """
    schema = INTENT_SLOT_SCHEMAS.get(intent, {})
    definition = schema.get("slots", {}).get(slot_name, {})
    if not definition.get("canonical_only"):
        return True
    return any(
        re.search(pattern, value, re.IGNORECASE) for pattern in definition.get("patterns", [])
    )


def slot_value_from_answer(intent: str, slot_name: str, answer: str) -> str:
    """The stored value of a whole-message answer (the fallback in collect_slots_node).

    A free-text slot keeps the reason alone, as a captured one does
    ("尺寸不合适，可以的话" → "尺寸不合适"). An answer that holds nothing
    but a tag returns empty and leaves the slot to be asked again. A reason
    of the item loses the refusal that introduces it ("不，不要了" → "不要了").
    """
    schema = INTENT_SLOT_SCHEMAS.get(intent, {})
    if not schema.get("slots", {}).get(slot_name, {}).get("clip_free_text"):
        return answer
    # The module is imported here: it imports this one.
    from app.services.dialogue.multi_intent import reason_answer_words

    words = reason_answer_words(answer)
    return clip_free_text(answer if words is None else words)


# Digit-bearing tokens (ORD1001, 12345) plus the connector words an
# order-reference answer is made of. Used to tell "my order is ORD1001"
# (an order_id answer, not a complaint) from "the screen of ORD1001
# arrived cracked" (a narrative that happens to cite an order).
_ORDER_TOKEN = re.compile(r"[A-Za-z]*\d[\dA-Za-z]*|\d+")
_ORDER_WORDS = re.compile(
    r"order|no\.?|number|#|订单号|订单|单号|号|is|my|the|的|是", re.IGNORECASE
)


def is_order_reference_only(message: str) -> bool:
    """True when the message carries nothing but an order reference.

    The complaint description terminator (collect_slots_node) consults
    this: a bare order-number answer must fill ``order_id``, never
    masquerade as the free-form complaint description. Everything else
    — a narrative citing an order, a plain description — reads as a
    description once a category is known.
    """
    return _words_beside_order(message) < 2


def _words_beside_order(message: str) -> int:
    """The words that stand beside the order reference once tokens and
    the connector words are removed."""
    stripped = _ORDER_WORDS.sub(" ", _ORDER_TOKEN.sub(" ", message))
    return len(re.findall(r"[A-Za-z]{2,}", stripped)) + len(re.findall(r"[一-鿿]", stripped))


def names_an_order_alone(message: str) -> bool:
    """True when no word but the connectors stands beside the order reference.

    ``is_order_reference_only`` lets one word through, and that word can be
    the verb of another request: ``track ORD1002``, ``complain ORD1002``.
    A shortcut that must see an answer and nothing else consults this.
    """
    return _words_beside_order(message) == 0


# Legacy slot definitions for backward compatibility with existing slot fillers.
# The dialogue module uses INTENT_SLOT_SCHEMAS above instead.
SLOT_DEFINITIONS: dict[str, dict[str, Any]] = {
    "product": {
        "entity_type": "Product",
        "keywords": {
            "iPhone": "iPhone",
            "iPad": "iPad",
            "MacBook": "MacBook",
            "MacBook Pro": "MacBook Pro",
            "MacBook Air": "MacBook Air",
            "iMac": "iMac",
            "Apple Watch": "Apple Watch",
            "AirPods": "AirPods",
        },
        "patterns": [
            r"(?P<product_name>[A-Z][a-zA-Z]+(?:\s(?:Pro|Air|Max|Mini|Plus|Ultra|SE|Lite))?)(?:\s\d+)?"
        ],
    },
    "issue": {
        "entity_type": "Issue",
        "keywords": {
            "蓝屏": "蓝屏",
            "黑屏": "黑屏",
            "死机": "死机",
            "卡顿": "卡顿",
            "闪退": "闪退",
            "崩溃": "崩溃",
            "无法开机": "无法开机",
            "无法连接": "无法连接",
            "发热": "发热",
            "耗电快": "耗电异常",
            "信号差": "信号问题",
            "登录失败": "登录失败",
            "数据丢失": "数据丢失",
        },
        "patterns": [r"(?P<issue_desc>无法.{1,6}|不能.{1,6}|总是.{1,6}|经常.{1,6})"],
    },
    "platform": {
        "entity_type": "Platform",
        "keywords": {
            "iOS": "iOS",
            "Android": "Android",
            "Windows": "Windows",
            "macOS": "macOS",
            "Linux": "Linux",
            "HarmonyOS": "HarmonyOS",
            "鸿蒙": "HarmonyOS",
        },
        "patterns": [
            r"(?P<platform>iOS|Android|Windows|macOS|Linux|HarmonyOS)\s*(?P<version>\d+(?:\.\d+)*)?"
        ],
    },
    "feature": {
        "entity_type": "Feature",
        "keywords": {
            "WiFi": "WiFi",
            "蓝牙": "蓝牙",
            "NFC": "NFC",
            "GPS": "GPS",
            "5G": "5G",
            "快充": "快充",
            "无线充电": "无线充电",
        },
        "patterns": [],
    },
    "category": {
        "entity_type": "Category",
        "keywords": {
            "硬件": "硬件",
            "软件": "软件",
            "网络": "网络",
            "账号": "账号",
            "退款": "退款",
            "物流": "物流",
            "售后": "售后",
            "退货": "退货",
        },
        "patterns": [],
    },
    "time_period": {
        "entity_type": "TimePeriod",
        "keywords": {},
        "patterns": [
            r"(?P<year>20\d{2})\s*年",
            r"(?P<month>\d{1,2})\s*月",
            r"(?P<relative>今天|昨天|前天|上周|本周|上个月|这个月|最近)",
        ],
    },
}

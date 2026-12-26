"""Bounded FIFO requests sharing the existing LIFO interruption stack.

Queue entries are distinguished by provenance and request identity, never by
intent kind. Only the serial completion boundary may remove a queued request.
"""

import re
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from app.models.enums.intent import GRAPH_INTENTS, META_INTENTS, RAG_INTENTS, TASK_INTENTS
from app.services.chat.citations import normalize_citations
from app.services.dialogue.state import DialogueState
from app.services.intent.multi_intent import (
    WAYS_OF_ASKING,
    classify_speech_act,
    conditional_request_clause,
    visible_text,
)

MULTI_INTENT_QUEUE_CAP = 2
QUEUEABLE_INTENTS = TASK_INTENTS | RAG_INTENTS | GRAPH_INTENTS | {"general_knowledge", "chitchat"}
WRITE_INTENTS = {"refund", "return", "cancel"}
# Tasks whose target is one order. Complaints and handoffs may mention an
# order as context but do not act on it.
ORDER_SCOPED_INTENTS = {"refund", "return", "query_order", "track_shipping"}
# Reads act on the order their request names; a write waits for the
# check of its condition and keeps the slots of the whole span.
READ_INTENTS = ORDER_SCOPED_INTENTS - WRITE_INTENTS
# A pronominal target names no order of its own: "just track it" refers to
# the order named earlier in the same message, usually in a negated or
# corrected clause. Plurals ("them", 它们, 它俩) stay out: several targets are
# ambiguous. So do words that merely contain the pronoun, 其它 ("other") and
# 吉它 ("guitar").
_ANAPHORIC_TARGET = re.compile(
    r"\b(?:it|its|this\s+one|that\s+one|"
    r"(?:the|my|this|that)\s+(?:order|package|parcel|shipment|delivery|item))\b|"
    r"(?<!其)(?<!吉)它(?!们|俩)|这单|那单|(?:这个|那个|这件|这笔|该)\s*(?:订单|包裹|快递|商品|货)|单子",
    re.IGNORECASE,
)
# A read may leave its target out altogether ("查一下到哪了"). That is a
# reference back too, but only for a read, only when the span holds a read
# cue, and only when its words do not point elsewhere or name several
# targets.
_READ_CUE = re.compile(
    r"查|看|跟踪|追踪|到哪|物流|快递|进度|状态|什么时候|多久"
    r"|\b(?:track|check|where|status|location|arriv\w*|shipping|delivery)\b",
    re.IGNORECASE,
)
_OTHER_TARGET = re.compile(
    r"它们|它俩|这些|那些|其它|其他|别的|另一|剩下|其余|所有|全部|每个|每一|哪些|一些|几个"
    r"|\b(?:other|another|others|all|any|every|each|some|both|rest|remaining|them"
    r"|those|these|orders)\b",
    re.IGNORECASE,
)
# Degraded (rule-fallback) write admission floor: only an explicit
# imperative pattern may stage a write when the model leg was unavailable
# or invalid. History/consultation phrasings must re-ask instead.
_STRICT_IMPERATIVE = re.compile(
    r"^(?:please\s+)?(?:i\s+(?:want|would\s+like|need)\s+(?:to\s+)?|help\s+me\s+|"
    r"can\s+you\s+|could\s+you\s+|i(')?d\s+like\s+to\s+)?"
    r"(?:refund|return|cancel|exchange)\b"
    r"|^(?:请|我要|帮我|麻烦|想)(?:退款|退货|换货|取消)",
    re.IGNORECASE,
)
# A waiting write is executed by an acknowledgement and nothing else: these
# words, with the politeness and the joiners that may accompany them ("确认吧",
# "yes, please", "确认；然后查一下…"), or followed by a request. The rule leg
# scores every acknowledgement word it finds in a turn, so "好的，取消吧" and
# "确认，等一下" were read as the "确认" the template asks for.
_ACKNOWLEDGEMENT_WORDS = frozenset(
    {
        "是的",
        "是",
        "对",
        "对的",
        "对对",
        "对对对",
        "没错",
        "正确",
        "确认",
        "确定",
        "好的",
        "好的好的",
        "好的没问题",
        "好",
        "可以",
        "行",
        "嗯",
        "嗯嗯",
        "继续",
        "要的",
        "没问题",
        "yes",
        "yeah",
        "yep",
        "ok",
        "okay",
        "sure",
        "confirm",
        "confirmed",
    }
)
_ACKNOWLEDGEMENT_POLITENESS = frozenset(
    {
        "请",
        "麻烦了",
        "麻烦你了",
        "谢谢",
        "谢谢你",
        "多谢",
        "执行",
        "please",
        "pls",
        "thanks",
        "thank",
        "you",
        "go",
        "ahead",
        "proceed",
        "do",
        "it",
        "i",
        "thing",
        "then",
        "and",
        "also",
        "too",
    }
)
_ACKNOWLEDGEMENT_JOINERS = frozenset({"然后", "接着", "另外", "顺便", "再", "还有", "以及", "同时"})
_ACK_ALLOWED = _ACKNOWLEDGEMENT_WORDS | _ACKNOWLEDGEMENT_POLITENESS | _ACKNOWLEDGEMENT_JOINERS
# The words that ask to go on, to begin, or to move on to what comes next
# ("continue", "go on", "carry on", "keep going", "move on", "resume", "next",
# "skip", "begin", "start", "on with it"). At a question they carry no
# answer, as little as the acknowledgement words and the politeness do.
_CONTINUATION_WORDS = frozenset(
    {
        "begin",
        "carry",
        "continue",
        "get",
        "going",
        "keep",
        "move",
        "next",
        "on",
        "resume",
        "skip",
        "start",
        "with",
    }
)
# The words of a turn that carry no answer. A way of asking is one of them:
# beside an open prompt the bare word was taken as the answer of the prompt,
# and the task was staged with the word as its reason.
_ASKING_WORDS = frozenset(WAYS_OF_ASKING)
_WORDS_WITHOUT_ANSWER = _ACK_ALLOWED | _CONTINUATION_WORDS | _ASKING_WORDS
_ACK_PARTICLE = re.compile(r"[吧呀啊呢哦噢哈啦呗嘞哒诶哎嘛的滴哟呦]+$")
_SEPARATORS = r"\s,，、;；.。!！~～"
_ACK_SEPARATOR = re.compile(f"[{_SEPARATORS}]+")
# Politeness written without a space after the word ("好的谢谢", "好的谢谢你").
_ACK_GLUED_POLITENESS = ("麻烦你了", "麻烦了", "谢谢", "谢谢你", "多谢")
# The cancel command starting a clause of its own. "不取消", "don't cancel"
# and "do not cancel" begin their clause with the negation and do not match.
_CANCEL_COMMAND = re.compile(
    r"(?:^|[,，;；\s])\s*(?:请|帮我|麻烦)?"
    r"(?<!n['’]t\s)(?<!not\s)(?<!never\s)(?:取消|算了|不要了|不办了|cancel\b)",
    re.IGNORECASE,
)


def _acknowledgement_tokens(text: str) -> list[str]:
    content = visible_text(text).strip()
    tokens: list[str] = []
    for token in _ACK_SEPARATOR.split(content):
        raw = token.strip("'’").lower()
        # The word as typed comes first: its particle taken off, "好的好的"
        # reads "好的好", which is no listed word.
        word = raw if raw in _ACK_ALLOWED else _ACK_PARTICLE.sub("", raw)
        tail = next((item for item in _ACK_GLUED_POLITENESS if word.endswith(item)), "")
        if tail and len(word) > len(tail):
            tokens.extend((word[: -len(tail)], tail))
        elif word:
            tokens.append(word)
    return tokens


def acknowledgement_rest(text: str) -> str:
    """The words of a turn that its leading acknowledgement does not account for.

    Empty when the turn is an acknowledgement and nothing else, politeness
    and joiners included. A question is never an acknowledgement.
    """
    content = visible_text(text).strip()
    tokens = _acknowledgement_tokens(content)
    index = 0
    while index < len(tokens) and tokens[index] in _ACK_ALLOWED:
        index += 1
    if index < len(tokens):
        return " ".join(tokens[index:])
    return content if "?" in content or "？" in content else ""


def acknowledgement_only(text: str) -> bool:
    """Whether a turn is an acknowledgement and nothing else."""
    tokens = _acknowledgement_tokens(text)
    return (
        bool(tokens)
        and all(word in _ACK_ALLOWED for word in tokens)
        and any(word in _ACKNOWLEDGEMENT_WORDS for word in tokens)
    )


_GRATITUDE = frozenset({"谢谢", "谢谢你", "多谢", "感谢", "非常感谢", "thanks", "thank"})
_COURTESY = _GRATITUDE | {
    "好",
    "好的",
    "好嘞",
    "嗯",
    "嗯嗯",
    "ok",
    "okay",
    "you",
    "very",
    "much",
    "a",
    "lot",
    "so",
}


def gratitude_only(text: str) -> bool:
    """Recognize a complete social closing without consuming an action request."""
    tokens = _acknowledgement_tokens(text)
    return bool(set(tokens) & _GRATITUDE) and all(word in _COURTESY for word in tokens)


def opens_with_acknowledgement(text: str) -> bool:
    """Whether a turn opens with one of the acknowledgement words.

    Politeness may stand before the word ("thanks, yes; …"). The word is the
    one that executes a write that waits ("是的", "好的", "yes", "okay"); what
    follows it is read on its own. The rule leg reads the whole turn by what
    follows: "好的，取消退款要收费吗" was a refund request, and the word was
    lost with it. Politeness alone ("please", "go ahead") opens nothing, nor
    does a refusal ("no") or a question.
    """
    tokens = _acknowledgement_tokens(text)
    index = 0
    while index < len(tokens) and tokens[index] in _ACKNOWLEDGEMENT_POLITENESS:
        index += 1
    return index < len(tokens) and tokens[index] in _ACKNOWLEDGEMENT_WORDS


# The question mark a bare word may carry: "请问？", "please?" and "好的？" ask
# leave, politeness or a repeat and state nothing more. A turn with any other
# word is a question, and never one.
_QUESTION_MARK_END = re.compile(r"[？?]+$")


def acknowledgement_words_only(text: str) -> bool:
    """Whether a turn holds the acknowledgement words, their politeness, the
    words that ask to go on, a way of asking, and nothing else.

    Such a turn answers no slot question. Taken for one, "continue" and
    "please" became the reason of a staged write, and one "confirm" ran it;
    so did a bare way of asking ("请问", "问一下"). A bare word may carry the
    question mark ("请问？", "please?", "好的？"): it asks leave, politeness or
    a repeat and states nothing more. A turn with any other word is a
    question and never one ("can I continue?").
    `acknowledgement_only` asks for an acknowledgement word as well; this
    holds for "please", "continue" and "请问" too.
    """
    tokens = _acknowledgement_tokens(text)
    return bool(tokens) and all(
        _QUESTION_MARK_END.sub("", word) in _WORDS_WITHOUT_ANSWER for word in tokens
    )


# A bare answer that states no reason: a refusal ("不", "不是", "no") or a
# non-answer ("不知道", "随便", "don't know"). "不行" is missing on purpose:
# "it does not work" is a reason as much as a refusal.
_NO_ANSWER_PHRASES = frozenset(
    {
        "不",
        "不是",
        "不对",
        "没有",
        "不知道",
        "不清楚",
        "随便",
        "无所谓",
        "都可以",
        "没原因",
        "no",
        "nope",
        "nah",
        "don't know",
        "dont know",
        "idk",
        "not sure",
        "no reason",
        "whatever",
        "any",
        "nothing",
        "none",
    }
)
# The bare English refusals among them.
_REFUSAL_WORDS = frozenset({"no", "nope", "nah"})


def _answer_words(text: str) -> list[str]:
    """The words of a turn that could state an answer.

    The acknowledgement words, the politeness and the words that ask to go
    on carry none. After a refusal an acknowledgement word carries as little
    as the politeness does, and the refusal is any of its words: with the
    English ones alone, "不，好的" was filed as the reason.
    """
    tokens = _acknowledgement_tokens(text.replace("’", "'"))
    bare_words = _ACKNOWLEDGEMENT_POLITENESS | _CONTINUATION_WORDS
    if len(tokens) > 1 and tokens[0] in _REFUSALS_BEFORE_WORDS:
        bare_words = bare_words | _ACKNOWLEDGEMENT_WORDS
    return [word for word in tokens if word not in bare_words]


def states_no_answer(text: str) -> bool:
    """Whether a turn only refuses to answer, or says it has no answer.

    The reason of a refund or a return has no floor ("不好吃" is a reason),
    so these words alone were filed as the reason of a staged write. The
    words are read as the acknowledgement ones are, so politeness beside
    them ("no thanks") and a particle ("不知道呢") change nothing. After a
    refusal the words that carry no answer change as little: "no, continue",
    "no, sure" and "不，好的" state no more than the refusal.
    """
    return " ".join(_answer_words(text)) in _NO_ANSWER_PHRASES


def states_refusal(text: str) -> bool:
    """Whether a turn is a refusal and nothing else ("nope", "nah", "不",
    "no, sure", "nope, thanks").

    The words are those that may stand before the decline words, with the
    words that carry no answer beside them. A turn that states no answer
    ("not sure", "不知道"), a reason of the item, and a decline, a cancel or
    a request beside the words are no bare refusal.
    """
    words = _answer_words(text)
    return bool(words) and all(word in _REFUSALS_BEFORE_WORDS for word in words)


def acknowledged_history_question(text: str) -> str:
    """The history question that follows an acknowledgement, or "".

    "好的。取消成功了吗" splits into two frames that are read alone: the
    word was a confirmation and the question beside it only context.
    """
    rest = acknowledgement_rest(text)
    return rest if rest and classify_speech_act(rest) == "historical" else ""


def cancel_command(text: str) -> bool:
    """Whether a turn holds the cancel command as a clause of its own."""
    return bool(_CANCEL_COMMAND.search(visible_text(text)))


_DECLINE_WORDS = frozenset(
    {
        "取消",
        "取消吧",
        "取消订单",
        "取消退款",
        "取消退货",
        "算了",
        "不了",
        "不办了",
        "cancel",
        "forget",
        "never",
        "mind",
    }
)
# What may stand before the decline words: the subject ("我不用了"), a lead
# ("那不用了", "我暂时不用了", "我先不用了") and an intensifier ("真的不用了",
# "我真的不需要了"). They change nothing.
_DECLINE_LEAD_WORDS = ("那", "那么", "还是", "暂时", "先")
_DECLINE_LEAD_PATTERN = "|".join(sorted(_DECLINE_LEAD_WORDS, key=len, reverse=True))
_DECLINE_SUBJECT = rf"(?:(?:我(?:们)?)?(?:{_DECLINE_LEAD_PATTERN})*(?:真的|确实|就是)?)"
# "不用了", "不要了", "不退了", "不要退款了": the customer no longer wants
# what is waiting for an answer.
_DECLINE_FORM = re.compile(
    r"^"
    + _DECLINE_SUBJECT
    + r"不(?:(?:用|要|需要|想|打算|申请|必)(?:退款|退货|换货|退|换|办|申请)?"
    r"|(?:退款|退货|换货|退|换|办|申请))了?$"
)
# English words of the same kind that say why the item is not wanted or
# needed: "no longer need it", "I don't want it anymore", "we don't need it
# anymore", "no longer". They name no request. Politeness may follow ("no
# longer need it, thanks").
_ITEM_REASON_EN = re.compile(
    r"^(?:i\s+|we\s+)?(?:(?:no\s+longer|do\s+not|don['’]t|dont)\s+(?:need|want)\s+"
    r"(?:it|this|that|them)(?:\s+anymore)?|no\s+longer)"
    r"(?:\s*,?\s*(?:thanks|thank\s+you))?$",
    re.IGNORECASE,
)
# What "never mind", "stop" and "don't do" may name: "it", "this", "that",
# "them", or the thing that is waiting with or without an article or "my"
# ("stop the refund", "never mind my order").
_EN_WITHDRAWN_THING = (
    r"(?:it|this|that|them"
    r"|(?:(?:the|my|this|that)\s+)?(?:refund|return|order|request|exchange|replacement))"
)
# English declines that name no reason of the item: "forget about it",
# "not anymore", "never mind", "stop", "don't bother", "leave it", "scratch
# that", "I changed my mind", "don't do it"; the thing that is waiting may
# follow "never mind", "stop" and "don't do". "skip it" may skip the question
# that is asked, so it is left out.
_DECLINE_FORM_EN = re.compile(
    r"^(?:forget\s+about\s+(?:it|this|that)|not\s+anymore"
    rf"|never\s?mind(?:\s+{_EN_WITHDRAWN_THING})?"
    r"|don['’]t\s+bother|scratch\s+that|leave\s+it|i\s+changed\s+my\s+mind"
    rf"|stop(?:\s+{_EN_WITHDRAWN_THING})?"
    rf"|(?:do\s+not|don['’]t)\s+do\s+{_EN_WITHDRAWN_THING})"
    r"(?:\s*,?\s*(?:thanks|thank\s+you))?$",
    re.IGNORECASE,
)
# Words of the decline form that say why the item is not wanted or needed.
# They are a reason as much when the reason is asked as when they stand
# beside the request ("退货 ORD1001，原因是不想要了"); at every other prompt
# they decline the task.
_ITEM_REASON = re.compile(r"^" + _DECLINE_SUBJECT + r"(?:不需要了|不要了|不想要了)$")
# An English acknowledgement or a word of politeness that introduces the
# words: "yes, forget about it", "sure, stop", "Yes. Stop.", "Please stop.",
# "Thanks, I changed my mind." One may follow the other ("yes, please, stop").
_EN_LEAD_WORDS = sorted(
    {word for word in _ACKNOWLEDGEMENT_WORDS if word.isascii()}
    | {"thank you", "thanks", "please", "pls"},
    key=len,
    reverse=True,
)
_EN_LEAD = re.compile(
    r"^(?:(?:" + "|".join(_EN_LEAD_WORDS) + f")[{_SEPARATORS}]+)+",
    re.IGNORECASE,
)
# The separator a turn ends with: "stop.", "I changed my mind!".
_TRAILING_SEPARATOR = re.compile(f"[{_SEPARATORS}]+$")
# "不取消" and "不要取消" say the opposite: what is waiting stays.
_DECLINE_KEEP = re.compile(r"^(?:先|暂时)?(?:不(?:要|用|想|必)?|别)取消$")
# A refusal may stand before the words ("no, forget it", "不，不要了", "no,
# 算了"). The bare refusal declines nothing.
_REFUSALS_BEFORE_WORDS = frozenset({*_REFUSAL_WORDS, "不", "不是", "不对"})
_DECLINE_FILLERS = frozenset({*_DECLINE_LEAD_WORDS, *_REFUSALS_BEFORE_WORDS})
_DECLINE_LEADS = re.compile(rf"^(?:{_DECLINE_LEAD_PATTERN})+")


# A refusal that introduces the words: "no, forget it", "No. stop.", "nope,
# never mind", "不，不要了". A stop or a space sets it off, except before
# "longer": "no longer need it" names a reason of the item and stays whole.
_REFUSAL_LEAD = re.compile(
    r"^(?:(?:nope|nah|no|不是|不对|不)(?:[,，;；.。!！~～]+|\s+(?!longer\b))\s*)+",
    re.IGNORECASE,
)


def _decline_body(text: str) -> str:
    """The turn without the acknowledgement, the word of politeness or the
    refusal it opens with ("Yes. Stop.", "Please stop.", "Thanks, I changed
    my mind.", "no, forget it") and the separator it ends with. The refusal
    and the other words may stand in either order ("no, please stop",
    "thanks, no, stop")."""
    content = visible_text(text).strip()
    for _ in range(2):
        content = _REFUSAL_LEAD.sub("", content, count=1)
        content = _EN_LEAD.sub("", content, count=1)
    return _TRAILING_SEPARATOR.sub("", content)


def decline_only(text: str) -> bool:
    """Whether a turn declines what is waiting and says nothing else.

    The decline words name no request, so the turn is no cancel frame either.
    A question, a request or "不取消" is not a decline.
    """
    content = visible_text(text).strip()
    if "?" in content or "？" in content:
        return False
    # "yes, forget about it", "sure, stop", "Please stop.", "Thanks, I changed
    # my mind.": the acknowledgement or the word of politeness introduces the
    # English words.
    body = _decline_body(text)
    if _DECLINE_FORM_EN.fullmatch(body) or _ITEM_REASON_EN.fullmatch(body):
        return True
    declining = False
    for token in _acknowledgement_tokens(content):
        # "那算了", "还是不用了": the lead belongs to the same word.
        word = _DECLINE_LEADS.sub("", token)
        if _DECLINE_KEEP.fullmatch(token) or _DECLINE_KEEP.fullmatch(word):
            return False
        if word in _DECLINE_WORDS or _DECLINE_FORM.fullmatch(word) or _ITEM_REASON.fullmatch(word):
            declining = True
        elif (
            word not in _ACK_ALLOWED and token not in _ACK_ALLOWED and token not in _DECLINE_FILLERS
        ):
            return False
    return declining


def answers_reason_prompt(text: str) -> bool:
    """Whether a turn is a reason of the item and nothing else.

    "不需要了" and "不要了" decline what is waiting at the confirmation
    prompt. At the reason prompt they are the answer: taken for a decline,
    the question stayed unanswered ("请问退货原因是什么？" — "不要了").
    The list is closed. Politeness beside the words ("不需要了，谢谢") and a
    particle ("不需要了呢") change nothing.
    """
    if _ITEM_REASON_EN.fullmatch(_decline_body(text)):
        return True
    # "那我不要了": the lead belongs to the same word.
    # "不，不要了", "不是，不需要了", "no, 不要了": the refusal before the words
    # is no part of the answer.
    words = [_DECLINE_LEADS.sub("", token) for token in _acknowledgement_tokens(text)]
    return any(_ITEM_REASON.fullmatch(word) for word in words) and all(
        _ITEM_REASON.fullmatch(word)
        or word in _ACKNOWLEDGEMENT_POLITENESS
        or word in _REFUSALS_BEFORE_WORDS
        for word in words
    )


def reason_answer_words(text: str) -> str | None:
    """The answer of the reason prompt without the refusal that introduces
    it, or ``None`` when the turn is no reason of the item.

    "不，不要了" → "不要了", "no, no longer need it" → "no longer need it",
    "No. I don't want it anymore" → "I don't want it anymore": at the stop
    of the refusal the stored reason had ended ("No"). Every other word
    stays as it was said ("yes, no longer need it", "那么我不需要了").
    """
    if not answers_reason_prompt(text):
        return None
    content = _REFUSAL_LEAD.sub("", visible_text(text).strip(), count=1)
    return _TRAILING_SEPARATOR.sub("", content)


# A clause of a turn ends at a comma, a sentence end or a line break.
_TURN_CLAUSE_END = re.compile(r"[,，;；。.!！?？\n]")

# What stands between "没" or "不是" and the cancel word: nothing, "说"
# (with or without "要"), or "要", "想", "打算", "准备" on their own.
_DENIED_BEFORE_CANCEL = r"(?:说(?:要|想|打算)?|要|想|打算|准备)?取消"

# A clause that says nothing is to be cancelled. The negation is written
# onto the word ("别取消", "我没说要取消", "取消不了") or stands before it
# inside the same clause ("don't cancel it", "It is not the refund I want
# to cancel"). After the word it negates something else ("cancel the order,
# not the refund") and does not match.
_CANCEL_DENIED = re.compile(
    rf"不(?:要|用|想|必|打算|准备)?取消|别取消|(?:没|没有){_DENIED_BEFORE_CANCEL}"
    rf"|不是{_DENIED_BEFORE_CANCEL}|取消不了|(?:不能|无法|没法)取消"
    r"|\b(?:not|never|no need to)\b[^,，;；。.!！?？\n]*\bcancel"
    r"|\b[a-z]+n['’]t\b[^,，;；。.!！?？\n]*\bcancel|\bwithout cancel",
    re.IGNORECASE,
)


# A question of the form "A不A" ("能不能取消", "需不需要取消") asks for the
# cancel. The "不" belongs to the question and says no denial.
_A_NOT_A_BEFORE_CANCEL = re.compile(r"([能可会行要需是])不(?=\1(?:要|以|可以|能|帮我)*取消)")


def denies_cancel(text: str) -> bool:
    """Whether the text says that nothing is to be cancelled.

    The cancel word alone ran the command: "我没说要取消" discarded the
    write the customer meant to keep. The forms are closed; one that is
    missing leaves the turn as read. A question of ability is no denial
    ("能不能取消"); the denial after it still is ("能不能不取消").
    """
    content = _A_NOT_A_BEFORE_CANCEL.sub("", visible_text(text))
    return bool(_CANCEL_DENIED.search(content))


def strip_denied_cancel(text: str) -> str:
    """The text without the clauses that say nothing is to be cancelled.

    "It is not the refund I want to cancel, track order ORD1001" leaves the
    lookup, "别取消，原因是损坏" the reason. A clause goes with the comma
    after it.
    """
    if not denies_cancel(text):
        return text
    parts = re.split(r"([,，;；。.!！?？\n])", text)
    kept: list[str] = []
    for index in range(0, len(parts), 2):
        if denies_cancel(parts[index]):
            continue
        kept.append(parts[index])
        if index + 1 < len(parts):
            kept.append(parts[index + 1])
    return "".join(kept).strip(" ,，;；.。!！?？\n")


# A cancel that is asked for. The clause is a closed form: a lead ("请",
# "麻烦", "我", "还是"), a modal ("能不能", "可以", "想"), the cancel word and
# what it names (the request, the return or the exchange, the order, with
# the order id or a word for what was named before), then a tail of
# agreement ("吗", "吧", "可以吗"). The cancel word may follow what it names,
# with the lead before it ("那退款可以取消吗"). "还" and "现在" may stand
# before the modal ("还能取消退款吗", "退款现在还能取消吗"), and "方便" asks as
# "可以" does ("方便取消退款吗", "取消退款方便吗").
_CANCEL_ASK_THING = (
    r"(?:(?:我的|我们的|这个|这笔|该|那个|那笔)?(?:退款|退货|订单|换货|退换货|退换)"
    r"|它|这个|那个)"
)
_CANCEL_ASK_MODAL = r"(?:可不可以|能不能|需不需要|可否|是否|需要|可以|能|会|想要|想|要|帮我|方便)"
_CANCEL_ASK_LEAD = r"(?:那|那么)?(?:(?:请问|请|麻烦你|麻烦|帮忙|帮我))?(?:我(?:们)?)?(?:还是)?"
_CANCEL_ASK_TAIL = (
    r"(?:(?:可以|行|能|好|方便)(?:吗|不|不行)?|(?:一下)?(?:吧|吗|么|呢)?)[?？。.!！~～\s]*"
)
# The order id as the slot patterns read it.
_CANCEL_ASK_ORDER = r"[A-Za-z]+\d{3,}[A-Za-z0-9]*"
_CANCEL_ASK_ORDER_THING = f"(?:{_CANCEL_ASK_ORDER})(?: ?的)? ?(?:{_CANCEL_ASK_THING})"
_CANCEL_ASK_THING_ORDER = f"(?:{_CANCEL_ASK_THING}) ?(?:{_CANCEL_ASK_ORDER})? ?"
# The cancel word first: "可以取消吗", "我想取消这个退款", "帮我取消 ORD1001 的退款".
_CANCEL_ASK_VERB_FIRST = re.compile(
    f"{_CANCEL_ASK_LEAD}(?:现在|还|也){{0,3}}(?:{_CANCEL_ASK_MODAL}){{0,2}}取消 ?(?:一下)? ?"
    f"(?:{_CANCEL_ASK_ORDER_THING}|{_CANCEL_ASK_THING_ORDER}|{_CANCEL_ASK_THING})?"
    f"{_CANCEL_ASK_TAIL}"
)
# What is cancelled first: "退款可以取消吗", "ORD1001 的退款能取消吗".
_CANCEL_ASK_THING_FIRST = re.compile(
    f"{_CANCEL_ASK_LEAD}(?:{_CANCEL_ASK_ORDER_THING}|{_CANCEL_ASK_THING_ORDER})"
    f"(?:我(?:们)?)?(?:现在|还|也){{0,3}}(?:我(?:们)?)?"
    f"(?:{_CANCEL_ASK_MODAL}){{0,2}}取消{_CANCEL_ASK_TAIL}"
)
_CANCEL_ASK_EN_MODAL = (
    r"(?:(?:can|could|would|may|will)\s+(?:i|you|we)\s+(?:(?:still|now)\s+)?"
    r"(?:(?:please|kindly)\s+)?"
    r"|(?:please|kindly)\s+(?:(?:can|could)\s+you\s+)?"
    r"|help\s+me\s+(?:to\s+)?|i\s+(?:want|would\s+like|'d\s+like|like)\s+to\s+"
    r"|is\s+it\s+(?:ok(?:ay)?|alright|fine|all\s+right)(?:\s+if\s+i|\s+to)\s+"
    r"|(?:would|will)\s+it\s+be\s+(?:ok(?:ay)?|alright|fine|all\s+right)\s+to\s+)"
)
_CANCEL_ASK_EN_THING = (
    r"(?:(?:the|my|this|that)\s+)?(?:refund|return|order|request|exchange|replacement"
    r"|it|them|this|that)"
)
_CANCEL_ASK_EN = re.compile(
    rf"(?:{_CANCEL_ASK_EN_MODAL})?cancel(?:\s+{_CANCEL_ASK_EN_THING})?"
    rf"(?:\s+for\s+(?:order\s+)?{_CANCEL_ASK_ORDER})?(?:\s+for\s+me)?"
    r"(?:\s+(?:please|instead|now|right\s+now)){0,2}[?？。.!！~～\s]*",
    re.IGNORECASE,
)
# Why the item is no longer wanted, which may lead to the question:
# "我不想退款了，可以取消吗". On its own it is no ask.
_CANCEL_ASK_NO_LONGER = re.compile(r"我(?:们)?不想(?:退款|退货|换货|办|申请)了?[?？。.!！~～\s]*")
# A tail on its own: "我想取消退款，可以吗".
_CANCEL_ASK_AGREEMENT = re.compile(_CANCEL_ASK_TAIL)
# The passive form asks the same: "can the refund be cancelled?". The form is
# closed: what follows the word names a manner ("would the refund be
# cancelled automatically"), which is a question about the cancel.
_CANCEL_ASK_EN_PASSIVE = re.compile(
    r"(?:can|could|would|will)\s+(?:(?:the|my|this|that)\s+)?"
    r"(?:refund|return|order|request|exchange|replacement|it|this|that)\s+"
    r"(?:still\s+)?be\s+cancel(?:l)?ed(?:\s+now|\s+for\s+me)?[?？。.!！~～\s]*",
    re.IGNORECASE,
)


def _is_cancel_ask(clause: str) -> bool:
    """Whether a clause on its own asks for the cancel."""
    return bool(
        _CANCEL_ASK_VERB_FIRST.fullmatch(clause)
        or _CANCEL_ASK_THING_FIRST.fullmatch(clause)
        or _CANCEL_ASK_EN.fullmatch(clause)
        or _CANCEL_ASK_EN_PASSIVE.fullmatch(clause)
    )


def asks_to_cancel(text: str) -> bool:
    """Whether the turn asks for the cancel and says nothing else.

    "can I cancel the refund?", "我可以取消这个退款吗" and "麻烦取消退款" name
    the thing that is waiting, and the rule leg read them as that thing: a
    staged write stayed armed behind the question, and the "确认" after the
    question ran it. At an open prompt the question was filed as the answer
    of the prompt. The question withdraws what is waiting.

    A clause that is an acknowledgement or politeness alone may lead, and so
    may the statement that the item is no longer wanted and a tail of
    agreement. Every other clause asks for the cancel. A question of how to
    cancel or of how long it takes is no ask ("怎么取消退款", "取消退款要多久"),
    and neither is one about the cancel itself ("取消退款要收费吗") or about
    the past ("取消退款了吗"). The passive form ("can the refund be cancelled?")
    is the ask. The forms are closed; one that is missing leaves the turn as
    read.
    """
    if denies_cancel(text):
        return False
    asked = False
    for clause in _TURN_CLAUSE_END.split(visible_text(text)):
        clause = clause.strip()
        if not clause:
            continue
        if (
            _introduces_control(clause)
            or _CANCEL_ASK_NO_LONGER.fullmatch(clause)
            or _CANCEL_ASK_AGREEMENT.fullmatch(clause)
        ):
            continue
        # The passive form carries the past participle ("can the refund be
        # cancelled?"): read as history, the ask was missed. Its modal makes it
        # the ask.
        passive = bool(_CANCEL_ASK_EN_PASSIVE.fullmatch(clause))
        if not _is_cancel_ask(clause) or (
            classify_speech_act(clause) == "historical" and not passive
        ):
            return False
        asked = True
    return asked


def leading_control(text: str) -> str:
    """The cancel command, the asked cancel or decline word the turn opens with, or "".

    "取消，退款 ORD1002" and "不用了，查一下 ORD1002 到哪了" begin with the
    clause that withdraws what is waiting. It is that clause only when it
    stands on its own: "不用了会怎么样" asks, "不取消" says the opposite and
    "取消成功了吗" is a question about the past. An acknowledgement or a word
    of politeness may introduce it ("好的，不用了", "谢谢，不用了", "yes,
    stop"). A later clause that
    says nothing is to be cancelled voids the word ("never mind, do not
    cancel it, just track order ORD1001"). A cancel that is asked for opens
    the turn the same way ("can I cancel it, track order ORD1002").
    """
    start = 0
    while True:
        boundary = _TURN_CLAUSE_END.search(text, start)
        head = text[start : boundary.start()] if boundary else text[start:]
        if (
            head
            and "?" not in head
            and "？" not in head
            and (
                decline_only(head)
                # A command is current; a mention of the past is not.
                or (cancel_command(head) and classify_speech_act(head) == "action")
                # A cancel the turn asks for ("can I cancel it, track order
                # ORD1002").
                or asks_to_cancel(head)
            )
        ):
            # The denial may sit in the clause itself ("do not cancel it,
            # just track order ORD1001") or in one after it.
            return "" if denies_cancel(text[start:]) else text[: start + len(head)]
        if not (boundary and _introduces_control(head)):
            return ""
        start = boundary.end()


def _introduces_control(clause: str) -> bool:
    """Whether a clause is an acknowledgement or a word of politeness alone,
    which may stand before the control: "好的，", "谢谢，", "Yes.", "Thanks,".
    """
    return acknowledgement_only(clause) or _politeness_only(_acknowledgement_tokens(clause))


# A question about the policy of the task that waits: its fee, process,
# difficulty, effect, what comes after it, its money, its place and its
# postage ("取消退款要收费吗", "退款流程是什么", "退货需要自己寄回吗", "does the
# refund cost anything?"). The rule leg reads the action word or the cancel
# word in it. The form is closed: the lead of the asked cancel, then the
# cancel word or the thing it names (the action, the return, the order, with
# its id), then one of the tails below. A form that is missing leaves the
# turn as read.
_POLICY_MODAL = (
    r"(?:是不是|是否|要不要|需不需要|会不会|能不能|可不可以|可以不可以|将|会|要|需要|得|可以|能"
    r"|一般|通常|大概|大约)"
)
_POLICY_PAY = r"(?:有|没有|收|扣|付|交|花|另收|额外收|额外付|额外要)"
_POLICY_ANY = r"(?:其他|其它|额外|别的|什么|任何)?"
_POLICY_TONE = r"(?:吗|么|呢|呀|啊|呗|不)?"
_POLICY_FEE_NOUN = r"(?:手续费|服务费|运费|邮费|费用|费|钱)"
_POLICY_FEE = (
    f"{_POLICY_MODAL}{_POLICY_PAY}?{_POLICY_ANY}{_POLICY_FEE_NOUN}(?:的)?{_POLICY_TONE}"
    f"|{_POLICY_PAY}{_POLICY_ANY}{_POLICY_FEE_NOUN}(?:的)?(?:吗|么|不)"
    f"|(?:{_POLICY_MODAL})?(?:收|扣|付|交|花)(?:多少|多少钱)(?:呀|啊|呢)?"
    rf"|{_POLICY_FEE_NOUN}(?:是|要|大概是|一般是|大概要)?"
    r"(?:多少|多少钱|几个点|百分之几)(?:呀|啊|呢)?"
    r"|(?:是不是|是否|是|完全|都|还|真的)?免费(?:的)?(?:吗|么|呀|啊|呢)?"
)
_POLICY_PROCESS = (
    r"(?:具体|整个|完整|详细|详细的|具体的)?(?:流程|步骤)"
    r"(?:是什么|是啥|是怎样的|是怎么样的|怎么样|是如何的|是怎样操作的|是怎么操作的|是怎样一个"
    r"|都有哪些|有哪些|长吗|多吗|复杂吗|麻烦吗|繁琐吗)?(?:呀|啊|呢)?"
    r"|(?:具体|都|有)?(?:有|有哪)(?:哪些|什么)(?:流程|步骤|手续|材料|要求|条件)(?:呀|啊|呢|吗)?"
    r"|(?:需要|要|得)(?:些什么|些什么|什么|哪些)"
    r"(?:手续|材料|流程|步骤|东西|证件|资料)?(?:呀|啊|呢|吗)?"
)
_POLICY_DIFFICULTY = (
    r"(?:很|是不是很|是不是|是不是特别|是不是太|特别|非常|太|真|真的|这么|那么|比较|挺)?"
    r"(?:麻烦|难|困难|复杂|繁琐|容易|简单|好办|难办|费事|费劲|快|慢|安全)"
    r"(?:吗|么|呀|啊|呢|不)?"
    r"|麻不麻烦|难不难|复不复杂|繁不繁琐|容不容易|简不简单|好不好办|好不好退|难不难办"
)
# What the effect touches: a few words, up to the end of the clause.
_POLICY_OBJECT = r"[^，,。；;？！?、\s]{0,8}?"
_POLICY_EFFECT = (
    r"(?:会|会不会|将|将要|是不是|是否|都|对|能|能不能|一般|通常)?"
    r"(?:有|会有|有没有|会带来|带来|造成|导致)?"
    r"(?:什么|哪些|别的|其他|其它|什么不良|任何)?"
    rf"(?:影响|后果|坏处|不利|风险|损失|副作用|处罚|违约金|罚金|记录)"
    f"{_POLICY_OBJECT}{_POLICY_TONE}"
    r"|会(?:怎么样|怎样|如何)(?:呀|啊|呢)?"
    r"|(?:有|会有|有没有)(?:什么|哪些)(?:条件|要求|限制|门槛)(?:吗|么|呢|呀|啊)?"
    r"|(?:有什么|有哪些|会不会有问题)(问题)?(?:吗|么|呢|呀|啊)?|有问题(?:吗|么|呢|呀|啊)"
)
_POLICY_AGAIN = (
    r"(?:之|以|过|然|随后)?后(?:我|我们|还|也|是不是|是否|能|可以){0,4}"
    r"(?:再|重新|再次|又)?(?:申请|退|退款|退货|换货|下单|买|购买|换)(?:一次|一遍)?"
    r"(?:吗|么|呢|呀|啊)?"
    r"|(?:还|也)(?:能|可以)?(?:再|重新|再次|又)?(?:申请|退|退款|退货|换货|下单|买|购买)"
    r"(?:一次)?(?:吗|么|呢|呀|啊)?"
)
_POLICY_MONEY = (
    r"(?:还|是不是|是否|能|可以|能不|可不可以|能不能|可以不可以|都能|都可以){0,4}"
    r"(?:退|拿到|拿回|返还|返回|赔偿|赔付|拿到手)"
    r"(?:全额|全款|多少钱|多少|全部|所有的|一半|多少比例|多少百分比|全款的多少)?"
    r"(?:吗|么|呢|呀|啊)?"
    r"|是(?:全额|全款|全额退款|原路退回|原路返还|原路返回|退到原支付方式|退到银行卡|退到支付宝"
    r"|退到微信|退现金|退余额)(?:吗|么|呢|呀|啊)?"
    r"|钱(?:会|能|可以)?(?:退|返还)?(?:到|去|回)(?:哪里|哪儿|哪|卡里|支付宝|微信|原卡|原账户)"
    r"(?:呀|啊|呢)?"
)
_POLICY_PLACE = (
    r"(?:要|需要|得|必须|是)?(?:在|去|到)(?:哪里|哪儿|什么地方|哪|哪个平台)"
    r"(?:办理|取消|退|操作|申请)?(?:呀|啊|呢|吗)?"
    r"|(?:能|可以|是不是能|是不是可以|可不可以|能不能|能不)"
    r"(?:在网上|在线|在手机上|在app上|在APP上|在App上|在网站上|在线上|自己|手动|找客服|让客服)"
    r"(?:取消|办理|退|操作|申请|退掉)(?:吗|么|呢|呀|啊)?"
    r"|(?:需要|必须|得|是不是要|要不要)本人(?:去|到场|到店|去店里|去网点|去现场|去柜台)"
    r"(?:办理|取消|退|申请)?(?:吗|么|呢|呀|啊)?"
)
_POLICY_SELF = (
    r"(?:需要|要|得|是不是要|是不是需要|必须|还得)(?:我)?(?:自己|本人|亲自)"
    r"(?:寄回|寄还|邮寄|寄|送回|邮回|付运费|承担运费|出运费|付钱|掏钱|去)(?:吗|么|呢|呀|啊)?"
)
_POLICY_TAIL = "|".join(
    f"(?:{part})"
    for part in (
        _POLICY_FEE,
        _POLICY_PROCESS,
        _POLICY_DIFFICULTY,
        _POLICY_EFFECT,
        _POLICY_AGAIN,
        _POLICY_MONEY,
        _POLICY_PLACE,
        _POLICY_SELF,
    )
)
_POLICY_END = r"[?？。.!！~～\s]*"
# The thing the question is about: the order with the action, the action with
# the order, the action or the order on its own.
_POLICY_TARGET = (
    f"(?:{_CANCEL_ASK_ORDER_THING}|{_CANCEL_ASK_THING_ORDER}|{_CANCEL_ASK_THING}"
    f"|{_CANCEL_ASK_ORDER})"
)
_POLICY_AFTER = r"(?:的|的话|时|的时候|以后|之后|后)? ?"
# The cancel word first: "取消退款要收费吗", "取消 ORD1001 的退款要收费吗".
_POLICY_CANCEL_FIRST = re.compile(
    f"{_CANCEL_ASK_LEAD}(?:现在|还|也){{0,3}}(?:取消|取消了|取消掉|取消过) ?(?:一下)? ?"
    f"(?:{_POLICY_TARGET})?{_POLICY_AFTER}(?:{_POLICY_TAIL}){_POLICY_END}"
)
# What is cancelled comes first: "退款取消了要收费吗", "退款取消后还能再申请吗".
_POLICY_THING_FIRST = re.compile(
    f"{_CANCEL_ASK_LEAD}{_POLICY_TARGET}(?: ?的)?"
    r"(?:取消|取消了|取消掉|取消后|取消以后|取消之后|取消的话|取消的|取消了以后|取消以后)"
    f"(?:的|的话)? ?(?:{_POLICY_TAIL}){_POLICY_END}"
)
# The action itself: "退款要收费吗", "退货需要自己寄回吗".
_POLICY_ACTION = re.compile(
    f"{_CANCEL_ASK_LEAD}{_CANCEL_ASK_THING}{_POLICY_AFTER}(?:{_POLICY_TAIL}){_POLICY_END}"
)
_POLICY_EN_THING = (
    r"(?:(?:the|my|this|that)\s+)?"
    r"(?:refund\w*|return\w*|exchange\w*|cancel\w*|order\w*|it|them|this|that|request\w*)"
)
# A question in English opens with one of these, names the thing, and holds a
# word of the policy. Each scan of the clause is capped. What opens the turn
# before it is taken off by "_task_policy_reading".
_POLICY_EN_FRAME = (
    r"(?:is|are|was|were|do|does|did|will|would|can|could|shall|should|may|might"
    r"|what|how|where)\b"
)
_POLICY_EN_WORD = (
    r"\b(?:fee\w*|charge\w*|cost\w*|penalt\w+|deduct\w*|withh(?:eld|old)|difficult|hard"
    r"|easy|complicated|complex|affect\w*|impact\w*|risk\w*|consequence\w*|downside"
    r"|disadvantage|side effects?|hurt\w*|harm\w*|reapply)\b"
    r"|\b(?:how much|how many|how long|how fast|how soon|does it take)\b"
    r"|\bwhere (?:can|do|did|could|would|should) (?:i|we|you)\b"
    r"|\b(?:is|are) (?:it|that|(?:cancelling|canceling|cancel) (?:the |my |this |that )?"
    r"(?:refund|return|order|request|it)? ?|(?:the|my|this|that) (?:refund|return|cancellation)"
    r"|cancel) (?:still )?(?:free|possible|allowed|necessary|required)\b"
    r"|\b(?:for free|free of charge|am i allowed|do i (?:need|have) to|must (?:i|we)"
    r"|is it necessary)\b"
    r"|\b(?:need|have) to pay\b"
    r"|\bpay (?:a fee|anything|for the (?:return|shipping|label|postage))\b"
    r"|\b(?:what|which) (?:is|are|does) (?:the |a |an |your |my |)?"
    r"(?:(?:refund|return|cancellation|exchange) )?(?:process|procedure|steps?|polic(?:y|ies)"
    r"|rules?|conditions?)\b"
    r"|\b(?:process|procedure|steps?) (?:for|to|of|involved)\b"
    r"|\bhappens? (?:if|when)\b|\b(?:will|would) happen\b|\bwould be the (?:result|outcome)\b"
    r"|\bapply again\b|\breapply\b|\b(?:another|a second) refund\b|\brefund (?:again|later)\b"
    r"|\bcredit score\b|\bon my record\b"
    r"|\b(?:affect|hurt|harm) my (?:credit|account|record|score)\b"
    r"|\b(?:get|be) (?:blocked|blacklisted|banned|suspended)\b"
    r"|\baccount (?:be )?(?:blocked|banned|suspended)\b"
    r"|\b(?:later|tomorrow|in (?:a|one|few|couple of) (?:day|days|week|weeks))\b"
)
_POLICY_EN = re.compile(
    rf"(?={_POLICY_EN_FRAME})(?=[^.?!\n]{{0,120}}\b{_POLICY_EN_THING})"
    rf"(?=[^.?!\n]{{0,120}}(?:{_POLICY_EN_WORD}))"
    r"[^.?!\n]{0,120}[?？.!！~～\s]*",
    re.IGNORECASE,
)


def _is_policy_question(clause: str) -> bool:
    """Whether a clause on its own asks about the policy of the task."""
    return bool(
        _POLICY_CANCEL_FIRST.fullmatch(clause)
        or _POLICY_THING_FIRST.fullmatch(clause)
        or _POLICY_ACTION.fullmatch(clause)
        or _POLICY_EN.fullmatch(clause)
    )


# A filler opens a turn and carries nothing ("well, is there a cancellation
# fee?", "那么，退款要收费吗", "对了，退款要收费吗"). The list is closed.
_POLICY_FILLER = frozenset({"well", "um", "uh", "hmm", "so", "那么", "那个", "对了"})
# What is taken off the start of a clause before the clause is read: the
# acknowledgement words, the words of politeness and the fillers of English
# written without their comma ("okay is there a cancellation fee?", "so is
# there a cancellation fee?"), and a word that only introduces the question
# ("请问，退款流程是什么", "不好意思，取消退款要收费吗", "excuse me, is there a
# cancellation fee?"). Read alone, that word hid the question from the
# grammar: the turn opened the task the question names, or cancelled. The
# words of the lead are closed: the ways of asking and the apology before the
# question. A word of Chinese is taken off at the end of its clause or before
# a space only. A greeting is no lead ("你好，退款流程是什么"). The ways of
# asking in Chinese are the one list of the intent module.
_POLICY_ENGLISH_LEAD = (
    r"(?:okay|ok|yes|yeah|yep|sure|please|pls|thanks|well|um|uh|hmm|so|then|and|also|too"
    r"|excuse me|may i ask|can i ask|could i ask|i['’]d like to ask|i would like to ask"
    r"|i want to ask|i was wondering|just wondering|quick question"
    r"|sorry to bother you|sorry|pardon me)\b[:：]?\s*"
)
_POLICY_GLUED_LEAD = re.compile(
    _POLICY_ENGLISH_LEAD + r"|(?:" + "|".join(WAYS_OF_ASKING) + r")(?![一-鿿])\s*",
    re.IGNORECASE,
)


# The ends of a clause, kept with the clause they end ("_question_clauses").
_TURN_CLAUSE_PARTS = re.compile(r"([,，;；。.!！?？\n])")


def _question_clauses(text: str) -> tuple[list[str], bool] | None:
    """The clauses of a turn that asks about the policy of the task and
    whether an acknowledgement opens the turn.

    A clause of politeness alone or of a filler alone is passed over. A clause
    that is an acknowledgement alone is passed over too and remembered: the
    turn is then the acknowledgement's as well ("好的，取消退款要收费吗",
    "yes; is there a cancellation fee?"). The word that only introduces the
    question is taken off ("_POLICY_GLUED_LEAD"). None when any other clause
    of the turn is not the question. A clause that is kept comes with the end
    it was given ("is there a cancellation fee?").
    """
    if asks_to_cancel(text):
        return None
    parts = _TURN_CLAUSE_PARTS.split(visible_text(text))
    questions: list[str] = []
    acknowledged = False
    for index in range(0, len(parts), 2):
        clause = parts[index].strip()
        for _ in range(3):
            lead = _POLICY_GLUED_LEAD.match(clause)
            if not lead:
                break
            word = lead.group(0).strip().lower()
            acknowledged = acknowledged or word in _ACKNOWLEDGEMENT_WORDS
            clause = clause[lead.end() :].lstrip()
        if not clause:
            continue
        tokens = _acknowledgement_tokens(clause)
        if _politeness_only(tokens) or (
            bool(tokens) and all(word in _POLICY_FILLER for word in tokens)
        ):
            continue
        if acknowledgement_only(clause):
            acknowledged = True
            continue
        if not _is_policy_question(clause):
            return None
        questions.append(clause + (parts[index + 1] if index + 1 < len(parts) else ""))
    return questions, acknowledged


def _task_policy_reading(text: str) -> tuple[bool, bool]:
    """Whether the turn asks about the policy of the task and whether an
    acknowledgement opens it ("_question_clauses").
    """
    clauses = _question_clauses(text)
    if clauses is None:
        return False, False
    return bool(clauses[0]), clauses[1]


def asks_task_policy(text: str) -> bool:
    """Whether the whole turn asks about the policy of the task.

    Every clause of the turn but a word of politeness, a filler or a word that
    only introduces the question asks about the fee, the process, the effect,
    the time after, the money or the place of the task or
    of its cancel ("取消退款要收费吗", "退款流程是什么", "does the refund cost
    anything?"). A cancel that is asked for is none, and neither is a turn
    that says anything else: a request, an order, a statement, or an
    acknowledgement before the question ("acknowledged_task_policy"). The
    forms are closed; one that is missing leaves the turn as read.
    """
    asked, acknowledged = _task_policy_reading(text)
    return asked and not acknowledged


def acknowledged_task_policy(text: str) -> bool:
    """Whether an acknowledgement opens a turn that asks about the policy of the task.

    The question is the one of "asks_task_policy". Before it stands the word
    that answers a prompt ("好的，取消退款要收费吗", "yes; is there a cancellation
    fee?"). A word of politeness alone or a filler alone opens nothing.
    """
    asked, acknowledged = _task_policy_reading(text)
    return asked and acknowledged


# An end that hung between the question and a word of politeness after it.
_OPEN_END = re.compile(r"[,，;；\s]+$")


def policy_question_text(text: str) -> str:
    """The question of a turn that asks about the policy of the task, as the
    knowledge lane is asked for it.

    The words that only introduce the question are left out: the
    acknowledgement before it ("好的，取消退款要收费吗"), the politeness and
    the fillers ("please, is there a cancellation fee?", "那么，退款要收费吗")
    and the word of asking or of apology ("请问，退款流程是什么", "excuse
    me, is there a cancellation fee?"). They open the turn and are no part of
    what is asked. The question keeps the end it was given ("is there a
    cancellation fee?"), and so does each sentence of a turn that asks two
    ("请问，退款流程是什么？取消退款要收费吗"). A turn that is no such
    question is given back as typed.
    """
    clauses = _question_clauses(text)
    if clauses is None or not clauses[0]:
        return text
    asked = clauses[0][0]
    for piece in clauses[0][1:]:
        # The space the customer left after the end of a sentence stays.
        asked += (" " if asked.endswith(("?", ".", "!")) else "") + piece
    return _OPEN_END.sub("", asked).strip() or text


# A cancel command that names what it withdraws: "cancel the refund",
# "please cancel my order". A clause with other words asks or says
# something else ("取消可以吗", "cancel the order or not").
_CANCEL_TAIL = re.compile(
    r"(?:please\s+|kindly\s+)?cancel(?:\s+(?:the|my|this|that))?"
    r"(?:\s+(?:refund|return|order|request|exchange|replacement|it|them))?(?:\s+please)?",
    re.IGNORECASE,
)


def _closes_with_control(clause: str) -> bool:
    """Whether a clause on its own is the cancel command or a decline word."""
    content = visible_text(clause).strip()
    return decline_only(content) or bool(_CANCEL_TAIL.fullmatch(content))


def _politeness_only(tokens: list[str]) -> bool:
    """Whether a clause holds politeness or a joiner and no other word."""
    return (
        bool(tokens)
        and all(word in _ACK_ALLOWED for word in tokens)
        and not any(word in _ACKNOWLEDGEMENT_WORDS for word in tokens)
    )


def trailing_control(text: str) -> str:
    """The cancel command or decline word the turn closes with, or "".

    "我退货了，取消" and "I already returned it, cancel the refund" end with
    the clause that withdraws what is waiting; what stands before it says
    what was done before. It is that clause only when it stands on its own
    at the end: "我退货了，取消了吗" asks about the past and "我退货了，
    查一下 ORD1001" closes with a request. A sentence end or a politeness
    word ("取消，谢谢") may follow it.
    """
    for clause in reversed(_TURN_CLAUSE_END.split(text)):
        clause = clause.strip()
        if not clause:
            continue
        # Politeness and nothing else ("取消，谢谢", "cancel it, thanks").
        if _politeness_only(_acknowledgement_tokens(clause)):
            continue
        return clause if _closes_with_control(clause) else ""
    return ""


# Words that can stand beside an order in an answer and state nothing:
# a pronoun, a demonstrative, politeness ("我的订单是 ORD1002", "it is ORD1002").
_ANSWER_FILLER = re.compile(r"我们|我|这个|这|那个|那|它|就|\b(?:it|this|that|please)\b")


def order_answer_only(text: str) -> bool:
    """Whether a turn only names an order, as an answer to "which order?".

    ``is_order_reference_only`` counts the words beside the order, so one
    request verb beside it ("track order ORD1002") still passes, and the
    list of request openers does not hold every verb ("complain ORD1002").
    A verb states a new request for the order, not an answer to the task
    that is waiting for an order of its own, so none may remain.
    """
    from app.services.slot_filling.slot_types import names_an_order_alone

    return names_an_order_alone(_ANSWER_FILLER.sub(" ", text))


def admit_request(intent: str, speech_act: str, span: str, *, degraded: bool = False) -> str:
    """Admission verdict for one request frame: task | clarify_* | knowledge.

    Reads and knowledge intents stay permissive (idempotent, low cost).
    A write task additionally requires current-action evidence: a plain
    action verdict (strict imperative when detection is degraded), never a
    history mention, an unverified condition or an option comparison.
    """
    if intent == "confirm" and speech_act != "action":
        # "好的，取消成功了吗": the word belongs to a question about the
        # past. It is not the "确认" that runs a waiting write.
        return {
            "historical": "clarify_history",
            "informational": "knowledge",
            "conditional": "clarify_condition",
        }.get(speech_act, "clarify_alternative")
    if speech_act == "historical" and intent in TASK_INTENTS | WRITE_INTENTS:
        return "clarify_history"
    if speech_act == "informational" and intent in TASK_INTENTS | WRITE_INTENTS:
        return "knowledge"
    if intent not in WRITE_INTENTS:
        return "task"
    if speech_act == "action":
        if degraded and not _STRICT_IMPERATIVE.match(span.strip()):
            return "clarify_degraded"
        return "task"
    if speech_act == "conditional":
        return "clarify_condition"
    if speech_act == "historical":
        return "clarify_history"
    return "clarify_alternative"


def normalize_admission(detection: dict[str, Any], message: str) -> dict[str, Any]:
    """Apply the same admission contract before overrides, slots and queues.

    Knowledge frames use the existing guarded FAQ lane. Historical frames
    are context, not executable slot answers. Deferred clarification frames
    retain their source evidence and are served after current requests.
    """
    frames = [
        {
            "intent": detection["intent"],
            "confidence": detection["confidence"],
            "query": detection.get("primary_query") or message,
            "speech_act": detection.get("speech_act", "action"),
            "entity_index": detection.get("entity_index", 0),
        },
        *detection["co_detected"],
    ]
    accepted: list[dict[str, Any]] = []
    clarifications: list[dict[str, Any]] = []
    for frame in frames:
        verdict = admit_request(
            frame["intent"],
            frame.get("speech_act", "action"),
            frame.get("query", ""),
            degraded=bool(detection.get("degraded")),
        )
        if verdict == "knowledge":
            accepted.append({**frame, "intent": "faq", "entity_index": 0})
        elif verdict == "task":
            accepted.append(frame)
        else:
            clarifications.append({**frame, "admission_verdict": verdict})
    # A history-only turn asks what is wanted; a history accompanying a
    # current request adds context but no additional prompt or task.
    if accepted:
        clarifications = [f for f in clarifications if f["admission_verdict"] != "clarify_history"]
    ordered = accepted + clarifications
    first, *rest = ordered
    return {
        **detection,
        "intent": first["intent"],
        "confidence": first["confidence"],
        "primary_query": first.get("query", ""),
        "speech_act": first.get("speech_act", "action"),
        "entity_index": first.get("entity_index", 0),
        "admission_verdict": first.get("admission_verdict", "task"),
        "co_detected": rest,
    }


def _refers_back(intent: str, span: str) -> bool:
    """Whether a span without an order refers to the order named before it."""
    text = visible_text(span)
    if _ANAPHORIC_TARGET.search(text):
        return True
    return (
        intent in READ_INTENTS and not _OTHER_TARGET.search(text) and bool(_READ_CUE.search(text))
    )


def inherited_order_id(intent: str, span: str, original: str) -> str:
    """Resolve a target left to an earlier clause to the one order named there.

    Only an order-scoped task whose own span names no order can inherit, and
    only when that span refers back: by a pronoun, or, for a read, by leaving
    the target out ("不退款 ORD1001，查一下到哪了"). A reference points back, so
    its order must be named earlier in the message. An order named later
    belongs to the request that names it: "refund it because damaged; also
    track order ORD1002" leaves the refund's order open. Zero or two candidates
    stay unresolved: the order is asked about, never guessed.
    """
    from app.services.slot_filling.slot_types import find_order_ids

    if intent not in ORDER_SCOPED_INTENTS or not original or original == span:
        return ""
    if find_order_ids(span) or not _refers_back(intent, span):
        return ""
    start = original.find(span)
    orders = find_order_ids(original[:start]) if start > 0 else []
    return orders[0] if len(orders) == 1 else ""


def bind_inherited_order(
    intent: str, span: str, original: str, slots: dict[str, Any]
) -> dict[str, Any]:
    """Return a frame's slots with its pronominal target resolved.

    A slot the frame already holds always wins; an inherited target only
    fills an absent ``order_id``.
    """
    inherited = "" if "order_id" in slots else inherited_order_id(intent, span, original)
    return {**slots, "order_id": inherited} if inherited else slots


def bind_conditional_read(
    intent: str, span: str, speech_act: str, slots: dict[str, Any]
) -> dict[str, Any]:
    """Return a read's slots with the order its request clause names.

    A conditional read runs at once, so its order is the one the request asks
    about. When a condition and its request each name an order, that order
    replaces the slot value, which slot extraction took from the condition's
    half of the span. A write keeps its slots: it waits for the check of its
    condition, and nothing of it runs now.
    """
    if speech_act != "conditional" or intent not in READ_INTENTS:
        return slots
    clause = conditional_request_clause(span)
    if clause == span:
        return slots
    from app.services.slot_filling.slot_types import find_order_ids

    orders = find_order_ids(clause)
    return {**slots, "order_id": orders[0]} if orders else slots


def bind_frame_order(
    state: DialogueState, intent: str, span: str, slots: dict[str, Any]
) -> dict[str, Any]:
    """Bind the target of a request detected from the current message.

    A conditional read takes the order its request clause names. A
    pronominal target is resolved within the limits below.

    An answer to a slot prompt borrows the interrupted task's intent, and its
    pronouns may refer to earlier dialogue: nothing is inherited there. A
    queued request dispatched without a fresh detection borrows nothing
    either: its target was settled when it was enqueued, and the message of
    the dispatching turn may answer another request's order prompt.
    """
    detection = state.get("request_detection") or {}
    if detection.get("intent") != intent:
        return slots
    slots = bind_conditional_read(intent, span, detection.get("speech_act", "action"), slots)
    return bind_inherited_order(intent, span, state.get("multi_intent_original_message", ""), slots)


def pack_detection(detection: Any) -> dict[str, Any]:
    """Keep checkpoint values primitive, including compatibility detector fakes."""
    return {
        "intent": detection.primary.intent.value,
        "confidence": detection.primary.confidence,
        "primary_query": getattr(detection, "primary_query", "") or "",
        "speech_act": getattr(detection, "speech_act", "action") or "action",
        "entity_index": getattr(detection, "entity_index", 0) or 0,
        "degraded": bool((getattr(detection.primary, "metadata", None) or {}).get("fallback")),
        "co_detected": [
            {
                "intent": item.intent.value,
                "confidence": item.confidence,
                "query": getattr(item, "query", "") or "",
                "speech_act": getattr(item, "speech_act", "action") or "action",
                "entity_index": getattr(item, "entity_index", 0) or 0,
            }
            for item in detection.co_detected
        ],
    }


def make_request_policy(
    state: DialogueState, *, read_only: bool = False, request_id: str = ""
) -> dict[str, Any]:
    """Mint server-owned authority without changing the scheduler's membership."""
    return {
        "version": 1,
        "request_id": request_id or state.get("active_request_id") or uuid4().hex,
        "mode": "read_only" if read_only else "normal",
        "user_id": state.get("user_id"),
        "intents": ["query_order"] if read_only else [],
        "target_order_id": None,
    }


def valid_request_policy(policy: Any) -> bool:
    """Validate persisted primitives; a malformed scope is never a normal scope."""
    if not isinstance(policy, dict):
        return False
    user = policy.get("user_id")
    target = policy.get("target_order_id")
    return (
        type(policy.get("version")) is int
        and policy["version"] == 1
        and isinstance(policy.get("request_id"), str)
        and bool(policy["request_id"])
        and "user_id" in policy
        and (user is None or type(user) is int)
        and "target_order_id" in policy
        and (target is None or isinstance(target, str) and bool(target))
        and (
            policy.get("mode") == "read_only"
            and policy.get("intents") == ["query_order"]
            or policy.get("mode") == "normal"
            and policy.get("intents") == []
            and target is None
        )
    )


def policy_fields(frame: Mapping[str, Any]) -> dict[str, Any]:
    """Move permission and its independent presence marker with task progress."""
    return {
        "request_policy": frame.get("request_policy"),
        "request_policy_required": frame.get("request_policy_required", False),
    }


def policy_denies(
    state: DialogueState,
    intent: str,
    args: dict[str, Any],
    *,
    executing: bool = False,
    agent: bool = False,
) -> bool:
    """Complete mediation for task/user/intent/target, including legacy absence."""
    policy = state.get("request_policy")
    if policy is None:
        return state.get("request_policy_required", False) is not False
    if not valid_request_policy(policy):
        return True
    if policy["user_id"] != state.get("user_id"):
        return True
    owner = state.get("active_request_id")
    if owner and owner != policy["request_id"]:
        return True
    if policy["mode"] == "normal":
        return False
    if agent or intent != "query_order":
        return True
    target = policy["target_order_id"]
    return bool(
        executing
        and (not target or args.get("order_id") != target)
        or target
        and args.get("order_id")
        and args["order_id"] != target
    )


def discard_queue(state: DialogueState) -> dict[str, Any]:
    """Remove queued requests without changing interrupted-task lifecycle."""
    stack = state.get("state_stack") or []
    kept = [item for item in stack if item.get("queued_from") != "multi_intent"]
    return {"state_stack": kept} if len(kept) != len(stack) else {}


def terminate_queue(state: DialogueState) -> dict[str, Any]:
    """Invalidate a failed/expired chain instead of resuming it on a later answer."""
    cleanup = {
        "request_policy": None,
        "request_policy_required": False,
        "pending_admission_request": None,
    }
    if not state.get("multi_intent_turn"):
        return cleanup
    return {
        **cleanup,
        **discard_queue(state),
        "active_request_id": "",
        "active_request_query": "",
        "multi_intent_stop": True,
        "filled_slots": {},
        "pending_slots": [],
    }


def pop_queued(stack: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """FIFO among queue entries, independent of LIFO suspended tasks."""
    for index, item in enumerate(stack):
        if item.get("queued_from") == "multi_intent":
            return item, [*stack[:index], *stack[index + 1 :]]
    return None, list(stack)


def pop_resumable_frame(
    stack: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Resume interrupted work only; a bare affirmative never eats a queue entry.

    Queue entries are dispatched exclusively by the completion boundary
    (FIFO). Popping one here would acknowledge a request without serving
    it, so the most recent non-queue frame is restored instead and queued
    work stays untouched.
    """
    for index in range(len(stack) - 1, -1, -1):
        if stack[index].get("queued_from") != "multi_intent":
            return stack[index], [*stack[:index], *stack[index + 1 :]]
    return None, list(stack)


def enqueue_requests(state: DialogueState, detection: Any) -> dict[str, Any]:
    """Append at most two requests in detector order; report every overflow.

    Missing secondary subqueries are not executable: replaying the entire
    compound message risks extracting another order's slots. Report them as
    unqueued rather than inventing a split or silently dropping the request.
    """
    packed = detection if isinstance(detection, dict) else pack_detection(detection)
    degraded = bool(packed.get("degraded"))
    candidates: list[dict[str, Any]] = []
    for item in packed["co_detected"]:
        verdict = item.get("admission_verdict") or admit_request(
            item["intent"],
            item.get("speech_act", "action"),
            item.get("query", ""),
            degraded=degraded,
        )
        if verdict == "knowledge":
            candidates.append({**item, "intent": "faq", "entity_index": 0})
        elif verdict.startswith("clarify_"):
            if verdict != "clarify_history":
                candidates.append({**item, "admission_verdict": verdict})
        elif item["intent"] in QUEUEABLE_INTENTS:
            candidates.append(item)
    primary_query = packed["primary_query"]
    # Filtering negated/quoted/superseded clauses can leave one accepted
    # request. Its source span must still own slot extraction and output
    # restoration even when there is no secondary work to queue.
    isolated_primary = bool(primary_query and primary_query != state.get("message", ""))
    if not candidates and not isolated_primary:
        return {"entity_index": packed.get("entity_index", 0)}
    stack = list(state.get("state_stack") or [])
    count = sum(item.get("queued_from") == "multi_intent" for item in stack)
    overflow = list(state.get("multi_intent_overflow") or [])
    # Queue entries can be dispatched on a later turn, when the original
    # message is no longer on the state; resolve their target now.
    original = state.get("message", "")
    for candidate in candidates:
        query = candidate["query"]
        if count >= MULTI_INTENT_QUEUE_CAP or not query:
            overflow.append(query or candidate["intent"])
            continue
        request_id = uuid4().hex
        # A clarification frame is served as a fixed prompt; a target on it
        # would only sit unused in the state.
        filled = (
            {}
            if candidate.get("admission_verdict")
            else bind_conditional_read(
                candidate["intent"],
                query,
                candidate.get("speech_act", "action"),
                bind_inherited_order(candidate["intent"], query, original, {}),
            )
        )
        stack.append(
            {
                "request_policy": make_request_policy(state, request_id=request_id),
                "request_policy_required": True,
                "intent": candidate["intent"],
                "confidence": candidate["confidence"],
                "queued_from": "multi_intent",
                "request_id": request_id,
                "query": query,
                "speech_act": candidate.get("speech_act", "action"),
                "entity_index": candidate.get("entity_index", 0),
                "admission_verdict": candidate.get("admission_verdict", ""),
                "filled_slots": filled,
                "pending_slots": [],
            }
        )
        count += 1
    return {
        "state_stack": stack,
        "multi_intent_turn": True,
        "multi_intent_original_message": state.get("message", ""),
        "multi_intent_overflow": overflow,
        "shared_cache_blocked": True,
        "active_request_id": state.get("active_request_id")
        or (state.get("request_policy") or {}).get("request_id")
        or uuid4().hex,
        "active_request_query": packed["primary_query"] or state.get("message", ""),
        "entity_index": packed.get("entity_index", 0),
        "message": packed["primary_query"] or state.get("message", ""),
    }


def queue_requests_with_cancel(
    state: DialogueState, detection: Mapping[str, Any], control: str
) -> dict[str, Any]:
    """Queue the requests made after a cancel or a denial; they follow its reply.

    "取消。退款 ORD1002，原因是损坏" and "yes, cancel it and refund order ORD1002"
    answered the cancel and dropped the refund asked for after it. A request
    made before the control word is retracted by it, as before, and so is one
    whose place on the turn is unknown (a span the message does not hold).
    What was queued before the turn is discarded by the control word.
    """
    pieces = [item for item in detection["co_detected"] if item.get("query")]
    if not pieces:
        return {}
    message = state.get("message", "")
    commands = [detection.get("primary_query") or ""] if detection["intent"] == control else []
    commands += [
        item.get("query") or ""
        for item in detection["co_detected"]
        if item.get("intent") in {"cancel", "deny"} and not item.get("admission_verdict")
    ]
    starts = [message.find(span) for span in commands if span]
    if not starts or min(starts) < 0:
        return {}
    # The last control word on the turn decides. A request asked twice counts
    # once it is asked after it.
    last = max(starts)
    kept = [
        item
        for item in pieces
        if item.get("intent") not in {"cancel", "deny"}
        and message.find(item["query"], last + 1) >= 0
    ]
    if not kept:
        return {}
    stack = discard_queue(state).get("state_stack", state.get("state_stack") or [])
    enqueued = enqueue_requests({**state, "state_stack": stack}, {**detection, "co_detected": kept})
    if len(enqueued.get("state_stack") or stack) == len(stack):
        return {}
    return {**enqueued, "multi_intent_stop": False, "cancel_with_requests": True}


def _serves_request(frame: Mapping[str, Any]) -> bool:
    verdict = frame.get("admission_verdict")
    if verdict:
        # A clarification is asked after the cancel reply. A mention of the
        # past adds nothing to do.
        return bool(verdict != "clarify_history")
    return frame["intent"] in QUEUEABLE_INTENTS


def holds_request(detection: Mapping[str, Any]) -> bool:
    """Whether a detection's first frame or one of its co pieces is a request to serve."""
    return any(_serves_request(frame) for frame in (detection, *detection["co_detected"]))


def states_only_history(detection: Mapping[str, Any]) -> bool:
    """Whether every frame of a detection only states what was done before."""
    return all(
        frame.get("admission_verdict") == "clarify_history"
        for frame in (detection, *detection["co_detected"])
    )


def cancel_frame_with_rest(lead: str, rest: Mapping[str, Any]) -> dict[str, Any]:
    """The cancel frame of a turn's opening control clause, the rest as its requests.

    "不用了，退款 ORD1002，原因是损坏": the clause cancels what is waiting and
    the rest of the turn, read on its own, supplies the requests that follow
    its reply. "{}" when the rest holds no request of its own (an answer to a
    slot, a greeting) or a control request: the turn is read as detected.
    """
    controls = META_INTENTS | {"handoff"}
    frames = [
        {
            key: value
            for key, value in {
                "intent": rest["intent"],
                "confidence": rest["confidence"],
                "query": rest.get("primary_query", ""),
                "speech_act": rest.get("speech_act", "action"),
                "entity_index": rest.get("entity_index", 0),
                "admission_verdict": (
                    rest["admission_verdict"]
                    if rest.get("admission_verdict", "task") != "task"
                    else None
                ),
            }.items()
            if value is not None
        },
        *rest["co_detected"],
    ]
    if rest["intent"] in controls or any(item["intent"] in controls for item in frames[1:]):
        return {}
    if not any(_serves_request(frame) for frame in frames):
        return {}
    return {
        **rest,
        "intent": "cancel",
        "confidence": 1.0,
        "primary_query": lead,
        "speech_act": "action",
        "admission_verdict": "task",
        "co_detected": frames,
    }


def aggregate_outputs(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Join already gated answers without asking a model to rewrite outcomes."""
    answers: list[str] = []
    shown: set[str] = set()
    for output in outputs:
        response = output["response"]
        if not response:
            continue
        # Two questions can select the same public FAQ. Collapse only its
        # repeated copy, preserving every tool outcome and source snapshot.
        if (
            not output["executed_tools"]
            and not output["action_execution"]
            and output["citations"]
            and all(str(ref.get("faq_id", "")).startswith("guest_") for ref in output["citations"])
        ):
            if response in shown:
                continue
            shown.add(response)
        answers.append(response)
    return {
        "response": "\n\n".join(answers),
        "action_execution": next(
            (
                output["action_execution"]
                for output in reversed(outputs)
                if output["action_execution"]
            ),
            {},
        ),
        "sources": list(
            dict.fromkeys(source for output in outputs for source in output["sources"])
        ),
        "citations": normalize_citations(
            [citation for output in outputs for citation in output["citations"]]
        ),
        "executed_tools": [entry for output in outputs for entry in output["executed_tools"]],
        "retrieved_docs": [doc for output in outputs for doc in output["retrieved_docs"]],
        "retrieval_ran": any(output["retrieval_ran"] for output in outputs),
        "retrieval_degraded": any(output["retrieval_degraded"] for output in outputs),
    }

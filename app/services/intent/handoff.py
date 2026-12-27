"""Resolve a refusal of customer-service escalation within a single user turn."""

import re

# Scope negation to the transfer and its direct object. A refusal of a refund,
# for example, must not override a request to speak to a person in that turn.
_ZH_TARGET = r"(?:人工(?!智能)|真人)(?:客服|服务|坐席|专员)?|客服(?:人员)?"
_ZH_ACTION = (
    r"(?:帮我|给我|为我|把我)?(?:转接?|联系|找|叫|接通?|换|让|和|跟)?"
    r"(?:到|给|去|个|一位)?(?:你们的?)?(?:" + _ZH_TARGET + r")(?:介入|接手|处理|沟通|对话)?"
)
_EN_TARGET = (
    r"(?:(?:a|an|the)\s+)?(?:human(?:\s+(?:agent|support|representative))?|"
    r"(?:(?:real|live|support)\s+)?(?:person|agent|human|representative)|customer\s+service|"
    r"hand[ -]?off|escalation)\b"
)
_EN_ACTION = (
    r"(?:(?:(?:be|the)\s+)?(?:transfer(?:red)?|connect(?:ed)?|route|pass|speak|talk|"
    r"escalate|hand\s+off)(?:\s+me)?\s+(?:to|with)\s+)?" + _EN_TARGET
)
_REFUSAL = re.compile(
    rf"(?:我(?:想|要)?|麻烦|请)?(?:这次|暂时|现在|先|还是)?(?:别|不要|不用|不想|"
    rf"不需要|无需|不必|不(?=转)|拒绝|取消|撤销|停止)\s*(?:再|继续)?{_ZH_ACTION}(?:请求)?(?:了|吧)?"
    rf"|{_ZH_ACTION}(?:吧)?[，, ]*(?:就|先|还是)?(?:不用|不需要|算了|取消)(?:了|吧)?(?=$|[\s，,。！!])"
    rf"|\b(?:please\s+)?(?:i\s+)?(?:don['’]?t|do\s+not|never|no(?:\s+longer)?|not|cancel|stop)\s+"
    rf"(?:(?:want|need|wish)(?:\s+you)?(?:\s+to|\s+for)?\s+)?{_EN_ACTION}"
    r"(?:\s+(?:please|needed|anymore))?",
    re.IGNORECASE,
)
_REQUEST = re.compile(
    rf"(?:请|我(?:想|要)|还是)?{_ZH_ACTION}(?:吧)?"
    rf"|\b(?:please\s+|i\s+(?:want|need)\s+)?{_EN_ACTION}(?:\s+please)?",
    re.IGNORECASE,
)
_EDGE = " \t\n，,。.!！;；、"
_CONNECTORS = re.compile(
    r"^(?:但是?|不过|可是|而是|还是|\b(?:but|and|actually|instead|please)\b)"
    r"|(?:但是?|不过|可是|还是|\b(?:but|and|actually|instead|please)\b)$",
    re.IGNORECASE,
)


def after_handoff_refusal(message: str) -> str | None:
    """Return remaining work, '' for refusal only, None when escalation is not declined.

    The last explicit choice wins. Remove earlier abandoned escalation requests
    without consuming independent work on either side of the refusal.
    """
    refusals = list(_REFUSAL.finditer(message))
    if not refusals or _REQUEST.search(message, refusals[-1].end()):
        return None
    rest = _REQUEST.sub("", _REFUSAL.sub(" ", message)).lstrip(_EDGE + "?？").rstrip(_EDGE)
    return _CONNECTORS.sub("", rest).strip(_EDGE)

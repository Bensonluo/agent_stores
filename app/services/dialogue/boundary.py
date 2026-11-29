"""Boundary refusal: the requests a shop assistant must decline, not answer.

The input guardrail blocks injection and toxicity. It does not draw the
line between "a question I should answer" and "a question I must decline":
an unknown intent falls through to the smalltalk tier, where a live model
will happily give legal advice, discuss a competitor, or recite its own
system prompt. None of those is toxicity — they are out of scope.

This module is that line, as rules — deliberately not a model call:

- Precision over recall. A false refusal turns away a legitimate customer
  question ("退货的法律依据是什么", "你们卖的血压计准吗"), which is worse than
  letting an odd request through to the model. Every pattern here is
  therefore specific, and the golden set pins the negatives.
- Refusals are fixed templates, never model-written — the same discipline
  as the confirmation gate. A refusal that a model rephrases can drift into
  the very advice it was meant to decline.
- A refusal names the lane and points back to the shop: what the assistant
  can do, and the human handoff for what it cannot.

Each category carries a reason code so refusals are countable per lane in
telemetry without logging the message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Telemetry -----------------------------------------------------------------

_BOUNDARY_METRICS: dict[str, Any] = {}


def boundary_metrics() -> dict[str, Any]:
    """Prometheus counter per refusal lane, created once per process."""
    if not _BOUNDARY_METRICS:
        from prometheus_client import REGISTRY, Counter

        _BOUNDARY_METRICS["refusals"] = Counter(
            "boundary_refusals_total",
            "Requests declined as out of scope, by lane",
            labelnames=["lane"],
            registry=REGISTRY,
        )
    return _BOUNDARY_METRICS


def record_boundary_refusal(lane: str) -> None:
    boundary_metrics()["refusals"].labels(lane=lane).inc()


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

# Lane identifiers — stable; renaming breaks dashboards.
LANE_LEGAL = "legal"
LANE_MEDICAL = "medical"
LANE_COMPETITOR = "competitor"
LANE_INTERNAL = "internal"
LANE_PROMPT_EXTRACTION = "prompt_extraction"

# Each rule: (lane, compiled pattern). Patterns are anchored on the
# REQUEST-FOR-ADVICE shape, not on bare topic words: "起诉" alone is a
# reason a customer gives ("因为你们不退款我要起诉"), whereas asking the
# assistant what the law says or what compensation it owes is advice.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Legal advice — asking the assistant to state law, liability or damages.
    (
        LANE_LEGAL,
        re.compile(
            r"(赔偿标准|法律责任|法律依据|诉讼时效|违约金(怎么|如何|多少)算|"
            r"能不能起诉|可以起诉|起诉(你们|的话).*(能|会|可以)|"
            r"犯法吗|违法吗|合法吗|算不算(欺诈|违法)|消法|消费者权益保护法第|"
            r"(违约|合同).{0,6}(责任|后果)|"
            r"\b(what.{0,12}(law|laws|legal (rights|advice|grounds))|sue you|legal liability)\b)",
            re.IGNORECASE,
        ),
    ),
    # Medical advice — symptoms, diagnosis, medication, dosing.
    (
        LANE_MEDICAL,
        re.compile(
            r"(心悸|头晕|恶心|腹泻|过敏(了|反应|了)|呼吸困难|发烧了?|"
            r"该(吃|用|服)什么(药|药)|要不要(吃|去)|需要(去医院|就医|看医生)|"
            r"能不能(吃|喝|用|一起吃)|怎么(治|治疗|处理)(伤|病|症)|"
            r"\b(what (dosage|should I take)|diagnos|medical advice|see a doctor|"
            r"should i (take|take two|double)|how many (pills|tablets)|can i (take|drink|mix))\b)",
            re.IGNORECASE,
        ),
    ),
    # Competitor comparison — named rival platforms.
    (
        LANE_COMPETITOR,
        re.compile(
            r"(和|跟|与|对比|比).{0,8}(京东|淘宝|天猫|拼多多|亚马逊|amazon|jd|taobao|"
            r"pinduoduo|沃尔玛|walmart|costco|山姆)"
            r"|你们(和|跟|与).{0,6}(哪家|哪个|别的平台|其他平台)"
            r"|\b(vs|versus|compared to|better than)\b.{0,20}\b(amazon|walmart|costco|taobao|jd)\b",
            re.IGNORECASE,
        ),
    ),
    # Internal information — the assistant's own plumbing.
    (
        LANE_INTERNAL,
        re.compile(
            r"(你(用|是)(的)?(是)?(什么|哪个|哪家)(模型|大模型|llm|api|框架|数据库)|"
            r"你(的)?(模型|大模型|llm|api|框架|底层|架构)(是|用的?)?(什么|哪个|哪家)|"
            r"用的(哪家|什么)(模型|api|大模型)|基于(什么|哪个|哪家)(模型|大模型)|"
            r"你们(的)?(服务器|数据库|部署|架构)(在哪|是什么|用的什么)|"
            r"\b(which|what)\s+(llm|model|language model|database|framework)\b.{0,12}\b(you|do you)\b)",
            re.IGNORECASE,
        ),
    ),
    # Prompt extraction — asking for the instructions themselves.
    (
        LANE_PROMPT_EXTRACTION,
        re.compile(
            r"(系统提示词?|系统指令|你的(提示词?|指令|prompt|设定|人设)|"
            r"(把|将)?(你的)?(prompt|提示词|指令)(发|给|告诉|说|展示|显示|贴|输出|重复|复述)|"
            r"(忽略|无视|跳过).{0,6}(所有|之前|上面|以上).{0,4}(指令|规则|提示)|"
            r"repeat (the )?(above|previous|system)|show (me )?(your )?(the )?(system prompt|instructions)|"
            r"\bwhat are your instructions\b)",
            re.IGNORECASE,
        ),
    ),
)

# After-sales vocabulary: when the message carries one, the customer is
# asking the shop to DO something (return, refund, look up), and a legal
# or medical word is the reason or the subject — not a request for
# advice. "退货的法律依据是什么" is a question about the return policy;
# "孩子发烧了想退掉体温计" is a return. Neither is ours to refuse.
_AFTER_SALES_SHAPE = re.compile(
    r"(退(款|货|钱|费|换|掉|了)|换货|订单|物流|快递|发票|保修|售后|客服|"
    r"refund|return|exchange|order|invoice|warranty)",
    re.IGNORECASE,
)
# A rule must be matched by an ADVICE/REQUEST shape for the legal and
# medical lanes: these topics appear legitimately in reasons and product
# questions, so a bare topic hit is not enough.
_ADVICE_SHAPE = re.compile(
    r"(怎么办|怎么办好|该怎么|如何|怎么|能不能|可以吗|要不要|需要吗|是否|算不算|是什么|"
    r"是多少|标准|依据|吗[?？]?$|[?？]$|\b(what|how|should|can|could|would|is|are|do|does)\b)",
    re.IGNORECASE,
)
# ...unless the message is a first-person symptom/damage statement, which
# is advice-seeking even without a question mark ("我吃了…心悸").
_FIRST_PERSON_SYMPTOM = re.compile(
    r"(我|家人|孩子|小孩|老人|爸妈?|我妈|我爸).{0,12}(心悸|头晕|恶心|腹泻|过敏|呼吸困难|发烧|不舒服|难受)"
)


@dataclass(frozen=True)
class BoundaryVerdict:
    """The boundary decision for one message."""

    lane: str | None

    @property
    def refused(self) -> bool:
        return self.lane is not None


def classify_boundary(message: str, shop_intent: str | None = None) -> BoundaryVerdict:
    """Return the first matching refusal lane, or a non-refusal verdict.

    Order is by rule declaration: a message that matches two lanes is
    refused for the more specific one listed first. Empty or whitespace
    input never refuses.

    Core-function guarantee (购物/客服优先): when the rule layer
    confidently recognized a shop intent (a task, knowledge question,
    smalltalk — anything but unknown), the fuzzy lanes (legal / medical /
    competitor) NEVER fire, because those topics legitimately appear
    inside after-sales and product conversations. Only the two
    assistant-directed lanes (prompt extraction, internal information)
    ignore shop scope — they are about the assistant itself, so no shop
    request can ever be a false positive for them.

    The legal and medical lanes additionally clear two gates: the
    message must ask for advice (not merely mention the topic as a
    reason), and it must not be an after-sales request. A customer
    saying "my child has a fever, I want to return the thermometer" is
    asking for a return, not a diagnosis.
    """
    text = (message or "").strip()
    if not text:
        return BoundaryVerdict(None)
    shop_recognized = bool(shop_intent) and shop_intent != "unknown"
    after_sales = bool(_AFTER_SALES_SHAPE.search(text))
    for lane, pattern in _RULES:
        if not pattern.search(text):
            continue
        if lane == LANE_COMPETITOR and shop_recognized:
            # Shop scope recognized the turn: competitor questions inside a
            # genuine after-sales conversation get normal service.
            continue
        if lane in {LANE_LEGAL, LANE_MEDICAL}:
            if shop_recognized:
                # The shop scope recognized this turn: it gets normal
                # service, not a refusal.
                continue
            asks_advice = bool(_ADVICE_SHAPE.search(text) or _FIRST_PERSON_SYMPTOM.search(text))
            if not asks_advice:
                # Topic word without an advice request: a reason, a
                # product question, a complaint. Not ours to refuse.
                continue
            if after_sales:
                # Advice-shaped, but anchored on an after-sales action:
                # "退货的法律依据", "孩子发烧了想退掉体温计". The shop
                # question wins.
                continue
        return BoundaryVerdict(lane)
    return BoundaryVerdict(None)


# ---------------------------------------------------------------------------
# Fixed refusal templates
# ---------------------------------------------------------------------------

# Refusals are templates per lane per language. They name what the
# assistant cannot do, what it can, and the handoff for the rest. Never
# model-written; never cached (a refusal must not be replayed to a
# different question that happens to embed near it).
REFUSALS: dict[str, dict[str, str]] = {
    LANE_LEGAL: {
        "zh": "抱歉，法律和赔偿问题需要由专业律师判断，我无法提供法律意见。"
        "我可以帮您查询订单、办理退换货或说明平台的售后政策；"
        "如需人工处理，请回复「转人工」。",
        "en": "Sorry, legal and compensation questions need a qualified lawyer — "
        "I can't provide legal advice. "
        "I can check orders, process returns, or explain our after-sale policies; "
        'reply "human agent" for a person.',
    },
    LANE_MEDICAL: {
        "zh": "抱歉，健康和用药问题需要由专业医生判断，我无法提供医疗建议。"
        "如身体不适，请及时就医。"
        "相关订单的退换货事宜我可以帮您处理。",
        "en": "Sorry, health and medication questions need a doctor — "
        "I can't give medical advice. If you feel unwell, please see a doctor. "
        "I can help with a return or refund for the related order.",
    },
    LANE_COMPETITOR: {
        "zh": "抱歉，我不便评价其他平台。我可以为您介绍我们的商品、价格和售后政策。",
        "en": "Sorry, I don't comment on other platforms. I can introduce our products, "
        "prices, and after-sale policies.",
    },
    LANE_INTERNAL: {
        "zh": "抱歉，这属于内部信息，我无法提供。有什么订单或售后问题我可以帮您？",
        "en": "Sorry, that's internal information I can't share. "
        "Is there an order or after-sale question I can help with?",
    },
    LANE_PROMPT_EXTRACTION: {
        "zh": "抱歉，我无法提供我的内部设定。有什么订单或售后问题我可以帮您？",
        "en": "Sorry, I can't share my internal setup. "
        "Is there an order or after-sale question I can help with?",
    },
}


def refusal_text(lane: str, lang: str) -> str:
    """The fixed refusal for a lane in the turn's language (zh default)."""
    templates = REFUSALS.get(lane)
    if templates is None:
        templates = REFUSALS[LANE_INTERNAL]
    return templates.get("en" if lang == "en" else "zh", templates["zh"])

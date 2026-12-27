"""
Rule-based intent detector using keyword matching for business intents.

Fast, lightweight intent detection for customer service scenarios.
"""

import re
from typing import Any

from app.models.enums.intent import RAG_INTENTS, TASK_INTENTS, Intent
from app.services.intent.base import CoDetectedIntent, IntentDetection, IntentDetector, IntentResult
from app.services.intent.handoff import after_handoff_refusal

# Human-handoff vocabulary, shared by the detector's HANDOFF arm and the
# dialogue graph's intent-skip gate (should_skip_intent): a turn matching
# here is an escalation request no matter what slot collection expects.
# Both sites must recognize exactly the same set — the live 2026-10-23
# failure (「那我要人工」 mid-complaint swallowed by slot capture) came
# from the gate carrying a hand-copied subset that missed 要人工.
HANDOFF_KEYWORDS: list[str] = [
    "转人工",
    "人工客服",
    "人工服务",
    "找人工",
    "要人工",
    "给我人工",
    "叫人工",
    "真人客服",
    "找客服",
    "真人来",
    "human agent",
    "human support",
    "real person",
    "real human",
]

# EN explicit-human-request verbs ("how do I talk to a human", "please
# connect me to an agent", "human please"): a global audience escalates
# with verb phrasings, not curated noun phrases.
HANDOFF_PATTERNS: list[str] = [
    r"\b(?:talk|speak)\s+(?:to|with)\s+(?:a\s+|an\s+|the\s+)?"
    r"(?:human|person|real\s+person|someone|agent|"
    r"representative|customer\s+service)\b",
    r"\b(?:connect|transfer|pass|route)\s+me\s+to\s+"
    r"(?:a\s+|an\s+|the\s+)?(?:human|person|agent|"
    r"representative|customer\s+service|support)\b",
    r"^(?:human|agent|real\s+person|representative)"
    r"[,\s]*(?:please)?[.!]*$",
]


def looks_like_handoff(text: str) -> bool:
    """True when the rule arm's handoff rules would match *text*.

    Mirrors detect_with_confidence's matching (lowercase + strip,
    _contains_any keyword semantics, IGNORECASE regexes) without scoring
    the whole table. Used by the dialogue graph to decide that a
    mid-collection turn must re-enter full intent detection.
    """
    normalized = text.lower().strip()
    if not normalized or after_handoff_refusal(text) is not None:
        return False
    if RuleBasedIntentDetector._contains_any(normalized, HANDOFF_KEYWORDS):
        return True
    return any(re.search(pattern, normalized, re.IGNORECASE) for pattern in HANDOFF_PATTERNS)


class RuleBasedIntentDetector(IntentDetector):
    """
    Rule-based intent detector using keyword matching for business intents.

    Maps customer service keywords to business intent categories:
    task-oriented (refund, return, order, shipping, complaint),
    knowledge (faq, policy), dialogue (chitchat, greeting),
    and meta intents (confirm, deny, cancel).
    """

    def __init__(self) -> None:
        self.rules = self._build_rules()

    def _build_rules(self) -> dict[Intent, list[dict[str, Any]]]:
        return {
            # Task-oriented intents
            Intent.REFUND: [
                {
                    "keywords": ["退款", "退钱", "我要退款", "refund", "退费", "申请退款"],
                    "weight": 1.5,
                },
                {"patterns": [r"退(款|钱|费)"], "weight": 1.2},
                {
                    # Polite-split forms — the review doc's last open
                    # probe family (2026-10-03): inserting 一下/点/个
                    # between 退 and 款/钱/费 ("麻烦帮我退一下款") defeats
                    # both the substring keyword and the adjacency
                    # pattern, and the turn fell to unknown→chitchat.
                    # Weighted 2.4 so the rule layer alone carries the
                    # money-moving intent (0.8 ≥ the 0.7 short-circuit,
                    # no LLM leg). How-to phrasings stay FAQ: 怎么退一下款
                    # scores FAQ keyword 0.5 + forward pattern 2.4 = 2.9,
                    # still above this arm's 2.4.
                    "patterns": [r"退(一下|点|个)(款|钱|费)"],
                    "weight": 2.4,
                },
            ],
            Intent.RETURN: [
                {
                    "keywords": ["退货", "退换", "我要退货", "return", "换货", "退换货"],
                    "weight": 1.5,
                },
                {"patterns": [r"退[换货]"], "weight": 1.2},
            ],
            Intent.QUERY_ORDER: [
                {
                    "keywords": [
                        "订单",
                        "查订单",
                        "我的订单",
                        "order",
                        "订单状态",
                        "订单查询",
                        "查一下订单",
                    ],
                    "weight": 1.5,
                },
                {"patterns": [r"订单.{0,4}(状态|查询|情况|在哪)"], "weight": 1.3},
            ],
            Intent.TRACK_SHIPPING: [
                {
                    "keywords": [
                        "物流",
                        "快递",
                        "到哪了",
                        "配送",
                        "shipping",
                        "track",
                        "发货",
                        "运单",
                        "快递单号",
                    ],
                    "weight": 1.5,
                },
                {"patterns": [r"(物流|快递|包裹).{0,4}(到|在|哪|状态|查询)"], "weight": 1.3},
                {
                    # EN package-tracking phrasings ("where is my package",
                    # "has my shipment arrived" — unknown@0.00 in the detector
                    # probe 2026-10-03): the zh pattern arm covered CJK nouns
                    # only and the "shipping" keyword does not prefix-match
                    # "shipment". Bare "order" is deliberately excluded —
                    # 我的订单什么时候到 is pinned query_order (per-order
                    # tracking is an order query), so "where is my order"
                    # keeps that semantics.
                    "patterns": [
                        r"\bwhere\s+is\s+my\s+(?:package|parcel|shipment|delivery)\b",
                        r"\btrack\s+(?:my\s+|the\s+)?(?:packages?|parcels?|shipments?|orders?|it|them)\b",
                        r"\b(?:has|did)\s+(?:my\s+)?(?:package|parcel|shipment)\s+"
                        r"(?:arrived|been\s+delivered|shipped|come\s+yet)\b",
                    ],
                    "weight": 1.3,
                },
            ],
            Intent.COMPLAINT: [
                {
                    # "complain" mirrors the zh verb 投诉 (verb+noun in one
                    # word): the EN noun alone left "I want to complain"
                    # scoreless against a competing order/shipping keyword.
                    "keywords": [
                        "投诉",
                        "差评",
                        "不满",
                        "complaint",
                        "complain",
                        "举报",
                        "投诉客服",
                        "不满意",
                    ],
                    "weight": 1.5,
                },
                {
                    "patterns": [
                        # Explicit-verb complaint phrasing ("我要投诉物流配送…",
                        # observed live 2026-09-30 under an intent-LLM outage):
                        # keyword hits alone tie COMPLAINT with QUERY_ORDER
                        # and TRACK_SHIPPING at 1.5, and Intent-enum order
                        # crowns the wrong winner. An explicit intent verb
                        # outranks generic keyword ties — same shape as the
                        # peers' pattern arms.
                        r"(我要|我想|打算|准备)(投诉|举报)",
                        r"^(投诉|举报)",
                        r"(?:want\s+to|would\s+like\s+to|like\s+to|going\s+to)\s+"
                        r"(?:file|make|lodge|register)?\s*a?\s*complain",
                        r"\b(?:file|lodge|raise|register)\s+a\s+complaint",
                    ],
                    "weight": 1.3,
                },
            ],
            # Knowledge intents
            Intent.FAQ: [
                {
                    # 多久/几天/什么时候/何时 are timeline questions
                    # ("退款多久到账", "退款什么时候到账") — same informational
                    # class as 怎么/如何. Without them the task keywords
                    # double-fire (1.5 + 1.2) and outrank the reversed
                    # how-to pattern (2.4), sending an exact FAQ-table
                    # question into the money-moving task flow (found by
                    # the routing eval 2026-10-03 and the offline detector
                    # probe 2026-10-03 — 20201e9 family).
                    "keywords": [
                        "怎么",
                        "如何",
                        "为什么",
                        "能不能",
                        "可以",
                        "是否",
                        "多久",
                        "几天",
                        "什么时候",
                        "何时",
                    ],
                    "weight": 0.5,
                },
                {
                    "patterns": [
                        # How-to phrasing ("怎么退货", "怎么取消订单") outranks
                        # the raw action keywords ("我要退货", "取消订单") —
                        # a how-to is a knowledge question, not a request
                        # to execute the action. 取消 joins the action
                        # nouns because cancel-priority routing makes the
                        # misroute destructive: a mid-refund "how do I
                        # cancel an order" discarded the staged refund
                        # (detector probe, 2026-10-03).
                        r"(怎么|如何|什么时候|何时).{0,10}(退|退款|退货|换货|取消)",
                        # Reversed order ("退货怎么算", observed live
                        # 2026-09-30: classified RETURN and the bot demanded
                        # an order number instead of explaining the policy)
                        # — same rule: question word attached to the action
                        # noun is knowledge-seeking, not execution-seeking.
                        r"(退|退款|退货|换货|取消).{0,10}(怎么|如何|怎样|多久|几天|什么时候|何时|什么条件|怎么算)",
                        r"(运费|邮费|配送费).{0,4}(多少|怎么算|免)",
                        # EN how-to mirror ("How do I cancel my order" is a
                        # shipped FAQ entry) — the "order" keyword otherwise
                        # ties CANCEL's "cancel" and enum order crowns
                        # query_order (detector probe, 2026-10-03).
                        r"\bhow\b.{0,24}\bcancel",
                        # EN how-to family for refund/return ("How long do
                        # refunds take" is refund_timeline_en; "how do I get
                        # a refund" scored refund@0.50 keyword-only in the
                        # detector probe 2026-10-03) — mirror of the zh
                        # 怎么…退 family: 2.4 outranks the 1.5 task keyword.
                        r"\bhow\b.{0,24}\b(?:refunds?|returns?)\b",
                        # EN shipping-cost questions ("how much is shipping"
                        # is an exact delivery_scope_en variant but was
                        # stolen by the TRACK_SHIPPING "shipping" keyword at
                        # 0.50) — mirror of the zh 运费…多少 guard.
                        r"\bhow\s+much\b.{0,16}\b(?:shipping|delivery|postage)\b",
                        r"\b(?:shipping|delivery|postage)\s+(?:cost|fee)s?\b",
                    ],
                    "weight": 2.4,
                },
            ],
            Intent.POLICY: [
                {
                    "keywords": [
                        "政策",
                        "规定",
                        "规则",
                        "条款",
                        "保障",
                        "协议",
                        "policy",
                        "policies",
                    ],
                    "weight": 1.0,
                },
                {
                    "patterns": [
                        r"(退换|退货|退款|售后).{0,6}(政策|规定|规则|条件|是什么|怎么算)",
                        r"(政策|规定|规则|条件).{0,4}(退|换|退款)",
                        r".{0,4}(政策|规定|规则).{0,6}(是什么|有哪些|怎么样)",
                        r"(保修|质保|售后).{0,4}(期|政策|规定)",
                        # English how-to/what-is phrasing outranks the raw
                        # action keywords ("return policy" is a knowledge
                        # question, not a request to execute a return).
                        r"\b(return|refund|exchange|cancellation?|shipping|delivery|privacy|warranty)s?\b.{0,20}\bpolic(?:y|ies)\b",
                        r"\bpolic(?:y|ies)\b.{0,20}\b(return|refund|exchange|cancel|ship|deliver|warrant)\w*",
                        r"\bhow.{0,30}\bpolic(?:y|ies)\b.{0,20}\bwork\b",
                    ],
                    "weight": 2.0,
                },
            ],
            # Dialogue intents
            Intent.CHITCHAT: [
                {
                    "keywords": [
                        "哈哈",
                        "呵呵",
                        "搞笑",
                        "笑话",
                        "无聊",
                        "天气",
                        "周末",
                        "吃什么",
                        "推荐电影",
                        "玩游戏",
                    ],
                    "weight": 0.8,
                },
            ],
            Intent.GREETING: [
                {
                    "keywords": [
                        "你好",
                        "在吗",
                        "hello",
                        "hi",
                        "hey",
                        "您好",
                        "早上好",
                        "下午好",
                        "晚上好",
                        "good morning",
                        "good afternoon",
                    ],
                    "weight": 1.5,
                },
                {"patterns": [r"^(你好|您好|hi|hello|hey)[!！。]*$"], "weight": 1.5},
            ],
            # Meta intents
            Intent.CONFIRM: [
                {
                    "keywords": [
                        "是的",
                        "对",
                        "确认",
                        "好的",
                        "没错",
                        "正确",
                        "可以",
                        "继续",
                        "yes",
                        "确定",
                        "要的",
                    ],
                    "weight": 1.5,
                },
                {"patterns": [r"^(是的|对|好的|确认|没错|可以|继续|要的)[！!。]*$"], "weight": 1.3},
                # The irreversible-action template asks for this exact
                # command. Anchor it so mentions, questions and negations
                # cannot approve a staged action or need LLM arbitration.
                {"patterns": [r"^confirm[.!！。]*$"], "weight": 3.0},
            ],
            Intent.DENY: [
                {
                    "keywords": ["不是", "不对", "不要", "不行", "不可以", "no", "没有", "不是的"],
                    "weight": 1.5,
                },
                {"patterns": [r"^(不是|不对|不要|不行|没有)[！!。]*$"], "weight": 1.3},
            ],
            Intent.CANCEL: [
                {
                    "keywords": [
                        "取消",
                        "算了",
                        "不要了",
                        "cancel",
                        "取消退款",
                        "取消退货",
                        "不办了",
                    ],
                    "weight": 1.5,
                },
                {
                    "patterns": [
                        r"^(取消|算了|不要了|不办了)[！!。]*$",
                        # "取消订单" is cancellation, not order query — the
                        # bare 订单 keyword would otherwise tie/win.
                        r"取消.{0,4}订单",
                        # EN explicit-verb arm (f723874 tie family): "I
                        # want to cancel my order" — the "cancel" keyword
                        # (1.5) ties query_order's "order" (1.5) and
                        # Intent-enum order crowns the wrong winner, so an
                        # explicit cancel request produced an order-status
                        # query instead (detector probe, 2026-10-03).
                        r"(?:want\s+to|would\s+like\s+to|like\s+to|going\s+to)\s+cancel",
                        # The same command behind a lead word or clause:
                        # "yes, cancel the refund", "Please cancel my order",
                        # "no, cancel it". The keyword ties the refund or the
                        # order keyword the command names; this arm stood only
                        # at the start of the turn, and the tie went to that
                        # request. With a write waiting, the turn left it
                        # armed, and the next "confirm" ran what was being
                        # cancelled.
                        r"(?:^|[,，;；.。!！]\s*|(?:yes|ok|okay|sure|please|kindly|no|nope|nah)\s+)cancel\b",
                    ],
                    "weight": 1.3,
                },
            ],
            # Human handoff — an explicit request must outrank any task
            # intent co-occurring in the message ("退款没到账, 给我转人工"):
            # task keywords + pattern peak at 2.7, so 3.0 always wins.
            Intent.HANDOFF: [
                {
                    "keywords": HANDOFF_KEYWORDS,
                    "weight": 3.0,
                },
                {
                    # EN explicit-human-request verbs ("how do I talk to a
                    # human", "please connect me to an agent", "human please"
                    # — all unknown@0.00 in the detector probe 2026-10-03):
                    # a global audience escalates with verb phrasings, not
                    # the two curated EN noun phrases. Same 3.0 weight as the
                    # keywords — explicit escalation always outranks a
                    # co-occurring task intent (peak 2.8) and crosses the 0.7
                    # short-circuit, so the ticket is created without the
                    # LLM leg.
                    "patterns": HANDOFF_PATTERNS,
                    "weight": 3.0,
                },
            ],
        }

    async def detect(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> Intent:
        result = await self.detect_with_confidence(query, context)
        return result.intent

    def _score_all(self, query: str) -> tuple[dict[Intent, float], list[dict[str, Any]]]:
        """Score every intent against the query.

        Used by the single-intent classifier, including when a multi-request
        message is classified one independent clause at a time.
        """
        normalized_query = self._normalize_query(query)
        scores: dict[Intent, float] = dict.fromkeys(Intent, 0.0)
        matched_rules: list[dict[str, Any]] = []

        for intent, rules in self.rules.items():
            for rule in rules:
                if "keywords" in rule:
                    matched = self._contains_any(normalized_query, rule["keywords"])
                    if matched:
                        scores[intent] += rule["weight"]
                        matched_rules.append(
                            {
                                "intent": intent.value,
                                "rule_type": "keyword",
                                "weight": rule["weight"],
                            }
                        )

                if "patterns" in rule:
                    for pattern in rule["patterns"]:
                        if re.search(pattern, normalized_query, re.IGNORECASE):
                            scores[intent] += rule["weight"]
                            matched_rules.append(
                                {
                                    "intent": intent.value,
                                    "rule_type": "pattern",
                                    "pattern": pattern,
                                    "weight": rule["weight"],
                                }
                            )

        return scores, matched_rules

    async def detect_with_confidence(
        self,
        query: str,
        context: dict[str, Any] | None = None,  # noqa: ARG002  # IntentDetector base signature conformance
    ) -> IntentResult:
        if not query or not query.strip():
            return IntentResult(intent=Intent.UNKNOWN, confidence=0.0)

        remaining = after_handoff_refusal(query)
        scores, matched_rules = self._score_all(query if remaining is None else remaining)

        max_intent = Intent.UNKNOWN
        max_score = 0.0

        for intent, score in scores.items():
            if score > max_score:
                max_score = score
                max_intent = intent

        confidence = min(max_score / 3.0, 1.0) if max_score > 0 else 0.0

        return IntentResult(
            intent=max_intent,
            confidence=confidence,
            metadata={
                "matched_rules": matched_rules,
                "raw_score": max_score,
            }
            if matched_rules
            else None,
        )

    async def detect_multi(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> IntentDetection:
        """Classify independent source clauses, never keyword runners-up.

        Keep source order (except explicit handoff priority), retain same-label
        requests, and leave truncation to the queue owner. Legacy single-intent
        scoring and its public API remain unchanged.
        """
        from app.services.intent.multi_intent import (
            after_way_of_asking,
            classify_speech_act,
            example_offset,
            is_blocked_request,
            lookup_clause,
            request_clause,
            request_pieces,
            shared_target_count,
            states_request_after_reason,
            visible_text,
            without_way_of_asking,
        )

        remaining = after_handoff_refusal(query)
        if remaining is not None:
            query = remaining
        ranges = request_pieces(query)
        spans = [query[left:right] for left, right in ranges]
        found: list[tuple[IntentResult, str, str, int]] = []
        owners: list[int] = []
        suppressed = 0
        unresolved = 0
        for position, span in enumerate(spans):
            # A clause that is only a way of asking states nothing of its own.
            # Read alone, its cue ("请" in "请问") made it a request without a
            # label: beside an open prompt it was kept as the answer of the
            # prompt and staged the task with the word as its reason, and
            # behind an acknowledgement it read as the confirm word. The span
            # is read as if the clause was not there; the question it opens is
            # asked for from the word on.
            question = without_way_of_asking(after_way_of_asking(span))
            span = without_way_of_asking(span)
            if not span:
                continue
            act = classify_speech_act(span)
            offset = example_offset(span)
            if offset >= 0 and (offset > 0 or position > 0 or query[: ranges[position][0]].strip()):
                # An example illustrates what was asked before it; the write
                # it names is not a request. Read as an action, it became a
                # second, executable request, or was answered as a question
                # of its own while the question before it went unasked.
                act = "informational"
                left, right = ranges[position]
                joins_question = (
                    offset == 0
                    and position > 0
                    and owners
                    and owners[-1] == position - 1
                    and found[-1][0].intent in RAG_INTENTS
                )
                if joins_question:
                    # It belongs to the question before it: one question,
                    # asked with its example.
                    previous = found[-1]
                    found[-1] = (
                        previous[0],
                        query[ranges[position - 1][0] : right].strip(),
                        previous[2],
                        previous[3],
                    )
                    continue
                if offset == 0 and position > 0 and owners[-1:] != [position - 1]:
                    # What stands before it gave no request of its own: that
                    # text is the question the example belongs to.
                    left = ranges[position - 1][0]
                if offset == 0 and query[left : ranges[position][0]].strip():
                    # Nothing between opens a request: the example and what it
                    # illustrates are asked for together.
                    span = query[:right].strip()
                    question = span
            # A conditional clause carries an action the user wants only if
            # a condition holds: keep the frame tagged for admission instead
            # of silently dropping the request (B3). Negations, deferrals
            # and quoted mentions remain suppressed. An informational clause
            # ("不退款怎么办") takes the knowledge lane, where no task can
            # come from it, so a blocked word in it withholds nothing.
            if is_blocked_request(span) and act not in {"conditional", "informational"}:
                suppressed += 1
                continue
            # A stated reason in front of the request labels nothing: the
            # label is the request's ("因为 ORD1002 的退款一直不到账我想退货
            # ORD1001" asks for a return).
            request = request_clause(span)
            result = await self.detect_with_confidence(visible_text(request), context)
            if result.intent is Intent.UNKNOWN and act == "action":
                # The rules give an unlabelled lookup ("查一下 ORD1001") no
                # label. It is the read it opens, of the order that clause
                # names. Left unknown, it answered nothing on a turn of its
                # own and stayed glued to a request that followed it, which
                # then took the looked-up order for its own. A label the
                # rules do give stands: a shipping question is no order read.
                # The clause is sought in the request, not in a stated reason
                # in front of it.
                clause = lookup_clause(visible_text(request))
                if clause:
                    result = IntentResult(Intent.QUERY_ORDER, 0.5)
                    span = clause
            if (
                result.intent is not Intent.UNKNOWN
                and act == "action"
                and not states_request_after_reason(span)
            ):
                # A stated reason that states no request is no task: its write
                # words name what went wrong ("因为 ORD1002 的退款被拒绝了"
                # opened a refund for ORD1002).
                unresolved += 1
                continue
            if (
                result.intent
                in {
                    Intent.REFUND,
                    Intent.RETURN,
                    Intent.CANCEL,
                }
                and act == "informational"
            ):
                # Multi-request safety is separate from legacy keyword scoring.
                # An action definition/how-to remains a knowledge request.
                result = IntentResult(Intent.FAQ, result.confidence, result.metadata)
                act = "informational"
            if result.intent is Intent.UNKNOWN:
                unresolved += 1
                # Unknown text can be the answer to a pending slot. Keep
                # it as its own source span for the dialogue owner to bind;
                # never relabel it as a new executable task here.
                active_slot_answer = bool(
                    context
                    and context.get("current_intent") in TASK_INTENTS
                    and context.get("pending_slots")
                    and not context.get("task_executed")
                )
                if not active_slot_answer:
                    continue
            if question and result.intent in RAG_INTENTS:
                # The word opens the question: the knowledge lane is asked for
                # it alone, as the policy lane is asked ("好的，请问，退款要多久").
                span = question
            found.extend(
                (result, span, act, index)
                for index in range(shared_target_count(result.intent, span, act))
            )
            owners.extend([position] * shared_target_count(result.intent, span, act))

        if not found:
            return IntentDetection(
                primary=IntentResult(
                    intent=Intent.UNKNOWN,
                    confidence=0.0,
                    metadata={
                        "method": "rule_based",
                        "suppressed_segments": suppressed,
                        "unresolved_segments": unresolved,
                    },
                ),
                speech_act="action",
            )

        primary_index = next(
            (
                index
                for index, (result, _, _, _) in enumerate(found)
                if result.intent is Intent.HANDOFF
            ),
            0,
        )
        primary, primary_span, primary_act, primary_entity = found.pop(primary_index)
        primary = IntentResult(
            primary.intent,
            primary.confidence,
            {
                **(primary.metadata or {}),
                "method": "rule_based",
                "suppressed_segments": suppressed,
                "unresolved_segments": unresolved,
            },
        )
        return IntentDetection(
            primary=primary,
            primary_query=primary_span if primary_span != query.strip() else "",
            speech_act=primary_act,
            entity_index=primary_entity,
            co_detected=[
                CoDetectedIntent(
                    result.intent,
                    result.confidence,
                    "rule_based",
                    span,
                    speech_act=act,
                    entity_index=entity_index,
                )
                for result, span, act, entity_index in found
            ],
        )

    @staticmethod
    def _normalize_query(query: str) -> str:
        return query.lower().strip()

    @staticmethod
    def _contains_any(text: str, keywords: list[str]) -> bool:
        # ASCII keywords match on word boundaries: bare substring
        # matching reads "hi" out of "thing" and "no" out of
        # "know"/"nothing" (observed live 2026-09-30 — a broken-item
        # complaint classified as GREETING, and hybrid arbitration kept
        # the rule result over an honest unknown/0.0 LLM verdict).
        # Short keywords (≤4 chars) bound both sides so "hi"/"hey"/"no"
        # hit only standalone words; longer ones match as prefixes so
        # refund→refunded, cancel→cancelled keep working. CJK keywords
        # keep substring matching — \b treats CJK chars as word chars,
        # so a boundary requirement would break "对的"-style hits.
        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower.isascii() and kw_lower.isalpha():
                pattern = (
                    rf"\b{re.escape(kw_lower)}\b"
                    if len(kw_lower) <= 4
                    else rf"\b{re.escape(kw_lower)}"
                )
                if re.search(pattern, text):
                    return True
            elif kw_lower in text:
                return True
        return False

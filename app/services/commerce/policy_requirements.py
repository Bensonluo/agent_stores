"""Keep selected product entitlements separate from informational policy queries."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.dialogue.i18n import detect_language

# These name policy domains, not products or catalog categories. Explicit
# conditions can span multiple clauses; every qualifier remains material.
_POLICY = re.compile(
    r"退货|退款|退换|换货|换新|无理由|(?:拆封|开封|试用).{0,12}退|保修|质保|延保|三包|售后|运费|邮费|"
    r"\b(?:returns?|refunds?|exchange|warranty|guarantee|shipping (?:fee|cost)|postage|restocking)\b",
    re.I,
)
_MANDATORY = re.compile(
    r"必须|务必|一定要|要求|只要|只选|只推荐|只考虑|仅考虑|前提是|需要|要能|"
    r"\b(?:must|have to|has to|required?|only|need|non[- ]negotiable|subject to|provided that)\b",
    re.I,
)
_INFORMATION = re.compile(
    r"吗[？?]?$|么[？?]?$|呢[？?]?$|[？?]$|(?:何时|多久|怎么|如何|能否|可否|是否|是什么|什么(?:政策|规定|条件))|"
    r"说(?:一下|下|说)|讲(?:一下|下|讲)|介绍|解释|说明|告诉|了解|知道|咨询|问(?:一下|下|问)|"
    r"\b(?:how|what|when|why|explain|describe|tell me|could you)\b",
    re.I,
)
_QUALIFIER = re.compile(
    r"拆封|开封|已使用|试用|激活|包括|包含|也(?:要|能|可|得)|免(?:运|邮)费|免费|包装|配件|标签|小票|费用|"
    r"\b(?:opened|unboxed|used|including|even after|also|free|no fee|without penalty|packaging|receipt|accessories|tag|fees)\b",
    re.I,
)
_NON_SHOPPING = re.compile(
    r"翻译|转述|写作|假设|举例|引用|作文|合同范本|\b(?:translate|translation|roleplay|hypothetical|write an example)\b",
    re.I,
)
_SHOPPING_LEAD = re.compile(
    r"找|挑|选(?:购)?|推荐|想买|我要买|\b(?:find|show|recommend|looking for|buy)\b",
    re.I,
)
# Exclusions or questions about whether a concrete condition is mandatory are
# not themselves requirements. A quoted condition remains model territory.
_WITHDRAWAL = re.compile(
    r"不必|不是必须|并非必须|不作要求|不需要|不用|无需|不要求|不再要求|不一定要|不要(?:这个|该|再)?条件|取消.{0,10}(?:条件|要求)|"
    r"\b(?:no longer|do not require|don't require|not necessary|not mandatory|optional|don't need|not required|remove the requirement)\b",
    re.I,
)


@dataclass(frozen=True)
class PolicyIntent:
    requirement: str | None = None
    question: str | None = None

    @property
    def retrieval_query(self) -> str | None:
        # One read-only lookup can cover independent questions when they concern
        # the same FAQ. Each exact source remains revision-bound at SKU review.
        parts = tuple(dict.fromkeys(part for part in (self.requirement, self.question) if part))
        return "\n".join(parts) if parts else None


def _clauses(message: str) -> list[str]:
    # A dot between digits belongs to a number, not a clause delimiter.
    return [
        part.strip()
        for part in re.split(r"(?<=[。！？!?])|(?<!\d)\.|\.(?!\d)|[，,；;\n]+", message)
        if part.strip()
    ]


def _whole_requirement(clause: str) -> str:
    marker = _MANDATORY.search(clause)
    if marker:
        lead = clause[: marker.start()]
        # Preserve all policy wording before the marker; opening, use and
        # other qualifiers must never be dropped by taking a shorter substring.
        if (
            lead
            and _SHOPPING_LEAD.search(lead)
            and not (_POLICY.search(lead) or _QUALIFIER.search(lead))
        ):
            return clause[marker.start() :].strip()
    return clause.strip()


_ACTION_REQUEST = re.compile(
    r"^(?:请|帮我|请帮我|我要|我想|要求|必须|申请|直接|马上|立即)*\s*(?:退款|退货|保修|换货)(?:一下|这单|这笔|吧|啊|了|。)?$"
    r"|(?:退款|退货|保修|换货).{0,8}(?:这单|这笔|这个订单|订单号)"
    r"|\b(?:refund this order|return my order|file a warranty claim|request a refund now)\b",
    re.I,
)


def explicit_policy_intent(
    message: str,
    *,
    proposed_requirement: str | None = None,
    proposed_question: str | None = None,
) -> PolicyIntent:
    """Extract bounded verbatim requirements and independent informational clauses.

    Router suggestions can identify an embedded requirement but are never
    authoritative when the user provides a fuller mandatory clause. Adjacent
    policy qualifiers are retained even when the model proposed a narrower
    label. Multiple requirements form a conjunction that remains unverified
    until the catalog provides evidence for the entire conjunction.
    """
    if _NON_SHOPPING.search(message):
        return PolicyIntent()
    clauses = _clauses(message)
    required: list[str] = []
    general: list[str] = []
    requirement_found = False
    preceding_qualifier: str | None = None
    for clause in clauses:
        domain = bool(_POLICY.search(clause))
        qualifier = bool(_QUALIFIER.search(clause))
        informational = bool(_INFORMATION.search(clause))
        withdrawal = _WITHDRAWAL.search(clause)
        mandatory = _MANDATORY.search(clause)
        affirmative = bool(
            mandatory and (withdrawal is None or mandatory.start() < withdrawal.start())
        )
        withdrawn = withdrawal is not None and not affirmative
        action = bool(_ACTION_REQUEST.search(clause.rstrip("。")))
        if action:
            # A request to operate on an order is not a shopping condition.
            return PolicyIntent(question=proposed_question)
        explicit = (
            domain
            and not informational
            and not withdrawn
            and (
                affirmative
                or (
                    proposed_requirement
                    and proposed_requirement in clause
                    and _POLICY.search(proposed_requirement)
                    and (_SHOPPING_LEAD.search(clause) or "的" in clause)
                )
            )
        )
        if explicit:
            # If the preceding independent phrase contains a policy qualifier,
            # it scopes this condition and may not be lost during extraction.
            if preceding_qualifier is not None:
                required.append(preceding_qualifier)
            required.append(_whole_requirement(clause))
            requirement_found = True
        elif requirement_found and not informational and (domain or qualifier):
            # Even a phrase such as "no packaging needed" tightens the
            # return entitlement. Only explicit withdrawal of a condition
            # may be omitted from the evidence string.
            if not withdrawn or (qualifier and not domain):
                required.append(clause)
        elif informational and (
            domain or (requirement_found and re.search(r"政策|规则|\bpolicy\b", clause, re.I))
        ):
            general.append(clause)
        preceding_qualifier = (
            clause
            if qualifier and not informational and not explicit and not requirement_found
            else None
        )
    if not required:
        independent = [clause for clause in general if not _SHOPPING_LEAD.search(clause)]
        if (
            proposed_question
            and len(independent) == 1
            and detect_language(independent[0]) == detect_language(message)
            and detect_language(proposed_question) != detect_language(message)
        ):
            return PolicyIntent(question=independent[0])
        return PolicyIntent(question=proposed_question)
    # A longer combined value is deliberately not shortened into a valid
    # standard entitlement. A generic unverified label remains a cart gate.
    requirement = "；".join(dict.fromkeys(required))
    if len(requirement) > 500:
        requirement = "Multiple policy requirements must be clarified before purchase."
    question = "\n".join(dict.fromkeys(general)) if general else None
    # With a separate explicit question, do not substitute an LLM paraphrase
    # of it for the requirement. A legacy model's standalone retrieval
    # question remains useful if it does not contradict the source text.
    if (
        not question
        and proposed_question
        and (
            proposed_question not in message
            or (
                proposed_question in clauses
                and proposed_question not in required
                and _INFORMATION.search(proposed_question)
            )
        )
    ):
        question = proposed_question
    return PolicyIntent(requirement=requirement, question=question)

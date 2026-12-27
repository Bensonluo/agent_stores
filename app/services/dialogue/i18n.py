"""Language-following copy for the dialogue graph's fixed branches.

The personas instruct the model to answer in the user's language, but
several branches never touch the LLM: the deterministic evidence-gap
copy, guardrail refusals, the generation-failure fallback, and the
handoff acknowledgement (deliberately model-free so an LLM outage can
never block reaching a human). Those branches pick their canned copy
here, keyed by the user's current message language.

The product serves a global audience — no language is assumed. For
LLM-generated text the persona follows whatever language the user
writes in. For the canned copy here, detection is intentionally a
cheap heuristic, not a language model: a CJK ideograph makes the turn
Chinese (a Chinese sentence naming an English product stays Chinese),
and everything else — Latin letters, other alphabets (Japanese kana,
Korean, Cyrillic...), digits-only, emoji-only, empty — selects
English, the international fallback, since zh/en are the only copy
pairs that exist today.

Known limitation: slot-collection prompts gained EN templates via
``prompt_en`` in slot_types.py; the meta-intent replies (resume hints,
cancel/confirm/deny acknowledgements) remain Chinese-only — they are
money-moving copy and stay single-language until reviewed.
"""

import re

LANG_ZH = "zh"
LANG_EN = "en"

_CJK_RE = re.compile(r"[一-鿿]")


def detect_language(text: str) -> str:
    """Return the turn language for canned-copy selection."""
    if _CJK_RE.search(text):
        return LANG_ZH
    return LANG_EN


# Reply-language pin for LLM generation (global-audience doctrine).
# The personas' one-line rule「用与用户当前消息相同的语言回答」loses to
# zh-dominant context — a Chinese persona, Chinese tool JSON, Chinese
# prompt scaffolding (observed live 2026-09-30: an English conversation
# got full-Chinese replies on both a tool turn and a direct turn).
# Generators append this directive keyed off the RAW user turn so the
# reply language is pinned regardless of what the context drags toward.
GENERATION_LANG_DIRECTIVE: dict[str, str] = {
    LANG_EN: (
        "[Language requirement: Reply in English only — every sentence "
        "addressed to the user must be in English, including suggested commands. "
        'If suggesting human help, ask the user to type "human agent" to request '
        "assistance. This submits a request; do not promise a live connection, "
        "pickup or response time.]"
    ),
    LANG_ZH: "[语言要求：请只用中文回答用户。]",
}


# Deterministic evidence-gap copy (review 2026-09-26, #6): a knowledge
# question with an empty KB slice must not fall through to free LLM
# generation. Two sentences, because the correct next move differs:
# rephrase/handoff when the KB lacks the answer, retry/handoff when
# retrieval itself failed.
NO_EVIDENCE: dict[str, str] = {
    LANG_ZH: (
        "抱歉，暂未在知识库中找到与您问题相关的信息。"
        "您可以换个说法再试，或输入「转人工」请求人工协助。"
    ),
    LANG_EN: (
        "Sorry, I couldn't find anything about that in the knowledge base. "
        'You could rephrase and try again, or type "human agent" to request human assistance.'
    ),
}

RETRIEVAL_DEGRADED: dict[str, str] = {
    LANG_ZH: "检索服务暂时不可用，请稍后再试，或输入「转人工」请求人工协助。",
    LANG_EN: (
        "Search is temporarily unavailable. Please try again shortly, "
        'or type "human agent" to request human assistance.'
    ),
}

# General-knowledge lane framing (deterministic, never LLM-generated —
# same doctrine as the confirmation gate: copy that protects the user's
# trust in what they are reading must be fixed). Prepended to every
# general_knowledge answer so the boundary between shop facts and
# model-generated common knowledge is always visible. The shop-scoped
# knowledge path (faq/policy) never carries this prefix — its answers
# are KB-grounded and citing.
GENERAL_KNOWLEDGE_DISCLAIMER: dict[str, str] = {
    LANG_ZH: "【通用参考信息，非本店政策】",
    LANG_EN: "[General reference — not this store's policy]",
}

GUARDRAIL_INPUT_BLOCKED: dict[str, str] = {
    LANG_ZH: "抱歉，您的消息未通过安全检查，请重新描述您的问题。",
    LANG_EN: "Sorry, your message didn't pass our safety check. Please rephrase your question.",
}

# Admission clarifications (fixed copy, never LLM-reworded — same doctrine
# as the confirmation gate: a write task must not be created from a history
# mention, an unverified condition, an alternative consultation, or a
# degraded-detection guess, and the user must be told why they are being
# asked instead of silently dropped).
POLICY_REFUSED: dict[str, str] = {
    LANG_ZH: "当前任务的授权不允许此操作。未执行任何更改，请重新明确您的请求。",
    LANG_EN: "This task's permission does not allow that operation. No changes were made; please state your request again.",
}

CLARIFY_WRITE_HISTORY: dict[str, str] = {
    LANG_ZH: "您提到之前已经办理过这项业务。是想查询它的进度，还是需要再办理一次？请确认。",
    LANG_EN: (
        "You mentioned this was already done. Would you like to check its status, "
        "or start a new one? Please confirm."
    ),
}
CLARIFY_WRITE_CONDITION: dict[str, str] = {
    LANG_ZH: "这个请求需要先核实条件是否满足。我先帮您查询订单当前状态，可以吗？",
    LANG_EN: (
        "This request depends on a condition I should verify first. "
        "Shall I check the order's current status?"
    ),
}
CLARIFY_WRITE_ALTERNATIVE: dict[str, str] = {
    LANG_ZH: "您似乎在比较不同方案。请告诉我更看重什么（速度、金额、保留商品），或直接说明要办理哪一项。",
    LANG_EN: (
        "It sounds like you are comparing options. Tell me what matters most "
        "(speed, amount, keeping the item), or state which one to proceed with."
    ),
}
CLARIFY_WRITE_DEGRADED: dict[str, str] = {
    LANG_ZH: "当前识别服务受限，为避免误操作，请您明确重述请求（例如「请退款订单 ORD1001」）再办理。",
    LANG_EN: (
        "Detection is degraded right now. To stay safe, please restate the request "
        'explicitly (e.g. "please refund order ORD1001") before I proceed.'
    ),
}

GUARDRAIL_OUTPUT_BLOCKED: dict[str, str] = {
    LANG_ZH: "抱歉，该回复未能通过安全检查，请重新提问。",
    LANG_EN: "Sorry, that reply didn't pass our safety check. Please ask differently.",
}

GENERATION_FAILED: dict[str, str] = {
    LANG_ZH: "抱歉，生成回复时出现错误，请稍后重试。",
    LANG_EN: "Sorry, something went wrong while generating a reply. Please try again shortly.",
}

# Handoff acknowledgement parts (fixed template, never LLM-generated).
HANDOFF_EMOTION_PREFIX: dict[str, str] = {
    LANG_ZH: "非常抱歉给您带来了不好的体验，",
    LANG_EN: "We're very sorry about the experience, ",
}

HANDOFF_REFUND_REVIEW_PREFIX: dict[str, str] = {
    LANG_ZH: "这笔退款需要人工审核，尚未执行退款。",
    LANG_EN: "This refund requires human review; no refund has been issued. ",
}

HANDOFF_NO_TICKET: dict[str, str] = {
    LANG_ZH: "暂时未能确认转接人工客服成功。请稍后输入「转人工」重试。",
    LANG_EN: (
        "Sorry, I couldn't confirm your transfer to a human agent. "
        'Please try again shortly by typing "human agent".'
    ),
}

HANDOFF_DECLINED: dict[str, str] = {
    LANG_ZH: "好的，这次不会发起新的人工客服请求。我们可以继续在这里处理。",
    LANG_EN: "I won't open a new human support request. We can continue here.",
}

HANDOFF_ACK: dict[str, str] = {
    LANG_ZH: "您的人工客服请求已记录（工单号 #{ticket_id}）",
    LANG_EN: "Your request for a human agent is recorded (ticket #{ticket_id})",
}

HANDOFF_QUEUE: dict[str, str] = {
    LANG_ZH: "当前排队位置：第 {queue_position} 位",
    LANG_EN: "your position in the queue: {queue_position}",
}

HANDOFF_ALREADY_QUEUED: dict[str, str] = {
    LANG_ZH: "已有您的人工客服请求记录，请稍候",
    LANG_EN: "your request is already recorded",
}

HANDOFF_CONTEXT_NOTE: dict[str, str] = {
    LANG_ZH: "工单已关联本次会话，请稍候",
    LANG_EN: "the ticket is linked to this conversation",
}

# Irreversible-action confirmation gate (fixed template, never
# LLM-generated): the ask that protects a money-moving action must be
# deterministic AND intelligible to the user it addresses — an English
# speaker who cannot read the gate copy cannot meaningfully confirm.
CONFIRMATION_ACTION_NAMES: dict[str, dict[str, str]] = {
    "refund": {LANG_ZH: "退款", LANG_EN: "Refund"},
    "return": {LANG_ZH: "退货", LANG_EN: "Return"},
    "query_order": {LANG_ZH: "查订单", LANG_EN: "Order lookup"},
    "track_shipping": {LANG_ZH: "查物流", LANG_EN: "Shipping tracking"},
    "complaint": {LANG_ZH: "投诉", LANG_EN: "Complaint"},
    "faq": {LANG_ZH: "常见问题", LANG_EN: "FAQ"},
    "policy": {LANG_ZH: "政策查询", LANG_EN: "Policy lookup"},
    "handoff": {LANG_ZH: "转人工", LANG_EN: "Human agent"},
}

CONFIRMATION_ASK: dict[str, str] = {
    LANG_ZH: (
        "⚠️ 即将为您执行「{action}」：{detail}。\n"
        "该操作不可自动撤销。请回复「确认」执行，或回复「取消」放弃。"
    ),
    LANG_EN: (
        '⚠️ About to execute "{action}": {detail}.\n'
        'This action cannot be undone automatically. Reply "confirm" to '
        'proceed, or "cancel" to abandon.'
    ),
}

CONFIRMATION_DETAIL_JOIN: dict[str, str] = {
    LANG_ZH: "，",
    LANG_EN: ", ",
}

CONFIRMATION_DETAIL_EMPTY: dict[str, str] = {
    LANG_ZH: "（无附加信息）",
    LANG_EN: "(no additional details)",
}

CONFIRMATION_EXPIRED: dict[str, str] = {
    LANG_ZH: "您此前提交的操作已超时失效，为保障安全未执行。如仍需办理，请重新发起。",
    LANG_EN: (
        "The action you started earlier has expired. For your safety it "
        "was not executed — please start again if you still need it."
    ),
}

# Replies to the gate (fixed copy as well). A customer who was asked in
# English is answered in English.
CANCEL_CURRENT: dict[str, str] = {
    LANG_ZH: "已取消当前操作。",
    LANG_EN: "The current operation has been cancelled.",
}

CANCEL_BACK_TO_PREVIOUS: dict[str, str] = {
    LANG_ZH: "已取消当前操作。返回到之前的任务。",
    LANG_EN: "The current operation has been cancelled. Back to the previous task.",
}

CONFIRM_RESUME: dict[str, str] = {
    LANG_ZH: "好的，继续为您处理{display}。",
    LANG_EN: "Okay, continuing with {display}.",
}

CONFIRM_RESUME_UNNAMED: dict[str, str] = {
    LANG_ZH: "好的，继续为您处理。",
    LANG_EN: "Okay, continuing.",
}

CONFIRM_NOTHING_WAITING: dict[str, str] = {
    LANG_ZH: "好的，已确认。请稍等，我正在为您处理。",
    LANG_EN: "Okay, confirmed. One moment please, I'm on it.",
}

NO_PENDING_ACTION: dict[str, str] = {
    LANG_ZH: "当前没有待确认的操作。本轮没有更改订单或提交申请。",
    LANG_EN: "There is no action awaiting confirmation. No order was changed or request submitted.",
}

# The hint that names a suspended task after an answer that interrupted it
# (fixed copy as well). It follows the language of the turn. The English
# gate asks for the word "confirm": it is the one the hint names, as "确认"
# and "继续" are the words the Chinese reader has.
RESUME_HINT: dict[str, str] = {
    LANG_ZH: "（提示：您还有一个进行中的{display}任务，随时可以继续。）",
    LANG_EN: '(Note: your {display} task is still in progress. Reply "confirm" to continue it.)',
}

# Cross-day resume (C2): a longer recap for a turn that arrives after a
# long idle gap — it names the task, what was already provided, what is
# still missing, and the word that resumes it. The lang key is decided by
# the turn's language inside begin_turn.
CROSS_DAY_RESUME: dict[str, str] = {
    LANG_ZH: (
        "距离上次对话已有一段时间。您之前在办理{display}，"
        "已提供：{filled}；还差：{pending}。"
        "回复「继续」可接着办理，或直接告诉我新问题。"
    ),
    LANG_EN: (
        "It's been a while since your last message. You were working on: {display}. "
        "Provided: {filled}. Still needed: {pending}. "
        'Reply "continue" to pick it up, or just ask something new.'
    ),
}

DENY_STAGED_ACTION: dict[str, str] = {
    LANG_ZH: "好的，已取消本次操作，未执行任何更改。请问还有什么可以帮您的？",
    LANG_EN: (
        "Okay, this operation has been cancelled and nothing was changed. "
        "Is there anything else I can help you with?"
    ),
}

DENY_PLAIN: dict[str, str] = {
    LANG_ZH: "好的，已取消。请问还有什么可以帮您的？",
    LANG_EN: "Okay, cancelled. Is there anything else I can help you with?",
}

META_UNUNDERSTOOD: dict[str, str] = {
    LANG_ZH: "抱歉，我没有理解您的意思，请重新描述。",
    LANG_EN: "Sorry, I didn't understand that. Please describe it again.",
}

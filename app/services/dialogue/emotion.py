"""
Negative-emotion detection for human-handoff escalation.

Deterministic keyword matching — deliberately not an LLM call. At
800K-1M daily requests, emotion screening runs on every message, so
it must be cheap, latency-free, and reproducible in tests; an
occasional false positive only costs a human-agent handoff (the safe
direction), while a false negative leaves an angry user talking to a
bot (the expensive direction: churn + complaints).

Escalation fires on either signal class:
- **Anger**: explicit strong-negative words (气死, 骗子, scam, …).
- **Frustration**: repeated-failure phrasing (还是没收到, 一直没解决,
  第三次了, …). The completion marker 了 / failure verbs keep benign
  uses ("第三次下单有优惠吗") out of the escalation set.
"""

from __future__ import annotations

from dataclasses import dataclass

# Explicit anger — escalate immediately.
ANGER_KEYWORDS: tuple[str, ...] = (
    "气死",
    "太生气",
    "火大",
    "太过分",
    "骗子",
    "骗人",
    "垃圾服务",
    "垃圾客服",
    "垃圾平台",
    "恶心",
    "欺负人",
    "欺骗消费者",
    "投诉你们",
    "忍无可忍",
    "失望透顶",
    "太失望了",
    "scam",
    "terrible service",
    "unacceptable",
)

# Repeated-failure frustration — escalate (the bot already had its chance).
FRUSTRATION_KEYWORDS: tuple[str, ...] = (
    "还是没",
    "还是不行",
    "还是没有",
    "又不行",
    "又失败了",
    "一直没",
    "一直没有",
    "一直不",
    "第三次了",
    "好几次了",
    "都说了",
    "没人管",
    "不解决就投诉",
    "再也不买了",
    "still not working",
    "still no",
    "again and again",
    "服了",
    "又出问题了",
    "this is ridiculous",
    "so frustrating",
)


@dataclass(frozen=True)
class EmotionSignal:
    """Result of screening one user message."""

    is_negative: bool
    matched: tuple[str, ...]
    signal_class: str  # "anger" | "frustration" | ""

    @property
    def should_escalate(self) -> bool:
        """Whether this message should escalate to a human agent."""
        return self.is_negative


def assess_emotion(message: str) -> EmotionSignal:
    """
    Screen a message for negative emotion.

    Args:
        message: Raw (post-guardrail) user message

    Returns:
        EmotionSignal with the matched keywords and their class.
    """
    if not message:
        return EmotionSignal(is_negative=False, matched=(), signal_class="")

    text = message.lower()
    matched_anger = tuple(kw for kw in ANGER_KEYWORDS if kw in text or kw in message)
    if matched_anger:
        return EmotionSignal(True, matched_anger, "anger")

    matched_frustration = tuple(kw for kw in FRUSTRATION_KEYWORDS if kw in text or kw in message)
    if matched_frustration:
        return EmotionSignal(True, matched_frustration, "frustration")

    return EmotionSignal(is_negative=False, matched=(), signal_class="")


# Trajectory (B3): a customer who keeps mildly complaining. Each mild
# word alone never escalates — these are common in benign phrasing — so
# the strong-word check above lets the conversation continue. But the
# SAME mild tone turn after turn is the signal that the bot is not
# solving anything: that is what escalates here.
MILD_NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "有点失望",
    "不太满意",
    "不太高兴",
    "有点烦",
    "无语",
    "太慢了",
    "等了好久",
    "怎么还没",
    "什么时候能解决",
    "效率太低",
    "很无奈",
    "frustrating",
    "annoying",
    "still waiting",
    "taking too long",
    "not happy",
)

# Intensity ranks, exposed for callers that want the trend's shape:
# 0 neutral, 1 mild, 2 frustration, 3 anger. Levels 2 and 3 escalate on
# their own (assess_emotion), so a trajectory only ever observes 0/1.
INTENSITY_NEUTRAL = 0
INTENSITY_MILD = 1
INTENSITY_FRUSTRATION = 2
INTENSITY_ANGER = 3

# Among the last N prior user turns, at least MIN_HITS carried mild
# negativity, and the current turn carries it too.
TRAJECTORY_WINDOW = 4
TRAJECTORY_MIN_HITS = 2


def intensity(message: str) -> int:
    """Intensity rank of one message; 0 when it carries no negativity."""
    if not message:
        return INTENSITY_NEUTRAL
    text = message.lower()
    if any(keyword in text or keyword in message for keyword in ANGER_KEYWORDS):
        return INTENSITY_ANGER
    if any(keyword in text or keyword in message for keyword in FRUSTRATION_KEYWORDS):
        return INTENSITY_FRUSTRATION
    if any(keyword in text or keyword in message for keyword in MILD_NEGATIVE_KEYWORDS):
        return INTENSITY_MILD
    return INTENSITY_NEUTRAL


def trajectory_escalation(previous_user_turns: list[str], current_message: str) -> bool:
    """True when mild negativity persists across recent turns and continues now.

    Precision-first, two conditions, both required: the current turn
    carries mild negativity, and at least ``TRAJECTORY_MIN_HITS`` of the
    last ``TRAJECTORY_WINDOW`` prior user turns did too. One complaint
    followed by normal turns is not a trend; a polite but unsolved
    customer (no negative words at all) never fires from the window alone.
    """
    if intensity(current_message) == INTENSITY_NEUTRAL:
        return False
    levels = [intensity(turn) for turn in previous_user_turns[-TRAJECTORY_WINDOW:]]
    signals = [level for level in levels if level > INTENSITY_NEUTRAL]
    return len(signals) >= TRAJECTORY_MIN_HITS

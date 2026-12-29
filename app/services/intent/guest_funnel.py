"""Select a guest lane, never a product, transaction, policy answer or authorization.

Use the support detector's rules and exemplar matcher before the existing guest
semantic router. The guest index is separate so catalog labels cannot be emitted
inside the support dialogue graph. Catalog evidence is always turn-local.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from app.config.settings import settings
from app.models.enums.intent import Intent
from app.models.schemas.commerce import CommerceView
from app.services.commerce.catalog_lookup import simple_read
from app.services.commerce.guidance import TurnCatalog
from app.services.commerce.visitor_routing import (
    browsing_with_budget,
    discovery_request,
    unsafe_catalog_shortcut,
)
from app.services.embeddings.local_embeddings import LocalEmbeddingService
from app.services.intent.exemplar_store import (
    DEFAULT_INTENT_EXEMPLAR_FILE,
    IntentExemplar,
    IntentExemplarStore,
    load_intent_exemplars,
)
from app.services.intent.guest_glm import GuestEmbeddings, GuestGLMRecall
from app.services.intent.multi_intent import (
    is_blocked_request,
    plausible_mixed_request,
    visible_text,
)
from app.services.intent.rule_based import HANDOFF_KEYWORDS, RuleBasedIntentDetector

_CATALOG = "catalog_search"
# Compete against all support examples, including refund and order vocabulary.
# These are ordinary discovery paraphrases, not evaluation questions or SKUs.
_CATALOG_EXAMPLES = [
    "有什么商品可以挑选",
    "想挑一款轻薄的笔记本电脑",
    "看看有货的商品",
    "这个还有库存吗",
    "还有别的颜色可选吗",
    "便宜一点的有吗",
    "有没有价格更低的款式",
    "给我看看其他尺寸",
    "还能换个颜色看看吗",
    "我想换一种颜色，其他要求不变",
    "按刚才的条件再找一次",
    "预算提高一点，其他条件不变",
    "把预算调低一些再找找",
    "重新按这个价格筛选一下",
    "换回之前的颜色，别的条件照旧",
    "我只想了解商品价格和库存",
    "这种商品要多少钱",
    "这个卖多少钱",
    "what other colors are available",
    "is there a cheaper option",
]
_SUPPORT = re.compile(
    r"你好|您好|在吗|在不在|有人吗|人工|客服|真人|接线员|\b(?:hello|hi|human|agent)\b", re.I
)
_ALTERNATIVE = re.compile(
    r"颜色|色号|换个色|款式|尺寸|尺码|有货|多少钱|便宜|更低|贵一点|\b(?:cheaper|colors?|sizes?)\b",
    re.I,
)
_REVISE = re.compile(r"改成|换成|换回|回到|刚才|之前|重新|不变|那款|可以到|只看")
_SAFE_SUPPORT = {Intent.HANDOFF, Intent.GREETING, Intent.CHITCHAT}
_GREETING_ONLY = re.compile(r"(?:你好|您好|hello|hi)(?:呀|啊|啦|哇|哈)?[!！。,.，\s]*", re.I)
_TRANSLATION = re.compile(
    r"(?:(?:请|帮我|麻烦)?(?:把|将)?\s*翻译(?:一下)?(?:(?:成|为)[\u4e00-\u9fff]{1,4}[语文])?|"
    r"(?:please )?translate(?:\s+(?:into|to) [a-z]+)?)",
    re.I,
)


@dataclass(frozen=True)
class GuestMatch:
    route: Literal["shopping", "support"]
    layer: Literal["rule_based", "vector_recall"]
    confidence: float


class GuestIntentFunnel:
    def __init__(self, recall: IntentExemplarStore | None = None):
        self.rules = RuleBasedIntentDetector()
        self.recall = recall

    async def warmup(self) -> bool:
        return bool(self.recall and await self.recall.warmup())

    async def select(
        self,
        text: str,
        purchase: CommerceView | None,
        catalog: TurnCatalog,
    ) -> GuestMatch | None:
        if not text.strip() or len(text) > 220 or (purchase and purchase.stage != "shopping"):
            return None
        # Quoted shopping terms are content. Only a complete translation
        # request may bypass the LLM; a second independent clause must not.
        visible = visible_text(text)
        if visible != text and _TRANSLATION.fullmatch(visible.strip(" \t\n。.!！?？")):
            return GuestMatch("support", "rule_based", 1.0)
        if re.sub(r"^(?:请|帮我|麻烦)", "", text.strip(" 。.!！").lower()) in HANDOFF_KEYWORDS:
            return GuestMatch("support", "rule_based", 1.0)
        if unsafe_catalog_shortcut(text):
            return None
        read = simple_read(text)
        alternative = bool(_ALTERNATIVE.search(text))
        support = bool(_SUPPORT.search(text)) and len(text) <= 32
        if not (read or alternative or support):
            return None
        rules = await self.rules.detect_multi(text)
        if rules.co_detected:
            return None
        primary = rules.primary
        if support:
            if (
                read
                or alternative
                or (primary.intent == Intent.GREETING and not _GREETING_ONLY.fullmatch(text))
                or plausible_mixed_request(text)
                or re.search(
                    r"买|选购|推荐|商品|产品|购物|上架|看看|想要|来一|有没|挑|找(?!人|客服)", text
                )
                or re.search(r"[，,。;；]\s*\S", text)
            ):
                return None
            if primary.intent in _SAFE_SUPPORT and primary.confidence >= 0.7:
                return GuestMatch("support", "rule_based", primary.confidence)
            if primary.intent != Intent.UNKNOWN:
                return None
        else:
            if primary.intent != Intent.UNKNOWN and primary.confidence >= 0.7:
                return None
            # Selection needs catalog evidence even if a vector looks convincing.
            brief = await catalog.brief(text, require_cue=False)
            if not catalog.full:
                return None
            active = next(
                (c for c in catalog.full.categories if c.category_id == catalog.previous_category),
                None,
            )
            if not brief and (not active or any(c.name in text for c in catalog.full.categories)):
                return None
            if (
                read
                and brief
                and (
                    browsing_with_budget(text)
                    or discovery_request(text)
                    or re.search(r"库存|价格|现货|\b(?:price|stock)\b", text, re.I)
                )
            ):
                return GuestMatch("shopping", "rule_based", 0.99)
            if (
                active
                and read
                and _REVISE.search(text)
                and (
                    re.search(r"\d+元|价格|库存|现货", text)
                    or any(
                        a.name in text and any(len(v) > 1 and v in text for v in a.allowed_values)
                        for a in active.attributes
                    )
                )
            ):
                return GuestMatch("shopping", "rule_based", 0.96)
        if self.recall is None or is_blocked_request(text) or plausible_mixed_request(text):
            return None
        hit = await self.recall.match_label(text)
        if hit is None:
            return None
        if support and hit.label in {i.value for i in _SAFE_SUPPORT}:
            return GuestMatch("support", "vector_recall", hit.confidence)
        if not support and hit.label == _CATALOG:
            return GuestMatch("shopping", "vector_recall", hit.confidence)
        return None


def guest_entries() -> list[IntentExemplar]:
    entries = load_intent_exemplars(DEFAULT_INTENT_EXEMPLAR_FILE)
    if entries:
        entries.append(IntentExemplar(_CATALOG, _CATALOG_EXAMPLES))
    return entries


@lru_cache(maxsize=3)
def _shared_funnel(provider: str) -> GuestIntentFunnel:
    entries = guest_entries() if provider != "off" else []
    if not entries:
        return GuestIntentFunnel()
    if provider == "glm" and settings.GLM_API_KEY:
        return GuestIntentFunnel(
            GuestGLMRecall(
                GuestEmbeddings(settings.GLM_API_KEY),
                entries,
                settings.GUEST_INTENT_GLM_THRESHOLD,
                settings.GUEST_INTENT_GLM_MARGIN,
                settings.INTENT_EXEMPLAR_RETRY_BACKOFF_SECONDS,
            )
        )
    return GuestIntentFunnel(
        IntentExemplarStore(
            LocalEmbeddingService("bge-small-zh-v1.5", local_files_only=True),
            entries,
            threshold=settings.INTENT_EXEMPLAR_SIMILARITY_THRESHOLD,
            margin=settings.INTENT_EXEMPLAR_MARGIN,
            retry_backoff_seconds=settings.INTENT_EXEMPLAR_RETRY_BACKOFF_SECONDS,
        )
    )


def get_guest_intent_funnel(*, allow_remote: bool = True) -> GuestIntentFunnel | None:
    if not settings.GUEST_INTENT_FUNNEL_ENABLED:
        return None
    if not settings.GUEST_INTENT_VECTOR_ENABLED:
        return _shared_funnel("off")
    provider = settings.GUEST_INTENT_EMBEDDING_PROVIDER
    if provider == "auto":
        provider = "glm" if settings.EMBEDDING_PROVIDER == "glm" else "local"
    if not allow_remote:
        provider = "local"
    if provider == "glm" and not settings.GLM_API_KEY:
        return _shared_funnel("off")
    return _shared_funnel(provider)


async def close_guest_intent_funnel(funnel: GuestIntentFunnel | None) -> None:
    if funnel and isinstance(funnel.recall, GuestGLMRecall):
        _shared_funnel.cache_clear()
        await funnel.recall.close()

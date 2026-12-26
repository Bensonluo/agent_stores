"""Recover narrow, turn-local catalog filters from authoritative vocabularies.

These are read filters, never transaction authorizations or durable preferences.
The planner still chooses the category. A page of samples is not the catalog:
intersect unambiguous literal criteria before selecting representatives.
"""

import re
from decimal import Decimal

from app.models.schemas.commerce import CatalogCategory, CatalogFilters, CatalogItem

_CLAUSES = re.compile(r"[，,;；。!！?？]|(?<!\d)\.|\.(?!\d)")
_WEAK = re.compile(
    r"不要|不必|不需要|不一定|不想|没必要|最好|优先|偏好|也行|也可以|随便|或者?|还是|不限|"
    r"\b(?:no|not|without|don't|dont|or|either|prefer\w*|optional|nice|instead)\b",
    re.I,
)
_JOINT = re.compile(r"必须|都要|且|同时|还得|\b(?:must|need|require|both)\b", re.I)
_ONLY = re.compile(r"只(?:要|看|找|接受)|仅(?:要|看|限|接受)|\bonly\b", re.I)
_SEARCH = re.compile(
    r"找|列|挑|搜索|查找|看看|(?:有没有|有什么|有.{1,50}吗)|\d+\s*(?:元|块|款)|[两三四五几]款"
)
_UNITS = r"(?:\d{1,3}(?:,\d{3})+|\d{1,9})(?:\.\d{1,2})?"
_CAP = re.compile(
    rf"(?<![\d,.-])({_UNITS})\s*(?:元|块)\s*(?:以内|之内|以下|内|封顶)|"
    rf"(?:不超过|最多(?:能花)?|上限(?:为|是)?|\b(?:under|at most|up to)\s+)\s*"
    rf"(?:[¥￥]\s*)?({_UNITS})\s*(?:元|块|yuan\b|rmb\b|cny\b)",
    re.I,
)
# A bare count only acts as a shopping ceiling in a direct price question.
# Do not convert capacities, sizes, stocks or quantities into monetary limits.
_BROWSE_CAP = re.compile(rf"(有|预算|找)\s*({_UNITS})\s*以内(?=的)")
# An explicit revision of a price field is a monetary value even when the
# visitor omits the currency. The storefront quotes in CNY. Clause boundaries
# keep a size, duration or product code from being read as an amount.
_BUDGET_UPDATE_CAP = re.compile(
    rf"(?:(?:预算|价格上限)\s*(?:改(?:成|为)|调(?:成|到|为)|降(?:到|至)|提(?:到|至)|"
    rf"变(?:成|为)|现在是|为|[：:])|\bbudget\s+(?:is now|now|changed to|reduced to|increased to))\s*"
    rf"(?:[¥￥]\s*)?({_UNITS})\s*(?:元|块|yuan|cny|rmb)?(?=\s*(?:以内|以下|[，,。.!！?？；;]|$))",
    re.I,
)
_SUBTYPE_AXIS = re.compile(
    r"^(?:产品)?(?:类型|品类|类别|种类|品种)$|^(?:product\s+)?(?:type|kind|category)$", re.I
)
_BARE_CAP = re.compile(
    rf"(?:(?:预算|上限)\s*)?(?:[¥￥]\s*)?({_UNITS})\s*(?:以内|之内|以下|内|封顶)",
    re.I,
)
_BROWSE_COMMAND = re.compile(
    r"(?:请)?(?:先)?(?:给我|帮我|我想)?(?:看看|看一下|找找|推荐(?:几款)?|选几款|挑几款)(?:吧|呢)?",
    re.I,
)
_POLICY_TOPIC = re.compile(
    r"政策|退货|退款|换货|售后|保修|运费|发票|开票|授权|正品|配送|送货|"
    r"\b(?:returns?|refunds?|warranty|guarantee|invoice|shipping|postage|delivery|authenticity|policy)\b",
    re.I,
)
_POLICY_QUESTION = re.compile(
    r"必须(?:支持|可以|允许)|需要支持|要求支持|可否|能不能|可不可以|是否|能否|可以吗|"
    r"谁(?:付|承担)|什么|为何|何时|怎么|哪里|多久|多少钱|问|告诉|说明|讲|咨询|吗|"
    r"\b(?:policy|how|what|can|who|where|would|do you|does|must support)\b",
    re.I,
)
_OTHER_PRODUCT_ACTION = re.compile(
    r"再加|搭配|配一|买|找|挑|选购|推荐|比较|对比|换一|"
    r"\b(?:buy|find|show|recommend|compare|checkout|bundle)\b",
    re.I,
)
_MEASURED = re.compile(
    r"实测|测评数据|测试(?:数据|报告|结果)|\b(?:measured|benchmarks?|test results?)\b", re.I
)


def explicit_price_cap(message: str) -> int | None:
    """Recognize one monetary or explicit shopping ceiling, never a bare spec."""
    values = {
        int(Decimal((left or right).replace(",", "")) * 100)
        for left, right in _CAP.findall(message)
    }
    values.update(
        int(Decimal(value.replace(",", "")) * 100) for _, value in _BROWSE_CAP.findall(message)
    )
    values.update(
        int(Decimal(value.replace(",", "")) * 100) for value in _BUDGET_UPDATE_CAP.findall(message)
    )
    # A standalone amount without a currency is accepted only alongside
    # a single clear shopping request, not as an arbitrary count.
    if _direct_target(message):
        for clause in _CLAUSES.split(message):
            if match := _BARE_CAP.fullmatch(clause.strip()):
                values.add(int(Decimal(match[1].replace(",", "")) * 100))
    if len(values) != 1 or re.search(
        r"不限|不限制|不再|或者?|不对|\b(?:or|instead|not)\b", message, re.I
    ):
        return None
    return next(iter(values))


def _direct_target(message: str) -> str | None:
    """Accept a single affirmative shopping object, never an incidental mention."""
    # Remove only explicitly independent monetary/policy clauses for target
    # inference. The original full message still reaches the planner and
    # all policy checks run independently. A second shopping directive,
    # unrecognized side task, comparison or alternative leaves scope open.
    text = _CAP.sub("", message)
    text = _BROWSE_CAP.sub(r"\1", text)
    clauses = [clause.strip() for clause in _CLAUSES.split(text) if clause.strip()]
    requests = [
        clause
        for clause in clauses
        if not _BARE_CAP.fullmatch(clause)
        and not (
            _POLICY_TOPIC.search(clause)
            and _POLICY_QUESTION.search(clause)
            and not _OTHER_PRODUCT_ACTION.search(clause)
        )
        and not re.fullmatch(
            r"(?:预算|价格|价钱|超(?:出|过)?(?:预算|上限|价位))(?:的|范围|内|外|就|请|别|不|用|要|推荐|展示|显示|列|出|发|来|了|限制){0,12}",
            clause,
        )
    ]
    # The object can precede a standalone browsing command. A lone object
    # without an affirmative request remains insufficient evidence.
    object_first = (
        len(requests) == 2
        and sum(bool(_BROWSE_COMMAND.fullmatch(clause)) for clause in requests) == 1
    )
    if object_first:
        requests = [clause for clause in requests if not _BROWSE_COMMAND.fullmatch(clause)]
    if len(requests) != 1 or re.search(
        r"不|别|没(?!有)|比较|对比|和|与|、|或|搭配|组合|换|替|再加|[+＋]|\b(?:or|and|with|instead|not|compare)\b",
        requests[0],
        re.I,
    ):
        return None
    if object_first:
        return requests[0].casefold()
    match = re.fullmatch(
        r"(?:(?:请)?(?:你们|帮我|给我|我)?(?:想)?(?:推荐|寻找|找|买|选购|挑|选|看看|有什么|有没有|有)"
        r"\s*(?:[一二两三四五六七八九十几\d]+(?:个|台|件|款|副|把|套|只|双|本|部|条|张)|(?:个|款|台|副|件|把)|(?:双|套)\s+)?"
        r"|(?:please\s+)?(?:find|show|recommend)\s+(?:me\s+)?(?:an?\s+)?)"
        r"\s*的?\s*(.{2,100}?)(?:吗|呢|吧)?",
        requests[0],
        re.I,
    )
    return match[1].strip().casefold() if match else None


def _target_subtypes(category: CatalogCategory, target: str) -> set[str]:
    """Exact subtype nouns may be qualified by a provider category's head.

    For example, a provider can expose a broader equipment category with a
    narrower product type. This only joins a known type value to a prefix or
    suffix of that category's own title, never to an arbitrary new noun.
    """
    matches: set[str] = set()
    name = category.name.casefold()
    for axis in category.attributes:
        if not _SUBTYPE_AXIS.fullmatch(axis.name):
            continue
        for value in axis.allowed_values:
            normalized = value.casefold()
            if target == normalized or target.endswith("的" + normalized):
                matches.add(value)
            elif len(normalized) >= 2 and target.startswith(normalized):
                head = target[len(normalized) :].strip().removeprefix("的").strip()
                if len(head) >= 2 and (name.startswith(head) or name.endswith(head)):
                    matches.add(value)
    return matches


def requested_category(message: str, categories: list[CatalogCategory]) -> CatalogCategory | None:
    """Require a whole category as the head noun of a positive request."""
    target = _direct_target(message)
    if not target:
        return None
    # Exact category names take precedence over shorter names and subtype
    # values that happen to overlap.
    exact = [c for c in categories if len(c.name) >= 2 and target == c.name.casefold()]
    if exact:
        return exact[0] if len(exact) == 1 else None
    matches = []
    for category in categories:
        name = category.name.casefold()
        if len(name) < 2 or not target.endswith(name):
            continue
        modifier = target[: -len(name)].strip()
        literal = modifier.removesuffix("的").strip()
        if any(c.name.casefold() in literal for c in categories if len(c.name) >= 2):
            continue
        if modifier.endswith("的") or any(
            literal == value.casefold()
            for axis in category.attributes
            for value in axis.allowed_values
        ):
            matches.append(category)
    # Some catalog categories contain product types as filterable values.
    # Only an exact, unique type name can identify a parent category. Generic
    # specifications such as a color or a shared type remain open to the model.
    if not matches:
        matches = [
            category for category in categories if len(_target_subtypes(category, target)) == 1
        ]
    if len(matches) != 1:
        return None
    return matches[0]


def unverified_measurements(message: str, items: list[CatalogItem]) -> bool:
    """A general product specification does not substantiate a measured result."""
    return bool(items and _MEASURED.search(message)) and not any(
        _MEASURED.search(key) for item in items for key in item.attributes
    )


def _literal_values(category: CatalogCategory, message: str) -> dict[str, str]:
    clauses = [part.strip() for part in _CLAUSES.split(message) if part.strip()]
    # A compound need may be a request for several products. Do not transfer
    # requirements across targets, or impose a single value on alternatives.
    if re.search(
        r"分别|另[一外]|再加|一套|组合|\b(?:bundle|another|respectively)\b|\bSKU-", message, re.I
    ):
        return {}
    literals: dict[str, set[str]] = {}
    for axis in category.attributes:
        for value in axis.allowed_values:
            if (
                2 <= len(value) <= 64
                and not value.isdecimal()
                and value.casefold() in message.casefold()
            ):
                literals.setdefault(value, set()).add(axis.name)
        # A numeric axis can be requested outside its vocabulary. Resolve
        # only a uniquely identified unit explicitly required by the visitor.
        if all(v.isdecimal() for v in axis.allowed_values):
            for part in clauses:
                if _ONLY.search(part):
                    match = re.search(r"(?<![.\d])(\d{1,6})\s*([^\d\s]{1,8})$", part)
                    if match and axis.name.endswith(match[2]):
                        literals.setdefault(match[1], set()).add(axis.name)
    target = _direct_target(message)
    subtype_values = _target_subtypes(category, target) if target else set()
    confirmed: dict[str, list[str]] = {}
    scoped = False
    for value, keys in literals.items():
        if len(keys) != 1 or any(
            value != other and value.casefold() in other.casefold() for other in literals
        ):
            continue
        token = re.escape(value)
        if value.isascii():
            token = rf"(?<![a-z0-9]){token}(?![a-z0-9])"
        mentions = [part for part in clauses if re.search(token, part, re.I)]
        if not mentions or any(_WEAK.search(part) for part in mentions):
            continue
        attached = (
            target == value.casefold() or (len(subtype_values) == 1 and value in subtype_values)
        ) or any(
            re.search(token + r"\s*(?:的)?" + re.escape(category.name), part, re.I)
            and _SEARCH.search(part)
            for part in mentions
        )
        exclusive = any(_ONLY.search(part) for part in mentions)
        compound = any(
            _JOINT.search(part)
            or re.fullmatch(token + r"的?", part, re.I)
            or re.search(
                r"[一两三四五六七八九十几\d](?:个|件|款|台|副|块|把|包)\s*" + token + r"$",
                part,
                re.I,
            )
            for part in mentions
        )
        if attached or exclusive or compound:
            confirmed.setdefault(next(iter(keys)), []).append(value)
            scoped |= attached or exclusive
    attrs = {key: values[0] for key, values in confirmed.items() if len(values) == 1}
    # A standalone assertion stays in the existing advisory conflict flow,
    # where the visitor can explicitly inspect and compare conflicting SKUs.
    return attrs if scoped or len(attrs) > 1 else {}


def constrain_search(
    category: CatalogCategory | None, message: str, filters: CatalogFilters | None
) -> tuple[CatalogFilters | None, dict[str, str]]:
    """Apply direct product modifiers and joint constraints on a single category."""
    if not category or not message:
        return filters, {}
    original = filters or CatalogFilters()
    cap = explicit_price_cap(message)
    # Do not allocate a combined budget, or hide a named product being
    # inspected. The ordinary final budget projection handles those paths.
    if (
        cap is not None
        and not re.search(r"组合|整套|总共|总价|\b(?:bundle|total|sku-|prd-)", message, re.I)
        and (original.min_price_minor is None or original.min_price_minor <= cap)
        and (original.max_price_minor is None or cap < original.max_price_minor)
    ):
        filters = original = original.model_copy(update={"max_price_minor": cap})
    attrs = _literal_values(category, message)
    if not attrs:
        return filters, {}
    merged = {**original.attributes, **{key: [value] for key, value in attrs.items()}}
    if len(merged) > 8:
        return filters, {}
    return original.model_copy(update={"attributes": merged}), attrs

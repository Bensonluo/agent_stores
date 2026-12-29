"""Recover narrow, turn-local catalog filters from authoritative vocabularies.

These are read filters, never transaction authorizations or durable preferences.
The planner still chooses the category. A page of samples is not the catalog:
intersect unambiguous literal criteria before selecting representatives.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from app.models.schemas.commerce import CatalogCategory, CatalogFilters, CatalogItem
from app.services.commerce.catalog_domains import DOMAIN_FRAME
from app.services.commerce.visitor_routing import explicit_order_lookup, read_only_service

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
    rf"(?:不超过|(?<![能是不])不能超过|最多(?:能花)?|上限(?:为|是)?|\b(?:under|at most|up to)\s+)\s*"
    rf"(?:[¥￥]\s*)?({_UNITS})\s*(?:元|块|yuan\b|rmb\b|cny\b)",
    re.I,
)
# A bare count only acts as a shopping ceiling in a direct price question.
# Do not convert capacities, sizes, stocks or quantities into monetary limits.
_BROWSE_CAP = re.compile(rf"(有|预算|找)\s*({_UNITS})\s*以内(?=的)")
_ITEM_PRICE_CAP = re.compile(
    rf"(?:单(?:个|台|件|副|把|套|只|双|本|部|条|张|份|根)(?:预算|价格)?|预算|价格)"
    rf"\s*(?:上限(?:为|是)?|最多|不超过)\s*({_UNITS})(?=\s*(?:[，,。.!！?？；;]|$))",
    re.I,
)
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
_STATED_BUDGET = re.compile(
    rf"(?:我的|本次)?预算\s*(?:为|是|[：:])?\s*[¥￥]?\s*({_UNITS})\s*(?:元|块)"
)
_BARE_CAP = re.compile(
    rf"(?:(?:预算|上限)\s*)?(?:[¥￥]\s*)?({_UNITS})\s*(?:以内|之内|以下|内|封顶)",
    re.I,
)
# A request for product facts does not introduce another product. Only accept
# whole clauses made of known fields, leaving comparisons and other nouns open.
_BROWSE_FIELD = r"(?:款式|型号|规格|颜色|价格|价钱|库存)"
_BROWSE_COMMAND = re.compile(
    r"(?:请)?(?:先)?(?:给我|帮我|我想)?(?:看看|看一下|找找|推荐(?:几款)?|选几款|挑几款)"
    rf"(?:(?:有哪些|有什么)?{_BROWSE_FIELD}(?:(?:和|及|、){_BROWSE_FIELD}){{0,3}})?(?:吧|呢)?",
    re.I,
)
_POLICY_TOPIC = re.compile(
    r"政策|退货|退款|换货|(?:拆封|开封|试用).{0,12}退|售后|保修|运费|发票|开票|授权|正品|配送|送货|"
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


# Catalog growth is optional for a visitor who explicitly limits this search
# to existing inventory. A hard specification or refusal of substitute goods
# alone is insufficient evidence for this restriction.
_EXISTING_CATALOG_REQUEST = re.compile(
    r"(?:只|仅)(?:要|需|需要|想|允许|限于|限)?\s*(?:在|用)?\s*"
    r"(?:查询|搜索|查看|查|找|看|展示|推荐|使用|浏览)?\s*"
    r"(?:现有|已有|当前已有|目前已有|现在已有|已经存在|现存|当前|目前|已经上架|已上架)(?:的)?(?:目录|库存|商品|货架|类别|类目)|"
    r"\b(?:only|just)\s+(?:(?:search|check|look at|show|use)\s+)?(?:the\s+)?"
    r"(?:existing|current|already listed)\s+(?:catalog(?:ue)?|inventory|products|categories)\b",
    re.I,
)
_CATALOG_CREATION = r"(?:生成|创建|新建|新增|铸造|铸出|上架|补充|补上|扩充|扩展)"
_CATALOG_OBJECT = r"(?:商品|产品|SKU|类目|类别|目录|货品|库存)"
_DENY_CATALOG_CREATION = re.compile(
    rf"(?:不要|不必|不需要|无需|不用|别|请勿|禁止|不允许|不准)\s*"
    rf"(?:额外|临时|现场|自行|自动|为我|帮我|给我|再|另外|虚构)*\s*{_CATALOG_CREATION}"
    rf"(?:\s*(?:或|和|及|以及)\s*{_CATALOG_CREATION})*\s*"
    rf"(?:任何|一个|一些|新的|新|模拟|虚拟|额外|不存在的)*\s*{_CATALOG_OBJECT}"
    rf"(?!的?(?:推荐|详情|表格|说明|比较|清单|描述|信息|链接|图片|文案|政策))"
    rf"(?!\s*(?:到|进|至)(?:我的|当前|这个)?购物车)|"
    r"\b(?:do not|don't|never|no need to)\s+(?:generate|create|mint|invent|expand|add\s+new)\s+"
    r"(?:any\s+|new\s+|additional\s+|simulated\s+|virtual\s+)*"
    r"(?:products|items|categories|catalog(?:ue)|inventory)\b"
    r"(?!\s+(?:recommendations?|information|tables?|to\s+(?:my\s+|the\s+)?(?:shopping\s+)?cart))",
    re.I,
)
_REPORT_NO_MATCH = re.compile(
    r"(?:如果|若|假如|要是)?\s*(?:(?:现有)?(?:目录|库存|货架)(?:里|中)?)?\s*"
    r"(?:没有|不存在|没货|无货|找不到|查不到|没找到|未找到|未匹配到|无匹配商品)"
    r"(?:符合(?:这些|上述|我的)?条件的(?:商品|款式)?|满足(?:这些|上述|我的)?要求的(?:商品|款式)?|"
    r"匹配的?(?:商品|款式)?|合适的(?:商品|款式)?|现货)?"
    r"\s*(?:就|那就|的话(?:就)?|则|[，,])\s*(?:请|直接|如实|明确)*\s*"
    r"(?:告诉我(?:没有|暂无|未找到|没找到)?|(?:说|说明|回复)(?:没有|暂无|未找到|没找到|没有匹配商品|不符合))"
    r"(?=\s*(?:[，,。！？!?；;]|$))|"
    r"\bif\s+(?:there (?:are|is) no (?:matches|matching (?:items|products))|there are none|"
    r"none match(?:es)?|nothing matches|(?:it|the product) (?:is|'s) unavailable)"
    r"\s*[,;]?\s*(?:just|simply|please)\s+(?:tell me|say (?:so|no matches|unavailable))"
    r"(?=\s*(?:[,.!?;]|$))",
    re.I,
)


def existing_catalog_only(message: str) -> bool:
    """Recognize an explicit, current-turn limit on creating catalog items."""
    return any(
        pattern.search(message)
        for pattern in (_EXISTING_CATALOG_REQUEST, _DENY_CATALOG_CREATION, _REPORT_NO_MATCH)
    )


def explicit_price_cap(message: str, *, category_name: str = "") -> int | None:
    """Recognize one monetary or explicit shopping ceiling, never a bare spec."""
    values = {
        int(Decimal((left or right).replace(",", "")) * 100)
        for left, right in _CAP.findall(message)
    }
    values.update(
        int(Decimal(value.replace(",", "")) * 100) for _, value in _BROWSE_CAP.findall(message)
    )
    values.update(
        int(Decimal(value.replace(",", "")) * 100) for value in _ITEM_PRICE_CAP.findall(message)
    )
    values.update(
        int(Decimal(value.replace(",", "")) * 100) for value in _BUDGET_UPDATE_CAP.findall(message)
    )
    for clause in _CLAUSES.split(message):
        clause = clause.strip()
        # Bind a category-prefixed budget only to the selected catalog noun.
        # Other categories and combined budgets must retain their own scope.
        if category_name and clause.startswith(category_name):
            clause = clause[len(category_name) :].strip().removeprefix("的")
        if match := _STATED_BUDGET.fullmatch(clause):
            values.add(int(Decimal(match[1].replace(",", "")) * 100))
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
        and not _STATED_BUDGET.fullmatch(clause)
        and not re.fullmatch(
            r"(?:只|仅)(?:看|列|展示)(?:有现货|有货)的?|(?:先|暂时)?(?:不要|别|不)(?:下单|加购|加购物车)",
            clause,
        )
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
    match = re.fullmatch(
        r"(?:(?:请)?(?:你们|帮我|给我|我)?(?:想|要)?(?:推荐|寻找|找|买|选购|挑|选|看看|有什么|有没有|有)"
        r"\s*(?:[一二两三四五六七八九十几\d]+(?:个|台|件|款|副|把|套|只|双|本|部|条|张)|(?:个|款|台|副|件|把)|(?:双|套)\s+)?"
        r"|(?:please\s+)?(?:find|show|recommend)\s+(?:me\s+)?(?:an?\s+)?)"
        r"\s*的?\s*(.{2,100}?)(?:吗|呢|吧)?",
        requests[0],
        re.I,
    )
    if match:
        return match[1].strip().casefold()
    return requests[0].casefold() if object_first else None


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


def _positive_feature(category: CatalogCategory, modifier: str) -> dict[str, str]:
    """Resolve a feature noun only when its vocabulary defines one positive value."""
    modifier = re.sub(r"^(?:支持|具备|带|有)\s*", "", modifier.removesuffix("的").strip())
    matches: dict[str, str] = {}
    for axis in category.attributes:
        name = axis.name.casefold()
        if modifier != name:
            continue
        negative = re.compile(
            r"^(?:无|不支持|不带|没有|未配备|no\s+|without\s+|not supported\s+)"
            + re.escape(name)
            + r"$"
        )
        positives = [
            value for value in axis.allowed_values if not negative.fullmatch(value.casefold())
        ]
        if (
            len(positives) == 1
            and len(axis.allowed_values) >= 2
            and name in positives[0].casefold()
        ):
            matches[axis.name] = positives[0]
    return matches if len(matches) == 1 else {}


# A narrow grammar for specifications attached to one catalog noun, including
# an explicit requirement list whose quantifier follows rather than precedes it.
_LIST_SEPARATOR = re.compile(r"、|以及|和|及|与|\band\b", re.I)
_REQUIRED_PREFIX = re.compile(
    r"^(?:我(?:们)?\s*)?(?:必须|一定要|需要|要求|只(?:要|接受)|要|"
    r"(?:I\s+)?(?:must|need|require)\b)\s*(?:是|有|为)?\s*",
    re.I,
)
_ALL_REQUIRED = re.compile(
    r"^(?:(?:这|上述|以上|前述)(?:[一二两三四五六七八九十\d]+[个项条])?"
    r"(?:条件|要求|规格|属性)(?:都|均|全部)?(?:不能少|不能缺|不可少|必须满足|必须有|要满足)|"
    r"缺一不可|(?:all|both)\s+(?:of\s+)?(?:these\s+)?(?:requirements|conditions|specifications)"
    r"\s+(?:are required|must be met))$",
    re.I,
)
_LIST_NEGATION = re.compile(
    r"不(?:是|买|要|选|接受|支持|推荐|考虑|用|需)|没有|并非|排除|拒绝|"
    r"\b(?:exclude|avoid|without|cannot|can't|no|not)\b",
    re.I,
)
_REQUIREMENT_TARGET = re.compile(
    r"买|找|选购|挑|推荐|需要|想要|(?:我(?:们)?(?:还)?要)|\b(?:buy|find|choose|recommend|need|want)\b",
    re.I,
)
AttributeConstraints = dict[str, str | tuple[str, ...]]
_COUNT = r"[1-9]\d?|[一二两三四五六七八九十]"
_CLASSIFIER = r"(?:个|台|件|副|把|套|只|双|本|部|条|张|份|根|瓶|包)"
_QUANTITY_ITEM = re.compile(
    rf"^(?:(?:请)?(?:帮我|给我|我(?:们)?)?(?:想)?(?:要|买|找|挑|选|配|搭配|搭|再加|加)?)\s*"
    rf"({_COUNT})\s*{_CLASSIFIER}\s*(.+)$",
    re.I,
)
_QUANTITY_JOIN = re.compile(
    rf"(?:再加|加|搭配|配|以及|和|与|\band\b)(?=\s*(?:{_COUNT})\s*{_CLASSIFIER})",
    re.I,
)
_BUNDLE_SIGNAL = re.compile(
    r"组合|搭配|配[一二两三四五六七八九十\d]|合起来|合计|总价|总预算|总共|整套|新增预算|整车预算|\bbundle\b",
    re.I,
)
_BUNDLE_CAP = re.compile(
    rf"(?P<label>新增(?:商品)?预算|(?:整个购物车|整车|购物车)(?:总价|总?预算)|总价|总计|合计|合起来|总预算|组合预算|总共|整套)"
    rf"\s*(?:预算|价格)?\s*(?:共计?|合计)?\s*(?:不超过|最多|上限(?:为|是)?|在)?\s*"
    rf"(?P<amount>{_UNITS})\s*(?:元|块|yuan|rmb|cny)?\s*(?:以内|以下|内|封顶|(?=[，,。.!！?？；;]|$))",
    re.I,
)
_SHARED_QUANTITY = re.compile(rf"各(?:要|买|来)?\s*({_COUNT})\s*{_CLASSIFIER}$")
_GROUP_START = re.compile(
    r"^(?:请)?(?:再)?(?:帮我|给我|我(?:们)?)?(?:想)?(?:要|买|找|挑|选|搭配|配|搭|推荐)?\s*(?:一套|一组)?"
)
_GROUP_JOIN = re.compile(r"\s*(?:、|以及|和|与|[+＋])\s*")
_UNPARSED_ITEM_ACTION = re.compile(
    r"^(?:请|先|我(?:们)?|想|帮我|给我|再|还|另外|顺便|同时|也)*"
    r"(?:买|找|挑|选购|配|搭配|加|添置|再给我)|"
    r"(?:还|也)(?:要|想买|需要)|(?:再|顺便)(?:给我|要|买|加|找|挑|配|来|带)|^另外",
    re.I,
)


@dataclass(frozen=True)
class CatalogNeed:
    """An explicitly quantified line, resolved against one provider category."""

    category_id: str
    quantity: int
    attributes: dict[str, str]
    # A shortened name must be searched as given. Only actual provider rows
    # in the intended category can then be used for a preview.
    query: str | None = None
    category_name: str | None = None

    def matches(self, item: CatalogItem) -> bool:
        # Older family catalogs publish a product ID and family title but
        # no category ID. Require *both* to agree with the provider taxonomy.
        # Never infer a family from a name alone or override an explicit ID.
        if item.category_id is None:
            if (
                not self.category_name
                or item.product_id != self.category_id
                or item.name.partition(" · ")[0] != self.category_name
            ):
                return False
        elif item.category_id != self.category_id:
            return False
        return matches_attributes(item, self.attributes)


def matches_attributes(item: CatalogItem, attrs: Mapping[str, str | tuple[str, ...]]) -> bool:
    return all(
        item.attributes.get(key) in (values if isinstance(values, tuple) else (values,))
        for key, values in attrs.items()
    )


# Compare only scalar physical quantities from the provider's own vocabulary.
# Keeping canonical units dimensioned avoids confusing capacities, weights,
# lengths, product model codes, memory sizes and prices.
_MEASURE_FACTORS: dict[str, tuple[str, int]] = {
    "毫米": ("length", 1),
    "mm": ("length", 1),
    "厘米": ("length", 10),
    "cm": ("length", 10),
    "米": ("length", 1000),
    "m": ("length", 1000),
    "毫升": ("volume", 1),
    "ml": ("volume", 1),
    "升": ("volume", 1000),
    "l": ("volume", 1000),
    "克": ("mass", 1),
    "g": ("mass", 1),
    "千克": ("mass", 1000),
    "公斤": ("mass", 1000),
    "kg": ("mass", 1000),
}
_SCALAR_MEASUREMENT = re.compile(
    r"(?<![\d.])(\d{1,9}(?:\.\d{1,6})?)\s*"
    r"(毫升|毫米|厘米|千克|公斤|米|升|克|ml|mm|cm|kg|m|l|g)(?![a-z0-9.])",
    re.I,
)
_MEASURE_AXES = {
    "length": re.compile(
        r"长度|宽度|高度|直径|厚度|深度|口径|距离|尺寸|length|width|height|diameter|thickness|depth|distance",
        re.I,
    ),
    "volume": re.compile(r"容量|容积|体积|capacity|volume", re.I),
    "mass": re.compile(r"重量|净重|毛重|克重|质量|weight|mass", re.I),
}
_GENERIC_MEASURE_AXIS = re.compile(r"规格|尺寸|大小|size|specification", re.I)
_COUNTED_SPEC = re.compile(r"([0-9]{1,3}|[一二两三四五六七八九十]{1,3})([\u3400-\u9fff]{1,4})$")
_GENERIC_COUNT_AXIS = re.compile(r"规格|数量|尺寸|计数|容量|size|count|quantity", re.I)


def _count_value(text: str) -> int | None:
    if text.isdecimal():
        return int(text)
    units = "一二三四五六七八九"
    normalized = text.replace("两", "二")
    if normalized in units:
        return units.index(normalized) + 1
    if re.fullmatch(r"[一二三四五六七八九]?十[一二三四五六七八九]?", normalized):
        left, right = normalized.split("十")
        return (units.index(left) + 1 if left else 1) * 10 + (
            units.index(right) + 1 if right else 0
        )
    return None


def _count_aliases(axis: str, value: str) -> set[str]:
    """Chinese numerals can spell the exact same count on a known catalog axis."""
    match = _COUNTED_SPEC.fullmatch(value.strip())
    if not match or (match[2] not in axis and not _GENERIC_COUNT_AXIS.fullmatch(axis)):
        return set()
    number = _count_value(match[1])
    if number is None or not 1 <= number <= 99:
        return set()
    tens, ones = divmod(number, 10)
    units = "一二三四五六七八九"
    chinese = (
        (units[tens - 1] if tens > 1 else "") + "十" + (units[ones - 1] if ones else "")
        if tens
        else units[ones - 1]
    )
    aliases = {str(number) + match[2], chinese + match[2]}
    if number == 2:
        aliases.add("两" + match[2])
    return aliases


def _measurement_value(match: re.Match[str]) -> tuple[str, Decimal]:
    dimension, factor = _MEASURE_FACTORS[match[2].casefold()]
    return dimension, Decimal(match[1]) * factor


def _catalog_measurement(axis: str, value: str) -> tuple[str, Decimal] | None:
    """Recognize a measurement only when the axis can carry that dimension."""
    match = _SCALAR_MEASUREMENT.fullmatch(value.strip())
    if match is None:
        return None
    dimension, amount = _measurement_value(match)
    if _MEASURE_AXES[dimension].search(axis):
        return dimension, amount
    # G/M in a generic SKU specification can denote generations or
    # model suffixes. Require a conventional physical unit spelling.
    if _GENERIC_MEASURE_AXIS.fullmatch(axis.strip()) and match[2] not in {"G", "M"}:
        return dimension, amount
    return None


def _complete_modifiers(category: CatalogCategory, modifier: str) -> dict[str, str] | None:
    """Require a unique, complete tokenization of attached catalog attributes."""
    raw_expression = re.sub(r"\s+", "", modifier).removesuffix("的")
    expression = raw_expression.casefold()
    if not expression:
        return {}
    if len(expression) > 100 or _WEAK.search(expression) or _LIST_NEGATION.search(expression):
        return None
    tokens: list[tuple[str, str, str]] = []
    measurements = [
        (match.group().casefold(), _measurement_value(match))
        for match in _SCALAR_MEASUREMENT.finditer(raw_expression)
        if match[2] not in {"G", "M"}
    ]
    for axis in category.attributes:
        for value in axis.allowed_values:
            key = re.sub(r"\s+", "", axis.name).casefold()
            normalized = re.sub(r"\s+", "", value).casefold()
            if not normalized or len(normalized) < 2:
                continue
            measurement = _catalog_measurement(axis.name, value)
            aliases = (
                {normalized, *_count_aliases(axis.name, value)} if measurement is None else set()
            )
            if measurement is not None:
                # An exact Chinese unit may border the next catalog token
                # (e.g. 1米USB-C). The complete parse must consume both.
                if normalized.endswith(("米", "升", "克")):
                    aliases.add(normalized)
                for text, actual in measurements:
                    if actual == measurement:
                        aliases.update({text, text + "大小", text + "尺寸", text + "规格"})
            tokens.extend(
                (token, axis.name, value)
                for alias in aliases
                for token in {alias, key + alias, alias + key}
            )
    solutions: set[tuple[tuple[str, str], ...]] = set()

    def parse(rest: str, found: dict[str, str]) -> None:
        if not rest:
            solutions.add(tuple(sorted(found.items())))
            return
        if len(found) >= 8 or len(solutions) > 1:
            return
        for token, key, value in tokens:
            if key not in found and rest.startswith(token):
                parse(rest[len(token) :].removeprefix("的").lstrip("、"), {**found, key: value})

    parse(expression, {})
    return dict(next(iter(solutions))) if len(solutions) == 1 else None


def _quantity_target(
    target: str, categories: list[CatalogCategory]
) -> tuple[CatalogCategory, dict[str, str]] | None:
    target = target.casefold().strip()
    exact = [category for category in categories if category.name.casefold() == target]
    if len(exact) > 1:
        return None
    if not exact:
        # Neutral colloquial modifiers do not introduce a new specification.
        target = re.sub(r"^(?:普通|常规|一般)(?:的)?", "", target)
    suffixes: list[tuple[CatalogCategory, dict[str, str]]] = []
    subtypes: list[tuple[CatalogCategory, dict[str, str]]] = []
    for category in categories:
        name = category.name.casefold()
        if len(name) >= 2 and target.endswith(name):
            attrs = _complete_modifiers(category, target[: -len(name)])
            if attrs is not None:
                suffixes.append((category, attrs))
        elif values := _target_subtypes(category, target):
            for axis in category.attributes:
                if (
                    _SUBTYPE_AXIS.fullmatch(axis.name)
                    and len(values) == 1
                    and next(iter(values)) in axis.allowed_values
                ):
                    subtypes.append((category, {axis.name: next(iter(values))}))
    # A more specific shelf name may absorb an attribute (including a
    # dynamically added shelf). Prefer the unique interpretation that
    # actually proves the most requested values against provider axes.
    if suffixes:
        count = max(len(attrs) for _, attrs in suffixes)
        best = [match for match in suffixes if len(match[1]) == count]
        return best[0] if len(best) == 1 else None
    return subtypes[0] if len(subtypes) == 1 else None


@dataclass(frozen=True)
class BundleCeiling:
    minor: int
    scope: Literal["added", "cart", "unknown"]
    evidence: str


def bundle_ceiling(message: str) -> BundleCeiling | None:
    """Read amount and scope together so an earlier cart cannot change the meaning."""
    ceiling = None
    for match in _BUNDLE_CAP.finditer(message):
        prefix = _CLAUSES.split(message[: match.start()])[-1]
        if _WEAK.search(prefix) or _LIST_NEGATION.search(prefix):
            continue
        value = int(Decimal(match["amount"].replace(",", "")) * 100)
        scope: Literal["added", "cart", "unknown"] = "unknown"
        if match["label"].startswith("新增"):
            scope = "added"
        elif "车" in match["label"]:
            scope = "cart"
        if ceiling and (value != ceiling.minor or scope != ceiling.scope):
            return None
        ceiling = BundleCeiling(value, scope, match[0].strip())
    return ceiling


def explicit_bundle_budget(message: str) -> int | None:
    ceiling = bundle_ceiling(message)
    return ceiling.minor if ceiling else None


def _group_line(text: str, quantity: int, categories: list[CatalogCategory]) -> CatalogNeed | None:
    """Prefer fully specified catalog nouns. Never strip an arbitrary modifier."""
    matched = _quantity_target(text, categories)
    if matched and text.casefold().endswith(matched[0].name.casefold()):
        return CatalogNeed(
            matched[0].category_id, quantity, matched[1], category_name=matched[0].name
        )

    # A category title can have a shorter head that is also a subtype on
    # another shelf. Retain the original query for provider verification.
    # Domain labels only identify optional context, never product features.
    heads = {text}
    for size in range(2, min(len(text) - 1, 7)):
        if any(label.startswith(text[:size]) for _, label in DOMAIN_FRAME):
            heads.add(text[size:])
    choices = [
        row
        for row in categories
        if any(len(head) >= 2 and row.name.endswith(head) for head in heads)
    ]
    # A subtype of this very shelf carries a real filter. Keep it even
    # when the subtype also happens to be the end of the shelf name.
    if len(choices) == 1 and (not matched or matched[0].category_id != choices[0].category_id):
        return CatalogNeed(
            choices[0].category_id, quantity, {}, query=text, category_name=choices[0].name
        )
    if matched and len(choices) <= 1:
        return CatalogNeed(
            matched[0].category_id, quantity, matched[1], category_name=matched[0].name
        )
    return None


def _shared_quantity_needs(
    clauses: list[str], categories: list[CatalogCategory]
) -> list[CatalogNeed]:
    """Bind a single trailing count to a complete list of two to four products."""
    groups = [(i, m) for i, clause in enumerate(clauses) if (m := _SHARED_QUANTITY.search(clause))]
    if len(groups) != 1:
        return []
    index, suffix = groups[0]
    nouns = clauses[index][: suffix.start()].strip()
    first = index
    if not nouns and index:
        first -= 1
        nouns = clauses[first]
    if not nouns or _WEAK.search(nouns) or _LIST_NEGATION.search(nouns):
        return []
    nouns = _GROUP_START.sub("", nouns, count=1)
    targets = _GROUP_JOIN.split(nouns)
    count = _quantity(suffix[1])
    if not 2 <= len(targets) <= 4 or len(targets) * count > 10:
        return []
    for part in clauses[:first] + clauses[index + 1 :]:
        # An instruction to assemble the named list is not an extra line.
        if _GROUP_START.fullmatch(part) and part.endswith(("一套", "一组")):
            continue
        if (
            _QUANTITY_ITEM.fullmatch(part)
            or _UNPARSED_ITEM_ACTION.search(part)
            or any(c.name in part for c in categories)
        ):
            return []
    lines: list[CatalogNeed] = []
    for target in targets:
        need = _group_line(target, count, categories)
        if not need or any(
            n.category_id == need.category_id and n.attributes == need.attributes for n in lines
        ):
            return []
        lines.append(need)
    return lines


def _quantity(text: str) -> int:
    return (
        int(text)
        if text.isdecimal()
        else "一二三四五六七八九十".index(text.replace("两", "二")) + 1
    )


def catalog_bundle_needs(message: str, categories: list[CatalogCategory]) -> list[CatalogNeed]:
    """Resolve a complete quantified shopping list without using another item's attributes."""
    if "各" in message:
        clauses = [clause.strip() for clause in _CLAUSES.split(message) if clause.strip()]
        if any(_SHARED_QUANTITY.search(clause) for clause in clauses):
            if len(clauses) > 16 or not 1 <= len(categories) <= 512:
                return []
            return _shared_quantity_needs(clauses, categories)
    if not _BUNDLE_SIGNAL.search(message):
        return []
    parts = [
        piece.strip()
        for clause in _CLAUSES.split(message)
        for piece in _QUANTITY_JOIN.split(clause)
        if piece.strip()
    ]
    needs: list[CatalogNeed] = []
    declared_totals: set[int] = set()
    for part in parts:
        match = _QUANTITY_ITEM.fullmatch(part)
        if not match:
            if not _LIST_NEGATION.search(part) and (
                _UNPARSED_ITEM_ACTION.search(part)
                or (
                    _REQUIRED_PREFIX.match(part)
                    and any(category.name in part for category in categories)
                )
            ):
                return []
            continue
        raw_quantity, target = match.groups()
        quantity = _quantity(raw_quantity)
        if _BUNDLE_SIGNAL.match(re.sub(r"^(?:东西|商品|产品)\s*", "", target)):
            declared_totals.add(quantity)
            continue
        line = _group_line(target, quantity, categories)
        if not line:
            return []
        needs.append(line)
    # The deterministic plan has a small, explicit item count. Larger or
    # incomplete requests remain handled by the planner.
    total = sum(need.quantity for need in needs)
    return needs if 2 <= len(needs) <= 4 and total <= 10 and declared_totals <= {total} else []


def constrain_bundle_search(
    category: CatalogCategory | None, needs: list[CatalogNeed], filters: CatalogFilters | None
) -> CatalogFilters | None:
    """Use the provider intersection of each scope, and union shared axes across scopes."""
    if not category:
        return filters
    local = [need.attributes for need in needs if need.category_id == category.category_id]
    if not local:
        return filters
    original = filters or CatalogFilters()
    constrained_keys = {key for scope in local for key in scope}
    attrs = {
        key: values for key, values in original.attributes.items() if key not in constrained_keys
    }
    for key in constrained_keys:
        if all(key in scope for scope in local):
            attrs[key] = list(dict.fromkeys(scope[key] for scope in local))
    return original.model_copy(update={"attributes": attrs})


def _single_target_clause(clause: str, name: str) -> bool:
    """Recognize a named shopping target for a following requirement clause."""
    if (
        not clause.casefold().endswith(name)
        or _WEAK.search(clause)
        or _LIST_NEGATION.search(clause)
    ):
        return False
    prefix = clause[: -len(name)]
    return bool(
        re.search(
            rf"(?:{_REQUIREMENT_TARGET.pattern})\s*(?:[一二两三四五六七八九十几\d]+(?:个|台|件|款|副|把|套|只|双|本|部|条|张))?$",
            prefix,
            re.I,
        )
    ) and not bool(
        _LIST_SEPARATOR.search(prefix) or re.search(r"搭配|组合|分别|再加|另[一外]", prefix)
    )


def _listed_values(category: CatalogCategory, expression: str) -> tuple[dict[str, str], bool]:
    """Map each member of an explicit list to exactly one provider axis."""
    parts = [part.strip() for part in _LIST_SEPARATOR.split(expression) if part.strip()]
    attrs: dict[str, str] = {}
    has_axis_name = False
    for part in parts:
        if _WEAK.search(part) or _LIST_NEGATION.search(part):
            return {}, False
        matches = []
        for axis in category.attributes:
            for value in axis.allowed_values:
                if len(value) < 2 or value.isdecimal():
                    continue
                token = re.escape(value)
                if value.isascii():
                    token = rf"(?<![a-z0-9]){token}(?![a-z0-9])"
                if re.search(token, part, re.I):
                    matches.append((axis.name, value))
        # Prefer a complete value over shorter vocabulary terms it contains.
        matches = [
            match
            for match in matches
            if not any(
                match[1] != other[1] and match[1].casefold() in other[1].casefold()
                for other in matches
            )
        ]
        if len(matches) != 1:
            return {}, False
        key, value = matches[0]
        if key in attrs:
            return {}, False
        attrs[key] = value
        atom = re.sub(r"\s+", "", part.removesuffix("的")).casefold()
        atom = re.sub(r"^(?:支持|具有|具备|带|有)", "", atom)
        has_axis_name |= atom in {
            (key + value).replace(" ", "").casefold(),
            (value + key).replace(" ", "").casefold(),
        }
    return attrs, has_axis_name


_COMPACT_SELECTOR = re.compile(
    rf"^(?:(?:那(?:就)?)?(?:请)?(?:你们|帮我|给我|我(?:们)?|(?:给|为|帮)[^，,。.!?？；;]{{1,12}}?(?=买|找|选购|挑|选|推荐))?(?:现在|正在|在|想)?"
    rf"(?:(?P<revision>改(?:成|为)?(?:看|找|选购|选|挑|买)|重新(?:看|找|选购|选|挑)|接受)|"
    rf"必要条件是|必须|一定要|需要|要求|只(?:看|要|接受)|要|找|买|选购|挑|选|推荐)"
    rf"\s*(?:(?:{_COUNT})\s*{_CLASSIFIER})?|"
    r"(?:please\s+)?(?:find|show|buy|recommend|choose|need|want)\s+(?:(?:me\s+)?(?:an?\s+)?)?)\s*",
    re.I,
)
_CAPABILITY_PREFIX = re.compile(
    r"^(?:配有|支持|具备|具有|带有|带|有|with\s+|support(?:s|ing)?\s+)", re.I
)
_WITHDRAWN = re.compile(
    r"取消|撤掉|去掉|放宽|不再|不用(?:满足|限制|考虑)|不要求|不限制|no longer|remove the requirement",
    re.I,
)


def _compact_attached_values(category: CatalogCategory, expression: str) -> dict[str, str]:
    """Interpret a complete affirmative modifier phrase immediately before its category."""
    selector = _COMPACT_SELECTOR.match(expression)
    if not selector:
        return {}
    modifier = expression[selector.end() :].strip()
    capability = _CAPABILITY_PREFIX.match(modifier)
    candidates = [_complete_modifiers(category, modifier)]
    # A capability connector can be grammatical or itself part of a
    # provider's value (e.g. "supports X"). Keep only a unique interpretation.
    if capability:
        candidates.append(_complete_modifiers(category, modifier[capability.end() :]))
    meanings = {tuple(sorted(attrs.items())) for attrs in candidates if attrs}
    if len(meanings) != 1:
        return {}
    attrs = dict(next(iter(meanings)))
    # A bare single-value assertion retains the established advisory flow.
    # A complete compound, an explicitly revised variant, or a grammatical
    # requirement attached to the noun establishes a narrower search.
    return (
        attrs
        if len(attrs) > 1 or capability or selector.group("revision") or modifier.endswith("的")
        else {}
    )


def _product_noun_overlap(name: str, attribute: str, value: str) -> bool:
    """A terminal attribute can name a product when it contains the category noun."""
    for size in range(1, len(value) + 1):
        head = value[-size:]
        if (
            head not in attribute
            and (name.startswith(head) or name.endswith(head))
            and (size >= 2 or re.fullmatch(r"[\u3400-\u9fff]", head))
        ):
            return True
    return False


def _compact_value_target(category: CatalogCategory, clause: str) -> dict[str, str]:
    """Read a positive quantified attribute phrase ending in a catalog subtype."""
    selector = _COMPACT_SELECTOR.match(clause)
    if not selector:
        return {}
    target = clause[selector.end() :].strip()
    if target.casefold().endswith(category.name.casefold()):
        # The exact category name is broader than an identically named
        # subtype axis. Let the full-category modifier parser handle it.
        return {}
    interpretations: set[tuple[tuple[str, str], ...]] = set()
    for axis in category.attributes:
        for value in axis.allowed_values:
            suffix = value.casefold()
            if len(suffix) < 2 or not target.casefold().endswith(suffix):
                continue
            prefix = target[: -len(suffix)].strip()
            attrs = _complete_modifiers(category, prefix)
            if attrs is None or axis.name in attrs:
                continue
            # Type names directly identify the catalog. A value on another
            # attribute axis needs a complete independent modifier and a
            # shared product noun before it can act as that product's name.
            if not _SUBTYPE_AXIS.fullmatch(axis.name) and not (
                attrs
                and _product_noun_overlap(category.name.casefold(), axis.name.casefold(), suffix)
            ):
                continue
            interpretations.add(tuple(sorted({**attrs, axis.name: value}.items())))
    return dict(next(iter(interpretations))) if len(interpretations) == 1 else {}


_AXIS_CLAUSE_PREFIX = re.compile(
    r"^(?:我(?:们)?)?(?:还是|仍(?:然|要)|继续要|需要|必须|一定要|只(?:要|接受)|要求|接受|要)\s*",
    re.I,
)
_SIZE_LABEL = re.compile(r"^(?:尺码|码数|号型|尺寸|size)$", re.I)
_SIZE_SPEC = re.compile(r"^(?:规格|specification)$", re.I)
_LETTER_SIZE = re.compile(r"^[A-Za-z]$")


def _independent_axis_clause(category: CatalogCategory, clause: str) -> dict[str, str]:
    """A standalone specification must name its axis or an explicit size classifier."""
    text = clause.strip()
    prefix = _AXIS_CLAUSE_PREFIX.match(text)
    if prefix:
        text = text[prefix.end() :].strip()
    if _WEAK.search(text) or _LIST_NEGATION.search(text):
        return {}
    text = re.sub(r"(?:就行|即可|就好|可以|吧|呢|了)$", "", text).strip()
    atom = re.sub(r"\s+", "", text.removesuffix("的")).casefold()
    matches: set[tuple[str, str]] = set()
    for axis in category.attributes:
        key = axis.name.casefold()
        size_axis = bool(_SIZE_LABEL.fullmatch(axis.name)) or (
            bool(_SIZE_SPEC.fullmatch(axis.name))
            and len({value.upper() for value in axis.allowed_values} & {"S", "M", "L"}) >= 2
        )
        for value in axis.allowed_values:
            val = value.casefold()
            if not val:
                continue
            named = {
                key + val,
                val + key,
                *(
                    key + marker + val
                    for marker in ("是", "为", "=", "改成", "改为", "换成", "换为")
                ),
            }
            if atom in named or (
                size_axis
                and _LETTER_SIZE.fullmatch(value)
                and atom in {val + "号", key + val + "号"}
            ):
                matches.add((axis.name, value))
    return dict(matches) if len(matches) == 1 else {}


_GENERIC_VARIANT = re.compile(
    r"(?:的?(?:款式|型号|款|产品|商品|选项|候选)|\s+(?:options?|models?|variants?))$", re.I
)
_HEAD_REQUEST = re.compile(
    r"(?:找|买|选购?|挑选?|推荐|看看|(?:find|show|recommend|choose)\s+(?:me\s+)?(?:an?\s+)?)"
    r"(?P<head>[^，,。!！?？;；]{2,64})$",
    re.I,
)
_OPTION_PREFIX = re.compile(
    r"^(?:[一二两三四五几\d]款|(?:one|two|three|four|five|\d)\s+(?:different\s+)?(?:options?|models?)\s+with\s+)",
    re.I,
)


def resolved_axis_list(category: CatalogCategory, message: str) -> dict[str, str]:
    """Bind an explicit list *after* a single catalog scope has been established.

    Do not use attribute names to choose a category. A shortened catalog head
    is allowed, but another object, an incomplete list, or an ambiguous axis
    prevents binding. A standalone spec remains advisory.
    """
    folded = message.casefold()
    if not any(axis.name.casefold() in folded for axis in category.attributes):
        return {}
    clauses = [part.strip() for part in _CLAUSES.split(message) if part.strip()]
    if len(clauses) > 16 or re.search(
        r"分别|再加|搭配|组合|一套|\b(?:bundle|respectively|sku-|prd-)", message, re.I
    ):
        return {}
    attrs: dict[str, str] = {}
    target = False
    selected = False
    name = category.name.casefold()
    for clause in clauses:
        if not _OTHER_PRODUCT_ACTION.search(clause) and (
            (_POLICY_TOPIC.search(clause) and _POLICY_QUESTION.search(clause))
            or read_only_service(clause)
            or explicit_order_lookup(clause)
        ):
            continue
        if _WEAK.search(clause) or _LIST_NEGATION.search(clause) or _WITHDRAWN.search(clause):
            return {}
        if _CAP.search(clause) and re.fullmatch(
            rf"(?:每{_CLASSIFIER}|单{_CLASSIFIER}|预算|价格|单价)?\s*", _CAP.sub("", clause)
        ):
            continue
        selector = _COMPACT_SELECTOR.match(clause)
        expression = (
            _OPTION_PREFIX.sub("", clause[selector.end() :].strip()).strip() if selector else clause
        )
        parts = _LIST_SEPARATOR.split(expression)
        if len(parts) > 8:
            return {}
        values = [_independent_axis_clause(category, part) for part in parts]
        if not values[-1] and _GENERIC_VARIANT.search(parts[-1]):
            values[-1] = _independent_axis_clause(category, _GENERIC_VARIANT.sub("", parts[-1]))
        if all(values):
            for value in values:
                if attrs.keys() & value.keys():
                    return {}
                attrs.update(value)
            selected |= bool(selector)
            continue
        # A separate request may use just the head noun of the selected
        # category. Never transfer a list across multiple shopping objects.
        noun = _HEAD_REQUEST.search(clause)
        if not noun or target or _LIST_SEPARATOR.search(clause):
            return {}
        head = noun["head"].strip().casefold()
        if len(head) < 2 or not (name.startswith(head) or name.endswith(head)):
            return {}
        target = True
    return attrs if (target or selected) and 2 <= len(attrs) <= 8 else {}


def recover_empty_category(
    message: str, query: str, categories: list[CatalogCategory]
) -> CatalogCategory | None:
    """Resolve a failed free-text query from one noun and a complete axis list.

    A recipient or a specification can leak into the planner's search text.
    Only remove that qualifier when it is explicitly grounded. An unknown
    qualifier might instead be a brand, a model or a different product.
    """
    if not query or not 1 <= len(categories) <= 512:
        return None
    clauses = _CLAUSES.split(message)
    if len(clauses) > 16:
        return None
    compact = "".join(query.casefold().split())
    for clause in clauses:
        clause = clause.strip()
        noun = _HEAD_REQUEST.search(clause)
        if not noun or _LIST_SEPARATOR.search(clause):
            continue
        prefix = re.fullmatch(
            r"(?:请)?(?:帮我|我)?(?:(?:给|为)([\u4e00-\u9fff]{1,12}))?|(?:please\s+)?",
            clause[: noun.start()],
            re.I,
        )
        if not prefix:
            continue
        head = noun["head"].strip().casefold()
        if len(head) < 2 or any(c.name.casefold() == head for c in categories):
            continue
        match: CatalogCategory | None = None
        for category in categories:
            name = category.name.casefold()
            if not (name.startswith(head) or name.endswith(head)):
                continue
            attrs = resolved_axis_list(category, message)
            if not attrs:
                continue
            if match is not None:
                return None
            match = category
            qualifiers = ("", prefix[1] or "", *attrs.values())
            if not any(
                compact == "".join((qualifier + target).casefold().split())
                for qualifier in qualifiers
                for target in (head, name)
            ):
                return None
        if match is not None:
            return match
    return None


def _neighboring_axis_clauses(
    category: CatalogCategory, clauses: list[str], index: int, attrs: dict[str, str]
) -> dict[str, str]:
    """Apply only adjacent independent requirements, never across another shopping task."""
    combined = dict(attrs)
    for direction in (-1, 1):
        position = index + direction
        while 0 <= position < len(clauses):
            clause = clauses[position]
            explicit = _independent_axis_clause(category, clause)
            if explicit:
                if any(
                    key in combined and combined[key] != value for key, value in explicit.items()
                ):
                    break
                combined.update(explicit)
            elif explicit_price_cap(clause) is None:
                break
            position += direction
    return combined


def _scoped_requirement_list(category: CatalogCategory, message: str) -> dict[str, str]:
    """Recover a complete single-target requirement list from its source clause."""
    if re.search(
        r"分别|另[一外]|再加|一套|组合|\b(?:bundle|another|respectively)\b|\bSKU-", message, re.I
    ):
        return {}
    clauses = [part.strip() for part in _CLAUSES.split(message) if part.strip()]
    name = category.name.casefold()
    if len(name) < 2:
        return {}
    for index, clause in enumerate(clauses):
        if _WEAK.search(clause) or _WITHDRAWN.search(clause):
            continue
        clause = re.sub(r"(?:好了|就行|吧|呢|吗)$", "", clause).strip()
        # "有没有" asks for availability. Check negation in the modifiers
        # separately so "没有" in the question itself cannot suppress them.
        if clause.casefold().startswith(name):
            scoped = re.fullmatch(
                r"(?:里|中)?(?:有哪些|有什么|有没有)\s*(.{2,100})", clause[len(name) :]
            )
            if scoped and (attrs := _complete_modifiers(category, scoped[1])):
                return _neighboring_axis_clauses(category, clauses, index, attrs)
        if _LIST_NEGATION.search(clause):
            continue
        compact_target = _compact_value_target(category, clause)
        if compact_target:
            return _neighboring_axis_clauses(category, clauses, index, compact_target)
        attached = clause.casefold().endswith(name)
        after_target = index > 0 and _single_target_clause(clauses[index - 1], name)
        expression = clause[: -len(name)].strip() if attached else clause
        if attached and (compact := _compact_attached_values(category, expression)):
            return _neighboring_axis_clauses(category, clauses, index, compact)
        prefix = _REQUIRED_PREFIX.match(expression)
        # A following universal qualifier attaches only to this noun's list,
        # optionally with an intervening independent price clause.
        tail = clauses[index + 1 : index + 3]
        if tail and explicit_price_cap(tail[0]) is not None:
            tail = tail[1:]
        postposed = bool(attached and tail and _ALL_REQUIRED.fullmatch(tail[0]))
        if not (attached and (prefix or postposed) or after_target and prefix):
            continue
        if prefix:
            expression = expression[prefix.end() :]
        attrs, named_axis = _listed_values(category, expression)
        # Single bare assertions are handled by the separate advisory flow.
        # Here a named axis is sufficient proof that the value modifies it.
        if len(attrs) > 1 or (len(attrs) == 1 and named_axis and attached):
            return _neighboring_axis_clauses(category, clauses, index, attrs)
    return {}


def _exclusive_alternatives(category: CatalogCategory, message: str) -> AttributeConstraints:
    """Accept an explicitly limited set of variants of one named product.

    A bare choice of values remains ambiguous. Every alternative must refer
    to this category through a common type noun or its complete name.
    """
    name = category.name.casefold()
    for clause in _CLAUSES.split(message):
        match = re.match(r"\s*(?:只|仅)(?:看|要|找|接受)\s*(.+)", clause, re.I)
        if not match:
            continue
        phrase = match.group(1)
        if _LIST_NEGATION.search(phrase):
            continue
        parts = re.split(r"或者|或|\bor\b", phrase, flags=re.I)
        if len(parts) < 2:
            continue
        choices: list[tuple[str, str]] = []
        for part in parts:
            target = part.strip().casefold()
            matches = [
                (axis.name, value)
                for axis in category.attributes
                for value in axis.allowed_values
                if _SUBTYPE_AXIS.fullmatch(axis.name)
                and target.startswith(value.casefold())
                and (head := target[len(value) :].strip().removeprefix("的").strip())
                and name.endswith(head)
            ]
            if len(matches) != 1:
                break
            choices.append(matches[0])
        if len(choices) == len(parts) and len({key for key, _ in choices}) == 1:
            key = choices[0][0]
            values = tuple(dict.fromkeys(value for _, value in choices))
            if len(values) >= 2:
                return {key: values}
    return {}


def _strongest_nested_scope(
    categories: list[CatalogCategory], message: str
) -> CatalogCategory | None:
    """Resolve nested shelf names only when they explain the same source clause."""
    for clause in _CLAUSES.split(message):
        local = []
        for category in categories:
            attrs = _scoped_requirement_list(category, clause)
            if not attrs and clause.strip().casefold().endswith(category.name.casefold()):
                expression = clause.strip()[: -len(category.name)]
                selector = _COMPACT_SELECTOR.match(expression)
                if selector:
                    attrs = _complete_modifiers(category, expression[selector.end() :]) or {}
            local.append((category, attrs))
        if len(local) != len(categories) or not all(attrs for _, attrs in local):
            continue
        count = max(len(attrs) for _, attrs in local)
        best = [category for category, attrs in local if len(attrs) == count]
        if len(best) == 1:
            return best[0]
    return None


def requested_category(message: str, categories: list[CatalogCategory]) -> CatalogCategory | None:
    """Require a whole category as the head noun of a positive request."""
    target = _direct_target(message)
    if not target:
        scoped = [
            category
            for category in categories
            if _scoped_requirement_list(category, message)
            or _exclusive_alternatives(category, message)
        ]
        if not scoped:
            return None
        if len(scoped) > 1:
            selected_scope = _strongest_nested_scope(scoped, message)
            if selected_scope is None:
                return None
            scoped = [selected_scope]
        # Existence of a local rule does not prove that a multi-target turn
        # is about this category alone. Keep those searches round-robin.
        clauses = [part.strip() for part in _CLAUSES.split(message) if part.strip()]
        if any(
            _single_target_clause(part, category.name.casefold())
            for category in categories
            if category.category_id != scoped[0].category_id
            for part in clauses
        ) or re.search(r"还(?:要|想)买|再买|顺便(?:买|找|挑)|也(?:要|想)买", message):
            return None
        return scoped[0]
    # Exact category names take precedence over shorter names and subtype
    # values that happen to overlap.
    exact = [c for c in categories if len(c.name) >= 2 and target == c.name.casefold()]
    if exact:
        return exact[0] if len(exact) == 1 else None
    matches = []
    for category in categories:
        if _scoped_requirement_list(category, message):
            matches.append(category)
            continue
        name = category.name.casefold()
        if len(name) < 2 or not target.endswith(name):
            continue
        modifier = target[: -len(name)].strip()
        literal = modifier.removesuffix("的").strip()
        if any(c.name.casefold() in literal for c in categories if len(c.name) >= 2):
            continue
        if (
            modifier.endswith("的")
            or _scoped_requirement_list(category, message)
            or _positive_feature(category, modifier)
            or any(
                literal == value.casefold()
                for axis in category.attributes
                for value in axis.allowed_values
            )
        ):
            matches.append(category)
    # Some catalog categories contain product types as filterable values.
    # Only an exact, unique type name can identify a parent category. Generic
    # specifications such as a color or a shared type remain open to the model.
    if not matches:
        matches = [
            category for category in categories if len(_target_subtypes(category, target)) == 1
        ]
        if len(matches) == 1:
            # A subtype can also be the head noun of another shelf (e.g.
            # instrument type 键盘 and 机械键盘). Preserve the planner's scope.
            noun = next(iter(_target_subtypes(matches[0], target))).casefold()
            if len(noun) >= 2 and any(
                other.category_id != matches[0].category_id and other.name.casefold().endswith(noun)
                for other in categories
            ):
                return None
    if len(matches) > 1:
        return _strongest_nested_scope(matches, message)
    return matches[0] if matches else None


def unverified_measurements(message: str, items: list[CatalogItem]) -> bool:
    """A general product specification does not substantiate a measured result."""
    return bool(items and _MEASURED.search(message)) and not any(
        _MEASURED.search(key) for item in items for key in item.attributes
    )


def _literal_values(
    category: CatalogCategory, message: str, *, required_clause: bool = False
) -> dict[str, str]:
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
                measurement = _catalog_measurement(axis.name, value)
                if measurement is not None and not any(
                    match[2] not in {"G", "M"} and _measurement_value(match) == measurement
                    for match in _SCALAR_MEASUREMENT.finditer(message)
                ):
                    continue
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
        if not mentions or any(_WEAK.search(part) or _WITHDRAWN.search(part) for part in mentions):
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
        if attached or exclusive or compound or required_clause:
            confirmed.setdefault(next(iter(keys)), []).append(value)
            scoped |= attached or exclusive
    attrs = {key: values[0] for key, values in confirmed.items() if len(values) == 1}
    name = category.name.casefold()
    if target and target.endswith(name) and not _WEAK.search(target):
        feature = _positive_feature(category, target[: -len(name)].strip())
        for key, value in feature.items():
            if key not in confirmed:
                attrs[key] = value
                scoped = True
    explicit_list = _scoped_requirement_list(category, message) or resolved_axis_list(
        category, message
    )
    if explicit_list and all(
        key not in attrs or attrs[key] == value for key, value in explicit_list.items()
    ):
        attrs.update(explicit_list)
        scoped = True
    # A named-attribute revision is independently grounded by the provider
    # axis and value, even when the visitor leaves the product noun implicit.
    for axis in category.attributes:
        revisions: set[str] = set()
        for clause in clauses:
            if _WEAK.search(clause) or _LIST_NEGATION.search(clause):
                continue
            match = re.fullmatch(
                rf"(?:把|将)?\s*{re.escape(axis.name)}(?:这个条件|要求)?\s*"
                r"(?:改成|改为|换成|换为|换到|调成|调整为|变成)\s*(.+)",
                clause,
                re.I,
            )
            if match:
                mapped = _complete_modifiers(category, match[1].strip())
                if mapped and set(mapped) == {axis.name}:
                    revisions.add(mapped[axis.name])
            else:
                change = re.search(r"(?:改用|换用|改成|换成)\s*(.+?)(?:了|吧)?$", clause)
                if change and axis.name in change[1]:
                    mapped = _complete_modifiers(category, change[1].strip())
                    if mapped and set(mapped) == {axis.name}:
                        revisions.add(mapped[axis.name])
        if len(revisions) == 1:
            attrs[axis.name] = next(iter(revisions))
            scoped = True
    # A standalone assertion stays in the existing advisory conflict flow,
    # where the visitor can explicitly inspect and compare conflicting SKUs.
    return attrs if scoped or required_clause or len(attrs) > 1 else {}


_SETUP_REQUIREMENT = re.compile(
    r"必须|一定要|只接受|只要|改成|改为|改回|换成|换为|换回|调整为|"
    r"\b(?:must|require|change to|switch to)\b",
    re.I,
)


def setup_requirements(
    categories: list[CatalogCategory], message: str, previous: dict[str, dict[str, str]]
) -> dict[str, dict[str, str]] | None:
    """Bind explicit specs to one proposed category, never to an entire basket."""
    result = {key: dict(attrs) for key, attrs in previous.items()}
    for clause in _CLAUSES.split(message)[:16]:
        named = [c for c in categories if c.name.casefold() in clause.casefold()]
        targets = named or categories
        if (_WITHDRAWN.search(clause) or "不限" in clause) and not _LIST_NEGATION.search(clause):
            for category in targets:
                saved = result.get(category.category_id, {})
                for axis, value in list(saved.items()):
                    if axis in clause or value.casefold() in clause.casefold():
                        saved.pop(axis)
            continue
        marker = _SETUP_REQUIREMENT.search(clause)
        if not marker or _WEAK.search(clause) or _LIST_NEGATION.search(clause):
            continue
        # A shared attribute (e.g. colour) needs an explicit product scope.
        candidates: dict[str, list[tuple[str, str, str]]] = {}
        for category in targets:
            attrs = _literal_values(category, clause[marker.end() :], required_clause=True)
            for axis, value in attrs.items():
                candidates.setdefault(value.casefold(), []).append(
                    (category.category_id, axis, value)
                )
        for matches in candidates.values():
            if len(matches) != 1:
                return None
            key, axis, value = matches[0]
            result.setdefault(key, {})[axis] = value
    return {key: attrs for key, attrs in result.items() if attrs}


def constrain_search(
    category: CatalogCategory | None, message: str, filters: CatalogFilters | None
) -> tuple[CatalogFilters | None, AttributeConstraints]:
    """Apply direct product modifiers and joint constraints on a single category."""
    if not category or not message:
        return filters, {}
    original = filters or CatalogFilters()
    cap = explicit_price_cap(message, category_name=category.name)
    alternatives = _exclusive_alternatives(category, message)
    if cap is None and (alternatives or _scoped_requirement_list(category, message)):
        caps = {
            amount
            for clause in _CLAUSES.split(message)
            if (amount := explicit_price_cap(clause)) is not None
        }
        if len(caps) == 1:
            cap = next(iter(caps))
    # Do not allocate a combined budget, or hide a named product being
    # inspected. The ordinary final budget projection handles those paths.
    if (
        cap is not None
        and not re.search(r"组合|整套|总共|总价|\b(?:bundle|total|sku-|prd-)", message, re.I)
        and (original.min_price_minor is None or original.min_price_minor <= cap)
        and (original.max_price_minor is None or cap < original.max_price_minor)
    ):
        filters = original = original.model_copy(update={"max_price_minor": cap})
    attrs: AttributeConstraints = {**_literal_values(category, message), **alternatives}
    if not attrs:
        return filters, {}
    merged = {
        **original.attributes,
        **{
            key: list(value) if isinstance(value, tuple) else [value]
            for key, value in attrs.items()
        },
    }
    if len(merged) > 8:
        return filters, {}
    return original.model_copy(update={"attributes": merged}), attrs


_KEEP_MARKER = re.compile(r"不变|不改|别变|别改|不调整|不修改|保持原样|保持不变|照旧|沿用", re.I)
_KEEP_ALL = re.compile(r"其他|其它|其余|别的|剩下|剩余|全部|所有|原有条件|原来的要求", re.I)
_RESTORE_REQUIREMENTS = re.compile(
    r"(?:回到|恢复|改回|按回)(?:原来|最初|之前)的?(?:条件|要求|标准|购物需求)", re.I
)
_REVISION_MARKER = re.compile(
    r"改成|改为|换成|换为|改用|换用|改看|重新找|取消[这那]?[个项]?条件", re.I
)
_AXIS_CORRECTION = re.compile(r"弄错|搞错|选错|说错|记错|改错|不对", re.I)
_REPEATED_REQUIREMENT = re.compile(r"^\s*(?:我(?:们)?)?(?:还是|仍然|仍要|继续要)", re.I)
_CONTINUATION_CEILING = re.compile(rf"^(?:最多|不超过|上限(?:为|是)?)\s*({_UNITS})$", re.I)
_RESTORED_VALUE = re.compile(r"^(?:还是)?(?:回到|恢复|改回)(?:原来|最初|最开始|之前)的(.{1,32})$")


def _history_target(turn: str, categories: list[CatalogCategory]) -> CatalogCategory | None:
    """Allow a branded noun as a history anchor, never as an unqualified new search."""
    target = requested_category(turn, categories)
    if target or _BUNDLE_SIGNAL.search(turn):
        return target
    clauses = [part.strip() for part in _CLAUSES.split(turn) if part.strip()]
    # Leave a product the visitor explicitly put aside out of the new task.
    active = [p for p in clauses if not re.fullmatch(r".{2,32}(?:先)?不看了", p)]
    heads = [noun for p in active if (noun := _direct_target(p))]
    if len(heads) != 1:
        return None
    matches = [
        cat
        for cat in categories
        if len(cat.name) >= 2 and any(cat.name.casefold() in p.casefold() for p in active)
    ]
    if len(matches) != 1 or not heads[0].endswith(matches[0].name.casefold()):
        return None
    return matches[0]


def _retained_values(category: CatalogCategory, message: str) -> dict[str, str]:
    """Resolve a single explicit '要…的' clause only on a later request to keep criteria."""
    clauses = [part.strip() for part in _CLAUSES.split(message) if part.strip()]
    values = [match[1] for part in clauses if (match := re.fullmatch(r"要(.{1,32})的", part))]
    if len(values) != 1 or any(_WEAK.search(p) or _WITHDRAWN.search(p) for p in clauses):
        return {}
    return _complete_modifiers(category, values[0]) or {}


def _explicit_axis_continuation(category: CatalogCategory, message: str) -> dict[str, str]:
    """Resolve independent specifications after an explicit correction or repetition."""
    clauses = [part.strip() for part in _CLAUSES.split(message) if part.strip()]
    corrected = {
        axis.name
        for axis in category.attributes
        if any(axis.name in clause and _AXIS_CORRECTION.search(clause) for clause in clauses)
    }
    repeated: set[str] = set()
    explicit: dict[str, str] = {}
    for clause in clauses:
        attrs = _independent_axis_clause(category, clause)
        if restore := _RESTORED_VALUE.fullmatch(clause):
            attrs = _complete_modifiers(category, restore[1]) or {}
            repeated.update(attrs)
        if any(key in explicit and explicit[key] != value for key, value in attrs.items()):
            return {}
        explicit.update(attrs)
        if attrs and _REPEATED_REQUIREMENT.match(clause):
            repeated.update(attrs)
    return explicit if (corrected | repeated).intersection(explicit) else {}


def _withdrawn_axes(category: CatalogCategory, message: str) -> set[str]:
    withdrawn: set[str] = set()
    for clause in _CLAUSES.split(message):
        if not (_WITHDRAWN.search(clause) or re.search(r"不限|撤销|解除", clause)):
            continue
        for axis in category.attributes:
            if axis.name.casefold() in clause.casefold() or any(
                len(value) >= 2
                and value.casefold() in clause.casefold()
                and not any(
                    value in other.allowed_values
                    for other in category.attributes
                    if other.name != axis.name
                )
                for value in axis.allowed_values
            ):
                withdrawn.add(axis.name)
    return withdrawn


def retained_search_scope(
    message: str, categories: list[CatalogCategory], history: list[str]
) -> tuple[CatalogCategory, AttributeConstraints, int | None] | None:
    """Recover only explicitly retained criteria from a bounded same-task history.

    Product facts and common properties of candidate cards are never a
    substitute for the visitor's actual prior constraint.
    """
    restoring = bool(_RESTORE_REQUIREMENTS.search(message))
    keep_clauses = [part for part in _CLAUSES.split(message) if _KEEP_MARKER.search(part)]
    revision_hint = bool(_AXIS_CORRECTION.search(message)) or any(
        _REPEATED_REQUIREMENT.match(part) for part in _CLAUSES.split(message)
    )
    if not restoring and not keep_clauses and not revision_hint:
        return None
    prior = history[-6:]
    if prior and prior[-1].strip() == message.strip():
        prior = prior[:-1]
    current_target = _history_target(message, categories)
    category: CatalogCategory | None = current_target
    anchor: str | None = None
    continuations: list[str] = []
    for turn in reversed(prior):
        target = _history_target(turn, categories)
        continued = bool(
            _KEEP_MARKER.search(turn)
            or _RESTORE_REQUIREMENTS.search(turn)
            or _REVISION_MARKER.search(turn)
            or _AXIS_CORRECTION.search(turn)
            or any(_REPEATED_REQUIREMENT.match(part) for part in _CLAUSES.split(turn))
        )
        if target:
            if category and target.category_id != category.category_id:
                return None
            category = target
            if continued:
                continuations.append(turn)
            else:
                anchor = turn
                break
        elif continued and not _BUNDLE_SIGNAL.search(turn):
            continuations.append(turn)
        else:
            break
    if category is None or anchor is None:
        return None
    independent = _explicit_axis_continuation(category, message)
    if independent and any(
        target.category_id != category.category_id
        for clause in _CLAUSES.split(message)
        if (target := requested_category(clause.strip(), categories))
    ):
        return None
    if not restoring and not keep_clauses and not independent:
        return None
    initial_filters, initial_attrs = constrain_search(category, anchor, None)
    initial_attrs = {**_retained_values(category, anchor), **initial_attrs}
    initial_budget = initial_filters.max_price_minor if initial_filters else None
    attrs = dict(initial_attrs)
    budget = initial_budget
    if not restoring:
        for turn in reversed(continuations):
            if _RESTORE_REQUIREMENTS.search(turn):
                attrs = dict(initial_attrs)
                budget = initial_budget
            attrs = {
                key: value
                for key, value in attrs.items()
                if key not in _withdrawn_axes(category, turn)
            }
            filters, changed = constrain_search(category, turn, None)
            revised = _explicit_axis_continuation(category, turn)
            if (
                not revised
                and not _KEEP_MARKER.search(turn)
                and not _RESTORE_REQUIREMENTS.search(turn)
                and not _REVISION_MARKER.search(turn)
            ):
                return None
            changed.update(revised)
            attrs.update(changed)
            if filters and filters.max_price_minor is not None:
                budget = filters.max_price_minor
    all_retained = restoring or any(
        _KEEP_ALL.search(part) or re.match(r"\s*(?:条件|要求|规格|属性)\s*(?:都|仍|仍然)?", part)
        for part in keep_clauses
    )
    keep_budget = all_retained or any(re.search(r"预算|价格|价位", part) for part in keep_clauses)
    # A ceiling without a currency is only a repeated monetary bound when
    # the current explicit revision confirms the previous same-task budget.
    if independent and budget is not None:
        ceilings = {
            int(Decimal(match[1].replace(",", "")) * 100)
            for part in _CLAUSES.split(message)
            if (match := _CONTINUATION_CEILING.fullmatch(part.strip()))
        }
        keep_budget |= ceilings == {budget}
    keep_keys = (
        set(attrs)
        if all_retained
        else {
            axis.name
            for axis in category.attributes
            if any(axis.name in part for part in keep_clauses)
        }
    )
    dropped = _withdrawn_axes(category, message)
    current_filters, current_attrs = constrain_search(category, message, None)
    current_attrs.update(independent)
    retained = {
        key: value
        for key, value in attrs.items()
        if key in keep_keys and key not in dropped and key not in current_attrs
    }
    if not keep_budget or (current_filters and current_filters.max_price_minor is not None):
        budget = None
    if not retained and budget is None and not current_attrs and not current_target:
        return None
    return category, {**retained, **independent}, budget

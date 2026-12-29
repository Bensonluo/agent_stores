"""Narrow routing evidence, independent of product names and model availability.

These cues may retrieve a published answer or choose a planner. They cannot
resolve an order, select a product, or authorize a change.
"""

import re
from dataclasses import dataclass

_OTHER_MERCHANT = re.compile(
    r"(?:其他|其它|别的|另外?一?家|第三方)(?:的)?(?:商家|店铺?|平台|商城|网店)|别家"
    r"|\b(?:another|other|different|third[- ]party)\s+(?:store|shop|merchant|seller|platform|retailer)\b",
    re.I,
)
_ORDER_SERVICE = re.compile(
    r"订单|下的?单|退款|退货|退掉|售后|物流|支付|付款|\b(?:orders?|purchases?|refunds?|returns?|payments?|tracking)\b",
    re.I,
)
_LANGUAGE_TASK = re.compile(
    r"翻译|译成|怎么说|怎么读|造句|写作|改写|\b(?:translat\w*|vocabulary|rephrase|how (?:do|would) you say)\b",
    re.I,
)
_MONEY = r"(?:[¥￥]\s*)?(?:\d{1,7}(?:\.\d{1,2})?|[一二两三四五六七八九十百千万零]{1,9})"
_BUDGET = re.compile(
    rf"(?:预算|封顶|不超(?:过)?|最多|上限)\s*(?:为|是|在)?\s*{_MONEY}(?![\d一二三四五六七八九十百千万零]|\s*(?:个|件|天|小时|分钟|款|人|年|次|字))"
    rf"|{_MONEY}\s*(?:元|块钱?)?\s*(?:以?内|封顶|以下)(?!存)"
    rf"|\b(?:under|below|up to|budget(?: of)?|less than|at most)\s+{_MONEY}\s*(?:yuan|cny|rmb)\b",
    re.I,
)
_BROWSE = re.compile(
    r"挑选|选购|试算|推荐|搭配|哪款|几款|可选|看看|有.{1,32}吗|有什么|找|列.{0,3}款"
    r"|\b(?:show|looking for|find|suggest|choose|buy|options|recommend)\b",
    re.I,
)
_ASK = re.compile(
    r"谁|怎么|哪里|哪个|如何|能否|是否|可不可以|能不能|吗|要不要|多久|几天|几点|什么时候|哪些|呢|[?？]|"
    r"\b(?:how|what|who|where|can|does|could|which|should|do|would)\b",
    re.I,
)
_RETURN = re.compile(r"退[货款]|退回|无理由|\b(?:returns?|refunds?)\b", re.I)
_POSTAGE = re.compile(r"运费|邮费|寄费|\b(?:postage|shipping(?: costs?)?|delivery fee)\b", re.I)
_NAVIGATION = re.compile(
    r"入口|页面|按钮|点击|(?:如何|怎么|哪里|在哪.{0,6})申请|\b(?:button|click|navigate|(?:where|how) (?:do|can|should) I (?:apply|request|start|return))\b",
    re.I,
)
_ACCESS = re.compile(
    r"注册|登录|密码|开.{0,3}账号|\b(?:sign up|register|password|account|log in)\b", re.I
)
_ORDER_READ = re.compile(
    r"(?:查|看|找).{0,8}订单|\b(?:view|see|find|check|access)\b.{0,24}\borders?\b", re.I
)
_COMPOUND = re.compile(
    r"推荐|下单|加购|选购|购物车|结算|试算|人工|客服|工单|投诉|发票|[a-z]+_\w{3,}"
    r"|\b(?:cart|checkout|buy|recommend|invoice|complaint|agent|ticket|human|representative)\b",
    re.I,
)


def mentions_other_merchant(message: str) -> bool:
    return bool(_OTHER_MERCHANT.search(message))


_OTHER_TASK = re.compile(
    r"退|换货|投诉|差价|保价|无理由|售后|坏了|故障|维修|保修|质保|物流|快递|"
    r"发货|到货|运费|包邮|配送|优惠|发票|会员|积分|政策|条款|降价|提醒|订阅|"
    r"购物车|加购|加进|加入|买|购买|下单|拍下|拿下|地址|寄|送到|结[账算]|试算|取消|确认|删除|清空|支付|付款|"
    r"记住|忘掉|偏好|上架|商户|工作台|账户|账号|怎么|如何|写[一篇个]|介绍|"
    r"解释|意思|关系|原因|能力|教程|生成|帮我算|天气|笑话|顺便|另外|同时|然后|还要帮|"
    r"\b(?:return|track|refund|policy|cart|checkout|shipping|warranty|cancel|pay|buy|"
    r"remember|forget|compare|explain|write|also|then)\b",
    re.I,
)


def unsafe_catalog_shortcut(message: str) -> bool:
    """Defer mixed and write requests. A refusal of a write never authorizes one."""
    text = re.sub(
        r"(?:先)?(?:别|不要|不)(?:加购物车|加购|下单|购买|买)(?=[，,。！!？?\s]|$)", "", message
    )
    return not independent_reads_allowed(text) or any(
        pattern.search(text)
        for pattern in (
            _ORDER_SERVICE,
            _NAVIGATION,
            _ACCESS,
            _OTHER_TASK,
        )
    )


def outside_order_scope(message: str) -> bool:
    return (
        mentions_other_merchant(message)
        and bool(_ORDER_SERVICE.search(message))
        and not _LANGUAGE_TASK.search(message)
        and not re.search(
            r"推荐|挑选|选购|加购|想买|再买|对比|比较|转人工|\b(?:recommend|buy|compare|agent)\b",
            message,
            re.I,
        )
    )


def browsing_with_budget(message: str) -> bool:
    """Strengthen the degraded selector only for a budget plus discovery signal."""
    return bool(
        not _LANGUAGE_TASK.search(message)
        and _BUDGET.search(message)
        and (_BROWSE.search(message) or re.search(r"预算|[元块]|[百千万]", message))
    )


def informational_topic(message: str) -> str | None:
    """Recover precise intersections when a router omits an information tag.

    A return word alone is insufficient. Leave multi-task and order-specific
    action requests to the semantic lanes and their existing confirmation gates.
    """
    if (
        not _ASK.search(message)
        or _LANGUAGE_TASK.search(message)
        or _COMPOUND.search(message)
        or mentions_other_merchant(message)
        or browsing_with_budget(message)
    ):
        return None
    if _RETURN.search(message):
        if _POSTAGE.search(message):
            return "shipping_insurance"
        if _NAVIGATION.search(message):
            return "returns_policy"
    elif _ACCESS.search(message) and _ORDER_READ.search(message):
        return "account_password"
    return None


def relative_options_only(message: str) -> bool:
    """Ordinal references without any product identity need a prior option set."""
    if "#" in message:
        return False
    text = re.sub(
        r"第\s*[一二三四五六七八九十0-9]{1,2}\s*[款件个种]|\b(?:first|second|third|fourth|fifth)\b(?:\s+(?:one|option|item))?",
        "#",
        message,
        flags=re.I,
    )
    if text.count("#") < 2:
        return False
    remainder = re.sub(
        r"请问|帮我|请|对比|比较|相比|哪个|哪款|哪一个|更|好|合适|划算|便宜|贵|一点|如何|跟|和|与|还是|呢|"
        r"\b(?:the|compare|which|is|better|or|and|vs|cheaper|please)\b|[#\s，,。.!?！？、]",
        "",
        text,
        flags=re.I,
    )
    return not remainder


def discovery_request(message: str) -> bool:
    """For an inconclusive verdict, require a separate catalog match as well."""
    return bool(_BROWSE.search(message) and not _LANGUAGE_TASK.search(message))


# Read-only service questions may take an authoritative fast path. Require a
# complete request or independently recognized clauses. In particular, a
# supported clause cannot consume a separate shopping or after-sales action.
_ORDER_LIST_REQUEST = re.compile(
    r"(?:请|麻烦|帮我|请帮我)?\s*(?:查(?:看|询|一下|下)?|看(?:看|一下|下)?|列(?:出|一下)?|显示)"
    r"\s*(?:一下)?\s*(?:我(?:的|在这里的)?|这里的|本店的)?\s*(?:(?:最近|近期|历史|所有|全部)订单(?:列表)?|订单列表)"
    r"|我(?:在(?:这里|这儿|本店|你们(?:店里)?))?(?:下过|买过|有过|有)(?:哪(?:些|几笔)|什么|多少)(?:笔|个)?订单"
    r"|(?:please\s+)?(?:show|list|display|check)\s+(?:me\s+)?(?:my\s+)?(?:recent\s+|past\s+|all\s+)?orders"
    r"(?:\s+(?:here|in this store))?"
    r"|what\s+orders\s+(?:have|did)\s+i\s+(?:placed?|made)(?:\s+(?:here|in this store))?",
    re.I,
)
_PHYSICAL_ACCESS = re.compile(
    r"门店|线下(?:店|门店)?|实体店|到店|自提|自取|店内取货|营业(?:时间|至|到)|几点(?:开门|关门)"
    r"|\b(?:in[- ]store(?: pickup)?|store pickup|pick[- ]?up (?:in|at) (?:the|your) store"
    r"|physical store|opening hours|store hours|what time (?:do|does) (?:you|the store) (?:open|close))\b",
    re.I,
)
_PHYSICAL_QUESTION = re.compile(
    r"(?:营业|开门|关门|自提|取货|自取|到店|实体店|线下店).{0,30}(?:吗|么|在哪|哪里|几点|多久|地址|营业|时间|可以|能否)"
    r"|(?:哪|几点|能否|可以|能|地址|营业|是否|有没有|有无).{0,24}(?:自提|自取|门店|线下(?:店|门店)?|实体店|开门|关门|营业时间)"
    r"|\b(?:where|when|what time|can|could|do|is|are|does|opening hours|store hours)\b",
    re.I,
)
_SHOPPING_OR_ACTION = re.compile(
    r"推荐|挑选|找(?:一|两|几|个|款)|选购|帮我买|我要买|我想买|加购|购物车|结算|重新下单|提交|确认(?:支付|退款|订单|购买)"
    r"|转人工|取消(?:订单|退款)|帮我退|替我退|给我退|申请退货|申请退款"
    r"|\b(?:recommend|compare|find|buy|purchase|checkout|add to cart|place (?:an|the) order"
    r"|submit|confirm|cancel (?:my|the) order|refund my order|speak to an agent)\b",
    re.I,
)
_QUOTE_OR_OTHER_CONTEXT = re.compile(
    r"例如|比如|举例|假设|写[一份个篇]|分析|设计|作文|解释.{0,12}(?:单词|术语|含义|什么是)|"
    r"\b(?:example|hypothetical|roleplay|design|explain the (?:word|term|meaning)|write (?:a|an))\b",
    re.I,
)
# Each recognizer requires both the topic and a question about a specific
# capability. A bare domain word cannot turn the conversation into an FAQ.
_REFUND_TIMING = re.compile(
    r"多久|几(?:个工作)?日|几天|什么时候|到账|等.{0,6}时间|"
    r"\b(?:how long|when|how many (?:days|hours)|processing time)\b",
    re.I,
)
_INVOICE = re.compile(r"发票|开票|\b(?:invoice|invoicing|tax receipt)s?\b", re.I)
_COUPON = re.compile(r"优惠券|折扣券|用券|\b(?:coupon|voucher|promo code)s?\b", re.I)
_STORE_CONTEXT = re.compile(
    r"本店|这里|这儿|这家店|你们|模拟|演示|当前商城|我的订单|订单|"
    r"\b(?:your (?:store|shop)|this (?:store|demo)|here|my order|simulated|demo)\b",
    re.I,
)
_INVOICE_CAPABILITY = re.compile(
    r"(?:开具?|出具|提供|申请|获取|收到|获得|索要|开不开|发不发|有没有|是否有|能否有).{0,10}(?:发票|票)"
    r"|(?:发票|开票).{0,8}(?:能否|能不能|可否|可不可以|支持|怎么(?:开|领|申请))"
    r"|\b(?:can|could|do|will|how).{0,40}(?:get|request|issue|provide|receive|include).{0,12}(?:invoice|tax receipt)\b",
    re.I,
)
_COUPON_CAPABILITY = re.compile(
    r"(?:使用|核销|领取|抵扣|能不能用|可以用|能否用|有没有|支不支持).{0,10}(?:优惠券|折扣券)"
    r"|(?:优惠券|折扣券|用券).{0,12}(?:能否|能不能|可否|可不可以|能用|支持|怎么用|怎么领|抵扣)"
    r"|\b(?:can|could|do|how).{0,30}(?:use|apply|redeem|get).{0,12}(?:coupon|voucher|promo code)\b",
    re.I,
)

_PAYMENT_FAILURE = re.compile(
    r"(?:支付|付款|扣款).{0,15}(?:失败|没成功|异常|出错|报错|重复)"
    r"|(?:失败|没成功|异常|出错|报错).{0,15}(?:支付|付款|扣款)"
    r"|\b(?:payment|charge).{0,60}(?:failed|failure|error|declined|duplicate)\b",
    re.I,
)
_DISPATCH_CAPABILITY = re.compile(
    r"(?:真实|实际|真的?|现实|模拟|演示|会不会|会|能否|能不能).{0,25}(?:发货|寄快递|寄货|配送|送货|物流)"
    r"|(?:发货|寄快递|寄货|配送|送货|物流).{0,20}(?:真实|实际|真的?|模拟|演示)"
    r"|\b(?:actually|really|real|simulated|demo).{0,40}(?:ship|deliver|parcel|tracking)"
    r"|\b(?:ship|deliver|parcel|tracking).{0,30}(?:actually|really|real|simulated|demo)\b",
    re.I,
)
_ENTITLEMENT = re.compile(
    r"部分|其中一|单件|一个|支持|允许|资格|政策|七天|7\s*天|拆封|开封"
    r"|\b(?:partial|one item|one of|eligible|eligibility|allowed|allow|policy|seven days|7 days|unbox|open)\b",
    re.I,
)
_AUTHENTICITY = re.compile(
    r"正品|假货|品牌授权|真伪|\b(?:authenticity|authentic|genuine|counterfeit|brand authorization)\b",
    re.I,
)


@dataclass(frozen=True)
class ReadOnlyService:
    """A complete read request; never represents consent to change state."""

    order_list: bool = False
    topics: tuple[str, ...] = ()
    physical_access: bool = False


def _clause_topic(clause: str) -> str | None:
    if not _ASK.search(clause):
        return None
    if (
        sum(
            bool(pattern.search(clause))
            for pattern in (
                _RETURN,
                _INVOICE,
                _COUPON,
                _PAYMENT_FAILURE,
                _DISPATCH_CAPABILITY,
                _AUTHENTICITY,
            )
        )
        > 1
    ):
        return None
    if _RETURN.search(clause):
        if _POSTAGE.search(clause):
            return "shipping_insurance"
        # "Where is my refund?" still needs an actual order lookup.
        if (
            _REFUND_TIMING.search(clause)
            and re.search(r"退款|\brefunds?\b", clause, re.I)
            and not re.search(r"我的.{0,6}退款|这笔退款|\bmy refund\b", clause, re.I)
        ):
            return "refund_timeline"
        if _ENTITLEMENT.search(clause):
            return "returns_policy"
    # The noun alone can occur in everyday knowledge questions. A direct
    # capability question can omit the store name; otherwise require the
    # visitor to actually refer to the storefront.
    store_context = bool(_STORE_CONTEXT.search(clause))
    if _INVOICE.search(clause) and (store_context or _INVOICE_CAPABILITY.search(clause)):
        return "invoice"
    if _COUPON.search(clause) and (store_context or _COUPON_CAPABILITY.search(clause)):
        return "coupon_rules"
    if _PAYMENT_FAILURE.search(clause):
        return "payment_failed"
    if _DISPATCH_CAPABILITY.search(clause):
        return "track_shipping"
    if _AUTHENTICITY.search(clause) and (
        store_context or re.search(r"(?:商品|产品|货).{0,12}(?:正品|假货|真伪)", clause)
    ):
        return "authenticity"
    return informational_topic(clause)


def read_only_service(message: str) -> ReadOnlyService | None:
    """Recognize only complete, narrow read-only service questions.

    The model remains responsible for open-ended requests, ambiguous references
    and queries that mix reading with changing orders, payments or carts.
    """
    if (
        not message.strip()
        or _LANGUAGE_TASK.search(message)
        or _QUOTE_OR_OTHER_CONTEXT.search(message)
        or mentions_other_merchant(message)
        or browsing_with_budget(message)
        or _SHOPPING_OR_ACTION.search(message)
        or re.search(r"客服|人工|工单|投诉|\b(?:human|agent|ticket|complaint)\b", message, re.I)
    ):
        return None
    clauses = [
        re.sub(
            r"^(?:另外|还有|顺便(?:问(?:一下)?)?|然后|接着|再问(?:一下)?|also|and|by the way)[，,\s]*",
            "",
            part.strip(),
            flags=re.I,
        )
        for part in re.split(
            r"(?<=[？?])\s*|[。！!；;，,]+|(?:另外|以及|同时|还有)(?=(?:谁|怎么|如何|何时|是否|能否|多少))|\band\s+(?=(?:who|how|what|when|where|can|do|does|is|are)\b)",
            message.strip(),
            flags=re.I,
        )
        if part.strip()
    ]
    clauses = [
        clause
        for clause in clauses
        if clause
        and not re.fullmatch(
            r"(?:那|好)?(?:先|暂时)?(?:不查了|不用查了|不看了)|(?:never mind|skip that lookup)",
            clause,
            flags=re.I,
        )
    ]
    # Join punctuation-delimited questions with at most three policy topics.
    # Unmatched fragments are not thrown away to synthesize a complete answer.
    if not 1 <= len(clauses) <= 4:
        return None
    order_list = physical_access = False
    topics: list[str] = []
    for clause in clauses:
        if _ORDER_LIST_REQUEST.fullmatch(clause.rstrip("？?").strip()):
            order_list = True
        elif _PHYSICAL_ACCESS.search(clause) and _PHYSICAL_QUESTION.search(clause):
            physical_access = True
        elif topic := _clause_topic(clause):
            if topic not in topics:
                topics.append(topic)
        else:
            return None
    if not (order_list or physical_access or topics) or len(topics) > 3:
        return None
    return ReadOnlyService(order_list, tuple(topics), physical_access)


def confirmation_process_question(message: str) -> bool:
    """Recognize a complete generic question about separate confirmations.

    A transaction stage name or imperative on its own is insufficient. Leave
    compound requests and specific order changes to the semantic router.
    """
    if (
        not (_ASK.search(message) or "么" in message)
        or _LANGUAGE_TASK.search(message)
        or _QUOTE_OR_OTHER_CONTEXT.search(message)
        or mentions_other_merchant(message)
        or browsing_with_budget(message)
        or re.search(
            r"帮我|替我|为我|给我|推荐|比较|挑选|查询|查一下|人工|客服|投诉|"
            r"\b(?:for me|on my behalf|recommend|compare|find|look up|support ticket|customer service)\b",
            message,
            re.I,
        )
    ):
        return False
    clauses = [
        part.strip()
        for part in re.split(r"[。！？!?；;，,]+", message)
        if part.strip()
        and not re.fullmatch(
            r"(?:我)?(?:只(?:是)?|仅(?:是)?|是)?(?:在)?问(?:问)?(?:一下)?(?:这个|下单|付款|完整)?流程"
            r"|(?:just|only) asking about (?:the )?(?:process|steps)",
            part.strip(),
            flags=re.I,
        )
    ]
    if len(clauses) == 2 and re.match(r"如果|要是|当|\b(?:if|when|after)\b", clauses[0], re.I):
        # A conditional first step and the following question form one
        # process inquiry even when separated by a comma.
        question = " ".join(clauses)
    elif len(clauses) == 1:
        question = clauses[0]
    else:
        return False
    return bool(
        re.search(r"下单|订单|\b(?:order|checkout)\b", question, re.I)
        and re.search(r"支付|付款|\b(?:pay|payment)\b", question, re.I)
        and re.search(r"确认|\bconfirm(?:ations?)?\b", question, re.I)
        and re.search(
            r"(?:还|再)(?:要|需|得|用)|是否(?:要|需|得)|要不要|需不需要|"
            r"分别(?:确认|操作)|分开(?:确认|操作)|确认(?:几次|两次|多少次)|"
            r"\b(?:do i need|must i|should i|how many confirmations|separate confirmations?|confirm separately)\b",
            question,
            re.I,
        )
    )


# A subset can be an item, a quantity or an amount. Match the amount next to
# refund language so progress percentages, discounts and payment rates do not
# become refund selections. Percentages must be strictly below the full amount.
_REFUND_ITEM_PORTION = re.compile(
    r"退(?:掉|款给)?[^，。！？\n]{0,24}(?:家店|店铺|商户|店的|子单)|(?:按店|本店|子单|这家店|那家店|店铺)(?:的)?(?:退货|退款|售后)|"
    r"\b(?:refund|return)\b.{0,36}\b(?:store|seller|merchant|suborder)\b|"
    r"只(?:想|能|要|可以|需要)?退|退(?:其中|一件|单件)|部分退款|按(?:件|数量)退|单件退款|"
    r"\b(?:partial (?:refund|return)|(?:refund|return) (?:only|one item|some items|one of the items))\b",
    re.I,
)
_REFUND_AMOUNT_PORTION = re.compile(
    r"(?:退(?:款|回|还)?(?:原|本|这笔|这单)?(?:订单|付款|支付|实付|商品)?(?:金额|总额|总价|货款)?(?:的)?\s*"
    r"(?:一半|半额|部分金额|部份金额|部分款项|[一二两三四五六七八九1-9]成|"
    r"百分之(?:[一二两三四五六七八九十]{1,3}|[1-9]\d?)(?![一二两三四五六七八九十百\d])))|"
    r"(?:半额|部分金额|部分款项)退款|"
    r"\b(?:partial amount refund|refund\s+(?:me\s+)?(?:half|part of (?:the|my) (?:amount|payment|total))|"
    r"half refund)\b",
    re.I,
)
_REFUND_AMOUNT_PERCENTAGE = re.compile(
    r"(?:(?:退(?:款|回|还)?(?:原|本|这笔|这单)?(?:订单|付款|支付|实付|商品)?(?:金额|总额|总价|货款)?(?:的)?|"
    r"\brefund(?:\s+me)?(?:\s+back)?)\s*(\d{1,3}(?:\.\d{1,2})?)\s*[%％]|"
    r"(?<![\d.])(\d{1,3}(?:\.\d{1,2})?)\s*[%％]\s*(?:的)?(?:订单金额|付款金额|总额)?"
    r"(?:可以|能否|能|可否)?\s*(?:退款|退回|refund\b(?!\s+(?:rate|progress))))",
    re.I,
)


def _amount_refund_subset(message: str) -> bool:
    return bool(_REFUND_AMOUNT_PORTION.search(message)) or any(
        0 < float(match.group(1) or match.group(2)) < 100
        for match in _REFUND_AMOUNT_PERCENTAGE.finditer(message)
    )


def partial_refund_scope(message: str) -> bool:
    """Detect explicit refund subsets without inferring the order's actual price."""
    return bool(
        _REFUND_ITEM_PORTION.search(message)
        or _amount_refund_subset(message)
        or (
            _RETURN.search(message)
            and re.search(r"\b(?:keep the rest|one of the items)\b", message, re.I)
        )
    )


def partial_refund_information(message: str) -> bool:
    """A bounded question about refunding a subset, without authorization."""
    # “本店退款什么时候到账” names the storefront, not part of an order.
    # Keep the stricter scope checks for transactional requests unchanged.
    if re.search(r"本店的?退款", message):
        request = read_only_service(message)
        if request and "refund_timeline" in request.topics:
            return False
    if (
        _LANGUAGE_TASK.search(message)
        or _QUOTE_OR_OTHER_CONTEXT.search(message)
        or mentions_other_merchant(message)
        or browsing_with_budget(message)
        or re.search(
            r"推荐|挑选|选购|加购|购物车|结算|重新下单|比较|对比|再买|"
            r"\b(?:recommend|compare|checkout|add to cart|buy another|place (?:an|the) order)\b",
            message,
            re.I,
        )
        or not _ASK.search(message)
    ):
        return False
    return bool(
        (
            _amount_refund_subset(message)
            or (
                re.search(r"订单|这单|这笔|退货|退款|\b(?:order|refund|return)\b", message, re.I)
                and partial_refund_scope(message)
            )
        )
        and not re.search(
            r"确认(?:整单)?退款|直接帮我退|立即退款|改(?:为|成|主意|一下)|"
            r"\b(?:confirm (?:the )?refund|issue the refund now|change (?:it|the refund) to|instead)\b",
            message,
            re.I,
        )
    )


def explicit_order_lookup(message: str) -> str | None:
    """Extract a single explicitly identified order from a lookup request."""
    if mentions_other_merchant(message):
        return None
    if not re.search(
        r"查询|查看|查找|查一下|查下|查|状态|物流|where|track|status|look\s*up|find", message, re.I
    ):
        return None
    matches = re.findall(
        r"(?:订单(?:号|编号)?|order(?:\s*(?:number|no\.?|#))?)\s*[:：#]?\s*"
        r"([A-Za-z0-9][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)",
        message,
        re.I,
    )
    return matches[0] if len(matches) == 1 and len(matches[0]) <= 100 else None


def independent_reads_allowed(message: str) -> bool:
    """Never lift clauses out of examples, conditional or transactional requests."""
    return not (
        _LANGUAGE_TASK.search(message)
        or _QUOTE_OR_OTHER_CONTEXT.search(message)
        or mentions_other_merchant(message)
        or re.search(
            r"如果|要是|假如|确认|下单|结算|购物车|加购|提交|取消|申请|帮我退|转人工|投诉|不要查|别查|不用查|"
            r"\b(?:if|unless|confirm|pay|checkout|cart|place an order|cancel|complaint|apply|don't|do not|refund my)\b"
            r"|[“”「」\"]",
            message,
            re.I,
        )
    )

"""Public storefront capability guidance shared by shopping and support."""

HIDDEN_PRICE_WATCH_POLICY = (
    "价格提醒目前不对访客开放，不要主动推荐或承诺提供；"
    "历史对话、记忆或通用知识库里关于价格提醒的描述不代表当前功能。"
    "用户明确询问时，简洁说明当前不可用。不把提醒请求保存为长期偏好，"
    "不承诺在未来主动联系用户；可以按需查询当前商品价格。"
)

PUBLIC_REFUND_POLICY = (
    "本店已模拟付款订单仅支持整单模拟退款，不支持按件、按数量或部分金额退款。"
    "发起退款后必须由用户另行明确确认才可执行。不要承诺实际退货物流或部分退款，"
    "即使通用政策或历史回复提到这些能力，也不是本店当前功能。"
    "访客只可点「查看最近订单」(Recent orders)，点对应订单的「查看这笔订单」(View this order)，对已付款订单选「申请整单退款」"
    "(Request full-order refund)，核对后另行确认。没有我的订单、申请售后、退货退款页面。"
    "不要教用户寄回、填写地址、投保、查快递或跳转页面。退货运费与发货运费分别说明，"
    "只问退货时不引用配送费、包邮门槛或承诺保险赔付。"
)


def public_capability_overview(*, english: bool) -> str:
    """Keep overview claims tied to the actions the public demo actually supports."""
    if english:
        return (
            "I’m the AI assistant for Agent Store. I can help you search and compare products, preview bundles and estimates, "
            "and review your simulated orders or relevant return policies. Orders and "
            "payment require separate confirmation. For paid orders, this demo supports "
            "full-order simulated refunds only, after another confirmation; individual items "
            "and partial refunds are not supported. No real payments or shipping are involved."
        )
    return (
        "我是 Agent Store 的 AI 助手。我可以帮你选购、比较商品、试算组合，也可以查询你的模拟订单和退货政策。"
        "下单和付款需要分别确认；已付款订单仅支持整单模拟退款，需要再次确认，"
        "暂不支持按件或部分退款。整个体验不涉及真实扣款或物流。"
    )


# These are limits of the current interaction, not policy claims or transaction receipts.
VISITOR_GUIDANCE = {
    "courtesy": (
        "不客气！有需要的时候随时来聊。",
        "You're welcome! Feel free to come back whenever you need something.",
    ),
    "physical_store": (
        "这里是在线模拟商店，未提供实际门店地址、自提安排或营业时间，无法确认到店取货或预约。",
        "This is an online simulation. No physical store address, pickup arrangements or opening hours are available, so I cannot confirm or reserve an in-store visit.",
    ),
    "outside_order_scope": (
        "本店只能查看和处理这里的模拟订单。其他商家的订单请联系原商家或下单平台，这里没有执行任何操作。",
        "I can only access simulated orders placed in this store. Please contact the original seller or platform. No action was taken here.",
    ),
    "missing_options": (
        "这段对话里还没有可核对的候选。你想比较哪几款？可以告诉我商品名或型号，也可以先说需求和预算。",
        "I don't have a list of options to compare yet. Which products or models do you mean? You can also start with your requirements and budget.",
    ),
}

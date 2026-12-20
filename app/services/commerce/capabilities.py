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
)


def public_capability_overview(*, english: bool) -> str:
    """Keep overview claims tied to the actions the public demo actually supports."""
    if english:
        return (
            "I can help you search and compare products, preview bundles and estimates, "
            "and review your simulated orders or relevant return policies. Orders and "
            "payment require separate confirmation. For paid orders, this demo supports "
            "full-order simulated refunds only, after another confirmation; individual items "
            "and partial refunds are not supported. No real payments or shipping are involved."
        )
    return (
        "我可以帮你选购、比较商品、试算组合，也可以查询你的模拟订单和退货政策。"
        "下单和付款需要分别确认；已付款订单仅支持整单模拟退款，需要再次确认，"
        "暂不支持按件或部分退款。整个体验不涉及真实扣款或物流。"
    )

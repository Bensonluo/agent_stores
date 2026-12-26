"""Visitor policy text. The ordinary FAQ and its citations stay unchanged."""

REFUND_STEPS = (
    "本店仅支持已模拟付款订单的模拟整单退款，不能只退一件或部分金额。"
    "点击「查看最近订单」，选择对应订单的「查看这笔订单」，再选「申请整单退款」，核对订单和金额后再单独确认。"
    "无需寄回商品，不涉及真实资金。"
)
REFUND_STEPS_EN = (
    "This demo supports simulated full-order refunds for paid orders only. "
    "Individual items and partial amounts cannot be refunded. Open “Recent orders”, "
    "choose “View this order” for the right order and select “Request full-order refund”, then check the order and "
    "amount before confirming separately. Nothing needs to be shipped back and no real money moves."
)

GUEST_FAQ_ANSWERS = {
    "returns_policy": (
        "一般政策为签收后 7 天内无理由退货，需商品完好、配件齐全且不影响二次销售。特殊商品可能不适用。"
        "具体商品拆封后是否可退，请先核实。质量问题的退货运费由平台承担，无理由退货运费由买家承担，有运费险时可按约定抵扣。\n\n"
        + REFUND_STEPS
    ),
    "refund_timeline": "本店退款是模拟操作，没有实际到账等待期。" + REFUND_STEPS,
    "delivery_scope": "本店不发生实际发货。订单配送费以结算时显示的模拟报价为准，选择商品后即可查看。退货运费另计。",
    "track_shipping": "本店订单不进行实际发货，也不提供真实物流轨迹。点击「查看最近订单」可以核对模拟订单及付款状态。",
    "shipping_insurance": "质量问题的退货运费由平台承担，无理由退货由买家承担。按一般政策，已投保的退货运费险最高赔付 25 元，超出部分由买家承担。演示中不实际投保、寄回或理赔。",
    "modify_address": "这里不收取真实地址，也不发货，无需修改收货地址。可以点「查看最近订单」核对模拟订单。",
    "cancel_order": "尚未确认下单时可以停止结算，未付款时可以先不付款。" + REFUND_STEPS,
    "invoice": "这里只模拟购买，不开具真实发票。点击「查看最近订单」可以核对订单记录。",
    "coupon_rules": "演示商店不发放或核销优惠券。模拟结算金额以当前报价为准。",
    "payment_failed": "这里不会真实扣款。先点击「查看最近订单」核实原单，仍待付款时再核对并确认模拟付款，避免重复下单。",
    "authenticity": "这里展示的是虚构商品和模拟库存，无法提供真实品牌授权或真伪鉴定。",
    "account_password": "访客无需注册或输入密码。请在当前浏览器中点击「查看最近订单」查找自己的模拟订单。",
    "complaint_channel": "请在对话中说明问题并请求人工协助，可登记演示工单。不要提供真实的付款或联系方式。",
    "returns_policy_en": (
        "The general policy allows no-reason returns within 7 days of delivery for intact, complete, resalable items. "
        "Exceptions may apply. Eligibility after opening needs verification. The platform covers return postage for quality issues. "
        "For a change of mind the buyer pays, subject to any return shipping insurance.\n\n"
        + REFUND_STEPS_EN
    ),
    "refund_timeline_en": "There is no bank processing delay in this simulation. "
    + REFUND_STEPS_EN,
    "delivery_scope_en": "Nothing is shipped. Order shipping charges appear in the simulated checkout quote. Return shipping is a separate matter.",
    "track_shipping_en": "Orders in this demo are not actually shipped and have no real tracking information. Open “Recent orders” to check order and payment status.",
    "shipping_insurance_en": "The platform covers return postage for quality issues. Buyers pay for a change of mind. Under the general policy, return shipping insurance covers up to CNY 25 when purchased. The buyer pays any excess. This demo has no real insurance, parcels or claims.",
    "modify_address_en": "No address is collected and nothing is shipped. Open “Recent orders” to check your simulated order.",
    "cancel_order_en": "You can stop before placing an order or leave it unpaid. "
    + REFUND_STEPS_EN,
    "invoice_en": "Simulated purchases do not include real invoices. Open “Recent orders” for your order record.",
    "coupon_rules_en": "This demo does not issue or redeem coupons. Check your simulated checkout quote for the amount.",
    "payment_failed_en": "No money is charged. Open “Recent orders” and check the original order before confirming simulated payment if it is still unpaid.",
    "authenticity_en": "The products and inventory are fictional. No real brand authorization or authentication is available.",
    "account_password_en": "Visitors need no account or password. Open “Recent orders” in this browser to check your simulated orders.",
    "complaint_channel_en": "Describe the issue in chat and ask for human assistance to register a demo ticket. Leave out real payment and contact details.",
}
for _suffix in ("", "_en"):
    GUEST_FAQ_ANSWERS["coupon_usage" + _suffix] = GUEST_FAQ_ANSWERS["coupon_rules" + _suffix]

# Exact, normalized labels for one narrow entitlement. Other requests require
# their own evidence. The language follows the revision cited in this turn.
STANDARD_RETURNS = (
    frozenset(
        prefix + number + "天无理由退货"
        for prefix in (
            "",
            "支持",
            "必须",
            "必须支持",
            "要求",
            "要求支持",
            "一定要支持",
            "需要支持",
            "只要支持",
            "务必支持",
            "可",
        )
        for number in ("7", "七")
    ),
    frozenset(
        prefix + duration + suffix
        for prefix in (
            "",
            "mustsupport",
            "itmustsupport",
            "needs",
            "require",
            "requires",
            "mustoffer",
            "onlysupport",
            "need",
            "needproductswith",
        )
        for duration in ("7-day", "7day", "seven-day")
        for suffix in ("no-reasonreturns", "no-reasonreturnpolicy", "no-reasonreturn")
    ),
)

# The routing prompt and the parser share one vocabulary. Serving an answer
# still requires an enabled entry and the corresponding localized revision.
GUEST_POLICY_TOPICS = {
    "returns_policy": "eligibility, how/where to request a return or refund, full vs partial refunds, whether goods must physically be sent back",
    "shipping_insurance": "who pays return postage or insurance coverage",
    "refund_timeline": "arrival of funds after a refund",
    "delivery_scope": "outbound shipping cost and delivery availability; excludes physical store pickup and opening hours",
    "track_shipping": "shipment tracking or actual dispatch; excludes store pickup and in-person visits",
    "modify_address": "delivery address changes or whether the demo collects real shipping or return addresses",
    "invoice": "invoicing",
    "coupon_rules": "coupon redemption",
    "account_password": "guest access, registration, login or password requirements",
    "cancel_order": "cancellation options or declining an unpaid order",
    "payment_failed": "payment failure guidance",
    "authenticity": "product or brand authenticity",
    "complaint_channel": "how to leave feedback or get help, not an actual handoff request",
}

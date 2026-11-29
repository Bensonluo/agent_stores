"""Deterministic generated tool catalog — the scale fixture for tool selection.

Production customer-service agents face 100–200 tools; this project's
registry has ~15, so tool-selection quality was never observable. This
module fabricates the missing scale the same way ``commerce_provider/
catalog.py`` fabricates a 154,624-SKU storefront: a pure, seeded,
deterministic projection (no randomness — same inputs, same tools,
same order) that exists to be measured against.

What it is NOT: production surface. The generated tools are fixture
handlers over an in-memory call recorder; they are never registered
into the default tool registry and never reachable unless an
experiment wires them in.

Confusables are intentional: descriptions deliberately overlap across
domains (refund progress vs refund, reschedule delivery vs change
delivery address, FAQ article lookup vs the knowledge lane), because
distinguishing near-neighbours is exactly the capability under test.
Descriptions carry disambiguating clauses so recall is solvable in
principle — a selector that cannot separate them is genuinely bad.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.services.dialogue.tools import ToolDefinition, ToolRegistry

_PARAM_TYPES = ("string", "integer", "boolean", "number")


@dataclass(frozen=True)
class CatalogToolSpec:
    """One generated tool: name, customer-facing description, parameters."""

    name: str
    description: str
    params: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.name or "." not in self.name:
            raise ValueError(f"Catalog tool name must be domain.action form: {self.name!r}")
        for _, param_type in self.params:
            if param_type not in _PARAM_TYPES:
                raise ValueError(f"Unsupported param type {param_type!r} on {self.name}")


def _schema_from_params(spec: CatalogToolSpec) -> dict[str, Any]:
    """JSON Schema for the function-calling API, mirroring real exports."""
    properties = {
        param: {"type": param_type, "description": f"{param} ({param_type})"}
        for param, param_type in spec.params
    }
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if properties:
        schema["required"] = [param for param, _ in spec.params]
    return schema


class GeneratedToolStore:
    """In-memory call recorder backing every generated handler.

    Deterministic: ids derive from the per-tool call sequence, never
    from randomness, so eval runs are reproducible.
    """

    def __init__(self) -> None:
        self.records: dict[str, list[dict[str, Any]]] = {}

    def record(self, tool_name: str, args: dict[str, Any]) -> int:
        sequence = len(self.records.setdefault(tool_name, [])) + 1
        self.records[tool_name].append(dict(args))
        return sequence

    def calls_for(self, tool_name: str) -> list[dict[str, Any]]:
        return list(self.records.get(tool_name, []))


def _make_handler(
    store: GeneratedToolStore, spec: CatalogToolSpec
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def handler(args: dict[str, Any]) -> dict[str, Any]:
        sequence = store.record(spec.name, args)
        visible = {key: str(value)[:120] for key, value in args.items() if not key.startswith("_")}
        return {
            "status": "ok",
            "tool": spec.name,
            "reference": f"{spec.name.replace('.', '_').upper()}_{sequence:04d}",
            "echo": visible,
        }

    return handler


def build_generated_tool(store: GeneratedToolStore, spec: CatalogToolSpec) -> ToolDefinition:
    """Project one spec into a registry-ready ToolDefinition."""
    return ToolDefinition(
        name=spec.name,
        intent=spec.name,
        description=spec.description,
        required_slots=[],
        handler=_make_handler(store, spec),
        parameters_schema=_schema_from_params(spec),
    )


def build_generated_registry(
    store: GeneratedToolStore,
    *,
    per_domain: int | None = 30,
    max_tools: int | None = None,
) -> ToolRegistry:
    """Build a registry from the catalog, deterministically truncated.

    Iteration order is the fixed declaration order below; ``max_tools``
    takes the first N in that order so a size-50 experiment is a strict
    prefix of the size-150 one (comparable curves, no reshuffling).
    ``per_domain=None`` keeps a whole domain intact.
    """
    registry = ToolRegistry()
    emitted = 0
    for domain_specs in DOMAIN_SPECS.values():
        specs = domain_specs if per_domain is None else domain_specs[:per_domain]
        for spec in specs:
            if max_tools is not None and emitted >= max_tools:
                return registry
            registry.register(build_generated_tool(store, spec))
            emitted += 1
    return registry


# ── The catalog ────────────────────────────────────────────────────────────
#
# Five business domains × 30 tools. Order matters: it is the fixture's
# deterministic truncation order. Descriptions are prose on purpose —
# description quality is a variable the selection index must exploit.

DOMAIN_SPECS: dict[str, tuple[CatalogToolSpec, ...]] = {
    "logistics": (
        CatalogToolSpec(
            "logistics.trace_shipment_checkpoint",
            "按运单号查询包裹运输轨迹的最新检查点节点与时间戳;只读追踪,不处理派送时间修改。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.estimate_delivery_window",
            "根据目的地与承运方式估算送达时间窗;纯估算,不查询实际包裹位置。",
            (("postcode", "string"), ("carrier", "string")),
        ),
        CatalogToolSpec(
            "logistics.list_shipment_events",
            "列出某运单从揽收到签收的全部历史事件流水。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.locate_parcel_locker",
            "按地址查找附近可用的快递柜网点与剩余格口。",
            (("address", "string"),),
        ),
        CatalogToolSpec(
            "logistics.reschedule_delivery",
            "改约包裹的派送日期或时段;不改地址本身,地址变更走 change_delivery_address。",
            (("shipment_id", "string"), ("new_date", "string")),
        ),
        CatalogToolSpec(
            "logistics.change_delivery_address",
            "修改尚未揽收包裹的收货地址;只改地址,改约时间走 reschedule_delivery。",
            (("shipment_id", "string"), ("new_address", "string")),
        ),
        CatalogToolSpec(
            "logistics.find_nearest_pickup_point",
            "查找距给定位置最近的自提点及其营业时间。",
            (("address", "string"),),
        ),
        CatalogToolSpec(
            "logistics.check_delivery_slot",
            "查询某日某区域是否仍有配送时段名额。",
            (("date", "string"), ("region", "string")),
        ),
        CatalogToolSpec(
            "logistics.report_lost_parcel",
            "登记疑似丢失包裹并开立调查单;不承担赔付,赔付需走售后流程。",
            (("shipment_id", "string"), ("description", "string")),
        ),
        CatalogToolSpec(
            "logistics.query_customs_status",
            "查询跨境包裹的清关状态与待缴税费。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.get_carrier_options",
            "列出可用的承运商与各自时效、价格区间。",
            (("origin", "string"), ("destination", "string")),
        ),
        CatalogToolSpec(
            "logistics.compare_carrier_rates",
            "对比多个承运商对同一包裹的报价与时效。",
            (("weight_kg", "number"), ("destination", "string")),
        ),
        CatalogToolSpec(
            "logistics.validate_postcode",
            "校验邮编格式与是否属于可配送区域。",
            (("postcode", "string"),),
        ),
        CatalogToolSpec(
            "logistics.calculate_shipping_fee",
            "按重量、体积和目的地试算运费;不含优惠,不改已有运单。",
            (("weight_kg", "number"), ("destination", "string")),
        ),
        CatalogToolSpec(
            "logistics.query_warehouse_stock_location",
            "查询某商品在哪个仓发货及当前是否可发。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.request_proof_of_delivery",
            "申请签收凭证(电子签收单或照片)的补发。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.open_damage_investigation",
            "对运输破损开立核查工单;赔付结论由售后给出。",
            (("shipment_id", "string"), ("description", "string")),
        ),
        CatalogToolSpec(
            "logistics.list_delivery_exceptions",
            "列出近期异常件(滞留、退回、破损)及状态。",
            (("date_range", "string"),),
        ),
        CatalogToolSpec(
            "logistics.subscribe_shipment_updates",
            "为运单订阅节点推送提醒;只加订阅,取消走 cancel_shipment_update。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.cancel_shipment_update",
            "取消已订阅的运单节点推送。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.estimate_bulk_freight",
            "按件数与总重估算批量货运费用。",
            (("pieces", "integer"), ("total_weight_kg", "number")),
        ),
        CatalogToolSpec(
            "logistics.query_temperature_log",
            "查询冷链包裹在途温度记录,用于鲜品争议。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.verify_signature_requirement",
            "查询某运单是否要求本人签收。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.locate_return_depot",
            "查找距离用户最近的退货揽收仓。",
            (("address", "string"),),
        ),
        CatalogToolSpec(
            "logistics.schedule_freight_pickup",
            "预约大件货物上门取件时间。",
            (("address", "string"), ("pickup_date", "string")),
        ),
        CatalogToolSpec(
            "logistics.check_frozen_chain_status",
            "查询冷链干线的在途温控状态是否正常。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.get_last_mile_eta",
            "查询末端派送当天的预计送达时间点。",
            (("shipment_id", "string"),),
        ),
        CatalogToolSpec(
            "logistics.query_cross_border_fee",
            "查询跨境件可能产生的关税与清关服务费。",
            (("destination", "string"), ("declared_value", "number")),
        ),
        CatalogToolSpec(
            "logistics.lookup_tracking_number",
            "按下单手机号反查名下运单号列表。",
            (("phone", "string"),),
        ),
        CatalogToolSpec(
            "logistics.confirm_safe_drop",
            "确认允许包裹在无人在场时放置于门口(安全投放)。",
            (("shipment_id", "string"),),
        ),
    ),
    "payments": (
        CatalogToolSpec(
            "payments.query_payment_status",
            "查询某笔订单的支付状态(待付/已付/失败);只读,不发起任何退款。",
            (("order_id", "string"),),
        ),
        CatalogToolSpec("payments.list_payment_methods", "列出当前可用的支付方式与限制条件。", ()),
        CatalogToolSpec(
            "payments.retry_failed_payment",
            "对失败的支付单生成新的重试链接;不改变金额。",
            (("order_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.query_refund_progress",
            "查询已提交退款的审核与打款进度;不能发起新退款。",
            (("refund_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.download_invoice_pdf",
            "生成并返回某订单电子发票的下载链接。",
            (("order_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.issue_credit_note",
            "为已开票订单开具红字冲销发票。",
            (("invoice_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.verify_card_bin", "校验银行卡 BIN 归属行与卡种。", (("card_bin", "string"),)
        ),
        CatalogToolSpec(
            "payments.query_settlement_date",
            "查询某笔已付订单的商户结算日期。",
            (("order_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.check_balance_sufficiency",
            "查询账户余额是否足够支付指定金额;不做扣款。",
            (("account_id", "string"), ("amount", "number")),
        ),
        CatalogToolSpec(
            "payments.get_transaction_receipt",
            "获取某笔交易的电子回单。",
            (("transaction_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.dispute_charge",
            "对已扣款交易发起拒付/争议登记;与退款流程互斥,先争议后不可再退款。",
            (("transaction_id", "string"), ("reason", "string")),
        ),
        CatalogToolSpec(
            "payments.query_installment_plans",
            "查询该金额可用的分期期数与费率。",
            (("amount", "number"),),
        ),
        CatalogToolSpec(
            "payments.calculate_installment_interest",
            "按期数计算分期的总利息与每期金额。",
            (("amount", "number"), ("periods", "integer")),
        ),
        CatalogToolSpec(
            "payments.bind_new_payout_account",
            "为账户绑定新的提现收款账户。",
            (("account_id", "string"), ("bank_account", "string")),
        ),
        CatalogToolSpec(
            "payments.unbind_payout_account",
            "解除已绑定的提现收款账户。",
            (("account_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.query_promotion_adjustment",
            "查询订单中促销分摊与实付拆分明细。",
            (("order_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.validate_coupon_stackability",
            "校验两张优惠券能否叠加使用;只校验,不核销。",
            (("coupon_a", "string"), ("coupon_b", "string")),
        ),
        CatalogToolSpec(
            "payments.hold_payment_release",
            "对结算款执行风控暂扣;解除走 release_payment_hold。",
            (("transaction_id", "string"), ("reason", "string")),
        ),
        CatalogToolSpec(
            "payments.release_payment_hold",
            "解除风控暂扣,恢复结算;发起暂扣走 hold_payment_release。",
            (("transaction_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.query_chargeback_risk",
            "评估某笔交易当前的拒付风险等级。",
            (("transaction_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.export_payment_statement",
            "导出指定月份的支付流水对账单。",
            (("month", "string"),),
        ),
        CatalogToolSpec(
            "payments.reconcile_daily_settlement",
            "触发某日结算的对账核对并返回差异。",
            (("date", "string"),),
        ),
        CatalogToolSpec(
            "payments.query_tax_breakdown", "查询订单金额中的税费拆分。", (("order_id", "string"),)
        ),
        CatalogToolSpec(
            "payments.apply_store_credit",
            "将商店余额抵扣到待付订单;只抵扣不退款。",
            (("order_id", "string"), ("amount", "number")),
        ),
        CatalogToolSpec(
            "payments.check_gift_card_balance",
            "查询礼品卡剩余余额。",
            (("gift_card_no", "string"),),
        ),
        CatalogToolSpec(
            "payments.top_up_gift_card",
            "为礼品卡充值指定金额。",
            (("gift_card_no", "string"), ("amount", "number")),
        ),
        CatalogToolSpec(
            "payments.query_fx_rate",
            "查询两种货币的当前结算汇率。",
            (("base", "string"), ("quote", "string")),
        ),
        CatalogToolSpec(
            "payments.estimate_cross_border_tax",
            "估算跨境订单的进口税与平台代缴额。",
            (("amount", "number"), ("destination", "string")),
        ),
        CatalogToolSpec(
            "payments.void_preauth",
            "作废一笔未请款的预授权;已请款走退款流程。",
            (("preauth_id", "string"),),
        ),
        CatalogToolSpec(
            "payments.capture_preauth",
            "对预授权执行请款扣款;作废走 void_preauth。",
            (("preauth_id", "string"),),
        ),
    ),
    "marketing": (
        CatalogToolSpec(
            "marketing.list_active_coupons",
            "列出当前有效、可领取的优惠券及门槛。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.check_coupon_eligibility",
            "校验某用户是否满足某券的领取或使用条件。",
            (("member_id", "string"), ("coupon_id", "string")),
        ),
        CatalogToolSpec(
            "marketing.enroll_flash_sale_reminder",
            "为用户订阅某场秒杀开始提醒;只订阅不占库存。",
            (("member_id", "string"), ("campaign_id", "string")),
        ),
        CatalogToolSpec(
            "marketing.query_point_balance_rules", "查询积分的获取、折抵与过期规则。", ()
        ),
        CatalogToolSpec(
            "marketing.grant_goodwill_voucher",
            "因服务瑕疵向用户发放安抚性优惠券;与退款互斥,发放需备注原因。",
            (("member_id", "string"), ("reason", "string")),
        ),
        CatalogToolSpec(
            "marketing.check_member_tier_benefits",
            "查询某会员等级对应的权益清单。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.query_campaign_calendar",
            "查询近期营销活动日历与报名状态。",
            (("month", "string"),),
        ),
        CatalogToolSpec(
            "marketing.subscribe_price_drop_alert",
            "为商品设置降价提醒;只提醒,绝不自动下单。",
            (("member_id", "string"), ("sku_id", "string"), ("target_price", "number")),
        ),
        CatalogToolSpec(
            "marketing.unsubscribe_price_drop_alert",
            "取消已设置的降价提醒。",
            (("member_id", "string"), ("sku_id", "string")),
        ),
        CatalogToolSpec(
            "marketing.query_group_buy_status",
            "查询某拼团单的成团进度与剩余时间。",
            (("group_order_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.share_referral_code",
            "生成用户的专属邀请码与链接。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.query_referral_bonus",
            "查询邀请好友已获得的奖励与待发放部分。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.check_birthday_benefit",
            "查询本月生日权益及领取方式。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.claim_new_user_bundle",
            "为新用户发放新人礼包;每身份限一次。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.query_lucky_draw_entries",
            "查询用户当前的抽奖次数与来源。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.spin_lucky_draw",
            "消耗一次抽奖机会并返回结果;次数不足会拒绝。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.query_limited_stock_queue",
            "查询限量商品当前的排队人数与排位。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.notify_restock",
            "为到货通知登记用户;货到只提醒不代购。",
            (("member_id", "string"), ("sku_id", "string")),
        ),
        CatalogToolSpec(
            "marketing.query_season_sale_preview",
            "查询即将开始的大促预告与预热权益。",
            (("season", "string"),),
        ),
        CatalogToolSpec(
            "marketing.check_bundle_discount",
            "校验当前购物车组合是否命中套装折扣。",
            (("cart_snapshot", "string"),),
        ),
        CatalogToolSpec(
            "marketing.calculate_cart_promotions",
            "试算购物车可享的全部促销金额;不核销任何券。",
            (("cart_snapshot", "string"),),
        ),
        CatalogToolSpec(
            "marketing.query_cashback_rules",
            "查询返现活动的规则与到账周期。",
            (("campaign_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.enroll_loyalty_program",
            "为用户加入会员忠诚计划。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.opt_out_loyalty_program",
            "将用户移出会员忠诚计划。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.query_ad_credit_balance",
            "查询广告推广账户的余额与消耗。",
            (("account_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.validate_promo_code",
            "校验某优惠码是否有效及可优惠金额;只校验不核销。",
            (("promo_code", "string"),),
        ),
        CatalogToolSpec(
            "marketing.list_expired_coupons",
            "列出用户已过期的优惠券历史。",
            (("member_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.query_trade_in_value",
            "查询旧品换新的预估抵扣价。",
            (("sku_id", "string"), ("condition", "string")),
        ),
        CatalogToolSpec(
            "marketing.check_exchange_offer",
            "查询以旧换新活动的可参与机型与加价档位。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "marketing.announce_price_match",
            "为商品申请价保补差登记;补差走审核,不是退款。",
            (("order_id", "string"), ("evidence_url", "string")),
        ),
    ),
    "crm": (
        CatalogToolSpec(
            "crm.update_customer_note",
            "在客户档案追加一条服务备注;只写备注,不改联系方式。",
            (("customer_id", "string"), ("note", "string")),
        ),
        CatalogToolSpec(
            "crm.list_customer_notes",
            "读取客户档案的历史服务备注列表。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.query_membership_profile",
            "查询客户的会员档案与注册信息。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.update_contact_preference",
            "更新客户的联系方式或触达偏好;与改收货地址无关。",
            (("customer_id", "string"), ("preference", "string")),
        ),
        CatalogToolSpec(
            "crm.flag_vip_customer",
            "将客户标记为 VIP 并记录依据。",
            (("customer_id", "string"), ("reason", "string")),
        ),
        CatalogToolSpec(
            "crm.log_inbound_call",
            "为一次来电登记通话摘要与结论。",
            (("customer_id", "string"), ("summary", "string")),
        ),
        CatalogToolSpec(
            "crm.attach_conversation_tag",
            "为当前会话打服务分类标签。",
            (("conversation_id", "string"), ("tag", "string")),
        ),
        CatalogToolSpec(
            "crm.query_service_history",
            "查询客户的历史服务记录列表;不含订单商品明细。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.count_past_complaints",
            "统计客户历史投诉次数与近一次时间。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.query_satisfaction_score",
            "查询客户历次服务满意度评分。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.set_followup_reminder",
            "设置客户跟进提醒;清除走 clear_followup_reminder。",
            (("customer_id", "string"), ("remind_at", "string")),
        ),
        CatalogToolSpec(
            "crm.clear_followup_reminder", "清除已设置的跟进提醒。", (("customer_id", "string"),)
        ),
        CatalogToolSpec(
            "crm.merge_duplicate_profiles",
            "合并两条重复的客户档案并保留主档案。",
            (("master_id", "string"), ("duplicate_id", "string")),
        ),
        CatalogToolSpec(
            "crm.verify_identity_answer",
            "核对客户身份保护问题的答案;只核对不改档。",
            (("customer_id", "string"), ("answer_hash", "string")),
        ),
        CatalogToolSpec(
            "crm.query_blacklist_status",
            "查询客户是否处于风控名单及原因类别。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.request_identity_recheck",
            "发起身份信息复审请求;复审期间限制敏感操作。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.export_conversation_summary",
            "导出某会话的结构化摘要供内部流转。",
            (("conversation_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.anonymize_customer_record",
            "按隐私请求匿名化客户档案;不可逆,需合规依据。",
            (("customer_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.query_preferred_language", "查询客户偏好的服务语言。", (("customer_id", "string"),)
        ),
        CatalogToolSpec(
            "crm.update_preferred_language",
            "更新客户偏好的服务语言。",
            (("customer_id", "string"), ("language", "string")),
        ),
        CatalogToolSpec(
            "crm.link_household_accounts",
            "将两个家庭成员账户建立关联。",
            (("primary_id", "string"), ("member_id", "string")),
        ),
        CatalogToolSpec(
            "crm.unlink_household_accounts",
            "解除家庭成员账户关联。",
            (("primary_id", "string"), ("member_id", "string")),
        ),
        CatalogToolSpec(
            "crm.query_assigned_agent", "查询客户当前绑定的专属客服。", (("customer_id", "string"),)
        ),
        CatalogToolSpec(
            "crm.reassign_account_owner",
            "改派客户的专属客服归属。",
            (("customer_id", "string"), ("agent_id", "string")),
        ),
        CatalogToolSpec(
            "crm.query_sla_remaining", "查询当前服务请求的 SLA 剩余时长。", (("case_id", "string"),)
        ),
        CatalogToolSpec(
            "crm.extend_response_deadline",
            "为服务请求申请一次答复时限延长。",
            (("case_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.archive_resolved_case",
            "归档已解决的服务单;重开走 reopen_closed_case。",
            (("case_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.reopen_closed_case",
            "重开已归档的服务单;归档走 archive_resolved_case。",
            (("case_id", "string"),),
        ),
        CatalogToolSpec(
            "crm.annotate_internal_risk",
            "在档案上追加内部风险标注(合规用途)。",
            (("customer_id", "string"), ("annotation", "string")),
        ),
        CatalogToolSpec(
            "crm.schedule_proactive_outreach",
            "安排一次主动回访任务。",
            (("customer_id", "string"), ("scheduled_at", "string")),
        ),
    ),
    "content": (
        CatalogToolSpec(
            "content.query_faq_article",
            "按关键词检索帮助中心的 FAQ 文章正文;只读知识库,不是订单或账户查询。",
            (("keyword", "string"),),
        ),
        CatalogToolSpec(
            "content.suggest_kb_correction",
            "对帮助中心某篇文章提交纠错建议。",
            (("article_id", "string"), ("correction", "string")),
        ),
        CatalogToolSpec(
            "content.list_product_manuals",
            "列出某商品可用的说明书与安装文档。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.fetch_warranty_document",
            "获取某商品的保修条款全文文档。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.query_video_tutorial",
            "检索某商品的使用视频教程列表。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.translate_help_article",
            "请求将帮助文章翻译到指定语言。",
            (("article_id", "string"), ("language", "string")),
        ),
        CatalogToolSpec(
            "content.report_broken_link", "上报帮助页面失效链接。", (("page_url", "string"),)
        ),
        CatalogToolSpec(
            "content.rate_help_article",
            "为帮助文章提交有用/无用评价。",
            (("article_id", "string"), ("helpful", "boolean")),
        ),
        CatalogToolSpec(
            "content.query_community_threads",
            "检索社区里关于某商品讨论帖列表。",
            (("keyword", "string"),),
        ),
        CatalogToolSpec(
            "content.post_community_reply",
            "以官方账号在社区帖子下发布回复。",
            (("thread_id", "string"), ("reply", "string")),
        ),
        CatalogToolSpec(
            "content.fetch_size_chart", "获取某品类或商品的尺码对照表。", (("category", "string"),)
        ),
        CatalogToolSpec(
            "content.query_material_specs", "查询商品的材质与成分参数。", (("sku_id", "string"),)
        ),
        CatalogToolSpec(
            "content.fetch_care_instructions", "获取商品的洗护与保养说明。", (("sku_id", "string"),)
        ),
        CatalogToolSpec(
            "content.query_compatibility_list",
            "查询配件与主设备的兼容型号列表。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.fetch_safety_datasheet",
            "获取化学品/电池类商品的安全数据表。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.query_recycling_guide", "查询旧品与包装的回收指引。", (("category", "string"),)
        ),
        CatalogToolSpec(
            "content.list_accessory_guides", "列出配件安装与搭配指南。", (("sku_id", "string"),)
        ),
        CatalogToolSpec(
            "content.fetch_installation_guide",
            "获取需要安装商品的安装指南全文。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.query_energy_label",
            "查询家电商品的能效等级与功耗数据。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.fetch_certification_copy",
            "获取商品的认证证书扫描件。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.fetch_dimension_drawing",
            "获取商品的尺寸图纸与安装空间要求。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.query_firmware_updates",
            "查询智能设备的固件更新版本与说明。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.subscribe_kb_updates", "订阅某帮助专题的更新通知。", (("topic", "string"),)
        ),
        CatalogToolSpec(
            "content.query_glossary_term", "查询帮助中心术语表的词条解释。", (("term", "string"),)
        ),
        CatalogToolSpec(
            "content.fetch_return_label_sample",
            "提供退货面单样式说明;真实退货走售后退货流程。",
            (("sku_id", "string"),),
        ),
        CatalogToolSpec(
            "content.list_video_subtitles",
            "列出某教程视频可用的字幕语言。",
            (("video_id", "string"),),
        ),
        CatalogToolSpec(
            "content.query_faq_related_articles",
            "查询某 FAQ 文章的相关推荐文章。",
            (("article_id", "string"),),
        ),
        CatalogToolSpec(
            "content.report_outdated_article",
            "上报某篇帮助文章内容已过期。",
            (("article_id", "string"), ("note", "string")),
        ),
        CatalogToolSpec(
            "content.request_expert_review",
            "就复杂问题请求专家团队出具解答。",
            (("question", "string"),),
        ),
        CatalogToolSpec("content.query_help_center_catalog", "浏览帮助中心的专题目录结构。", ()),
    ),
}

# Fixture invariants the tests pin: five domains, thirty tools each.
DOMAIN_NAMES: tuple[str, ...] = tuple(DOMAIN_SPECS)
CATALOG_TOTAL_TOOLS = sum(len(specs) for specs in DOMAIN_SPECS.values())

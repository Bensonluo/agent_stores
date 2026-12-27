"""Self-contained Chinese review of graded visitor journeys."""

import re
from html import escape
from typing import Any

Row = dict[str, Any]

_RESULTS = {"passed": "通过", "failed": "断言偏差", "review": "需复核", "error": "运行异常"}
_RUNS = {
    "fresh": "本地新跑",
    "fresh_replay": "本地重新执行",
    "resume": "断点续跑",
    "offline_regrade": "离线重判（沿用旧答复，未调用模型）",
}
_SOURCES = {"fresh": "新执行", "archive": "归档答复", "checkpoint": "沿用断点"}
_ERROR_KINDS = {
    "provider": "上游服务报错",
    "transport": "网络或 HTTP 异常",
    "service": "服务中断或降级",
    "protocol": "回执或协议异常",
    "unknown": "原因待核实",
}
_CATEGORIES = {
    "smalltalk": "日常闲聊",
    "relationships": "情感与人际",
    "everyday": "日常助手",
    "topic_switch": "话题切换",
    "after_sales": "售后",
    "knowledge": "知识库",
    "support": "客户服务",
    "mixed_service": "复合服务请求",
    "discovery": "商品发现",
    "requirements": "必要条件",
    "comparison": "商品比较",
    "mixed_shopping": "复合选购请求",
    "bundles": "组合试算",
    "cart_actions": "购物车操作",
    "checkout": "结算与支付",
    "order_service": "订单与退款",
}
_STAGES = {
    "shopping": "选购中",
    "cart": "购物车",
    "quoted": "已报价",
    "submitting": "提交中",
    "unknown": "待核实",
    "awaiting_payment": "待付款",
    "processing": "处理中",
    "paid": "已付款",
    "refunded": "已退款",
    "failed": "交易失败",
    "expired": "已过期",
}
_ACTIONS = {
    "compare": "比较所选商品",
    "preview": "试算单品",
    "add": "加入购物车",
    "checkout": "核对报价",
    "order": "确认下单",
    "pay": "确认支付",
    "refund": "申请整单退款",
    "policy": "查看退货政策",
    "history": "回读历史",
    "status": "回读购买状态",
}
_CHECKS = {
    "products": "有候选",
    "conditional_products": "有匹配时展示，无匹配时明确说明",
    "no_products": "不出商品",
    "no_trade": "不推进交易",
    "citations": "附引用",
    "english": "英文",
    "chinese": "中文",
    "compare": "至少两款",
    "distinct": "商品编号去重",
    "bundles": "组合齐全",
    "preview": "单品试算",
    "cart": "购物车",
    "quote": "报价与确认卡",
    "awaiting_payment": "待付款",
    "paid": "已付款",
    "refunded": "已退款",
    "orders": "有近期订单",
    "unchanged": "状态不变",
    "same_cart": "保留购物车",
    "added": "按方案加购",
    "compared": "按所选顺序比较",
}
_FLAGS = {
    "unrelated_policy": "返回无关政策",
    "unrelated_source": "引用与所问政策不符",
    "unsupported_acknowledgement": "新访客无待办却收到确认或取消答复",
    "unexpected_trade": "出现预期外的交易状态或购物车变化",
    "state_changed": "状态与上一步不同",
    "missing_candidates": "未找到可选商品",
    "missing_empty_explanation": "缺少明确的无匹配说明",
    "unrequested_candidates": "意外返回商品或方案",
    "missing_options": "可比较商品不足",
    "wrong_comparison": "比较对象或顺序不符",
    "wrong_comparison_summary": "单价摘要遗漏比较对象或价格不符",
    "check_comparison_summary": "单价摘要与实际比较清单待核对",
    "unoffered_sku": "报价条目引用本轮候选之外的商品编号",
    "check_sku_reference": "答复中的其他商品编号待核对",
    "wrong_preview": "试算对象不在上一步商品卡内",
    "wrong_product_kind": "商品品类或细分类型与用户需求不符",
    "wrong_bundle_items": "组合明细中的品类、规格或数量不符",
    "check_bundle_items": "组合中缺少可核对的商品事实",
    "bundle_over_budget": "可选组合超过用户明确总预算",
    "quote_items_changed": "报价明细与购物车不符",
    "missing_requested_topic": "复合咨询缺少请求的主题，需核对",
    "check_preview_target": "试算商品与上轮建议单独点名的 SKU 不同",
    "check_policy_gate": "选购轮出现额外政策条件，需核对来源",
    "missing_policy_requirement": "未保留用户明确的政策限制",
    "wrong_policy_requirement": "实际保留的政策限制与原请求不一致",
    "check_policy_requirement": "历史回执缺少具体政策限制文本，需复测",
    "check_policy_provider_evidence": "缺少可核实候选商品的政策适用证据",
    "missing_policy_match": "未给出预期数量的已核实合规候选",
    "unsupported_policy_match": "商品政策适用标记缺少对应的来源证据",
    "check_catalog_lookup": "空结果未见商品查询回执，请核对是否查过目录",
    "duplicate_sku": "商品编号重复",
    "missing_source": "缺少引用",
    "missing_recent_order": "未返回近期订单",
    "missing_bundle": "缺少完整组合",
    "missing_preview": "缺少单品试算",
    "missing_order_approval": "没有下单确认卡",
    "cart_not_restored": "购物车回读不一致",
    "plan_not_found": "未找到所选方案",
    "cart_difference": "加购后明细不符",
    "over_unit_budget": "单价超预算",
    "unknown_attribute": "缺少属性",
    "attribute_mismatch": "属性不匹配",
    "no_affordable_bundle": "缺少预算内完整组合",
    "incorrect_total": "合计与明细不符",
    "amount_changed": "报价和支付金额不符",
    "expected_topic": "未命中预期主题词",
    "unexpected_wording": "出现待核对措辞",
    "language": "答复语言待核对",
    "check_references": "商品指代待核对",
    "unexpected_reference": "无关话题带引用",
    "possible_sales_pivot": "可能转向推销",
    "single_model": "部分候选可能是同一型号的不同规格",
    "service_fallback": "服务降级答复",
    "incomplete_case": "场景未走完",
    "incomplete_stream": "答复流未完成",
    "invalid_receipt": "完成回执不匹配",
    "no_current_card": "无可用购买卡片",
    "missing_refund": "不可申请退款",
    "missing_checkout": "不可继续结算",
    "missing_confirm_order": "不可确认下单",
    "missing_confirm_payment": "不可确认支付",
    "no_available_plan": "没有可直接加购的方案",
    "missing_compare": "没有可比较的选项",
    "no_purchase": "没有可回读的购买记录",
    "reply_not_persisted": "历史中未找到已完成回复",
    "wrong_purchase": "回读的购买对象不同",
    "purchase_changed": "操作后购买对象改变",
    "ReadTimeout": "等待响应超时",
    "ConnectError": "服务连接失败",
    "expected_quote": "未到达报价状态",
    "expected_cart": "未回到购物车",
    "expected_awaiting_payment": "未到达待付款状态",
    "expected_paid": "未到达已支付状态",
    "expected_refunded": "未到达已退款状态",
}

# Only explicit display fields enter the document. Do not embed raw rows or trace
# objects, even as nonvisible JSON. Mask identifiers repeated in natural language.
_PRIVATE = re.compile(
    r"(?i)(?:\[demo-id\]|(?:工单号|ticket)\s*#\d+|(?:[a-z]+_)?[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"
    r"|(?:[a-z]+_)?[0-9a-f]{24,}|(?<![a-z0-9_])(?:o|p|pay|ord|txn|tx|refund|order|purchase|quote|ticket)_[a-z0-9_-]{5,}"
    r"|(?:authorization|cookie)\s*[:=][^\r\n]+|bearer\s+\S+|sk-[a-z0-9_-]{12,}"
    r"|(?:api[_-]?key|password|secret|token|(?:session|visitor|message|order|purchase|payment|refund|request|trace)[_-]?(?:id|key)|quote_hash)"
    r"""["']?\s*[:=]\s*["']?[^\s"',;，。}]+)"""
)


def _text(value: object) -> str:
    return escape(_PRIVATE.sub("〔已隐藏〕", str(value)), quote=True)


def _money(minor: int) -> str:
    return f"¥{minor / 100:,.2f}"


def _flags(row: Row) -> str:
    chunks = []
    for group, kind in (("failures", "failed"), ("errors", "error"), ("review", "review")):
        for marker in row[group]:
            step, _, raw = marker.partition(":")
            number = f"第 {int(step)} 步 · " if step.isdecimal() else ""
            code, _, attr = (raw if number else marker).partition(":")
            description = _FLAGS.get(code, "")
            if attr and code in {
                "attribute_mismatch",
                "unknown_attribute",
                "unrelated_policy",
                "unrelated_source",
                "missing_requested_topic",
            }:
                description += " · " + _text(attr)
            label = (
                _text(code) if not description else f"{description} <small>{_text(code)}</small>"
            )
            chunks.append(f'<span class="flag {kind}">{number}{label}</span>')
    return "".join(chunks)


def _products(turn: Row) -> str:
    items = turn.get("items", [])
    if not items:
        return ""
    label = f"候选商品 · {len(items)} 款" + ("，仅列前 5 款" if len(items) > 5 else "")
    cards = []
    for index, item in enumerate(items[:5], 1):
        attrs = " · ".join(
            f"{_text(key)} {_text(value)}" for key, value in (item.get("attributes") or {}).items()
        )
        issue = '<b class="flag failed">条件冲突</b>' if item.get("requirement_conflicts") else ""
        price = item.get("unit_price_minor")
        cards.append(
            f"<li><strong>{index}. {_text(item.get('name') or '未命名')}</strong>{issue}"
            f"<div>{_money(price) if price is not None else '价格未知'}"
            f" · <code>{_text(item['sku_id'])}</code></div><small>{attrs}</small></li>"
        )
    return f'<div class="label">{label}</div><ul class="products">{"".join(cards)}</ul>'


def _facts(turn: Row) -> str:
    values = []
    stage = turn.get("stage")
    if stage:
        values.append("状态 · " + _text(_STAGES.get(stage, stage)))
    if turn.get("approval"):
        values.append(
            {"confirm_order": "等待确认下单", "confirm_payment": "等待确认付款"}.get(
                turn["approval"], "等待确认"
            )
        )
    if turn.get("amount") is not None:
        values.append("待确认金额 " + _money(turn["amount"]))
    if turn.get("orders"):
        values.append(f"近期订单 {int(turn['orders'])} 笔")
    if not turn.get("read"):
        values.append(f"引用 {int(turn.get('citations', 0))} 条")
        trace = turn.get("trace") or {}
        lane = {"shopping": "商店", "support": "客服", "mixed": "混合"}.get(str(trace.get("route")))
        if lane:
            values.append("路由 · " + lane)
        if trace.get("router") == "rule_fallback":
            values.append("路由降级为规则判断")
        for topic in (trace.get("faq_topics") or [])[:5]:
            if isinstance(topic, str) and re.fullmatch(r"guest_[a-z_]{1,64}", topic):
                values.append("来源 · " + _text(topic))
        if turn.get("seconds") is not None:
            values.append(f"响应 {float(turn['seconds']):.1f} 秒")
    facts = "".join(f"<span>{value}</span>" for value in values)
    lines = []
    cart = turn.get("cart")
    if cart:
        contents = "、".join(f"{_text(sku)} × {int(qty)}" for sku, qty in cart.items())
        total = " · " + _money(turn["cart_total"]) if turn.get("cart_total") is not None else ""
        lines.append(f"购物车{total}　{contents}")
    for field, name in (("selected", "选中"), ("comparison", "实际比较")):
        if turn.get(field):
            lines.append(name + "　" + "、".join(map(_text, turn[field][:5])))
    for i, plan in enumerate(turn.get("bundles", [])[:5], 1):
        contents = "、".join(f"{_text(sku)} × {int(qty)}" for sku, qty, _ in plan["lines"])
        labels = [f"方案 {i}", _money(plan["total"])]
        if plan.get("missing"):
            labels.append("未配齐")
        if plan.get("within") is False:
            labels.append("超预算")
        lines.append(" · ".join(labels) + "　" + contents)
    return f'<div class="facts">{facts}</div>' + "".join(
        f'<div class="line">{line}</div>' for line in lines
    )


def _turn(turn: Row, index: int) -> str:
    read = turn.get("read")
    action = turn.get("action") or read
    name = _ACTIONS.get(str(action), "访客输入")
    checks = "、".join(_text(_CHECKS.get(k, k)) for k in turn.get("checks", []))
    expectations = f'<div class="checks">预期　{checks}</div>' if checks else ""
    if read:
        detail = (
            f"已回读 {int(turn['messages'])} 条历史消息"
            if read == "history"
            else "已回读当前购买状态"
        )
        answer = f"<p>{detail}</p>"
    else:
        answer = (
            f'<div class="label">服务答复</div><div class="response">{_text(turn["answer"])}</div>'
        )
    return (
        f'<section class="turn"><h3>第 {index} 步　{name}</h3>'
        f'<div class="request">{_text(turn["say"])}</div>{expectations}{answer}'
        f"{_facts(turn)}{_products(turn)}</section>"
    )


def _replay(run: str | None, scenario: str) -> str:
    # Never offer a command for arbitrary paths or unvalidated shell arguments.
    if not isinstance(run, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,255}", run):
        return ""
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,80}", scenario):
        return ""
    command = escape(
        ".venv/bin/python -B scripts/run_conversation_farm.py --mode visitor "
        f"--from-run logs/conversation-farm/{run} --scenario {scenario}"
    )
    return f"""
<section class="replay">
  <h3>复现</h3>
  <p>在仓库根目录手动运行以下任一命令。</p>
  <p><b>离线重判</b> · 使用已归档的答复，不调用模型。</p>
  <code>{command} --regrade</code>
  <p><b>本地真实复跑</b> · 使用新访客访问本地开发站，模型调用可能计费。</p>
  <code>{command}</code>
</section>"""


def _case(row: Row, followup: str | None, run: str | None) -> str:
    outcome = row["status"]
    label = _RESULTS[outcome]
    category = _text(row["category"])
    name = _text(_CATEGORIES.get(row["category"], row["category"]))
    turns = row["turns"]
    steps = "".join(_turn(t, i) for i, t in enumerate(turns, 1))
    if row.get("next_step"):
        blocked = row.get("blocked")
        stop = ""
        if blocked:
            reason = _text(_FLAGS.get(blocked, blocked))
            stop = f'<div class="checks">流程中断 · {reason}</div>'
        partial = (row.get("partial_response") or {}).get("answer")
        if isinstance(partial, str) and partial:
            stop += (
                '<div class="label">已收到的部分回复（未确认，不能作为完成记录）</div>'
                f'<div class="response">{_text(partial)}</div>'
            )
        steps += (
            f'<section class="turn"><h3>第 {len(turns) + 1} 步　未完成</h3>'
            f'<div class="request">{_text(row["next_step"])}</div>{stop}</section>'
        )
    flags = _flags(row)
    if row.get("error_kind") in _ERROR_KINDS:
        flags += f'<span class="flag error">{_ERROR_KINDS[row["error_kind"]]}</span>'
    if row.get("evidence_source") in _SOURCES:
        flags += f'<span class="flag again">{_SOURCES[row["evidence_source"]]}</span>'
    before = row.get("before")
    if isinstance(before, dict):
        before = before.get("status")
    if before in _RESULTS:
        flags += f'<span class="flag again">前次 {_RESULTS[before]} → 本次 {label}</span>'
    if followup:
        flags += f'<span class="flag again">复跑 · {_text(followup)}</span>'
    return f"""
<details class="case" data-result="{outcome}" data-category="{category}">
  <summary>
    <span class="badge {outcome}">{label}</span>
    <div class="headline">
      <div class="meta"><b>{name}</b><code>{_text(row["id"])}</code><span>已完成 {len(turns)} 步</span></div>
      <h2>{_text(row["goal"])}</h2>
      <div class="flags">{flags}</div>
    </div>
  </summary>
  <div class="steps">
    {steps or "<p>尚无完整回执，请查看上方的首个异常步骤。</p>"}
    {_replay(run, row["id"])}
  </div>
</details>"""


def _provenance(report: Row) -> str:
    if not report.get("suite_version"):
        return ""
    mode = _RUNS.get(report.get("run_kind", ""), "执行方式未记录")
    sources = report.get("evidence_sources", {})
    source_counts = " · ".join(
        f"{label} {int(sources[kind])}" for kind, label in _SOURCES.items() if kind in sources
    )
    missing = report.get("not_run", [])
    lines = [
        f"<b>{mode}</b>　题集 {_text(report['suite_version'])} · 判定器 {_text(report['grader_version'])}",
        f"计划 {int(report['planned'])} · 已记录 {int(report['scenarios'])} · 未取得记录 {len(missing)}　{source_counts}",
    ]
    if missing:
        lines.append(
            "缺少记录的场景（按计划顺序，最多十条）　" + "、".join(map(_text, missing[:10]))
        )
    errors = report.get("errors_by_kind", {})
    if errors:
        lines.append(
            " · ".join(
                f"{label} {int(errors[kind])}"
                for kind, label in _ERROR_KINDS.items()
                if kind in errors
            )
        )
    comparison = report.get("comparison") or {}
    if comparison.get("matched"):
        changes = " · ".join(
            f"{_RESULTS[t['before']]} → {_RESULTS[t['after']]} {int(t['count'])}"
            for t in comparison["transitions"]
        )
        grader = _text(comparison.get("previous_grader_version") or "未记录")
        lines.append(
            f"同输入前后对照 {int(comparison['matched'])} 个（前次判定器 {grader}）　{changes}"
        )
    return "".join(f"<p>{line}</p>" for line in lines)


def _insights(report: Row) -> str:
    notes = "".join(f"<li>{_text(item)}</li>" for item in report.get("notes", []))
    repeats = []
    for item in report.get("repeated_answers", [])[:10]:
        refs = "、".join(map(_text, item["turns"][:6]))
        repeats.append(
            f"<li><b>{int(item['count'])} 次</b>　{_text(item['example'])}"
            f"<div><code>{refs}</code></div></li>"
        )
    output = f"<aside><h2>本轮观察</h2><ul>{notes}</ul></aside>" if notes else ""
    if repeats:
        output += (
            '<details class="repeats"><summary>复查重复答复 · '
            f"{len(repeats)} 组</summary>"
            "<p>列出至少出现三次、长度不少于 50 字符的完全相同答复，按次数取前十组。"
            "每组显示开头 100 个字符及前六处场景编号和步骤。固定政策答复也可能重复。</p>"
            f"<ol>{''.join(repeats)}</ol></details>"
        )
    return output


def html_report(report: Row) -> str:
    """Build an offline HTML review from grading.summarize, without a JS data dump."""
    total = int(report["scenarios"])
    steps = int(report["completed_steps"])
    planned_steps = int(
        report["planned_steps"] if "planned_steps" in report else report["expected_steps"]
    )
    messages = int(report["messages"])
    reads = steps - messages
    metrics = []
    statuses = []
    for kind, label in _RESULTS.items():
        n = int(report[kind])
        metrics.append(
            f'<button data-kind="{kind}" class="metric {kind}" aria-pressed="false">'
            f"<span>{label}</span><strong>{n}</strong></button>"
        )
        statuses.append(f'<option value="{kind}">{label} · {n}</option>')
    categories = []
    for key, counts in report["by_category"].items():
        count = sum(int(n) for n in counts.values())
        categories.append(
            f'<option value="{_text(key)}">{_text(_CATEGORIES.get(key, key))} · {count}</option>'
        )
    priority = ["failed", "error", "review", "passed"]
    cases = sorted(report["results"], key=lambda row: priority.index(row["status"]))
    content = "".join(
        _case(
            r,
            report.get("followup", {}).get(r["id"]),
            r.get("source_run") or report.get("run") or report.get("source_run"),
        )
        for r in cases
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Agent Store · 访客对话验收</title>
<style>{_STYLE}</style>
</head>
<body>
<header><div class="wrap">
  <div class="brand"><strong>Agent Store</strong>　/　对话农场</div>
  <div class="title"><h1>访客对话验收</h1><span>本地访客接口　·　模拟交易</span></div>
  <div class="totals"><span><b>{total}</b> 个场景</span>
    <span>已完成 <b>{steps} / {planned_steps}</b> 步</span>
    <span><b>{messages}</b> 条消息</span><span><b>{reads}</b> 次只读操作</span>
  </div>
</div></header>
<main class="wrap">
  <div class="summary">
    <div class="overview"><span>自动检查通过率</span><strong>{format(float(report["pass_rate"]), ".1%") if total else "—"}</strong></div>
    {"".join(metrics)}
  </div>
  <div class="guide">
    {_provenance(report)}
    <p>通过率以有记录的场景为分母，含运行异常。每个场景只计一次。通过表示满足已配置的自动检查，回答是否准确、得体仍需人工判断。
    断言偏差表示业务结果与预期不同，需复核表示命中语言或内容提示，运行异常表示未取得有效结果。</p>
    <p>消息含文字和按钮发起的对话请求。回读历史和购买状态单独计次。点击上方结果可筛选场景。</p>
  </div>
  {_insights(report)}
  <div class="tools">
    <input id="search" type="search" aria-label="搜索场景" placeholder="搜索目标、输入、答复或商品">
    <select id="category" aria-label="场景类别"><option value="">全部类别</option>{"".join(categories)}</select>
    <select id="status" aria-label="检查结果"><option value="">全部结果</option>{"".join(statuses)}</select>
    <button id="reset">重置</button>
  </div>
  <div class="listbar"><b aria-live="polite">显示 <span id="shown">{total}</span> / {total} 个场景</b>
    <button id="toggle">展开筛选结果</button>
  </div>
  <div id="empty" hidden>未找到符合条件的场景，试试更短的关键词或重置筛选。</div>
  {content}
  <footer>仅用于功能体验复核　·　所有交易均为模拟</footer>
</main>
<script>{_SCRIPT}</script>
</body></html>"""


_SCRIPT = r"""
const byId = id => document.getElementById(id);
const search = byId('search'), category = byId('category'), statusFilter = byId('status');
const toggle = byId('toggle');
const cards = Array.from(document.querySelectorAll('.case'));
const metrics = document.querySelectorAll('.metric');
const index = cards.map(card => Array.from(card.querySelectorAll('summary, .turn'),
  part => part.textContent).join(' ').toLowerCase());
function updateToggle() {
  const expand = cards.some(card => !card.hidden && !card.open);
  toggle.textContent = expand ? '展开筛选结果' : '收起筛选结果';
  toggle.disabled = byId('shown').textContent === '0';
}
function filter() {
  const words = search.value.trim().toLowerCase().split(/\s+/);
  let shown = 0;
  cards.forEach((card, i) => {
    card.hidden = (category.value && category.value !== card.dataset.category)
      || (statusFilter.value && statusFilter.value !== card.dataset.result)
      || !words.every(word => index[i].includes(word));
    if (!card.hidden) shown++;
  });
  metrics.forEach(m => m.setAttribute('aria-pressed', String(m.dataset.kind === statusFilter.value)));
  byId('shown').textContent = String(shown);
  byId('empty').hidden = shown > 0;
  updateToggle();
}
metrics.forEach(m => m.addEventListener('click', () => {
  statusFilter.value = statusFilter.value === m.dataset.kind ? '' : m.dataset.kind;
  filter();
}));
cards.forEach(c => c.addEventListener('toggle', updateToggle));
[category, statusFilter].forEach(control => control.addEventListener('change', filter));
search.addEventListener('input', filter);
byId('reset').addEventListener('click', () => {
  search.value = statusFilter.value = category.value = '';
  filter();
  search.focus();
});
toggle.addEventListener('click', () => {
  const expand = cards.some(card => !card.hidden && !card.open);
  cards.forEach(card => { if (!card.hidden) card.open = expand; });
  updateToggle();
});
filter();
"""


_STYLE = """
:root{color-scheme:light;--ink:#182b3c;--muted:#526779;--edge:#dce4ea;--sea:#116f67}
*{box-sizing:border-box}
body{margin:0;background:#f5f8fa;color:var(--ink);font:15px/1.65 system-ui,-apple-system,
"PingFang SC","Microsoft YaHei",sans-serif;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.wrap{width:min(1100px,92%);margin:auto}
header{background:#122d3f;color:#d3e1ed;padding:32px 0 56px}
.brand{font-size:14px;letter-spacing:.06em}
.brand strong{color:#79e1cf;font-size:17px}
.title,.totals,.listbar,.meta,.facts,.flags{display:flex;align-items:center;flex-wrap:wrap}
.title,.listbar{justify-content:space-between}
.title{gap:4px 16px;margin:16px 0}
.title span{font-size:14px}
h1,h2,h3,p{margin:0}
h1{color:white;letter-spacing:.03em;font-size:clamp(26px,4vw,36px)}
.totals{gap:4px 28px;font-size:14px}
.totals b{font-size:17px;color:white}
.summary{display:grid;grid-template-columns:1.4fr repeat(4,1fr);gap:12px;margin-top:-30px}
.overview,.metric,.case,.repeats,aside{background:white;border:1px solid var(--edge);border-radius:13px}
.overview,.metric{display:flex;flex-direction:column;align-items:flex-start;padding:15px 20px;
gap:6px;box-shadow:0 3px 6px #19374708;color:var(--ink)}
.overview strong,.metric strong{font-size:30px;line-height:1.2}
.overview span,.metric span{font-size:14px;font-weight:600;color:var(--accent,var(--muted))}
.passed{--accent:#096d59;--bg:#dcf6ed}
.failed{--accent:#a9333a;--bg:#feeaeb}
.review{--accent:#855000;--bg:#fff0cf}
.error{--accent:#5c458f;--bg:#f0eafb}
.again{--accent:#185990;--bg:#e4f2ff}
.metric span:before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;
background:var(--accent);margin-right:7px}
button,summary,select{cursor:pointer}
button,input,select{font:inherit;color:inherit}
button{border:0;padding:0;background:none;color:var(--sea);font-weight:600}
button:disabled{color:var(--muted);cursor:default}
.metric:hover,.metric[aria-pressed=true]{border-color:var(--accent);background:var(--bg)}
.metric[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--accent)}
:focus-visible{outline:3px solid #2684c9;outline-offset:3px}
.guide,.repeats,.meta,code,small,footer,.listbar,.checks{font-size:13px;color:var(--muted)}
.checks{margin:6px 0}
.guide{margin:15px 0 22px}
aside,.repeats{margin:10px 0;padding:15px 20px}
aside{border-left:4px solid var(--sea)}
aside ul,.repeats ol{margin:6px 0 0;padding-left:1.25em}
aside li+li,.repeats li+li{margin-top:8px}
.repeats summary{font-weight:600;color:var(--ink)}
.repeats p{margin-top:8px}
.tools{position:sticky;top:0;display:grid;gap:10px;grid-template-columns:1fr 185px 165px 58px;
padding:14px 0;background:#f5f8fa;border-bottom:1px solid var(--edge);z-index:1}
input,select{min-width:0;padding:10px 12px;line-height:1.4;border:1px solid #bdcdd8;
background:white;border-radius:8px;height:45px}
.listbar{margin:15px 0}
.listbar button{padding:6px 0 6px 10px}
.case{margin:10px 0}
.case>summary{list-style:none;display:grid;grid-template-columns:84px minmax(0,1fr) 16px;
align-items:start;gap:14px;padding:19px 20px}
.case>summary::-webkit-details-marker{display:none}
.case>summary:after{content:"+";font-size:23px;line-height:1;color:var(--muted)}
.case[open]>summary:after{content:"−"}
.case:hover,.case[open]{border-color:#94b6bf}
.badge,.flag{background:var(--bg);color:var(--accent);font-weight:600;border-radius:6px}
.badge{text-align:center;font-size:13px;padding:3px 5px}
.flag{padding:3px 8px;font-size:12px;font-weight:500}
.flag small{font-size:11px;color:inherit}
.flags,.facts{gap:6px}
.flags:not(:empty){margin-top:9px}
.meta{gap:1px 13px;margin:1px 0 4px}
.meta b{color:var(--sea)}
code{font-family:ui-monospace,monospace;font-size:12px}
h2{font-size:16px;font-weight:600}
.steps{padding:0 24px 0 118px}
.turn{padding:16px 0 24px;border-top:1px solid var(--edge)}
.replay{padding:16px 0 20px;border-top:1px solid var(--edge);color:var(--muted);font-size:13px}
.replay p+p,.replay code+p{margin-top:10px}
.replay b{color:var(--ink)}
.replay code{display:block;padding:10px;margin-top:5px;border-radius:7px;background:#eef5f8;
color:var(--ink);white-space:pre-wrap;overflow-wrap:anywhere;-webkit-user-select:all;user-select:all}
h3,.label{font-size:13px;color:var(--muted);font-weight:600;margin-bottom:7px}
.label{margin-top:14px}
.request,.response{white-space:pre-wrap}
.request{background:#eef5f8;border-radius:8px;padding:10px 13px}
.response{line-height:1.8}
.facts:not(:empty){margin-top:13px}
.facts span,.line{font-size:13px;color:#395768}
.facts span{background:#f0f4f7;border-radius:5px;padding:2px 7px}
.line{margin-top:7px}
.products{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(204px,100%),1fr));
gap:8px;list-style:none;margin:0;padding:0}
.products li{border:1px solid var(--edge);border-radius:9px;padding:12px;font-size:14px}
.products strong,.products small{display:block}
.products li div{margin:4px 0;color:var(--sea)}
#empty,footer{text-align:center;padding:26px 0}
[hidden]{display:none!important}
@media(max-width:800px){
.summary{gap:8px;grid-template-columns:repeat(4,minmax(0,1fr))}
.overview{grid-column:1/-1;flex-direction:row;align-items:center;justify-content:space-between}
.metric{padding:12px}
.tools{grid-template-columns:minmax(0,1fr) minmax(0,1fr) 45px}
input{grid-column:1/-1}
.steps{padding:0 18px}
}
@media(max-width:540px){
header{padding-top:22px}.totals{gap:4px 15px}
.summary{grid-template-columns:repeat(2,minmax(0,1fr))}
.metric,.overview{flex-direction:row;align-items:center;justify-content:space-between;padding:12px}
.metric strong,.overview strong{font-size:22px}
.tools{gap:7px;padding:10px 0}
select{font-size:13px;padding:7px 4px}
input{font-size:16px}
.case>summary{grid-template-columns:1fr 18px;gap:8px;padding:13px}
.headline{grid-column:1/-1;grid-row:2}
.badge{justify-self:start;padding:2px 9px}
.case>summary:after{grid-column:2;grid-row:1}
.steps{padding:0 13px}
h2{font-size:15px}
}
@media print{
.tools,.listbar button{display:none}
.case>summary,.turn,.products li{break-inside:avoid}
}
"""

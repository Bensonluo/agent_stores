import { useState } from "react";
import { money, type Translate } from "./Workspace";
import { Fulfillment, stages, type Delivery } from "./Fulfillment";
import type { Access } from "@/lib/merchant-api";
type Order = Delivery & {
  status: string;
  payment: string;
  released: boolean;
  shipping_minor: number;
  created_at: string;
  expires_at: string;
};
export type Movement = {
  ref: string;
  sku_id: string;
  kind: string;
  delta: number;
  reason: string;
  before_qty: number;
  after_qty: number;
  created_at: string;
  actor_ref: string;
  corrected: boolean;
  reverses_id: string;
};
export function History({
  path,
  t,
  items,
  visit,
  correct,
  access,
  blocked,
  refresh,
}: {
  access?: Access;
  blocked?: boolean;
  refresh: () => void;
  path: string;
  t: Translate;
  items: unknown[];
  visit: (url: string) => void;
  correct?: (m: Movement) => void;
}) {
  const orders = path.startsWith("/orders"),
    p = new URLSearchParams(path.split("?")[1]);
  const [updated, setUpdated] = useState("");
  const states: Record<string, string> = {
    awaiting_payment: t("待付款", "Awaiting payment"),
    processing: t("处理中", "Processing"),
    paid: t("已支付", "Paid"),
    failed: t("失败", "Failed"),
    expired: t("已过期", "Expired"),
    refunded: t("已退款", "Refunded"),
  };
  const kinds: Record<string, string> = {
    reserve: t("下单占用", "Reserved"),
    release: t("释放", "Released"),
    adjust: t("人工调整", "Adjustment"),
  };
  const reasons: Record<string, string> = {
    return: t("售后回库", "Return"),
    restock: t("补货", "Restock"),
    loss: t("盘亏", "Loss"),
    gain: t("盘盈", "Gain"),
    damage: t("报损", "Damage"),
    correction: t("更正", "Correction"),
  };
  const sku = (id: string) => (
    <button onClick={() => visit("/inventory?q=" + encodeURIComponent(id))}>
      {id}
    </button>
  );
  return (
    <>
      <form
        key={path}
        className="line filters"
        onSubmit={(e) => {
          e.preventDefault();
          const q = new URLSearchParams();
          new FormData(e.currentTarget).forEach((v, k) => {
            if (v) q.set(k, String(v));
          });
          visit(path.split("?")[0] + "?" + q);
        }}
      >
        <input
          name="order_id"
          placeholder={t("订单号", "Order ID")}
          defaultValue={p.get("order_id") || ""}
        />
        <input name="sku" placeholder="SKU" defaultValue={p.get("sku") || ""} />
        <select
          name={orders ? "status" : "kind"}
          aria-label={t("筛选", "Filter")}
          defaultValue={p.get(orders ? "status" : "kind") || ""}
        >
          <option value="">{t("全部", "All")}</option>
          {Object.entries(orders ? states : kinds).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        {orders && (
          <select
            aria-label={t("履约状态", "Fulfillment")}
            name="fulfillment"
            defaultValue={p.get("fulfillment") || ""}
          >
            <option value="">{t("全部履约进度", "All stages")}</option>
            <option value="overdue">{t("接单超时", "Overdue acceptance")}</option>
            {Object.entries(stages(t)).map(([id, label]) => (
              <option value={id} key={id}>
                {label}
              </option>
            ))}
          </select>
        )}
        {orders && (
          <select
            name="after_sale"
            aria-label={t("售后状态", "After-sales")}
            defaultValue={p.get("after_sale") || ""}
          >
            <option value="">{t("全部售后状态", "All return stages")}</option>
            <option value="requested">{t("待审核", "To review")}</option>
            <option value="returning">
              {t("待验收", "Awaiting inspection")}
            </option>
            <option value="rejected">{t("已驳回", "Declined")}</option>
            <option value="refunded">
              {t("按店退款完成", "Store refund complete")}
            </option>
          </select>
        )}
        <label>
          {t("截至日期", "Through")} UTC
          <input name="until" type="date" defaultValue={p.get("until") || ""} />
        </label>
        <select
          name="days"
          aria-label={t("时间范围", "Period")}
          defaultValue={p.get("days") || "7"}
        >
          {[1, 7, 31].map((d) => (
            <option key={d} value={d}>
              {d} {t("天", "days")}
            </option>
          ))}
        </select>
        <button className="primary">{t("查询", "Search")}</button>
      </form>
      <p>
        {t(
          "按单号、待付款、处理中、履约或售后状态筛选不限日期",
          "Order ID, pending payment and fulfillment filters include older orders.",
        )}
      </p>
      {orders && updated && !items.some((row) => (row as Order).order_id === updated) && (
        <div role="status" className="line">
          {t("操作成功，该订单已移出当前列表。", "Order updated and moved out of this list.")}
          <button onClick={() => visit("/orders?order_id=" + encodeURIComponent(updated))}>
            {t("继续查看这笔订单", "View updated order")}
          </button>
        </div>
      )}
      {!items.length && (
        <section className="empty">{t("暂无记录", "No records")}</section>
      )}
      {orders
        ? (items as Order[]).map((o) => (
            <section key={o.order_id} className="detail">
              <div className="line">
                <h2>
                  {states[o.status]} · {money(o.total_minor)}
                </h2>
                <small>
                  {new Date(o.created_at).toLocaleString()} · {o.order_id}
                </small>
              </div>
              <p>
                {t("支付", "Payment")} ·{" "}
                {o.payment
                  ? states[o.payment] || t("待核对", "Review")
                  : t("未创建", "Not started")}
                　{t("运费", "Shipping")} {money(o.shipping_minor)}　
                {o.released
                  ? t("库存已释放", "Released")
                  : o.status === "refunded" && !o.refunded_at
                    ? t("已退款，未回库", "Refunded, not restocked")
                    : o.status === "awaiting_payment" && o.expires_at
                      ? t("预留至 ", "Reserved until ") +
                        new Date(o.expires_at).toLocaleString()
                      : ""}
              </p>
              {o.lines.map((l) => (
                <div className="line" key={l.sku_id}>
                  {sku(l.sku_id)}
                  <span>
                    {l.name} · {Object.values(l.attributes || {}).join(" / ")}
                  </span>
                  {money(l.unit_price_minor)} × {l.quantity}
                </div>
              ))}
              {(o.status === "paid" || o.refunded_at) && (
                <Fulfillment
                  key={o.revision}
                  order={o}
                  t={t}
                  access={access}
                  blocked={blocked}
                  refresh={() => {
                    setUpdated(o.order_id);
                    refresh();
                  }}
                />
              )}
              <button
                onClick={() => visit("/movements?order_id=" + o.order_id)}
              >
                {t("查看库存流水", "Stock history")}
              </button>
            </section>
          ))
        : (items as Movement[]).map((m) => (
            <section key={m.kind + m.ref + m.sku_id} className="detail">
              <div className="line">
                <h2>
                  {kinds[m.kind]} {m.delta > 0 ? "+" : ""}
                  {m.delta}
                </h2>
                <small>{new Date(m.created_at).toLocaleString()}</small>
              </div>
              <div className="line">
                {sku(m.sku_id)}
                {m.kind === "adjust" ? (
                  <>
                    <p>
                      {reasons[m.reason]} · {m.before_qty} → {m.after_qty} ·{" "}
                      {t("操作人", "Operator")} {m.actor_ref.slice(0, 8)} ·{" "}
                      {m.ref}
                    </p>
                    {m.corrected
                      ? t("已更正", "Corrected")
                      : m.reason !== "return" &&
                        !m.reverses_id &&
                        correct && (
                          <button onClick={() => correct(m)}>
                            {t("更正", "Correct")}
                          </button>
                        )}
                  </>
                ) : (
                  <button onClick={() => visit("/orders?order_id=" + m.ref)}>
                    {m.ref}
                  </button>
                )}
              </div>
            </section>
          ))}
    </>
  );
}

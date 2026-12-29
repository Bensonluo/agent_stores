import { useState, type FormEvent } from "react";
import { request, StoreError, type Access } from "@/lib/merchant-api";
import type { Translate } from "./Workspace";

export type Delivery = {
  order_id: string;
  lines: {
    sku_id: string;
    name: string;
    attributes: Record<string, string>;
    quantity: number;
    unit_price_minor: number;
  }[];
  total_minor: number;
  acceptance_overdue?: number;
  fulfillment: "pending" | "accepted" | "shipped" | "completed";
  revision: number;
  after_sale: string;
  reason?: string;
  rejection?: string;
  requested_at?: string;
  restocked?: number;
  refunded_at?: string;
  accepted_at?: string;
  shipped_at?: string;
  completed_at?: string;
  carrier?: string;
  tracking?: string;
};

export function stages(t: Translate) {
  return {
    pending: t("待接单", "To accept"),
    accepted: t("待发货", "To ship"),
    shipped: t("已发货", "Shipped"),
    completed: t("已完成", "Completed"),
  };
}

export function Fulfillment({
  order: o,
  t,
  access,
  blocked = false,
  refresh,
}: {
  order: Delivery;
  t: Translate;
  access?: Access;
  blocked?: boolean;
  refresh: () => void;
}) {
  const [saving, setSaving] = useState(false);
  // Refreshes must not unmount drafts. A new order revision resets them via the React key.
  const disabled = blocked || saving;
  const [error, report] = useState("");
  const [cancelReason, setCancelReason] = useState("");
  const listings = o.lines.filter((line) => line.sku_id.startsWith("SKU-M"));
  const cancelLabel = t("取消本店订单并退款", "Cancel and refund this store order");
  const cancelOptions: Record<string, string> = {
    cannot_deliver: t("无法配送", "Unable to deliver"),
    out_of_stock: t("商品缺货", "Out of stock"),
    other: t("其他履约问题", "Other fulfillment issue"),
  };
  const pending = o.after_sale === "requested";
  const receiving = o.after_sale === "returning";
  const reasons: Record<string, string> = {
    changed_mind: t("不想要了", "Changed mind"),
    quality: t("质量问题", "Defective"),
    wrong_item: t("发错商品", "Wrong item"),
    other: t("其他", "Other"),
    full_refund: t("买家整单退款", "Buyer requested a full refund"),
    acceptance_timeout: t("接单超时，买家已取消", "Buyer cancelled after the acceptance deadline"),
    ...Object.fromEntries(Object.entries(cancelOptions).map(([key, label]) =>
      ["seller_" + key, t("商户取消", "Seller cancellation") + " · " + label])),
  };
  const action =
    o.after_sale === "refunded"
      ? ""
      : {
          pending: "accept",
          accepted: "ship",
          shipped: "complete",
          completed: "",
        }[o.fulfillment];
  const label =
    action === "accept"
      ? t("接单", "Accept")
      : action === "ship"
        ? t("确认发货", "Ship")
        : t("确认完成", "Complete");
  async function send(
    e: FormEvent<HTMLFormElement>,
    decision = action,
    caption = label,
  ) {
    e.preventDefault();
    if (!access || disabled || !decision) return;
    const details = Object.fromEntries(new FormData(e.currentTarget));
    if (
      !window.confirm(
        caption +
          " · " +
          o.order_id +
          (decision === "cancel"
            ? " · ¥" + (o.total_minor / 100).toFixed(2) + " · " + cancelOptions[cancelReason] +
              (details.unavailable_sku ? " · " + t("同时下架 ", "Also unlist ") + details.unavailable_sku : "")
            : "") +
          (details.tracking ? " · " + details.tracking : ""),
      )
    )
      return;
    setSaving(true);
    report("");
    try {
      await request(
        access,
        "/orders/" + encodeURIComponent(o.order_id) + "/actions",
        "POST",
        { action: decision, revision: o.revision, ...details },
        crypto.randomUUID(),
      );
      refresh();
    } catch (err) {
      report(
        err instanceof StoreError && err.status === 409
          ? t("订单已变化，请先刷新", "Order changed. Refresh first.")
          : t(
              "未确认结果，请刷新订单核对",
              "Check order status before retrying.",
            ),
      );
    } finally {
      setSaving(false);
    }
  }
  return (
    <div className="fulfillment">
      <strong>{o.after_sale === "refunded" ? t("售后已结束", "Refund complete") : stages(t)[o.fulfillment]}</strong>
      {!!o.acceptance_overdue && <p className="late-order">
        {t("接单已超时，买家可直接取消本店订单。", "Acceptance overdue. The buyer can cancel this store order.")}
      </p>}
      {o.carrier && (
        <p>
          {o.carrier} · {o.tracking}
        </p>
      )}
      <div className="line">
        {[
          [t("接单", "Accepted"), o.accepted_at],
          [t("发货", "Shipped"), o.shipped_at],
          [t("完成", "Completed"), o.completed_at],
        ].map(
          ([step, at]) =>
            at && (
              <small key={step}>
                {step} · {new Date(at).toLocaleString()}
              </small>
            ),
        )}
      </div>
      {o.reason && (
        <p>
          {t("售后原因", "Return reason")} · {reasons[o.reason]}{" "}
          {o.requested_at && new Date(o.requested_at).toLocaleString()}
        </p>
      )}
      {o.rejection && (
        <p>
          {t("驳回原因", "Declined")} · {o.rejection}
        </p>
      )}
      {o.refunded_at && (
        <p>
          {o.restocked
            ? t("已退款并回库", "Refunded and restocked")
            : t("已退款，未回库", "Refunded without restock")}{" "}
          · {new Date(o.refunded_at).toLocaleString()}
        </p>
      )}
      {(pending || receiving) && (
        <>
          <b>
            {pending
              ? t("待审核", "Review requested")
              : t("等待退货验收", "Awaiting inspection")}
          </b>
          {access &&
            (pending
              ? [
                  [
                    "approve",
                    ["pending", "accepted"].includes(o.fulfillment)
                      ? t("同意退款并回库", "Refund and restock")
                      : t("同意退货", "Approve return"),
                  ],
                  ["reject", t("驳回申请", "Decline")],
                ]
              : [
                  ["receive", t("验收通过，退款并回库", "Refund and restock")],
                  [
                    "write_off",
                    t("已收货，退款不回库", "Refund without restock"),
                  ],
                ]
            ).map(([id, caption]) => (
              <form
                className="line"
                key={id}
                onSubmit={(e) => send(e, id, caption)}
              >
                {id === "reject" && (
                  <input
                    required
                    name="rejection"
                    maxLength={80}
                    placeholder={t("填写驳回原因", "Reason for declining")}
                  />
                )}
                <button
                  disabled={disabled}
                  className={
                    id === "approve" || id === "receive" ? "primary" : ""
                  }
                >
                  {caption}
                </button>
              </form>
            ))}
        </>
      )}
      {access && action && !pending && !receiving && (
        <form className="line" onSubmit={send}>
          {action === "ship" && (
            <>
              <label>
                {t("承运商", "Carrier")}
                <input name="carrier" required maxLength={80} />
              </label>
              <label>
                {t("运单号", "Tracking number")}
                <input
                  name="tracking"
                  required
                  pattern={"[A-Za-z0-9_\\-]{3,64}"}
                />
              </label>
            </>
          )}
          <button className="primary" disabled={disabled}>
            {label}
          </button>
        </form>
      )}
      {access && (action === "accept" || action === "ship") && !pending && !receiving && (
        <details>
          <summary>{t("无法履约", "Unable to fulfill")}</summary>
          <p>{t("将退还本店订单的全部金额，其他店铺不受影响。", "All items in this store order will be refunded. Other stores are unaffected.")}</p>
          <form className="line" onSubmit={(e) => send(e, "cancel", cancelLabel)}>
            <label>
              {t("取消原因", "Cancellation reason")}
              <select required name="cancel_reason" value={cancelReason} onChange={(e) => setCancelReason(e.target.value)}>
                <option value="" disabled>{t("选择原因", "Choose a reason")}</option>
                {Object.entries(cancelOptions).map(([key, label]) =>
                  key !== "out_of_stock" || listings.length ? <option value={key} key={key}>{label}</option> : null)}
              </select>
            </label>
            {cancelReason === "out_of_stock" && <label>
              {t("缺货商品将下架，核对库存后再上架", "Unlist this item until you verify stock")}
              <select name="unavailable_sku" required defaultValue={listings.length === 1 ? listings[0].sku_id : ""}>
                <option value="" disabled>{t("选择缺货商品", "Choose the unavailable item")}</option>
                {listings.map((line) => <option value={line.sku_id} key={line.sku_id}>{line.name} · {line.sku_id}</option>)}
              </select>
            </label>}
            <button disabled={disabled || !cancelReason}>{cancelLabel}</button>
          </form>
        </details>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}

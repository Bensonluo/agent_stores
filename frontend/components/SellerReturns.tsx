"use client";
import { useState } from "react";
import { productVariant } from "@/lib/product-variant";
import type { PurchaseStatus, SellerProgress } from "@/lib/purchase-status";

type Props = {
  purchase: PurchaseStatus;
  isEn: boolean;
  busy: boolean;
  onReturn?: (row: SellerProgress, reason: string) => Promise<void>;
};

export function SellerReturns({ purchase, isEn, busy, onReturn }: Props) {
  const t = (zh: string, en: string) => (isEn ? en : zh);
  const [sending, send] = useState(false);
  const [error, report] = useState(false);
  if (purchase.sellerUnavailable)
    return (
      <p role="alert">
        {t(
          "暂时无法读取店铺进度，请重新查询订单。",
          "Refresh the order to check seller status.",
        )}
      </p>
    );
  if (!purchase.sellers) return null;
  const labels: Record<string, string> = {
    pending: t("待接单", "Pending"),
    accepted: t("待发货", "Accepted"),
    shipped: t("已发货", "Shipped"),
    completed: t("已完成", "Completed"),
    requested: t("售后审核中", "Under review"),
    returning: t(
      "退货已同意，待商户验收",
      "Return approved, awaiting inspection",
    ),
    refunded: t("已退款", "Refunded"),
    rejected: t("申请已驳回", "Declined"),
  };
  const cancellations = {
    cannot_deliver: t("商户无法配送，已取消本店订单。", "The seller cancelled this order because delivery was unavailable."),
    out_of_stock: t("商品缺货，商户已取消本店订单。", "The seller cancelled this order because an item was out of stock."),
    other: t("商户无法履约，已取消本店订单。", "The seller was unable to fulfill this store order and cancelled it."),
    acceptance_timeout: t("接单超时，已按你的确认取消本店订单。", "You cancelled this order after the seller missed the acceptance deadline."),
  };
  const lines = purchase.quote?.lines ?? purchase.cart?.lines ?? [];
  return (
    <div className="my-3 space-y-2">
      {purchase.sellers.map((row) => {
        const amount = "¥" + (row.total_minor / 100).toFixed(2);
        const own = lines.filter(
          (l) => (l.attributes?.["商户"] ?? "demo-store") === row.store_id,
        );
        const store = [own[0]?.attributes?.["店铺"], row.store_id]
          .filter(Boolean)
          .join(" · ");
        const refunded =
          purchase.stage === "refunded" || row.after_sale === "refunded";
        const overdue = !refunded && row.acceptance_overdue;
        const canRequest = purchase.returnsEnabled && purchase.stage === "paid" && !!onReturn;
        async function submit(reason: string) {
          const confirmation = reason === "acceptance_timeout"
            ? t("取消超时店铺的全部商品并立即模拟退款？", "Cancel this overdue store order for an immediate simulated refund?")
            : t("申请退还该店全部商品？", "Return all items from this store?");
          if (!onReturn || sending || busy || !window.confirm(confirmation + " " + store + " · " + amount)) return;
          send(true);
          report(false);
          try {
            await onReturn(row, reason);
          } catch {
            report(true);
          } finally {
            send(false);
          }
        }
        return (
          <section className="rounded-lg border p-3" key={row.sub_id}>
            <b>
              {store} · {amount}
            </b>
            <p>
              {refunded ? labels.refunded : labels[row.fulfillment]}
              {!refunded &&
                row.after_sale !== "none" &&
                " · " + labels[row.after_sale]}
            </p>
            {refunded && row.cancel_reason && <p role="status">{cancellations[row.cancel_reason]}</p>}
            {overdue && <div className="mt-2 rounded border p-2">
              <p>{t("付款已满 24 小时，这家店仍未接单。", "This store has not accepted the order within 24 hours of payment.")}</p>
              {canRequest && <button
                type="button"
                disabled={sending || busy}
                className="mt-1 rounded border px-2 py-1"
                onClick={() => void submit("acceptance_timeout")}
              >{t("取消本店订单并退款", "Cancel and refund this store order")}</button>}
            </div>}
            {own.map((l) => (
              <p key={l.sku_id}>
                {l.name} · {productVariant(l.attributes, l.sku_id, isEn)} × {l.quantity}
              </p>
            ))}
            {row.tracking && (
              <p>
                {row.carrier} · {row.tracking}
              </p>
            )}
            {row.rejection && <p>{row.rejection}</p>}
            {!overdue && canRequest &&
              ["none", "rejected"].includes(row.after_sale) && (
                <form
                  className="mt-2 flex flex-wrap gap-2"
                  onSubmit={(e) => {
                    e.preventDefault();
                    void submit(String(new FormData(e.currentTarget).get("reason")));
                  }}
                >
                  <select
                    className="rounded border bg-background"
                    aria-label={t("售后原因", "Return reason")}
                    name="reason"
                    required
                    defaultValue=""
                  >
                    <option value="" disabled>
                      {t("选择售后原因", "Choose reason")}
                    </option>
                    <option value="changed_mind">
                      {t("不想要了", "Changed my mind")}
                    </option>
                    <option value="quality">
                      {t("质量问题", "Defective")}
                    </option>
                    <option value="wrong_item">
                      {t("发错商品", "Wrong item")}
                    </option>
                    <option value="other">{t("其他", "Other")}</option>
                  </select>
                  <button
                    disabled={sending || busy}
                    className="rounded border px-2 py-1"
                  >
                    {t("申请本店售后", "Request store return")}
                  </button>
                </form>
              )}
          </section>
        );
      })}
      {error && (
        <p role="alert">
          {t(
            "未确认提交结果，请重新查询订单。",
            "Refresh the order to verify the request.",
          )}
        </p>
      )}
    </div>
  );
}

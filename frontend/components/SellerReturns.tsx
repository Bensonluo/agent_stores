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
            {onReturn &&
              purchase.returnsEnabled &&
              purchase.stage === "paid" &&
              ["none", "rejected"].includes(row.after_sale) && (
                <form
                  className="mt-2 flex flex-wrap gap-2"
                  onSubmit={async (e) => {
                    e.preventDefault();
                    const reason = String(
                      new FormData(e.currentTarget).get("reason"),
                    );
                    if (
                      sending ||
                      busy ||
                      !window.confirm(
                        t(
                          "申请退还该店全部商品？",
                          "Return all items from this store?",
                        ) +
                          " " +
                          store +
                          " · " +
                          amount,
                      )
                    )
                      return;
                    send(true);
                    report(false);
                    try {
                      await onReturn(row, reason);
                    } catch {
                      report(true);
                    } finally {
                      send(false);
                    }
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

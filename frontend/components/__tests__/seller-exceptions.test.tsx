import { act } from "react";
import { createRoot } from "react-dom/client";
import { GuestApi } from "@/lib/guest-api";
import { request } from "@/lib/merchant-api";
import { PurchaseStatusCard } from "../PurchaseStatusCard";
import { Fulfillment, type Delivery } from "../merchant/Fulfillment";

jest.mock("@/lib/merchant-api", () => ({
  request: jest.fn(),
  StoreError: class extends Error {},
}));
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const sub = "so_" + "2".repeat(32);

test("only the buyer's confirmation cancels a timed-out store, with an explicit reason after refresh", async () => {
  const scope = { session_id: 1, session_key: "11111111-1111-4111-8111-111111111111" };
  const id = "22222222-2222-4222-8222-222222222222";
  const seller = {
    store_id: "test-shop",
    sub_id: sub,
    total_minor: 46900,
    revision: 0,
    fulfillment: "pending",
    after_sale: "none",
    acceptance_overdue: true,
  };
  const response = {
    ...scope, purchase_id: id, returns_enabled: true,
    seller_orders: [seller],
    ui: {
      mode: "mock", purchase_id: id, version: 4, stage: "paid",
      blocks: [{
        type: "payment", order_id: "o_" + "1".repeat(32), payment_id: "p1",
        status: "paid", currency: "CNY", total_minor: 46900,
      }],
    },
  };
  const original = global.fetch;
  global.fetch = jest.fn(async () => ({ ok: true, json: async () => response }) as Response);
  const confirm = jest.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValue(true);
  const node = document.createElement("div");
  document.body.append(node);
  const root = createRoot(node);
  const onReturn = jest.fn(async () => {});
  try {
    const show = async () => {
      const purchase = await GuestApi.getPurchaseStatus(scope, id);
      act(() => root.render(<PurchaseStatusCard purchase={purchase} busy={false} isEn={false}
        onAction={jest.fn()} onReturn={onReturn} />));
    };
    await show();
    expect(node.textContent).toContain("24 小时");
    const cancel = Array.from(node.querySelectorAll("button")).find(b => b.textContent === "取消本店订单并退款")!;
    await act(async () => cancel.click());
    expect(onReturn).not.toHaveBeenCalled();
    await act(async () => cancel.click());
    expect(onReturn).toHaveBeenCalledWith(seller, "acceptance_timeout");
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining("¥469.00"));
    response.ui.stage = response.ui.blocks[0].status = "refunded";
    Object.assign(seller, { after_sale: "refunded", acceptance_overdue: false, cancel_reason: "out_of_stock" });
    await show();
    expect(node.textContent).toContain("商品缺货，商户已取消");
    expect(node.textContent).not.toContain("取消本店订单并退款");
  } finally {
    act(() => root.unmount());
    node.remove();
    global.fetch = original;
    confirm.mockRestore();
  }
});

test("an operator confirms the specific listing suspended by an out-of-stock cancellation", async () => {
  const sku = "SKU-M" + "A".repeat(20);
  const order: Delivery = {
    order_id: sub, revision: 2, fulfillment: "accepted", after_sale: "none",
    total_minor: 49900, lines: [{ sku_id: sku, name: "显示器", quantity: 1, unit_price_minor: 49900, attributes: {} }],
  };
  const node = document.createElement("div");
  document.body.append(node);
  const root = createRoot(node);
  const refresh = jest.fn();
  const confirm = jest.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValue(true);
  function render(access?: string) {
    act(() => root.render(<Fulfillment order={order} access={access} t={zh => zh} refresh={refresh} />));
  }
  try {
    render();
    expect(node.querySelector("form")).toBeNull();
    render("operator");
    const reason = node.querySelector<HTMLSelectElement>("select[name=cancel_reason]")!;
    const cancel = node.querySelector<HTMLButtonElement>("details button")!;
    expect(cancel.disabled).toBe(true);
    act(() => {
      reason.value = "out_of_stock";
      reason.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await act(async () => cancel.click());
    expect(request).not.toHaveBeenCalled();
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining(sku));
    await act(async () => cancel.click());
    expect(request).toHaveBeenCalledWith("operator", "/orders/" + sub + "/actions", "POST", {
      action: "cancel", revision: 2, cancel_reason: "out_of_stock", unavailable_sku: sku,
    }, expect.any(String));
    expect(refresh).toHaveBeenCalledTimes(1);
    order.fulfillment = "shipped";
    render("operator");
    expect(node.querySelector("details")).toBeNull();
  } finally {
    act(() => root.unmount());
    node.remove();
    confirm.mockRestore();
  }
});

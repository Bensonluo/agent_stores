import { act } from "react";
import { createRoot } from "react-dom/client";
import { GuestApi } from "@/lib/guest-api";
import { PurchaseStatusCard } from "@/components/PurchaseStatusCard";
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

test("buyer checks shipping and requests only one store, forwarding its displayed revision", async () => {
  const scope = {
    session_id: 1,
    session_key: "11111111-1111-4111-8111-111111111111",
  };
  const id = "22222222-2222-4222-8222-222222222222";
  const payment = {
    type: "payment",
    order_id: "o_" + "1".repeat(32),
    payment_id: "p1",
    currency: "CNY",
    total_minor: 96800,
    status: "paid",
  };
  const sellers = ["shop-a", "shop-b"].map((store_id, i) => ({
    store_id,
    sub_id: "so_" + String(i).repeat(32),
    total_minor: i ? 46900 : 49900,
    revision: 3,
    fulfillment: "shipped",
    after_sale: "none",
    tracking: "SIM-" + i,
    carrier: "模拟快递",
  }));
  const response = {
    ...scope,
    purchase_id: id,
    returns_enabled: true,
    seller_orders: sellers,
    ui: {
      mode: "mock",
      purchase_id: id,
      version: 4,
      stage: "paid",
      blocks: [payment],
    },
  };
  const original = global.fetch;
  const transport = jest.fn(
    async (_url: string, _init?: RequestInit) =>
      ({ ok: true, json: async () => response }) as Response,
  );
  global.fetch = transport as typeof fetch;
  const confirm = jest.spyOn(window, "confirm").mockReturnValue(true);
  const node = document.createElement("div");
  document.body.append(node);
  const root = createRoot(node);
  try {
    const purchase = await GuestApi.getPurchaseStatus(scope, id);
    await act(async () =>
      root.render(
        <PurchaseStatusCard
          purchase={purchase}
          isEn={false}
          busy={false}
          onAction={() => {}}
          onReturn={(row, reason) =>
            GuestApi.requestStoreReturn(scope, id, row, reason)
          }
        />,
      ),
    );
    expect(node.textContent).toContain("SIM-1");
    expect(node.textContent).not.toContain("申请整单退款");
    const forms = node.querySelectorAll("form");
    expect(forms).toHaveLength(2);
    forms[1].querySelector("select")!.value = "quality";
    await act(async () => forms[1].querySelector("button")!.click());
    expect(transport.mock.calls[1][0]).toContain("/" + id + "/returns?");
    expect(JSON.parse(String(transport.mock.calls[1][1]?.body))).toEqual({
      sub_id: sellers[1].sub_id,
      revision: 3,
      reason: "quality",
    });
    sellers[1].after_sale = "refunded";
    const updated = await GuestApi.getPurchaseStatus(scope, id);
    for (const isEn of [false, true]) {
      await act(async () => root.render(
        <PurchaseStatusCard purchase={updated} isEn={isEn} busy={false} onAction={() => {}} />
      ));
      expect(node.textContent).toContain(isEn
        ? "Refunded ¥469.00 · Net paid ¥499.00"
        : "已退 ¥469.00 · 退款后实付 ¥499.00");
    }
    sellers[0].total_minor++;
    await expect(GuestApi.getPurchaseStatus(scope, id)).rejects.toThrow();
  } finally {
    act(() => root.unmount());
    node.remove();
    global.fetch = original;
    confirm.mockRestore();
  }
});

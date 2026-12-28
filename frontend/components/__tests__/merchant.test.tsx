import { act } from "react";
import { createRoot } from "react-dom/client";
import Commands from "../merchant/Commands";
import type { Identity } from "@/lib/merchant-api";
import { request } from "@/lib/merchant-api";
import type { Item } from "../merchant/Workspace";

jest.mock("@/lib/merchant-api", () => ({
  request: jest.fn(),
  StoreError: class extends Error {},
}));
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
const me: Identity = {
  name: "test",
  role: "operator",
  source: "generated",
  dataset: "sample",
  actor: "op",
  write: true,
};
const row: Item = {
  name: "显示器",
  sku: "SKU-00000033",
  price: 90500,
  initial: 0,
  available: 0,
  adjusted: 0,
  held: 0,
  processing: 0,
  anomaly: false,
  attributes: {},
  origin: "generated",
  listed: true,
  version: 0,
  revision: 0,
  cap: 4,
};
function render(identity: Identity) {
  const host = document.createElement("div");
  document.body.appendChild(host);
  const root = createRoot(host),
    done = jest.fn();
  act(() =>
    root.render(
      <Commands
        token="test"
        t={(z) => z}
        me={identity}
        item={row}
        cats={[]}
        disabled={false}
        done={done}
        clear={jest.fn()}
        fail={jest.fn()}
      />,
    ),
  );
  return {
    host,
    done,
    close: () => {
      act(() => root.unmount());
      host.remove();
    },
  };
}
afterEach(() => {
  sessionStorage.clear();
});
test("viewer cannot list or adjust stock", () => {
  const ui = render({ ...me, role: "viewer", write: false });
  expect(ui.host.querySelector("button")).toBeNull();
  ui.close();
});
test("generated SKU can be adjusted but has no listing controls", () => {
  const ui = render(me);
  expect(ui.host.textContent).toContain("调整库存");
  expect(ui.host.textContent).not.toContain("下架");
  ui.close();
});
test("recovery only looks up the original key for the same session and store", async () => {
  const key = "merchant.pending.sample.op";
  const pending = JSON.stringify({
    key: "example-original",
    path: "/inventory/SKU-00000033/adjustments",
    label: "pending",
    body: { delta: 1 },
  });
  sessionStorage.setItem(key, pending);
  const other = render({ ...me, actor: "another" });
  expect(other.host.textContent).not.toContain("pending");
  other.close();
  const ui = render(me);
  jest.mocked(request).mockResolvedValueOnce({ sku: row.sku, after_qty: 1 });
  await act(async () => ui.host.querySelector("button")!.click());
  expect(request).toHaveBeenCalledWith(
    "test",
    "/adjustment-receipt",
    "GET",
    undefined,
    "example-original",
  );
  expect(ui.done).toHaveBeenCalledWith(row.sku);
  expect(sessionStorage.getItem(key)).toBeNull();
  ui.close();
});

import { GuestApi, type GuestScope } from '@/lib/guest-api';
import { parsePurchaseStatus } from '@/lib/purchase-status';
import { parseShoppingView } from '@/lib/shopping-ui';

const scope: GuestScope = { session_id: 1, session_key: '11111111-1111-4111-8111-111111111111' };
const purchase = '22222222-2222-4222-8222-222222222222';
const line = { sku_id: 'SKU-1', name: 'Earphones', quantity: 1, unit_price_minor: 3200, subtotal_minor: 3200 };
const ui = {
  mode: 'mock', purchase_id: purchase, version: 5, stage: 'awaiting_payment',
  blocks: [
    { type: 'cart', cart: { currency: 'CNY', lines: [line], subtotal_minor: 3200 } },
    { type: 'quote', quote: { currency: 'CNY', lines: [line], subtotal_minor: 3200, shipping_minor: 0, total_minor: 3200, expires_at: '2035-01-01T00:00:00Z' } },
    { type: 'payment', order_id: 'order-1', payment_id: 'payment-1', status: 'awaiting_payment', total_minor: 3200, currency: 'CNY' },
    { type: 'status', stage: 'awaiting_payment', message: 'Awaiting payment' },
  ],
  approval: { purchase_id: purchase, purchase_version: 5, generation: 1, stage: 'awaiting_payment', action: 'confirm_payment', action_label: '确认支付', lines: [line], total_minor: 3200, currency: 'CNY', quote_hash: 'abc', expires_at: '2035-01-01T00:00:00Z' },
};
const previousFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = previousFetch; });

test('loads a particular purchase and parses its authoritative facts', async () => {
  const fetchMock = jest.fn(async (_input: RequestInfo | URL) => ({ ok: true, status: 200, json: async () => ({ ...scope, ui }) } as Response));
  globalThis.fetch = fetchMock;
  const result = await GuestApi.getPurchaseStatus(scope, purchase);
  expect(result.quote?.total_minor).toBe(3200);
  expect(result.cart?.lines[0].sku_id).toBe('SKU-1');
  expect(result.payment?.order_id).toBe('order-1');
  expect(result.approval?.purchase_id).toBe(purchase);
  expect(String(fetchMock.mock.calls[0][0])).toContain(`/purchases/${purchase}?`);
});

test('rejects a mismatched session, purchase and malformed totals', async () => {
  expect(parsePurchaseStatus({ ...ui, purchase_id: scope.session_key }, purchase)).toBeNull();
  expect(parsePurchaseStatus({ ...ui, approval: { ...ui.approval, purchase_version: 4 } }, purchase)).toBeNull();
  const bad = { ...ui, blocks: [{ type: 'cart', cart: { currency: 'CNY', lines: [line], subtotal_minor: 10 } }] };
  expect(parsePurchaseStatus(bad, purchase)).toBeNull();
  globalThis.fetch = jest.fn(async () => ({ ok: true, status: 200, json: async () => ({ session_id: 2, session_key: scope.session_key, ui }) } as Response));
  await expect(GuestApi.getPurchaseStatus(scope, purchase)).rejects.toMatchObject({ kind: 'invalid_response' });
});

test('does not fall back to a different current purchase after 404', async () => {
  const fetchMock = jest.fn(async (_input: RequestInfo | URL) => ({ ok: false, status: 404, body: null, headers: new Headers() } as Response));
  globalThis.fetch = fetchMock;
  await expect(GuestApi.getPurchaseStatus(scope, purchase)).rejects.toBeTruthy();
  expect(fetchMock).toHaveBeenCalledTimes(1);
  expect(String(fetchMock.mock.calls[0][0])).not.toContain('/active');
});

test('cart budget previews validate totals, scope and preserve legacy snapshots', () => {
  const item = { sku_id: 'SKU-1', name: 'Earphones', quantity: 1, unit_price_minor: 3200, subtotal_minor: 3200, orderable: true };
  const preview = { before_minor: 1000, delta_minor: 3200, after_minor: 4200, scope: 'cart', remaining_minor: 800, orderable: true, changes: [{ sku_id: 'SKU-1', before_qty: 0, after_qty: 1 }] };
  const bundle = { label: 'Option', lines: [item], total_minor: 3200, budget_minor: 5000, within_budget: true, missing: [], cart_preview: preview };
  const view = { mode: 'mock', stage: 'shopping', blocks: [], bundles: [bundle], shopping_context: { fields: { budget_scope: { value: 'cart', source: 'explicit', evidence: 'entire cart' } } } };
  expect(parseShoppingView(view)?.bundles[0].cart_preview?.remaining_minor).toBe(800);
  expect(parseShoppingView(view)?.context?.fields.budget_scope?.value).toBe('cart');
  const corrupt = { ...view, bundles: [{ ...bundle, cart_preview: { ...preview, remaining_minor: 1800 } }] };
  expect(parseShoppingView(corrupt)?.bundles_stale).toBe(true);
  expect(parseShoppingView(corrupt)?.bundles[0].cart_preview).toBeUndefined();
  const legacy = { ...view, bundles: [{ ...bundle, cart_preview: undefined }] };
  expect(parseShoppingView(legacy)?.bundles_stale).toBe(false);
  expect(parseShoppingView(legacy)?.bundles[0].within_budget).toBe(true);
});

test('a blocked approval is read-only and cannot coexist with an active card', () => {
  const blocked = { ...ui, approval: null, blocks: ui.blocks.map(block => block.type === 'status' ?
    { ...block, blocked_approval_reason: 'policy_unverified' } : block) };
  expect(parsePurchaseStatus(blocked, purchase)?.blocked_approval_reason).toBe('policy_unverified');
  expect(parsePurchaseStatus({ ...blocked, approval: ui.approval }, purchase)).toBeNull();
});

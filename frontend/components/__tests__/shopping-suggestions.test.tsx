import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ReadableStream } from 'node:stream/web';
import { TextDecoder, TextEncoder } from 'node:util';
import { ShoppingPanel } from '@/components/ShoppingPanel';
import { ChatInterfaceUpdated } from '@/components/ChatInterfaceUpdated';
import { LanguageProvider } from '@/lib/i18n/context';
import { parseShoppingView } from '@/lib/shopping-ui';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true, TextDecoder, TextEncoder });

const items = [
  { sku_id: 'K', name: 'K3', attributes: { 商户: 'shop-a', 店铺: '青禾数码' }, unit_price_minor: 12900 },
  { sku_id: 'M', name: 'M2', attributes: { 商户: 'shop-b', 店铺: '星桥办公' }, unit_price_minor: 3549 },
].map(row => ({ ...row, available_quantity: 3, max_order_quantity: 3 }));
const bundle = {
  label: '轻办公', total_minor: 19998, budget_minor: 20000, within_budget: true, missing: [],
  lines: items.map((row, i) => ({
    ...row, orderable: true, quantity: i + 1, subtotal_minor: row.unit_price_minor * (i + 1),
  })),
};
const raw = {
  mode: 'mock', stage: 'shopping', purchase_id: '', version: 0, suggestion_only: true,
  blocks: [{ type: 'catalog', items }], bundles: [bundle],
};
const cart = { type: 'cart', cart: { lines: [{ sku_id: 'OLD', name: 'Existing', quantity: 1, subtotal_minor: 9000 }] } };
const purchase = '33333333-3333-4333-8333-333333333333';
const controls = 'button, input, select, [role="button"], [role="checkbox"]';

function render(payload: unknown, isEn = false) {
  const view = parseShoppingView(payload)!;
  const action = jest.fn();
  const host = document.createElement('div');
  const root = createRoot(host);
  act(() => root.render(<ShoppingPanel view={view} stale={false} isEn={isEn} busy={false}
    onCheckout={action} onChoose={action} onRefresh={action} onCompare={action} onPreview={action}
    onPreviewReplacement={action} onPreviewBundleReplacement={action} onApplyReplacement={action} />));
  const copy = host.cloneNode(true) as HTMLDivElement;
  act(() => root.unmount());
  expect(action).not.toHaveBeenCalled();
  return copy;
}

test('visible products in the picker and restored suggestion count once across two shops', async () => {
  const old = window.IntersectionObserver;
  const observed = new Set<Element>();
  let notify!: IntersectionObserverCallback;
  class Observer {
    constructor(callback: IntersectionObserverCallback) { notify = callback; }
    observe(title: Element) { observed.add(title); }
    disconnect() { observed.clear(); }
  }
  window.IntersectionObserver = Observer as unknown as typeof IntersectionObserver;
  const report = jest.fn().mockResolvedValue(undefined);
  const host = document.createElement('div');
  const root = createRoot(host);
  const show = (sku: string) => {
    const title = [...observed].find(el => host.contains(el) && el.getAttribute('data-view-sku') === sku);
    expect(title).toBeDefined();
    notify([{ target: title, intersectionRatio: 1, isIntersecting: true } as IntersectionObserverEntry],
      {} as IntersectionObserver);
  };
  try {
    await act(async () => root.render(<ShoppingPanel view={parseShoppingView(raw)!} stale={false}
      isEn={false} busy={false} onChoose={jest.fn()} onRefresh={jest.fn()} onPreviewAdvice={jest.fn()}
      onView={report} />));
    // A short viewport can reveal the action before either title.
    await act(async () => host.querySelector<HTMLButtonElement>('[data-shopping-bundle] button')!.click());
    expect(report).not.toHaveBeenCalled();
    show('K');
    await act(async () => host.querySelector<HTMLButtonElement>('[data-advice-picker] button:last-child')!.click());
    show('K');
    show('M');
    expect(report.mock.calls).toEqual([[['K']], [['M']]]);
  } finally {
    act(() => root.unmount());
    window.IntersectionObserver = old;
  }
});

test.each([false, true])('shows item costs, seller amounts, total and balance without a purchase, en=%s', isEn => {
  expect(parseShoppingView(raw)).toMatchObject({ suggestion_only: true, purchase_id: null, version: 0 });
  const panel = render(raw, isEn).querySelector('[data-suggestion-only]')!;
  expect(panel.textContent).toContain(isEn ? 'Nothing added to your cart' : '本次未加购');
  expect(panel.textContent).toContain(isEn ? 'in chat' : '在聊天里');
  expect(panel.querySelector('[data-shopping-item="M"]')?.textContent).toContain('¥35.49 × 2');
  expect(panel.querySelector('[data-bundle-sellers]')?.textContent).toContain('青禾数码 · shop-a¥129.00');
  expect(panel.querySelector('[data-bundle-sellers]')?.textContent).toContain('星桥办公 · shop-b¥70.98');
  expect(panel.textContent).toContain('¥199.98');
  expect(panel.querySelector('[data-suggestion-budget]')?.textContent).toContain('¥200.00');
  expect(panel.querySelector('[data-suggestion-budget]')?.textContent).toContain('¥0.02');
  expect(panel.querySelector(controls)).toBeNull();
});

test('an existing cart cannot turn a suggestion into checkout or selection controls', () => {
  const mixed = { ...raw, stage: 'cart', purchase_id: purchase, blocks: [...raw.blocks, cart] };
  expect(parseShoppingView(mixed)?.purchase_id).toBeNull();
  const panel = render(mixed);
  expect(panel.querySelector(controls)).toBeNull();
  expect(panel.textContent).not.toContain('自行选购');
  expect(panel.textContent).not.toContain('Existing');
  const normal = render({ ...mixed, suggestion_only: false });
  expect(normal.textContent).toContain('去结算');
  expect(normal.textContent).toContain('将此方案加入购物车');
  expect(parseShoppingView({ ...mixed, suggestion_only: 'true' })).toBeNull();
});

test('unbundled items are individual alternatives without an implied selection or sum', () => {
  const panel = render({ ...raw, bundles: [], shopping_context: {
    fields: { budget: { source: 'explicit', value: '100元', evidence: '100元' } }, budget_minor: 10000,
  } });
  expect(panel.querySelectorAll('[data-shopping-item]')).toHaveLength(2);
  expect(panel.textContent).toContain('超出预算 ¥29.00');
  expect(panel.textContent).toContain('预算剩余 ¥64.51');
  expect(panel.textContent).not.toContain('商品预估合计');
  expect(panel.querySelector(controls)).toBeNull();
});

test.each([false, true])('streamed advice requires review and a separate cart action, selecting=%s', async selecting => {
  const original = globalThis.fetch;
  localStorage.clear();
  sessionStorage.clear();
  localStorage.setItem('portfolio-locale', 'zh');
  const scope = { session_id: 317, session_key: '11111111-1111-4111-8111-111111111111' };
  const sent: Record<string, unknown>[] = [];
  const json = (value: unknown) => ({ ok: true, status: 200, json: async () => value }) as Response;
  const history = { role: 'assistant', message_id: 1, status: 'completed', content: '旧建议', ui: raw };
  const review = { mode: 'mock', stage: 'shopping', purchase_id: purchase, version: 0, blocks: [], advice_preview: true,
    bundles: [{ ...bundle, lines: [bundle.lines[1]], total_minor: 7098, cart_preview: {
      before_minor: 0, delta_minor: 7098, after_minor: 7098, scope: 'added', remaining_minor: 12902,
      orderable: true, changes: [{ sku_id: 'M', before_qty: 0, after_qty: 2 }],
    } }] };
  const mixed = { ...raw, stage: 'quoted', purchase_id: purchase, approval: {
    stage: 'quoted', action: 'confirm_order', action_label: '确认下单', purchase_id: purchase,
    generation: 1, purchase_version: 0, lines: bundle.lines, total_minor: bundle.total_minor,
    quote_hash: 'a'.repeat(64), currency: 'CNY', expires_at: '2099-01-01T00:00:00Z',
  } };
  globalThis.fetch = jest.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const path = new URL(String(input), 'http://localhost').pathname;
    if (path === '/health') return json({ status: 'healthy' });
    if (path.endsWith('/guest/bootstrap')) return json({ visitor_id: '22222222-2222-4222-8222-222222222222',
      expires_at: '2099-01-01T00:00:00Z', session: { id: scope.session_id, session_key: scope.session_key } });
    if (path.endsWith('/guest/history')) return json({ ...scope, messages: [history] });
    if (path.endsWith('/purchases/active')) return json({ ...scope, ui: null });
    if (!path.endsWith('/guest/chat/stream')) throw new Error(path);
    sent.push(JSON.parse(String(init.body)));
    const receipt = { ...scope, message_id: sent.length + 1, status: 'completed',
      ui: sent.length === 1 ? raw : selecting && sent.length === 2 ? review : mixed };
    const bytes = new TextEncoder().encode(`data: 新建议\n\nevent: completion\ndata: ${JSON.stringify(receipt)}\n\ndata: [DONE]\n\n`);
    return { ok: true, headers: { get: () => 'text/event-stream' }, body: new ReadableStream({
      start(controller) { controller.enqueue(bytes); controller.close(); },
    }) } as unknown as Response;
  });
  const host = document.body.appendChild(document.createElement('div'));
  const root = createRoot(host);
  try {
    await act(async () => root.render(<LanguageProvider><ChatInterfaceUpdated /></LanguageProvider>));
    expect(host.querySelector('[data-suggestion-only]')?.textContent).toContain('历史建议');
    const input = host.querySelector<HTMLInputElement>('input[aria-label="消息"]')!;
    for (const text of selecting ? ['轻办公，200元以内'] : ['轻办公，200元以内', '把预算改成180元']) {
      await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, text);
        input.dispatchEvent(new Event('input', { bubbles: true }));
      });
      await act(async () => host.querySelector<HTMLButtonElement>('button[aria-label="发送消息"]')!.click());
    }
    if (selecting) {
      const button = (title: string) =>
        Array.from(host.querySelectorAll('button')).find(b => b.textContent === title)!;
      expect(host.querySelector('[data-suggestion-only] button')).not.toBeNull();
      expect(host.querySelector('[data-suggestion-only] input')).toBeNull();
      await act(async () => button('自行选购').click());
      const checks = host.querySelectorAll<HTMLInputElement>('[data-advice-picker] input');
      expect(checks).toHaveLength(2);
      checks.forEach(c => expect(c.checked).toBe(false));
      expect(button('核对价格和库存').disabled).toBe(true);
      await act(async () => checks[1].click());
      const quantity = host.querySelector<HTMLSelectElement>('[data-advice-picker] select')!;
      await act(async () => {
        quantity.value = '2';
        quantity.dispatchEvent(new Event('change', { bubbles: true }));
      });
      expect(host.querySelector('[data-advice-picker]')?.textContent).toContain('¥70.98');
      await act(async () => checks[0].click());
      const firstQuantity = host.querySelector<HTMLSelectElement>('[data-advice-picker] select')!;
      await act(async () => {
        firstQuantity.value = '2';
        firstQuantity.dispatchEvent(new Event('change', { bubbles: true }));
      });
      expect(button('核对价格和库存').disabled).toBe(true);
      await act(async () => checks[0].click());
      expect(sent).toHaveLength(1);
      await act(async () => button('核对价格和库存').click());
      expect(sent).toHaveLength(2);
      expect(sent[1].shopping_action).toEqual({
        action: 'preview_advice', message_id: 2, bundle_index: 0, lines: [{ sku_id: 'M', quantity: 2 }],
      });
      expect(host.querySelector('[data-cart-preview]')?.textContent).toContain('¥70.98');
      await act(async () => button('确认加入购物车').click());
      expect(sent[2].shopping_action).toEqual({
        action: 'add_bundle', message_id: 3, purchase_id: purchase, version: 0, bundle_index: 0,
      });
      expect(sent.every(request => !request.approval_action && !request.order_action)).toBe(true);
      return;
    }
    expect(sent.map(request => request.message)).toEqual(['轻办公，200元以内', '把预算改成180元']);
    expect(sent.every(request => !request.shopping_action && !request.approval_action && !request.order_action)).toBe(true);
    const panels = host.querySelectorAll('[data-suggestion-only]');
    expect(panels).toHaveLength(3);
    panels.forEach(panel => expect(panel.querySelector(controls)).toBeNull());
    expect(host.querySelector('[data-approval-card], [data-purchase-receipt]')).toBeNull();
  } finally {
    await act(async () => root.unmount());
    host.remove();
    globalThis.fetch = original;
  }
});

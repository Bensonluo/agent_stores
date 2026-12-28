/** Structured approval cards: server-owned amounts, chat-channel buttons.

Real React and guest transport (only fetch is controlled). The card must
render exactly what the server's structured approval says — when the
model's reply text disagrees, the card wins — and its buttons must reuse
the ordinary chat send channel instead of any new endpoint.
 */
import { act, StrictMode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { ReadableStream as NativeReadableStream } from 'node:stream/web';
import { TextDecoder, TextEncoder } from 'node:util';
import { LanguageProvider } from '@/lib/i18n/context';
import { ChatInterfaceUpdated } from '@/components/ChatInterfaceUpdated';
import { ApprovalCard } from '@/components/ApprovalCard';
import type { CommerceApproval } from '@/lib/api';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true, TextDecoder, TextEncoder });
const scope = { session_id: 317, session_key: '11111111-1111-4111-8111-111111111111' };
const visitor = { visitor_id: '22222222-2222-4222-8222-222222222222', expires_at: '2099-01-01T00:00:00Z', session: { id: scope.session_id, session_key: scope.session_key } };
const json = (value: unknown, status = 200): Response => ({ ok: status >= 200 && status < 300, status, json: async () => value } as Response);
let root: Root | undefined;
let container: HTMLDivElement;
let transport: jest.Mock;
let historyRows: unknown[];
let override: ((url: URL, init: RequestInit) => Response | Promise<Response> | undefined) | undefined;
const originalFetch = globalThis.fetch;

const orderApproval = (over: Record<string, unknown> = {}): CommerceApproval => ({
  purchase_id: 'purchase-one',
  stage: 'quoted',
  action: 'confirm_order',
  action_label: '确认下单',
  lines: [
    { sku_id: 'ANC-02', name: '轻音降噪耳机 · 白色', quantity: 2, unit_price_minor: 30400, subtotal_minor: 60800 },
  ],
  total_minor: 60800,
  currency: 'CNY',
  quote_hash: 'a'.repeat(64),
  expires_at: '2099-01-01T00:00:00Z',
  purchase_version: 4,
  generation: 1,
  ...over,
} as CommerceApproval);

const payApproval = (over: Record<string, unknown> = {}): CommerceApproval => orderApproval({
  stage: 'awaiting_payment',
  action: 'confirm_payment',
  action_label: '确认支付',
  ...over,
});

const commerceUi = (approval: CommerceApproval | null) => ({
  schema_version: 1,
  purchase_id: approval?.purchase_id ?? 'purchase-one',
  version: 4,
  mode: 'mock',
  stage: approval?.stage ?? 'quoted',
  snapshot_at: '2026-11-11T00:00:00Z',
  blocks: [],
  approval,
});

beforeEach(() => {
  localStorage.clear(); sessionStorage.clear(); localStorage.setItem('portfolio-locale', 'zh');
  historyRows = [{ role: 'assistant', content: '历史记录', message_id: 51, status: 'completed' }];
  container = document.createElement('div'); document.body.appendChild(container);
  override = undefined;
  transport = jest.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost');
    const custom = override?.(url, init); if (custom !== undefined) return custom;
    if (url.pathname === '/health') return json({ status: 'healthy' });
    if (url.pathname === '/api/v1/guest/bootstrap') return json(visitor);
    if (url.pathname === '/api/v1/guest/history') return json({ session_id: scope.session_id, session_key: scope.session_key, messages: historyRows });
    throw new Error(`Unexpected controlled request: ${url.pathname}`);
  });
  globalThis.fetch = transport;
});
afterEach(async () => { await act(async () => root?.unmount()); container.remove(); globalThis.fetch = originalFetch; });
async function mount() { await act(async () => { root = createRoot(container); root.render(<StrictMode><LanguageProvider><ChatInterfaceUpdated /></LanguageProvider></StrictMode>); }); }
const calls = (path: string) => transport.mock.calls.filter(([input]) => new URL(String(input), 'http://localhost').pathname === path);
async function send(text: string) {
  const input = container.querySelector<HTMLInputElement>('input[aria-label="消息"]')!;
  await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, text); input.dispatchEvent(new Event('input', { bubbles: true })); });
  await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="发送消息"]')!.click());
}
function streamReply(messageId: number, content: string, approval: CommerceApproval | null, ui?: Record<string, unknown>): Response {
  const receipt = { message_id: messageId, status: 'completed', session_id: scope.session_id, session_key: scope.session_key, ui: ui ?? commerceUi(approval) };
  const body = content.split('\n').map(line => `data: ${line}`).join('\n');
  const bytes = new TextEncoder().encode(`${body}\n\nevent: completion\ndata: ${JSON.stringify(receipt)}\n\ndata: [DONE]\n\n`);
  return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: new NativeReadableStream({ start(controller) { controller.enqueue(bytes); controller.close(); } }) } as unknown as Response;
}
const card = () => container.querySelector<HTMLElement>('[data-approval-card]');
const confirmButton = () => container.querySelector<HTMLButtonElement>('[data-approval-confirm]')!;
const cancelButton = () => container.querySelector<HTMLButtonElement>('[data-approval-cancel]')!;

// ── Component contract ─────────────────────────────────────────────────────

test('both approval stages group by store id, including generated and manual demo items', () => {
  const lines = [
    { sku_id: 'SKU-00000032', name: 'A', quantity: 1, unit_price_minor: 1000, subtotal_minor: 1000 },
    ...['demo-store', 'shop-b'].map(id => ({
      sku_id: 'SKU-M' + id, name: 'B', quantity: 1, unit_price_minor: 29900, subtotal_minor: 29900,
      attributes: { 商户: id, 店铺: '星河店' },
    })),
  ];
  root = createRoot(container);
  for (const approval of [orderApproval({ lines }), payApproval({ lines })]) {
    act(() => root!.render(<ApprovalCard approval={approval} status="active" busy={false}
      now={Date.now()} isEn={false} onConfirm={() => {}} onCancel={() => {}} />));
    const summary = container.querySelector('[data-seller-summary]');
    expect(summary?.textContent).toContain('按店铺列出小计');
    expect(Array.from(summary!.querySelectorAll('p'), p => p.textContent)).toEqual([
      '星河店 · demo-store¥309.00', '星河店 · shop-b¥299.00',
    ]);
    expect(container.querySelector('[data-approval-total]')?.textContent).toBe('¥608.00');
  }
});

test('the card renders server-owned line items, total and countdown', () => {
  const now = Date.parse('2026-11-11T00:00:00Z');
  const approval = orderApproval({ expires_at: '2026-11-11T00:04:00Z' });
  act(() => {
    root = createRoot(container);
    root.render(
      <ApprovalCard approval={approval} status="active" busy={false} now={now} isEn={false}
        onConfirm={() => {}} onCancel={() => {}} />
    );
  });
  expect(card()?.textContent).toContain('轻音降噪耳机 · 白色');
  expect(container.querySelector('[data-approval-line="ANC-02"]')?.textContent).toContain('¥304.00');
  expect(container.querySelector('[data-approval-total]')?.textContent).toBe('¥608.00');
  expect(container.querySelector('[data-approval-meta]')?.textContent).toContain('04:00');
  expect(confirmButton().textContent).toBe('确认下单');
  expect(cancelButton().disabled).toBe(false);
});

test('a payment card shows no quote countdown and its label is 确认支付', () => {
  const approval = payApproval({ expires_at: '2020-01-01T00:00:00Z' });
  act(() => {
    root = createRoot(container);
    root.render(
      <ApprovalCard approval={approval} status="active" busy={false} now={Date.now()} isEn={false}
        onConfirm={() => {}} onCancel={() => {}} />
    );
  });
  // The order already exists: an expired quote must not disable payment.
  expect(container.querySelector('[data-approval-meta]')?.textContent).toContain('订单已创建');
  expect(confirmButton().textContent).toBe('确认支付');
  expect(confirmButton().disabled).toBe(false);
});

test('a payment card uses the stock reservation deadline, not the quote deadline', () => {
  const now = Date.parse('2026-11-11T00:00:00Z');
  const approval = payApproval({
    expires_at: '2020-01-01T00:00:00Z',
    reservation_expires_at: '2026-11-11T00:02:00Z',
  });
  act(() => {
    root = createRoot(container);
    root.render(
      <ApprovalCard approval={approval} status="active" busy={false} now={now} isEn={false}
        onConfirm={() => {}} onCancel={() => {}} />
    );
  });
  expect(container.querySelector('[data-approval-meta]')?.textContent).toContain('02:00');
  expect(confirmButton().disabled).toBe(false);
  act(() => {
    root!.render(
      <ApprovalCard approval={approval} status="active" busy={false} now={now + 120_000} isEn={false}
        onConfirm={() => {}} onCancel={() => {}} />
    );
  });
  expect(container.querySelector('[data-approval-meta]')?.textContent).toContain('库存预留已过期');
  expect(confirmButton().disabled).toBe(true);
  expect(cancelButton().disabled).toBe(true);
});

test('an expired or completed order card disables both buttons', () => {
  const now = Date.parse('2026-11-11T00:00:00Z');
  act(() => {
    root = createRoot(container);
    root.render(
      <StrictMode>
        <ApprovalCard approval={orderApproval({ expires_at: '2026-11-11T00:04:00Z' })} status="active" busy={false} now={now + 5 * 60 * 1000} isEn={false} onConfirm={() => {}} onCancel={() => {}} />
        <ApprovalCard approval={orderApproval()} status="done" busy={false} now={now} isEn={false} onConfirm={() => {}} onCancel={() => {}} />
      </StrictMode>
    );
  });
  const expiredCard = container.querySelectorAll('[data-approval-card]')[0] as HTMLElement;
  const doneCard = container.querySelectorAll('[data-approval-card]')[1] as HTMLElement;
  expect(expiredCard.getAttribute('data-approval-status')).toBe('expired');
  expect(expiredCard.querySelector<HTMLButtonElement>('[data-approval-confirm]')!.disabled).toBe(true);
  expect(expiredCard.textContent).toContain('报价已过期');
  expect(doneCard.getAttribute('data-approval-status')).toBe('done');
  expect(doneCard.querySelector<HTMLButtonElement>('[data-approval-confirm]')!.disabled).toBe(true);
  expect(doneCard.textContent).toContain('已完成');
});

// ── Chat integration ───────────────────────────────────────────────────────

test.each([orderApproval({ purchase_id: '33333333-3333-4333-8333-333333333333' }), payApproval({ purchase_id: '33333333-3333-4333-8333-333333333333' })])('a historical purchase requires a fresh status before the card can be used: $stage', async (approval) => {
  historyRows = [{ role: 'assistant', content: '历史交易', message_id: 51, status: 'completed', ui: commerceUi(approval) }];
  override = url => url.pathname.endsWith('/commerce/purchases/33333333-3333-4333-8333-333333333333')
    ? json({ ...scope, ui: commerceUi(approval) })
    : undefined;
  await mount();
  expect(card()).toBeNull();
  expect(container.querySelector('[data-purchase-recovery]')?.textContent).toContain('状态可能已经变化');
  await act(async () => container.querySelector<HTMLButtonElement>('[data-purchase-recovery-check]')!.click());
  expect(calls('/api/v1/guest/commerce/purchases/33333333-3333-4333-8333-333333333333')).toHaveLength(1);
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  expect(container.querySelector('[data-purchase-recovery]')).toBeNull();
  expect(card()?.getAttribute('data-approval-status')).toBe('active');
});

test('a payment reservation deadline survives the streamed completion', async () => {
  historyRows = [];
  const deadline = new Date(Date.now() + 120_000).toISOString();
  override = url => url.pathname.endsWith('/chat/stream')
    ? streamReply(102, '订单已创建。', payApproval({
        expires_at: '2020-01-01T00:00:00Z',
        reservation_expires_at: deadline,
      }))
    : undefined;
  await mount();
  await send('查看付款');
  expect(card()?.getAttribute('data-approval-status')).toBe('active');
  expect(container.querySelector('[data-approval-meta]')?.textContent).toContain('库存保留');
  expect(confirmButton().disabled).toBe(false);
});

test('an invalid reservation deadline cannot activate a payment card', async () => {
  historyRows = [];
  override = url => url.pathname.endsWith('/chat/stream')
    ? streamReply(102, '订单已创建。', payApproval({ reservation_expires_at: 'not-a-date' }))
    : undefined;
  await mount();
  await send('查看付款');
  expect(card()).toBeNull();
});

test('a completion with approval renders one card whose amounts follow the card, not the reply text', async () => {
  historyRows = []; let nextId = 102;
  override = url => url.pathname.endsWith('/chat/stream')
    ? streamReply(nextId++, '模型口头说总价 ¥999.00，请确认。', orderApproval())
    : undefined;
  await mount();
  await send('结算');
  expect(card()).not.toBeNull();
  // The card total is the structured server amount (¥608.00), never ¥999.00.
  expect(container.querySelector('[data-approval-total]')?.textContent).toBe('¥608.00');
  expect(container.textContent).toContain('以本卡为准');
  // The same approval arriving again (e.g. a follow-up question) adds no card.
  await send('总价是多少');
  expect(container.querySelectorAll('[data-approval-card]')).toHaveLength(1);
});

test('confirm and cancel buttons send their pre-filled phrase through the chat stream channel', async () => {
  historyRows = []; let nextId = 102; let approval = orderApproval();
  override = (url, init) => url.pathname.endsWith('/chat/stream') ? streamReply(nextId++, '已收到。', approval) : undefined;
  await mount();
  await send('结算');
  await act(async () => confirmButton().click());
  const sent = calls('/api/v1/guest/chat/stream');
  expect(sent).toHaveLength(2);
  expect(JSON.parse(String(sent[1][1]!.body)).message).toContain('确认下单');
  expect(JSON.parse(String(sent[1][1]!.body)).message).toContain('¥608.00');
  expect(JSON.parse(String(sent[1][1]!.body)).approval_action).toEqual({
    action: approval.action, purchase_id: approval.purchase_id,
    purchase_version: approval.purchase_version, generation: approval.generation,
    quote_hash: approval.quote_hash, total_minor: approval.total_minor, currency: approval.currency,
  });
  expect(sent[1][1]!.credentials).toBe('include');
  // No commerce endpoint exists for the card: everything rides the chat stream.
  expect(calls('/api/v1/guest/chat')).toHaveLength(0);

  // Cancel path on a fresh payment card.
  approval = payApproval();
  await send('下单了');
  const payCard = container.querySelectorAll('[data-approval-card]')[1] as HTMLElement;
  const payCancel = payCard.querySelector<HTMLButtonElement>('[data-approval-cancel]')!;
  await act(async () => payCancel.click());
  const cancelSent = calls('/api/v1/guest/chat/stream');
  expect(JSON.parse(String(cancelSent[cancelSent.length - 1][1]!.body)).message).toContain('暂不支付');
  expect(payCard.getAttribute('data-approval-status')).toBe('dismissed');
  expect(payCard.textContent).toContain('请查看对话中的处理结果');
  expect(payCancel.disabled).toBe(true);
});

test('deferring payment leaves the order unpaid and allows the same payment card to be reopened later', async () => {
  historyRows = []; let nextId = 102;
  override = url => url.pathname.endsWith('/chat/stream')
    ? streamReply(nextId++, '等待付款。', payApproval())
    : undefined;
  await mount();
  await send('查看付款');
  expect(cancelButton().textContent).toBe('暂不支付');
  await act(async () => cancelButton().click());
  expect(card()?.getAttribute('data-approval-status')).toBe('dismissed');
  const sent = JSON.parse(String(calls('/api/v1/guest/chat/stream').at(-1)![1]!.body));
  expect(sent.message).toContain('未付款订单');
  expect(sent.order_action).toEqual({ action: 'defer_payment', purchase_id: 'purchase-one', purchase_version: 4 });
  expect(sent.approval_action).toBeUndefined();
  await send('继续支付');
  expect(card()?.getAttribute('data-approval-status')).toBe('active');
  expect(confirmButton().disabled).toBe(false);
});

test('a new quote can be confirmed after the previous card was dismissed', async () => {
  historyRows = []; let nextId = 102; let approval = orderApproval();
  override = url => url.pathname.endsWith('/chat/stream')
    ? streamReply(nextId++, '已收到。', approval)
    : undefined;
  await mount();
  await send('结算');
  await act(async () => cancelButton().click());
  const sent = JSON.parse(String(calls('/api/v1/guest/chat/stream').at(-1)![1]!.body));
  expect(sent.order_action).toEqual({ action: 'defer_checkout', purchase_id: 'purchase-one', purchase_version: 4 });
  expect(sent.approval_action).toBeUndefined();
  expect(card()?.getAttribute('data-approval-status')).toBe('dismissed');
  approval = orderApproval({ quote_hash: 'b'.repeat(64), generation: 2, total_minor: 50000 });
  await send('重新报价');
  const cards = container.querySelectorAll('[data-approval-card]');
  expect(cards).toHaveLength(2);
  expect(cards[0].getAttribute('data-approval-status')).toBe('dismissed');
  expect(cards[0].querySelector<HTMLButtonElement>('[data-approval-confirm]')?.disabled).toBe(true);
  expect(cards[1].getAttribute('data-approval-status')).toBe('active');
  expect(cards[1].querySelector('[data-approval-total]')?.textContent).toBe('¥500.00');
  expect(cards[1].querySelector<HTMLButtonElement>('[data-approval-confirm]')?.disabled).toBe(false);
});

test.each([orderApproval(), payApproval()])('an interrupted dismissal of $stage can be checked again', async approval => {
  historyRows = [];
  let first = true;
  override = url => {
    if (!url.pathname.endsWith('/chat/stream')) return undefined;
    if (!first) return json({}, 503);
    first = false;
    return streamReply(102, '请核对。', approval);
  };
  await mount();
  await send('查看');
  await act(async () => cancelButton().click());
  expect(card()?.getAttribute('data-approval-status')).toBe('pending');
  expect(card()?.querySelector('[data-approval-check]')).not.toBeNull();
  expect(confirmButton().disabled).toBe(true);
});

test('a payment click stays unconfirmed on failure and completes only after an authoritative paid status', async () => {
  historyRows = []; let step = 0;
  override = url => {
    if (!url.pathname.endsWith('/chat/stream')) return undefined;
    step += 1;
    if (step === 1) return streamReply(102, '等待付款。', payApproval());
    if (step === 2) return json({}, 503);
    return streamReply(104, '已支付。', null, { ...commerceUi(null), stage: 'paid', approval: null });
  };
  await mount();
  await send('查看付款');
  await act(async () => confirmButton().click());
  expect(card()?.getAttribute('data-approval-status')).toBe('pending');
  expect(card()?.textContent).toContain('操作状态待核实');
  expect(card()?.textContent).not.toContain('已完成');
  await send('查询订单状态');
  expect(card()?.getAttribute('data-approval-status')).toBe('done');
  expect(card()?.textContent).toContain('已完成');
});

test('an order click stays unconfirmed on failure until the current quote is checked', async () => {
  historyRows = []; let step = 0;
  override = url => {
    if (!url.pathname.endsWith('/chat/stream')) return undefined;
    step += 1;
    return step === 2 ? json({}, 503) : streamReply(101 + step, '请确认报价。', orderApproval());
  };
  await mount();
  await send('结算');
  await act(async () => confirmButton().click());
  expect(card()?.getAttribute('data-approval-status')).toBe('pending');
  expect(confirmButton().disabled).toBe(true);
  await send('查询购买状态');
  expect(card()?.getAttribute('data-approval-status')).toBe('active');
});

test('an authoritative unpaid payment card permits another attempt', async () => {
  historyRows = []; let step = 0;
  override = url => {
    if (!url.pathname.endsWith('/chat/stream')) return undefined;
    step += 1;
    if (step === 2) return json({}, 503);
    return streamReply(101 + step, '等待付款。', payApproval());
  };
  await mount();
  await send('查看付款');
  await act(async () => confirmButton().click());
  expect(card()?.getAttribute('data-approval-status')).toBe('pending');
  await send('查询订单状态');
  expect(card()?.getAttribute('data-approval-status')).toBe('active');
  expect(confirmButton().disabled).toBe(false);
});

test('a changed cart invalidates the earlier quote confirmation', async () => {
  historyRows = []; let step = 0;
  override = url => {
    if (!url.pathname.endsWith('/chat/stream')) return undefined;
    step += 1;
    return step === 1
      ? streamReply(102, '请确认报价。', orderApproval())
      : streamReply(103, '购物车已更新。', null, { ...commerceUi(null), stage: 'cart', approval: null });
  };
  await mount();
  await send('结算');
  expect(card()?.getAttribute('data-approval-status')).toBe('active');
  await send('改成两件');
  expect(card()?.getAttribute('data-approval-status')).toBe('unavailable');
  expect(confirmButton().disabled).toBe(true);
});

test('a stage advance greys the earlier order card and adds the payment card', async () => {
  historyRows = []; let nextId = 102; let approval: CommerceApproval | null = orderApproval();
  override = url => url.pathname.endsWith('/chat/stream') ? streamReply(nextId++, '已下单。', approval) : undefined;
  await mount();
  await send('结算');
  expect(container.querySelectorAll('[data-approval-card]')).toHaveLength(1);
  approval = payApproval();
  await send('确认下单');
  const cards = container.querySelectorAll('[data-approval-card]');
  expect(cards).toHaveLength(2);
  expect(cards[0].getAttribute('data-approval-status')).toBe('done');
  expect(cards[1].getAttribute('data-approval-status')).toBe('active');
  expect((cards[0] as HTMLElement).querySelector<HTMLButtonElement>('[data-approval-confirm]')!.disabled).toBe(true);
});

test('completions without approval data render no card at all', async () => {
  historyRows = []; let nextId = 102;
  override = url => url.pathname.endsWith('/chat/stream') ? streamReply(nextId++, '模拟订单已创建。', null) : undefined;
  await mount();
  await send('结算');
  expect(container.querySelector('[data-approval-section]')).toBeNull();
  expect(card()).toBeNull();
});

test('a malformed approval payload never becomes a card', async () => {
  historyRows = []; let nextId = 102;
  const bad = { ...orderApproval(), total_minor: 'lots' } as unknown;
  override = url => url.pathname.endsWith('/chat/stream') ? streamReply(nextId++, '请确认。', bad as CommerceApproval) : undefined;
  await mount();
  await send('结算');
  expect(card()).toBeNull();
});

test('a paid purchase offers assistance for the exact checked order', async () => {
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  historyRows = [];
  const ui = { ...commerceUi(null), purchase_id: purchaseId, stage: 'paid' };
  override = url => url.pathname.endsWith('/chat/stream')
    ? streamReply(102, '模拟付款已完成。', null, ui)
    : url.pathname.endsWith('/commerce/purchases/' + purchaseId)
      ? json({ ...scope, ui })
      : undefined;
  await mount();
  await send('查看订单');
  await act(async () => Array.from(container.querySelectorAll('button')).find(b => b.textContent === '查看这笔订单')!.click());
  await act(async () => Array.from(container.querySelectorAll('button')).find(b => b.textContent === '申请整单退款')!.click());
  const sent = calls('/api/v1/guest/chat/stream');
  expect(JSON.parse(String(sent.at(-1)![1]!.body)).order_action).toEqual({ action: 'request_full_refund', purchase_id: purchaseId });
});

test('expired quote recovery requests a new quote for the checked purchase and version', async () => {
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  const saved = orderApproval({ purchase_id: purchaseId });
  historyRows = [{ role: 'assistant', content: '历史交易', message_id: 51, status: 'completed', ui: commerceUi(saved) }];
  override = url => url.pathname.endsWith('/commerce/purchases/' + purchaseId)
    ? json({ ...scope, ui: { ...commerceUi(null), purchase_id: purchaseId, approval: null } })
    : url.pathname.endsWith('/chat/stream') ? streamReply(102, '请核对新的报价。', saved) : undefined;
  await mount();
  await act(async () => container.querySelector<HTMLButtonElement>('[data-purchase-recovery-check]')!.click());
  await act(async () => Array.from(container.querySelectorAll('button')).find(b => b.textContent === '为这笔重新报价')!.click());
  const sent = calls('/api/v1/guest/chat/stream');
  expect(JSON.parse(String(sent.at(-1)![1]!.body)).order_action).toEqual({
    action: 'refresh_quote', purchase_id: purchaseId, purchase_version: 4,
  });
});

test.each(['same purchase', 'other purchase', 'other action'])('a newer card hides only its superseded unanchored recovery card: %s', async scenario => {
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  const old = orderApproval({ purchase_id: purchaseId, expires_at: '2020-01-01T00:00:00Z' });
  const fresh = (scenario === 'other action' ? payApproval : orderApproval)({
    purchase_id: scenario === 'other purchase' ? '44444444-4444-4444-8444-444444444444' : purchaseId,
    purchase_version: 5, generation: 2, quote_hash: 'b'.repeat(64),
  });
  historyRows = [];
  let turn = 0;
  override = url => {
    if (url.pathname.endsWith('/chat/stream')) {
      turn += 1;
      return streamReply(101 + turn, '报价。', turn === 1 ? old : fresh,
        { ...commerceUi(turn === 1 ? old : fresh), version: turn === 1 ? 4 : 5 });
    }
    if (url.pathname.endsWith('/commerce/purchases/' + purchaseId))
      return json({ ...scope, ui: commerceUi(old) });
    return undefined;
  };
  await mount();
  await send('结算');
  await act(async () => container.querySelector<HTMLButtonElement>('[data-approval-check]')!.click());
  await send('重新结算');
  const cards = [...container.querySelectorAll<HTMLElement>('[data-approval-card]')];
  expect(cards).toHaveLength(scenario === 'same purchase' ? 1 : 2);
  const latest = cards.find(entry => entry.getAttribute('data-approval-card')?.includes(fresh.quote_hash));
  expect(latest?.getAttribute('data-approval-status')).toBe('active');
});

test('a missing confirmation response can check the same purchase without replaying the write', async () => {
  historyRows = [];
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  let step = 0;
  override = url => url.pathname.endsWith('/chat/stream')
    ? ++step === 1 ? streamReply(102, '等待付款。', payApproval({ purchase_id: purchaseId })) : json({}, 503)
    : url.pathname.endsWith('/commerce/purchases/' + purchaseId)
      ? json({ ...scope, ui: { ...commerceUi(null), purchase_id: purchaseId, version: 5, stage: 'paid' } })
      : undefined;
  await mount();
  await send('结算');
  await act(async () => confirmButton().click());
  expect(card()?.getAttribute('data-approval-status')).toBe('pending');
  await act(async () => container.querySelector<HTMLButtonElement>('[data-approval-check]')!.click());
  expect(calls('/api/v1/guest/commerce/purchases/' + purchaseId)).toHaveLength(1);
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(2);
  expect(card()?.getAttribute('data-approval-status')).toBe('done');
  expect(container.querySelector('[data-checked-purchase]')).toBeTruthy();
});

test('two historical paid orders can be checked independently and a failed second check exposes no previous actions', async () => {
  const first = '33333333-3333-4333-8333-333333333333';
  const second = '44444444-4444-4444-8444-444444444444';
  const ui = (id: string) => ({ ...commerceUi(null), purchase_id: id, stage: 'paid' });
  historyRows = [first, second].map((id, index) => ({ role: 'assistant', content: '模拟付款完成', message_id: 51 + index, status: 'completed', ui: ui(id) }));
  override = url => url.pathname.endsWith('/commerce/purchases/' + first)
    ? json({ ...scope, ui: ui(first) })
    : url.pathname.endsWith('/commerce/purchases/' + second) ? json({}, 404) : undefined;
  await mount();
  expect(container.querySelectorAll('[data-purchase-receipt]')).toHaveLength(2);
  await act(async () => container.querySelector<HTMLButtonElement>(`[data-purchase-receipt="${first}"] button`)!.click());
  expect(calls('/api/v1/guest/commerce/purchases/' + first)).toHaveLength(1);
  expect(container.textContent).toContain('申请整单退款');
  await act(async () => container.querySelector<HTMLButtonElement>(`[data-purchase-receipt="${second}"] button`)!.click());
  expect(calls('/api/v1/guest/commerce/purchases/' + second)).toHaveLength(1);
  expect(container.querySelector('[data-checked-purchase]')).toBeNull();
  expect(container.textContent).not.toContain('申请整单退款');
  expect(container.textContent).toContain('暂时无法核对这笔购买');
  await act(async () => Array.from(container.querySelectorAll('button')).find(b => b.textContent === '重新查询这笔购买')!.click());
  expect(calls('/api/v1/guest/commerce/purchases/' + second)).toHaveLength(2);
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
});

test('a new purchase freezes the old active confirmation', async () => {
  historyRows = [];
  const first = '33333333-3333-4333-8333-333333333333';
  const second = '44444444-4444-4444-8444-444444444444';
  let step = 0;
  override = url => url.pathname.endsWith('/chat/stream')
    ? ++step === 1 ? streamReply(102, '核对第一笔报价。', orderApproval({ purchase_id: first }))
      : streamReply(103, '开始第二笔购买。', null, { ...commerceUi(null), purchase_id: second, stage: 'cart' })
    : undefined;
  await mount();
  await send('结算');
  await send('新购物');
  expect(card()?.getAttribute('data-approval-status')).toBe('unavailable');
  expect(confirmButton().disabled).toBe(true);
});

test.each(['paid', 'expired', 'failed'])('after reload, an unpaid order can resolve as %s without losing a newer cart', async stage => {
  const orderId = '33333333-3333-4333-8333-333333333333';
  const cartId = '44444444-4444-4444-8444-444444444444';
  const payment = payApproval({ purchase_id: orderId });
  historyRows = [
    { role: 'assistant', content: '旧订单未付款', message_id: 51, status: 'completed', ui: commerceUi(payment) },
    { role: 'assistant', content: '新购物车', message_id: 52, status: 'completed', ui: { ...commerceUi(null), purchase_id: cartId, stage: 'cart' } },
  ];
  override = url => url.pathname.endsWith('/commerce/purchases/' + orderId)
    ? json({ ...scope, ui: commerceUi(payment) })
    : url.pathname.endsWith('/chat/stream')
      ? streamReply(103, '旧订单状态已更新。', null, { ...commerceUi(null), purchase_id: orderId, version: 5, stage })
      : undefined;
  await mount();
  const oldReceipt = container.querySelector<HTMLElement>(`[data-purchase-receipt="${orderId}"]`);
  expect(oldReceipt?.textContent).toContain('查看这笔订单');
  await act(async () => oldReceipt!.querySelector<HTMLButtonElement>('button')!.click());
  expect(calls('/api/v1/guest/commerce/purchases/' + orderId)).toHaveLength(1);
  expect(calls('/api/v1/guest/commerce/purchases/' + cartId)).toHaveLength(0);
  expect(container.querySelector<HTMLElement>('[data-approval-card]')?.getAttribute('data-approval-card')).toContain(orderId);
  expect(container.querySelector<HTMLElement>('[data-approval-card]')?.getAttribute('data-approval-status')).toBe('active');
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  await act(async () => container.querySelector<HTMLButtonElement>('[data-approval-confirm]')!.click());
  const sent = calls('/api/v1/guest/chat/stream');
  expect(JSON.parse(String(sent[0][1]!.body)).approval_action.purchase_id).toBe(orderId);
  expect(container.querySelector<HTMLElement>('[data-approval-card]')?.getAttribute('data-approval-status')).toBe(stage === 'paid' ? 'done' : 'unavailable');
  expect(container.querySelector(`[data-purchase-receipt="${cartId}"]`)?.textContent).toContain('查询购买状态');
});

test('checking and paying a historical order keeps the current quote confirmable', async () => {
  const oldId = '33333333-3333-4333-8333-333333333333';
  const newId = '44444444-4444-4444-8444-444444444444';
  const oldPay = payApproval({ purchase_id: oldId });
  const newQuote = orderApproval({ purchase_id: newId });
  historyRows = [{ role: 'assistant', content: '历史未付款', message_id: 51, status: 'completed', ui: commerceUi(oldPay) }];
  let turns = 0;
  override = url => {
    if (url.pathname.endsWith('/commerce/purchases/' + oldId)) return json({ ...scope, ui: commerceUi(oldPay) });
    if (url.pathname.endsWith('/chat/stream')) return ++turns === 1
      ? streamReply(102, '新报价', newQuote)
      : streamReply(103, '旧单已付款', null, { ...commerceUi(null), purchase_id: oldId, stage: 'paid', version: 5 });
    return undefined;
  };
  await mount(); await send('新的报价');
  await act(async () => container.querySelector<HTMLButtonElement>(`[data-purchase-receipt="${oldId}"] button`)!.click());
  const cardFor = (id: string) => [...container.querySelectorAll<HTMLElement>('[data-approval-card]')].find(card => card.getAttribute('data-approval-card')?.startsWith(id));
  expect(cardFor(newId)?.getAttribute('data-approval-status')).toBe('active');
  expect(cardFor(oldId)?.getAttribute('data-approval-status')).toBe('active');
  await act(async () => cardFor(oldId)!.querySelector<HTMLButtonElement>('[data-approval-confirm]')!.click());
  expect(JSON.parse(String(calls('/api/v1/guest/chat/stream')[1][1]!.body)).approval_action.purchase_id).toBe(oldId);
  expect(cardFor(newId)?.getAttribute('data-approval-status')).toBe('active');
  expect(cardFor(oldId)?.getAttribute('data-approval-status')).toBe('done');
});

test('reload chooses the server active cart rather than a later historical order reply', async () => {
  const oldId = '33333333-3333-4333-8333-333333333333';
  const newId = '44444444-4444-4444-8444-444444444444';
  historyRows = [
    { role: 'assistant', content: '新购物车', message_id: 51, status: 'completed', ui: { ...commerceUi(null), purchase_id: newId, stage: 'cart' } },
    { role: 'assistant', content: '旧单已付款', message_id: 52, status: 'completed', ui: { ...commerceUi(null), purchase_id: oldId, stage: 'paid' } },
  ];
  override = url => url.pathname.endsWith('/commerce/purchases/active')
    ? json({ ...scope, ui: { ...commerceUi(null), purchase_id: newId, stage: 'cart' } }) : undefined;
  await mount();
  expect(container.querySelector(`[data-purchase-receipt="${newId}"]`)?.textContent).toContain('查询购买状态');
  expect(container.querySelector(`[data-purchase-receipt="${oldId}"]`)?.textContent).toContain('查看这笔订单');
});

test('an active purchase missing from history still has a status recovery entry', async () => {
  const activeId = '44444444-4444-4444-8444-444444444444';
  historyRows = [];
  override = url => url.pathname.endsWith('/commerce/purchases/active')
    ? json({ ...scope, ui: { ...commerceUi(null), purchase_id: activeId, stage: 'cart' } })
    : url.pathname.endsWith('/commerce/purchases/' + activeId)
      ? json({ ...scope, ui: { ...commerceUi(null), purchase_id: activeId, stage: 'cart' } }) : undefined;
  await mount();
  const recovery = container.querySelector<HTMLButtonElement>('[data-purchase-recovery-check]');
  expect(recovery?.textContent).toBe('查询购买状态');
  await act(async () => recovery!.click());
  expect(calls('/api/v1/guest/commerce/purchases/' + activeId)).toHaveLength(1);
});

test('no active purchase retains read-only access to historical unpaid orders', async () => {
  const oldId = '33333333-3333-4333-8333-333333333333';
  const payment = payApproval({ purchase_id: oldId });
  historyRows = [{ role: 'assistant', content: '旧订单', message_id: 51, status: 'completed', ui: commerceUi(payment) }];
  override = url => url.pathname.endsWith('/commerce/purchases/active') ? json({ ...scope, ui: null }) : undefined;
  await mount();
  expect(container.querySelector(`[data-purchase-receipt="${oldId}"]`)?.textContent).toContain('查看这笔订单');
});

test('when active lookup fails, a historical order does not replace the unverified cart', async () => {
  const oldId = '33333333-3333-4333-8333-333333333333';
  const cartId = '44444444-4444-4444-8444-444444444444';
  historyRows = [
    { role: 'assistant', content: '历史购物车', message_id: 51, status: 'completed', ui: { ...commerceUi(null), purchase_id: cartId, stage: 'cart' } },
    { role: 'assistant', content: '历史订单', message_id: 52, status: 'completed', ui: { ...commerceUi(null), purchase_id: oldId, stage: 'paid' } },
  ];
  override = url => url.pathname.endsWith('/commerce/purchases/active') ? json({}, 503) : undefined;
  await mount();
  expect(container.querySelector(`[data-purchase-receipt="${cartId}"]`)?.textContent).toContain('购物车状态可能已变化');
  expect(container.querySelector(`[data-purchase-receipt="${oldId}"]`)?.textContent).toContain('查看这笔订单');
  expect(container.querySelector('[data-approval-card]')).toBeNull();
});

test('a policy-blocked quote explains the next step without offering a futile requote', async () => {
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  const approval = orderApproval({ purchase_id: purchaseId });
  historyRows = [{ role: 'assistant', content: '报价历史', message_id: 51, status: 'completed', ui: commerceUi(approval) }];
  override = url => url.pathname.endsWith('/commerce/purchases/' + purchaseId)
    ? json({ ...scope, ui: { ...commerceUi(null), purchase_id: purchaseId,
        blocks: [{ type: 'status', stage: 'quoted', message: '待核实', blocked_approval_reason: 'policy_unverified' }] } })
    : undefined;
  await mount();
  await act(async () => container.querySelector<HTMLButtonElement>('[data-purchase-recovery-check]')!.click());
  expect(container.textContent).toContain('必要政策条件仍未核实');
  expect(container.textContent).not.toContain('为这笔重新报价');
  expect(card()).toBeNull();
});


test('a quote receipt without a matching approval freezes the preceding active card', async () => {
  historyRows = [];
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  const approval = orderApproval({ purchase_id: purchaseId });
  let step = 0;
  override = url => url.pathname.endsWith('/chat/stream')
    ? (++step === 1 ? streamReply(102, '先核对报价。', approval)
      : streamReply(103, '政策条件需核实。', approval, { ...commerceUi(approval), version: 5 }))
    : undefined;
  await mount(); await send('结算'); await send('还必须拆封可退');
  expect(card()?.getAttribute('data-approval-status')).toBe('unavailable');
  expect(confirmButton().disabled).toBe(true);
});

test('a completed answer with an older purchase snapshot keeps the newer state without reporting an interrupted reply', async () => {
  historyRows = [];
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  const fresh = orderApproval({ purchase_id: purchaseId, purchase_version: 5, generation: 2, quote_hash: 'b'.repeat(64) });
  const old = orderApproval({ purchase_id: purchaseId });
  let step = 0;
  override = url => url.pathname.endsWith('/chat/stream')
    ? (++step === 1
      ? streamReply(102, '最新报价。', fresh, { ...commerceUi(fresh), version: 5 })
      : streamReply(103, '查询已完成。', old, { ...commerceUi(old), version: 4 }))
    : undefined;
  await mount(); await send('结算'); await send('解释一下');
  expect(container.textContent).toContain('查询已完成。');
  expect(container.textContent).not.toContain('服务端未确认保存结果');
  expect([...container.querySelectorAll('[role="status"]')].filter(node => node.textContent === '回复接收完成')).toHaveLength(2);
  expect(container.querySelector('[data-approval-card]')?.getAttribute('data-approval-status')).toBe('active');
  expect(container.querySelectorAll('[data-approval-card]')).toHaveLength(1);
  expect(container.querySelector('[data-approval-card]')?.getAttribute('data-approval-card')).toContain(fresh.quote_hash);
});

// Visitor journey regression: history may only resume through a checked purchase.
test.each(['active', 'inactive_purchase', 'policy_unverified'])('recovered cart checkout follows the live purchase and version (%s)', async reason => {
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  const line = { sku_id: 'A', name: 'Desk', quantity: 1, unit_price_minor: 5000, subtotal_minor: 5000 };
  const ui = { ...commerceUi(null), purchase_id: purchaseId, stage: 'cart', blocks: [
    { type: 'cart', cart: { lines: [line], subtotal_minor: 5000, currency: 'CNY' } },
    { type: 'status', stage: 'cart', message: '已核对购物车', ...(reason === 'active' ? {} : { blocked_approval_reason: reason }) },
  ] };
  historyRows = [{ role: 'assistant', content: 'Saved cart', message_id: 51, status: 'completed', ui }];
  override = url => url.pathname.endsWith('/purchases/active') ? json({ ...scope, ui })
    : url.pathname.endsWith('/purchases/' + purchaseId) ? json({ ...scope, ui: { ...ui, version: 6 } })
    : url.pathname.endsWith('/chat/stream') ? streamReply(110, '已报价', null, { ...ui, stage: 'quoted', version: 7 }) : undefined;
  await mount();
  expect(container.textContent).not.toContain('继续结算');
  await act(async () => container.querySelector<HTMLButtonElement>('[data-purchase-recovery-check]')!.click());
  const resume = [...container.querySelectorAll<HTMLButtonElement>('[data-checked-purchase] button')].find(el => el.textContent === '继续结算');
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  if (reason !== 'active') {
    expect(resume).toBeUndefined();
    return;
  }
  expect(resume?.disabled).toBe(false);
  await act(async () => { resume!.click(); resume!.click(); });
  const sent = calls('/api/v1/guest/chat/stream');
  expect(sent).toHaveLength(1);
  const body = JSON.parse(String(sent[0][1]!.body));
  expect(body.order_action).toEqual({ action: 'refresh_quote', purchase_id: purchaseId, purchase_version: 6 });
  expect(body.approval_action).toBeUndefined();
});

test('English purchase recovery explains payment from the typed stage, independently of Chinese server copy', async () => {
  localStorage.setItem('portfolio-locale', 'en');
  const purchaseId = '33333333-3333-4333-8333-333333333333';
  const ui = { ...commerceUi(null), purchase_id: purchaseId, stage: 'paid',
    blocks: [{ type: 'status', stage: 'paid', message: '模拟付款已核实成功；没有真实扣款。' }] };
  historyRows = [{ role: 'assistant', content: 'Your order', message_id: 51, status: 'completed', ui }];
  override = url => url.pathname.endsWith('/purchases/' + purchaseId) ? json({ ...scope, ui }) : undefined;
  await mount();
  await act(async () => container.querySelector<HTMLButtonElement>('[data-purchase-recovery-check]')!.click());
  const cardText = container.querySelector('[data-checked-purchase]')!.textContent;
  expect(cardText).toContain('Simulated payment completed');
  expect(cardText).toContain('No real charge');
  expect(cardText).not.toMatch(/[\u4e00-\u9fff]/);
});

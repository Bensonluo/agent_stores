/** Real React and guest transport. Only fetch is controlled; no real cookies or browser. */
import { act, StrictMode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { ReadableStream as NativeReadableStream } from 'node:stream/web';
import { TextDecoder, TextEncoder } from 'node:util';
import { LanguageProvider } from '@/lib/i18n/context';
import { ChatInterfaceUpdated } from '@/components/ChatInterfaceUpdated';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true, TextDecoder, TextEncoder });
const scope = { session_id: 317, session_key: '11111111-1111-4111-8111-111111111111' };
const visitor = { visitor_id: '22222222-2222-4222-8222-222222222222', expires_at: '2099-01-01T00:00:00Z', session: { id: scope.session_id, session_key: scope.session_key } };
const json = (value: unknown, status = 200): Response => ({ ok: status >= 200 && status < 300, status, json: async () => value } as Response);
let root: Root | undefined;
let container: HTMLDivElement;
let transport: jest.Mock;
let bootstrapStatus: number;
let currentVisitor: typeof visitor;
let historyRows: unknown[];
let override: ((url: URL, init: RequestInit) => Response | Promise<Response> | undefined) | undefined;
const originalFetch = globalThis.fetch;

/** Every purchase control the old card UI exposed; none may ever render again. */
const REMOVED_CONTROLS = ['Add simulated item', 'Review simulated checkout', 'Confirm simulated order', 'Simulate payment · no charge', 'Check purchase status', 'Continue simulated purchase', 'Reload conversation', 'Clear this conversation'];

beforeEach(() => {
  localStorage.clear(); sessionStorage.clear(); localStorage.setItem('portfolio-locale', 'en');
  localStorage.setItem('access_token', 'UNRELATED_LEGACY_TOKEN');
  bootstrapStatus = 200;
  currentVisitor = { ...visitor, session: { ...visitor.session } }; override = undefined;
  historyRows = [{ role: 'assistant', content: 'This visitor history', message_id: 51, status: 'completed' }];
  container = document.createElement('div'); document.body.appendChild(container);
  transport = jest.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost');
    const custom = override?.(url, init); if (custom !== undefined) return custom;
    if (url.pathname === '/health') return json({ status: 'healthy' });
    if (url.pathname === '/api/v1/guest/bootstrap') return json(currentVisitor, bootstrapStatus);
    if (url.pathname === '/api/v1/guest/history') return json({ session_id: currentVisitor.session.id, session_key: currentVisitor.session.session_key, messages: historyRows });
    if (url.pathname === '/api/v1/guest/commerce/purchases/active') return json({ session_id: currentVisitor.session.id, session_key: currentVisitor.session.session_key, ui: null });
    if (url.pathname === '/api/v1/chat/history') return json({ session_id: 1, messages: [{ role: 'assistant', content: 'SHARED OLD HISTORY' }] });
    throw new Error(`Unexpected controlled request: ${url.pathname}`);
  });
  globalThis.fetch = transport;
});
afterEach(async () => { await act(async () => root?.unmount()); container.remove(); globalThis.fetch = originalFetch; });
async function mount() { await act(async () => { root = createRoot(container); root.render(<LanguageProvider><ChatInterfaceUpdated /></LanguageProvider>); }); }
function calls(path: string) { return transport.mock.calls.filter(([input]) => new URL(String(input), 'http://localhost').pathname === path); }
function button(prefix: string, enabled = true): HTMLButtonElement {
  const value = Array.from(container.querySelectorAll('button')).find(row => row.textContent?.startsWith(prefix) && (!enabled || !row.disabled));
  if (!value) throw new Error(`Missing button ${prefix}: ${container.textContent}`);
  return value;
}
async function click(prefix: string) { await act(async () => button(prefix).click()); }
async function write(selector: string, value: string) {
  const input = container.querySelector<HTMLInputElement>(selector)!;
  await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, value); input.dispatchEvent(new Event('input', { bubbles: true })); });
}
async function send(text: string) { await write('input[aria-label="Message"]', text); await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="Send message"]')!.click()); }
function commerceRequests() { return transport.mock.calls.filter(([input]) => String(input).includes('/commerce') && !String(input).includes('/commerce/purchases/active?')); }
function removedControls() {
  return Array.from(container.querySelectorAll('button'))
    .map(row => row.textContent ?? '')
    .filter(text => REMOVED_CONTROLS.some(label => text.startsWith(label)));
}
function sseData(content: string): string {
  // The transport parser joins consecutive `data:` lines with newlines, so
  // multi-line reply text must be encoded as one data line per source line.
  return content.split('\n').map(line => `data: ${line}`).join('\n');
}
function streamReply(messageId: number, content: string, recent_orders?: unknown): Response {
  const receipt = { recent_orders, message_id: messageId, status: 'completed', session_id: currentVisitor.session.id, session_key: currentVisitor.session.session_key };
  const bytes = new TextEncoder().encode(`${sseData(content)}\n\nevent: completion\ndata: ${JSON.stringify(receipt)}\n\ndata: [DONE]\n\n`);
  return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: new NativeReadableStream({ start(controller) { controller.enqueue(bytes); controller.close(); } }) } as unknown as Response;
}
function streamText(content: string): Response {
  const bytes = new TextEncoder().encode(`${sseData(content)}\n\ndata: [DONE]\n\n`);
  return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: new NativeReadableStream({ start(controller) { controller.enqueue(bytes); controller.close(); } }) } as unknown as Response;
}

test('public chat bootstraps a cookie visitor and reads only its server-issued session', async () => {
  await mount();
  expect(calls('/api/v1/guest/bootstrap')).toHaveLength(1);
  const [, options] = calls('/api/v1/guest/bootstrap')[0];
  expect(options.credentials).toBe('include');
  expect(options.headers['X-Rag-Guest']).toBe('1');
  expect(options.headers.Authorization).toBeUndefined();
  const [url] = calls('/api/v1/guest/history')[0];
  expect(new URL(String(url), 'http://localhost').searchParams.get('session_id')).toBe('317');
  expect(new URL(String(url), 'http://localhost').searchParams.get('expected_session_key')).toBe(scope.session_key);
  expect(container.textContent).toContain('This visitor history');
  expect(container.textContent).not.toContain('SHARED OLD HISTORY');
  expect(calls('/api/v1/chat/history')).toHaveLength(0);
});

test('bootstrap failure never falls back to shared session1 or enables a send', async () => {
  bootstrapStatus = 503; await mount();
  expect(calls('/api/v1/chat/history')).toHaveLength(0);
  expect(container.textContent).not.toContain('SHARED OLD HISTORY');
  expect(container.querySelector<HTMLButtonElement>('button[aria-label="Send message"]')?.disabled).toBe(true);
});

describe('visitor connection recovery', () => {
  beforeEach(() => { jest.useFakeTimers(); });
  afterEach(() => { jest.useRealTimers(); });
  const advance = async (ms: number) => act(async () => { await jest.advanceTimersByTimeAsync(ms); });

  test.each([502, 503, 504, 'network'])('recovers from %s without sending the draft', async status => {
    override = url => url.pathname.endsWith('/bootstrap')
      ? status === 'network' ? Promise.reject(new Error('offline')) : json({}, Number(status))
      : undefined;
    await mount();
    await write('input[aria-label="Message"]', 'Keep this draft');
    expect(container.textContent).toContain('Retrying automatically (1/8)');
    expect(container.querySelector<HTMLButtonElement>('button[aria-label="Send message"]')?.disabled).toBe(true);
    override = undefined;
    await advance(1000);
    expect(calls('/api/v1/guest/bootstrap')).toHaveLength(2);
    expect(container.textContent).toContain('This visitor history');
    expect(container.querySelector<HTMLInputElement>('input[aria-label="Message"]')?.value).toBe('Keep this draft');
    expect(container.querySelector<HTMLButtonElement>('button[aria-label="Send message"]')?.disabled).toBe(false);
    expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  });

  test('manual retry brings the scheduled attempt forward without adding another request', async () => {
    bootstrapStatus = 502;
    await mount();
    bootstrapStatus = 200;
    await click('Retry now');
    expect(container.textContent).toContain('This visitor history');
    await advance(95000);
    expect(calls('/api/v1/guest/bootstrap')).toHaveLength(2);
  });

  test('reconnects when a slow restart outlasts the first seven requests', async () => {
    bootstrapStatus = 502;
    await mount();
    await advance(52000);
    expect(calls('/api/v1/guest/bootstrap')).toHaveLength(7);
    bootstrapStatus = 200;
    await advance(45000);
    expect(calls('/api/v1/guest/bootstrap')).toHaveLength(8);
    expect(container.textContent).toContain('This visitor history');
    expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  });

  test('an extended outage stops retries and keeps the draft through explicit reconnection', async () => {
    bootstrapStatus = 503;
    await mount();
    await write('input[aria-label="Message"]', 'My pending question');
    await advance(95000);
    expect(calls('/api/v1/guest/bootstrap')).toHaveLength(9);
    expect(calls('/api/v1/guest/history')).toHaveLength(0);
    bootstrapStatus = 200;
    await click('Retry connection');
    expect(container.textContent).toContain('This visitor history');
    expect(container.querySelector<HTMLInputElement>('input[aria-label="Message"]')?.value).toBe('My pending question');
    expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  });

  test.each([401, 403, 429, 200])('does not automatically retry rejection or malformed HTTP %i', async status => {
    override = url => url.pathname.endsWith('/bootstrap') ? json({}, status) : undefined;
    await mount();
    await advance(95000);
    expect(calls('/api/v1/guest/bootstrap')).toHaveLength(1);
    expect(calls('/api/v1/guest/history')).toHaveLength(0);
    expect(container.textContent).toContain(status === 401 ? 'visitor session expired' : 'Retry connection');
  });

  test('unmount cancels a pending bootstrap retry', async () => {
    bootstrapStatus = 503;
    await mount();
    await act(async () => { root?.unmount(); root = undefined; });
    await advance(95000);
    expect(calls('/api/v1/guest/bootstrap')).toHaveLength(1);
  });
});

test('concurrent StrictMode chat mounts share only one in-flight visitor allocation', async () => {
  let finish!: (value: Response) => void;
  override = url => url.pathname.endsWith('/bootstrap') ? new Promise(resolve => { finish = resolve; }) : undefined;
  await act(async () => { root = createRoot(container); root.render(<StrictMode><LanguageProvider><ChatInterfaceUpdated /><ChatInterfaceUpdated /></LanguageProvider></StrictMode>); });
  expect(calls('/api/v1/guest/bootstrap')).toHaveLength(1);
  await act(async () => finish(json(visitor)));
  expect(calls('/api/v1/guest/history')).toHaveLength(2);
  expect(container.textContent?.match(/This visitor history/g)).toHaveLength(2);
});

test('expired guest feedback clears private history and restarting never resends the old vote', async () => {
  override = url => url.pathname.endsWith('/feedback') ? json({ detail: 'SECRET COOKIE DETAIL' }, 401) : undefined;
  await mount();
  await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="Helpful"]')!.click());
  expect(container.textContent).not.toContain('This visitor history');
  expect(container.textContent).toContain('visitor session expired');
  expect(container.textContent).not.toContain('SECRET COOKIE DETAIL');
  expect(calls('/api/v1/guest/bootstrap')).toHaveLength(1);
  currentVisitor = { ...visitor, visitor_id: '55555555-5555-4555-8555-555555555555', session: { id: 318, session_key: '44444444-4444-4444-8444-444444444444' } };
  historyRows = [];
  await click('Start a new visitor session');
  expect(calls('/api/v1/guest/feedback')).toHaveLength(1);
  expect(calls('/api/v1/guest/bootstrap')).toHaveLength(2);
  expect(container.textContent).not.toContain('This visitor history');
});

// The whole purchase flow is agent-orchestrated chat text: catalog, cart,
// quote, order and simulated payment all arrive as ordinary assistant replies.
// The only structured UI is the server-owned approval card, and it renders
// only when a completion receipt carries validated approval data — this
// journey's receipts carry none, so it stays pure text.
const JOURNEY: Array<[string, string]> = [
  ['想买降噪耳机', '模拟商品目录（演示模式 · 仅模拟交易，不会真实扣款）：\n模拟降噪耳机 · 黑色 · ¥100.00 · 可选数量 10'],
  ['来两件', '模拟购物车：\n模拟降噪耳机 · 黑色 × 2 · 小计 ¥200.00'],
  ['结算', '模拟报价（有效期至 2099-01-01）：\n商品小计 ¥200.00 · 配送 ¥5.00\n请核对本次模拟总价：¥205.00'],
  ['确认下单', '模拟订单已创建：mock-order-one · 待付款 · ¥205.00'],
  ['付款', '模拟付款成功（无真实扣款）：mock-order-one · ¥205.00'],
];

test('a visitor completes a simulated purchase entirely through chat text with no purchase controls', async () => {
  historyRows = []; let step = 0; let nextId = 102;
  override = (url, init) => {
    if (!url.pathname.endsWith('/chat/stream')) return undefined;
    expect(JSON.parse(String(init.body))).toMatchObject({ session_id: 317, expected_session_key: currentVisitor.session.session_key });
    return streamReply(nextId++, JOURNEY[step++][1]);
  };
  await mount();
  for (const [question, reply] of JOURNEY) {
    await send(question);
    expect(container.textContent).toContain(reply);
  }
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(5);
  // Each confirmed turn is rateable; the text is all the UI offers.
  expect(container.querySelectorAll('[role="group"][aria-label="Rate this reply"]')).toHaveLength(5);
  const catalogBubble = Array.from(container.querySelectorAll('p.whitespace-pre-wrap')).find(row => row.textContent?.includes('模拟商品目录'));
  expect(catalogBubble?.textContent).toContain('\n模拟降噪耳机');
  expect(removedControls()).toEqual([]);
  expect(container.querySelector('input[aria-label="Simulated item quantity"]')).toBeNull();
  // No structured approval payloads arrived, so no confirmation card either:
  // the new card contract is opt-in per server-provided approval data.
  expect(container.querySelector('[data-approval-card]')).toBeNull();
  expect(container.querySelector('[data-approval-section]')).toBeNull();
  expect(commerceRequests()).toHaveLength(0);
  // The active purchase is read once at mount, with no post-reply re-read.
  expect(calls('/api/v1/guest/commerce/purchases/active')).toHaveLength(1);
  expect(calls('/api/v1/guest/history')).toHaveLength(1);
});

test('restored purchase history remains plain text and only checks the active purchase', async () => {
  historyRows = [
    { role: 'assistant', content: '模拟付款成功（无真实扣款）：mock-order-one · ¥205.00', message_id: 51, status: 'completed', ui: { schema_version: 1, purchase_id: 'purchase-one', actions: [{ kind: 'select_sku' }] } },
  ];
  await mount();
  expect(container.textContent).toContain('模拟付款成功（无真实扣款）');
  expect(container.querySelector('input[aria-label="Simulated item quantity"]')).toBeNull();
  expect(removedControls()).toEqual([]);
  expect(commerceRequests()).toHaveLength(0);
  expect(calls('/api/v1/guest/commerce/purchases/active')).toHaveLength(1);
  expect(calls('/api/v1/guest/history')).toHaveLength(1);
});

test('handoff lock and provider outage explain themselves instead of a generic failure', async () => {
  historyRows = []; let status = 423;
  const streamFailure = (): Response =>
    ({ ok: false, status, headers: { get: () => 'application/json' } } as unknown as Response);
  override = url => url.pathname.endsWith('/chat/stream') ? streamFailure() : undefined;
  await mount(); await send('买点东西');
  expect(container.textContent).toContain('A human agent is handling this conversation.');
  expect(container.textContent).not.toContain('The service could not finish the reply.');
  status = 503;
  await send('再试试');
  expect(container.textContent).toContain('The service is temporarily unavailable.');
});

test('a chat budget rejection names the server-stated wait instead of vague advice', async () => {
  historyRows = [];
  override = url => url.pathname.endsWith('/chat/stream')
    ? ({ ok: false, status: 429, headers: { get: (name: string) => (name === 'Retry-After' ? '42' : 'application/json') } } as unknown as Response)
    : undefined;
  await mount(); await send('再来一单');
  expect(container.textContent).toContain('try again in 42s');
  expect(container.textContent).not.toContain('Wait before sending another request');
});

const changedConversation = () =>
  ({ ok: false, status: 409, headers: { get: () => 'application/json' } } as unknown as Response);

test('a changed-conversation rejection offers a refresh that re-syncs server state', async () => {
  historyRows = [];
  override = url => url.pathname.endsWith('/chat/stream')
    ? changedConversation()
    : undefined;
  await mount(); await send('继续买');
  expect(container.textContent).toContain('changed while you were away');
  // The recovery is explicit: the button re-runs the mount-time allocation
  // (bootstrap reuse returns the current session key) and re-reads history.
  historyRows = [{ role: 'assistant', content: 'Server state after refresh', message_id: 77, status: 'completed' }];
  await click('Refresh conversation');
  expect(calls('/api/v1/guest/bootstrap')).toHaveLength(2);
  expect(calls('/api/v1/guest/history')).toHaveLength(2);
  expect(container.textContent).toContain('Server state after refresh');
});

test.each(['conflict', 'busy'])('%s refresh keeps the latest draft without sending it', async reason => {
  override = url => url.pathname.endsWith('/chat/stream')
    ? reason === 'busy' ? streamText('[CONVERSATION_BUSY]') : changedConversation()
    : undefined;
  await mount();
  await send('Check my cart');
  const input = container.querySelector<HTMLInputElement>('input[aria-label="Message"]')!;
  await write('input[aria-label="Message"]', 'My next question');
  let finish!: (value: Response) => void;
  override = url => url.pathname.endsWith('/bootstrap') ? new Promise(resolve => { finish = resolve; }) : undefined;
  await click('Refresh conversation');
  const pendingDraft = input.value;
  await write('input[aria-label="Message"]', 'My edited question');
  const disabled = container.querySelector<HTMLButtonElement>('button[aria-label="Send message"]')!.disabled;
  await act(async () => finish(json({ ...visitor, expires_at: '2099-01-02T00:00:00Z' })));
  expect(pendingDraft).toBe('My next question');
  expect(disabled).toBe(true);
  expect(input.value).toBe('My edited question');
  expect(container.querySelector<HTMLButtonElement>('button[aria-label="Send message"]')!.disabled).toBe(false);
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(1);
});

test.each(['visitor', 'session', 'key', 'same', 'expired'])('a failed refresh retains the draft only for the same conversation (%s)', async change => {
  override = url => url.pathname.endsWith('/chat/stream') ? changedConversation() : undefined;
  await mount();
  await send('Check my cart');
  await write('input[aria-label="Message"]', 'Only for this conversation');
  bootstrapStatus = 500;
  await click('Refresh conversation');
  const input = container.querySelector<HTMLInputElement>('input[aria-label="Message"]')!;
  expect(input.value).toBe('Only for this conversation');
  if (change === 'visitor') currentVisitor.visitor_id = scope.session_key;
  if (change === 'session') currentVisitor.session.id += 1;
  if (change === 'key') currentVisitor.session.session_key = visitor.visitor_id;
  bootstrapStatus = change === 'expired' ? 401 : 200;
  await click('Retry connection');
  expect(input.value).toBe(change === 'same' ? 'Only for this conversation' : '');
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(1);
});

test('a reply without a server completion stays unconfirmed instead of claiming receipt', async () => {
  historyRows = [];
  override = url => url.pathname.endsWith('/chat/stream') ? streamText('模拟订单已创建：mock-order-two · 待付款 · ¥205.00') : undefined;
  await mount(); await send('再买一个');
  expect(container.textContent).toContain('mock-order-two');
  expect(container.textContent).not.toContain('Reply received');
  expect(container.textContent).toContain('did not confirm saving it');
  // No confirmed message id means no feedback offer and no fabricated controls.
  expect(container.querySelectorAll('[role="group"][aria-label="Rate this reply"]')).toHaveLength(0);
  expect(removedControls()).toEqual([]);
  expect(commerceRequests()).toHaveLength(0);
  // The conversation stays usable for a follow-up verification question.
  override = url => url.pathname.endsWith('/chat/stream') ? streamReply(120, '已核实：模拟订单 mock-order-two 待付款。') : undefined;
  await send('查一下状态');
  expect(container.textContent).toContain('已核实：模拟订单 mock-order-two 待付款。');
});

test('example prompts fill an empty draft without sending or replacing a draft', async () => {
  historyRows = [];
  await mount();
  const input = container.querySelector<HTMLInputElement>('input[aria-label="Message"]')!;
  const example = Array.from(container.querySelectorAll('button')).find(el => el.textContent?.includes('Who pays return shipping'))!;
  await act(async () => example.click());
  expect(input.value).toContain('return shipping');
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  await write('input[aria-label="Message"]', 'My own draft');
  const other = Array.from(container.querySelectorAll('button')).find(el => el.textContent?.includes('monitor and keyboard'))!;
  await act(async () => other.click());
  expect(input.value).toBe('My own draft');
});

test('an untouched example can be switched but a manual draft is preserved', async () => {
  await mount();
  const input = container.querySelector<HTMLInputElement>('input[aria-label="Message"]')!;
  const prompts = container.querySelectorAll<HTMLButtonElement>('#chat-examples button');
  await act(async () => prompts[0].click());
  await act(async () => prompts[1].click());
  expect(input.value).toBe(prompts[1].textContent);
  await write('input[aria-label="Message"]', 'I changed my mind');
  await act(async () => prompts[2].click());
  expect(input.value).toBe('I changed my mind');
  expect(container.textContent).toContain('Your draft is safe');
  await write('input[aria-label="Message"]', '');
  await act(async () => prompts[2].click());
  expect(input.value).toBe(prompts[2].textContent);
  expect(container.textContent).not.toContain('Your draft is safe');
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
});

test('history-only outage keeps the session and draft, with a read-only retry', async () => {
  override = url => url.pathname.endsWith('/guest/history') ? json({}, 503) : undefined;
  await mount();
  expect(container.textContent).toContain('Past messages could not be loaded');
  expect(container.textContent).not.toContain('visitor conversation could not be verified');
  await write('input[aria-label="Message"]', 'Keep this draft');
  expect(container.querySelector<HTMLButtonElement>('button[aria-label="Send message"]')!.disabled).toBe(false);
  override = undefined;
  await click('Retry history');
  expect(calls('/api/v1/guest/bootstrap')).toHaveLength(1);
  expect(calls('/api/v1/guest/history')).toHaveLength(2);
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
  expect(container.textContent).toContain('This visitor history');
  expect(container.textContent).not.toContain('Retry history');
  expect(container.querySelector<HTMLInputElement>('input[aria-label="Message"]')?.value).toBe('Keep this draft');
});


const recent = [
  { purchase_id: '22222222-2222-4222-8222-222222222222', order_id: 'order-newest' },
  { purchase_id: '33333333-3333-4333-8333-333333333333', order_id: 'order-earlier' },
];
const orderButtons = () => Array.from(container.querySelectorAll<HTMLButtonElement>('[data-recent-orders] button'));
test('the cart toolbar reads current state, never commits a cancelled removal or duplicate click', async () => {
  const purchase_id = recent[0].purchase_id;
  const active = '/api/v1/guest/commerce/purchases/active';
  const line = { sku_id: 'S1', name: 'Desk', quantity: 1, unit_price_minor: 5000, subtotal_minor: 5000 };
  const ui = { mode: 'mock', purchase_id, stage: 'cart', version: 9, blocks: [
    { type: 'cart', cart: { currency: 'CNY', lines: [line], subtotal_minor: 5000 } },
  ] };
  await mount();
  await click('Cart');
  expect(container.textContent).toContain('Your cart is empty');
  override = url => url.pathname.endsWith(active) ? json({ ...scope, ui })
    : url.pathname.endsWith('/chat/stream') ? streamReply(101, 'Cart updated') : undefined;
  await click('Cart');
  const remove = container.querySelector<HTMLButtonElement>('[aria-label="Remove Desk"]')!;
  const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
  try {
    await act(async () => remove.click());
    expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
    const increase = container.querySelector<HTMLButtonElement>('[aria-label="Increase Desk"]')!;
    await act(async () => { increase.click(); increase.click(); });
    const sent = calls('/api/v1/guest/chat/stream');
    expect(sent).toHaveLength(1);
    expect(JSON.parse(sent[0][1].body).shopping_action).toEqual({
      action: 'edit_cart_line', purchase_id, version: 9, sku_id: 'S1', quantity: 2,
    });
  } finally { confirm.mockRestore(); }
});

function paidOrder(order: typeof recent[number]) {
  return json({ ...scope, ui: { mode: 'mock', purchase_id: order.purchase_id, stage: 'paid', version: 7,
    blocks: [{ type: 'payment', order_id: order.order_id, payment_id: 'paid', currency: 'CNY', status: 'paid', total_minor: 25000 }] } });
}

test('recent orders receipt opens the selected original purchase and ties a refund request to it', async () => {
  override = url => {
    if (url.pathname.endsWith('/chat/stream')) return streamReply(101, 'Your two recent orders', recent);
    if (url.pathname.endsWith('/' + recent[1].purchase_id)) return paidOrder(recent[1]);
  };
  await mount();
  await click('Recent orders');
  expect(orderButtons().map(el => el.textContent)).toEqual(recent.map(row => 'View this order' + row.order_id));
  expect(commerceRequests()).toHaveLength(0);
  await act(async () => orderButtons()[1].click());
  expect(commerceRequests()).toHaveLength(1);
  expect(document.activeElement).toBe(container.querySelector('[data-checked-purchase]'));
  expect(document.activeElement?.textContent).toContain(recent[1].order_id);
  await click('Refresh status');
  expect(calls('/api/v1/guest/commerce/purchases/' + recent[1].purchase_id)).toHaveLength(2);
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(1);
  await click('Request full-order refund');
  expect(JSON.parse(calls('/api/v1/guest/chat/stream')[1][1].body).order_action)
    .toEqual({ action: 'request_full_refund', purchase_id: recent[1].purchase_id });
});

test('restored order links require a completed assistant turn and a matching fresh lookup, including retries', async () => {
  const turn = { role: 'assistant', status: 'completed', content: 'Previous orders', recent_orders: recent };
  historyRows = [
    { ...turn, role: 'user' }, { ...turn, status: 'failed' }, { ...turn, recent_orders: Array(11).fill(recent[0]) },
    { ...turn, recent_orders: [recent[0], { ...recent[1], order_id: recent[0].order_id }] },
    { ...turn, recent_orders: [{ ...recent[0], order_id: 'x'.repeat(65) }, { ...recent[1], purchase_id: 'invalid' }] },
    { ...turn, message_id: 52 },
  ];
  let mismatch = true;
  override = url => url.pathname.endsWith('/' + recent[0].purchase_id)
    ? paidOrder({ ...recent[0], order_id: mismatch ? 'different' : recent[0].order_id }) : undefined;
  await mount();
  expect(orderButtons()).toHaveLength(2);
  expect(commerceRequests()).toHaveLength(0);
  await act(async () => orderButtons()[0].click());
  await click('Retry this lookup');
  expect(container.querySelector('[data-checked-purchase]')).toBeNull();
  mismatch = false;
  await click('Retry this lookup');
  expect(container.querySelector('[data-checked-purchase]')?.textContent).toContain(recent[0].order_id);
  expect(calls('/api/v1/guest/chat/stream')).toHaveLength(0);
});

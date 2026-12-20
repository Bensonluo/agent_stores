import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ReadableStream as NativeReadableStream } from 'node:stream/web';
import { TextDecoder, TextEncoder } from 'node:util';
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { LanguageProvider } from '@/lib/i18n/context';
import { ChatInterfaceUpdated } from '@/components/ChatInterfaceUpdated';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true, TextDecoder, TextEncoder });
const dir = process.env.COMMERCE_BRIDGE_DIR;
const bridgeTest = dir ? test : test.skip;

bridgeTest('shopping and after-sales use the same real ASGI purchase', async () => {
  const path = dir!;
  const fixture = JSON.parse(readFileSync(join(path, 'fixture.json'), 'utf8'));
  const english = process.env.COMMERCE_BRIDGE_LANG === 'en';
  const label = (zh: string, en: string) => english ? en : zh;
  localStorage.clear(); sessionStorage.clear(); localStorage.setItem('portfolio-locale', english ? 'en' : 'zh');
  const json = (value: unknown) => ({ ok: true, status: 200, json: async () => value }) as Response;
  const stream = (body: string) => ({ ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: new NativeReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(body)); c.close(); } }) }) as unknown as Response;
  const previousFetch = globalThis.fetch;
  let index = 0;
  const received = new Set<number>();
  globalThis.fetch = jest.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost');
    if (url.pathname === '/health') return json({ status: 'healthy' });
    if (url.pathname.endsWith('/bootstrap')) return json(fixture.visitor);
    if (url.pathname.endsWith('/history')) return json({ session_id: fixture.scope.session_id, session_key: fixture.scope.expected_session_key, messages: [] });
    if (url.pathname.endsWith('/chat/stream') || url.pathname.includes('/commerce/purchases/')) {
      const n = index++;
      const request = join(path, `journey-request-${n}.json`);
      const temporary = join(path, `journey-request-${n}.tmp`);
      writeFileSync(temporary, JSON.stringify({ url: url.pathname + url.search, body: init.body ? JSON.parse(String(init.body)) : null }));
      renameSync(temporary, request);
      const response = join(path, `journey-response-${n}.json`);
      for (let i = 0; i < 400; i++) {
        if (existsSync(response)) {
          const value = JSON.parse(readFileSync(response, 'utf8'));
          received.add(n);
          return value.stream ? stream(value.body) : json(value.body);
        }
        await new Promise(resolve => setTimeout(resolve, 20));
      }
      throw new Error('Journey bridge timed out');
    }
    throw new Error(`Unexpected request ${url.pathname}`);
  }) as typeof fetch;
  const container = document.createElement('div'); document.body.appendChild(container);
  const root = createRoot(container);
  const eventually = async (predicate: () => boolean, description: string) => {
    for (let i = 0; i < 500; i++) {
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 20)); });
      if (predicate()) return;
    }
    throw new Error(`Timed out waiting for ${description}; requests=${index}, received=${[...received].join(',')}; page=${container.textContent?.slice(-1200)}`);
  };
  const perform = async (action: () => void) => {
    const expected = index;
    await act(async () => { action(); });
    await eventually(() => received.has(expected) && !container.querySelector(`button[aria-label="${label('停止接收', 'Stop receiving')}"]`), `request ${expected} and response rendering`);
  };
  const clickText = async (text: string) => {
    const find = () => [...container.querySelectorAll('button')].reverse().find(b => b.textContent?.trim() === text && !b.disabled);
    await eventually(() => !!find(), `enabled button ${text}`);
    await perform(() => find()!.click());
  };
  const send = async (text: string) => {
    const input = container.querySelector<HTMLInputElement>(`input[aria-label="${label('消息', 'Message')}"]`)!;
    await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, text); input.dispatchEvent(new Event('input', { bubbles: true })); });
    const sendButton = () => container.querySelector<HTMLButtonElement>(`button[aria-label="${label('发送消息', 'Send message')}"]`);
    await eventually(() => !!sendButton() && !sendButton()!.disabled, 'enabled send button');
    await perform(() => sendButton()!.click());
  };
  try {
    await act(async () => { root.render(<LanguageProvider><ChatInterfaceUpdated /></LanguageProvider>); });
    await send(label('新增显示器和键盘预算1300元', 'Budget 1300 for adding a monitor and keyboard'));
    await eventually(() => !!container.querySelector(`select[aria-label="${label('方案1中要替换的商品', 'Item to replace in combination 1')}"]`), 'combination replacement controls');
    let select = container.querySelector<HTMLSelectElement>(`select[aria-label="${label('方案1中要替换的商品', 'Item to replace in combination 1')}"]`)!;
    await act(async () => { select.value = 'MON-01'; select.dispatchEvent(new Event('change', { bubbles: true })); });
    select = container.querySelector<HTMLSelectElement>(`select[aria-label="${label('方案1的替代商品', 'Replacement for combination 1')}"]`)!;
    await act(async () => { select.value = 'MON-02'; select.dispatchEvent(new Event('change', { bubbles: true })); });
    await clickText(label('方案中换一件', 'Replace one in preview'));
    expect(container.textContent).toContain('¥1471.00');
    await send(label('继续考虑刚才的组合，退货运费谁承担', 'Keep that combination. Who pays return shipping?'));
    expect(container.textContent).toContain(label('无理由退货运费', 'return shipping'));
    await clickText(label('将此方案加入购物车', 'Add this combination to cart'));
    await send(label('结算', 'Checkout'));
    const confirm = async () => {
      const button = () => container.querySelector<HTMLButtonElement>('[data-approval-status="active"] [data-approval-confirm]');
      await eventually(() => !!button() && !button()!.disabled, 'active approval confirmation');
      await perform(() => button()!.click());
    };
    await confirm(); await confirm();
    // The provider committed payment, but the SSE receipt was dropped. The
    // pending card must give a direct read of the exact purchase.
    await eventually(() => !!container.querySelector('[data-approval-status="pending"]'), 'pending approval');
    const pending = container.querySelector<HTMLElement>('[data-approval-status="pending"]');
    expect(pending).toBeTruthy();
    const recovery = pending!.querySelector<HTMLButtonElement>('[data-approval-check]');
    expect(recovery).toBeTruthy();
    await perform(() => recovery!.click());
    await eventually(() => !!container.querySelector('[data-checked-purchase]'), 'checked purchase');
    expect(container.querySelector('[data-checked-purchase]')?.textContent).toContain('¥1471.00');
    await send(label('只退键盘', 'Only return the keyboard'));
    expect(container.textContent).toContain(label('仅支持整单', 'full-order'));
    await clickText(label('查看这笔订单', 'View this order'));
    await clickText(label('申请整单退款', 'Request full-order refund'));
    expect(container.textContent).toContain(label('确认退款', 'confirm refund'));
    await clickText(label('查看这笔订单', 'View this order'));
    await clickText(label('查看退货政策', 'View return policy'));
    await send(label('取消', 'cancel'));
    await clickText(label('查看这笔订单', 'View this order'));
    await clickText(label('申请整单退款', 'Request full-order refund'));
    await send(label('确认退款', 'confirm refund'));
    await send(label('确认退款', 'confirm refund'));
  } finally {
    await act(async () => root.unmount()); container.remove(); globalThis.fetch = previousFetch;
  }
}, 60000);

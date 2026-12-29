/** Live React click to an in-process ASGI test through a temporary file bridge. */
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

bridgeTest('actual order and payment clicks advance the ASGI purchase', async () => {
  const path = dir!;
  const fixture = JSON.parse(readFileSync(join(path, 'fixture.json'), 'utf8'));
  localStorage.clear();
  sessionStorage.clear();
  const english = process.env.COMMERCE_BRIDGE_LANG === 'en';
  const scenario = process.env.COMMERCE_BRIDGE_SCENARIO || 'normal';
  localStorage.setItem('portfolio-locale', english ? 'en' : 'zh');
  const json = (value: unknown) => ({ ok: true, status: 200, json: async () => value }) as Response;
  const stream = (body: string) => ({ ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: new NativeReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(body)); c.close(); } }) }) as unknown as Response;
  let n = 0;
  let delivered = 0;
  // A click only starts the request. Flush React after the ASGI response
  // has actually crossed the bridge, even on a busy test worker.
  async function waitForResponse(index: number) {
    for (let i = 0; i < 310 && delivered < index; i++) {
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 20)); });
    }
    expect(delivered).toBe(index);
  }
  const previousFetch = globalThis.fetch;
  globalThis.fetch = jest.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost');
    if (url.pathname === '/health') return json({ status: 'healthy' });
    if (url.pathname.endsWith('/bootstrap')) return json(fixture.visitor);
    if (url.pathname.endsWith('/history')) return json({ session_id: fixture.scope.session_id, session_key: fixture.scope.expected_session_key, messages: [] });
    if (url.pathname.endsWith('/chat/stream')) {
      n += 1;
      if (n === 1) return stream(fixture.initial);
      const index = n - 1;
      const request = join(path, `request-${index}.json`);
      const temporary = join(path, `request-${index}.tmp`);
      writeFileSync(temporary, String(init.body));
      renameSync(temporary, request);
      const response = join(path, `response-${index}.txt`);
      for (let i = 0; i < 300; i++) {
        if (existsSync(response)) {
          const result = stream(readFileSync(response, 'utf8'));
          delivered = index;
          return result;
        }
        await new Promise(resolve => setTimeout(resolve, 20));
      }
      throw new Error('ASGI bridge timed out');
    }
    throw new Error(`Unexpected request ${url.pathname}`);
  }) as typeof fetch;
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  try {
    await act(async () => { root.render(<LanguageProvider><ChatInterfaceUpdated /></LanguageProvider>); });
    const input = container.querySelector<HTMLInputElement>(`input[aria-label="${english ? 'Message' : '消息'}"]`)!;
    await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, '结算'); input.dispatchEvent(new Event('input', { bubbles: true })); });
    await act(async () => container.querySelector<HTMLButtonElement>(`button[aria-label="${english ? 'Send message' : '发送消息'}"]`)!.click());
    const deferQuote = scenario === 'defer' || scenario === 'stale-defer';
    let button = container.querySelector<HTMLButtonElement>(deferQuote ? '[data-approval-cancel]' : '[data-approval-confirm]')!;
    expect(button.disabled).toBe(false);
    await act(async () => { button.click(); if (scenario === 'double') button.click(); });
    await waitForResponse(1);
    if (deferQuote) {
      expect(n).toBe(2);
      expect(container.querySelector('[data-approval-status="dismissed"]')).toBeTruthy();
      expect(Boolean(container.querySelector('[data-approval-status="active"]'))).toBe(scenario === 'stale-defer');
      return;
    }
    if (scenario === 'stale' || scenario === 'disconnect') {
      expect(n).toBe(2);
      if (scenario === 'disconnect') expect(container.querySelector('[data-message-status="failed"]')).toBeTruthy();
      return;
    }
    const active = container.querySelector<HTMLElement>('[data-approval-status="active"]')!;
    button = active.querySelector<HTMLButtonElement>(scenario === 'pay-later' ? '[data-approval-cancel]' : '[data-approval-confirm]')!;
    expect(button).toBeTruthy();
    await act(async () => { button.click(); });
    await waitForResponse(2);
    expect(n).toBe(3);
    if (scenario === 'pay-later') {
      expect(container.querySelector('[data-approval-status="dismissed"]')).toBeTruthy();
      expect(container.querySelector('[data-approval-status="active"]')).toBeNull();
      expect(container.querySelector('[data-purchase-receipt] button')?.textContent).toBe(english ? 'View this order' : '查看这笔订单');
    }
  } finally {
    await act(async () => root.unmount());
    container.remove();
    globalThis.fetch = previousFetch;
  }
}, 20000);

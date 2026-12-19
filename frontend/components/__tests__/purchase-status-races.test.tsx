import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { LanguageProvider } from '@/lib/i18n/context';
import { ChatInterfaceUpdated } from '@/components/ChatInterfaceUpdated';
import { GuestApi, GUEST_EXPIRED, type GuestScope } from '@/lib/guest-api';
import { parseShoppingView } from '@/lib/shopping-ui';
import type { PurchaseStatus } from '@/lib/purchase-status';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
const sessionKey = '11111111-1111-4111-8111-111111111111';
const purchaseId = '22222222-2222-4222-8222-222222222222';
const scope: GuestScope = { session_id: 317, session_key: sessionKey };
const snapshot = (version: number) => parseShoppingView({ mode: 'mock', purchase_id: purchaseId, version, stage: 'cart', blocks: [] })!;
const status = (version: number, text: string): PurchaseStatus => ({
  purchase_id: purchaseId, version, stage: 'cart', shopping: snapshot(version),
  cart: null, quote: null, payment: null, status_message: text, approval: null,
});
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(ok => { resolve = ok; });
  return { promise, resolve };
}
let root: Root;
let container: HTMLDivElement;
beforeEach(() => {
  localStorage.clear(); sessionStorage.clear(); localStorage.setItem('portfolio-locale', 'zh');
  container = document.createElement('div'); document.body.appendChild(container);
  jest.spyOn(GuestApi, 'healthCheck').mockResolvedValue({ status: 'healthy' });
  jest.spyOn(GuestApi, 'bootstrap').mockResolvedValue({ visitor_id: purchaseId, expires_at: '2099-01-01T00:00:00Z', session: { id: scope.session_id, session_key: scope.session_key } });
  jest.spyOn(GuestApi, 'getChatHistory').mockResolvedValue({ session_id: scope.session_id, session_key: scope.session_key,
    messages: [{ role: 'assistant', content: '购物车已保存', message_id: 5, status: 'completed', shopping: snapshot(5) }] });
});
afterEach(async () => { await act(async () => root?.unmount()); container.remove(); });
async function mount() { await act(async () => { root = createRoot(container); root.render(<LanguageProvider><ChatInterfaceUpdated /></LanguageProvider>); }); }
async function check() {
  const button = container.querySelector<HTMLButtonElement>('[data-purchase-recovery-check]');
  expect(button).toBeTruthy();
  await act(async () => { button!.click(); });
}

test('a superseded status response cannot overwrite a newer lookup', async () => {
  const first = deferred<PurchaseStatus>(), second = deferred<PurchaseStatus>();
  const lookup = jest.spyOn(GuestApi, 'getPurchaseStatus').mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
  await mount(); await check(); await check();
  expect(lookup).toHaveBeenCalledTimes(2);
  await act(async () => { second.resolve(status(6, 'Newer version')); await second.promise; });
  await act(async () => { first.resolve(status(5, 'Older response')); await first.promise; });
  expect(container.textContent).toContain('Newer version');
  expect(container.textContent).not.toContain('Older response');
});

test('an old lookup cannot populate a session after its identity expires', async () => {
  const pending = deferred<PurchaseStatus>();
  jest.spyOn(GuestApi, 'getPurchaseStatus').mockReturnValueOnce(pending.promise);
  await mount(); await check();
  await act(async () => window.dispatchEvent(new CustomEvent(GUEST_EXPIRED, { detail: scope })));
  await act(async () => { pending.resolve(status(6, 'Prior visitor order')); await pending.promise; });
  expect(container.textContent).not.toContain('Prior visitor order');
  expect(container.querySelector('[data-checked-purchase]')).toBeNull();
});

test('a lookup older than the already visible purchase must not replace it', async () => {
  jest.spyOn(GuestApi, 'getPurchaseStatus').mockResolvedValueOnce(status(4, 'Outdated order'));
  await mount(); await check();
  expect(container.textContent).not.toContain('Outdated order');
  expect(container.querySelector('[data-checked-purchase]')).toBeNull();
});

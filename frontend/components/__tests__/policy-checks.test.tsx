import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { PolicyChecks } from '@/components/PolicyChecks';
import { parseShoppingView } from '@/lib/shopping-ui';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const payload = {
  mode: 'mock', stage: 'shopping', version: 1,
  blocks: [{ type: 'catalog', items: [
    { sku_id: 'A', name: '耳机 A', unit_price_minor: 20000, available_quantity: 1, max_order_quantity: 1, attributes: {} },
    { sku_id: 'B', name: '耳机 B', unit_price_minor: 25000, available_quantity: 1, max_order_quantity: 1, attributes: {} },
  ] }],
  policy_checks: [
    { sku_id: 'A', requirement: '拆封试听能退吗', status: 'met', source_type: 'faq', source_id: 'r', version_id: 'v1' },
    { sku_id: 'B', requirement: '拆封试听能退吗', status: 'met' },
  ],
};

test('shows verified and unknown eligibility without promoting missing evidence', () => {
  const view = parseShoppingView(payload)!;
  expect(view.policy_checks.map(c => c.status)).toEqual(['met', 'unknown']);
  const container = document.createElement('div');
  const root = createRoot(container);
  const citations = [{ source_type: 'faq' as const, faq_id: 'r', version_id: 'v1', excerpt: '可退货', section_path: [], source_document_ids: [], source_version_ids: [], source_chunk_ids: [] }];
  act(() => root.render(<PolicyChecks checks={view.policy_checks} items={view.items} isEn={false} stale citations={citations} />));
  expect(container.textContent).toContain('耳机 A · 上次核验符合');
  expect(container.textContent).toContain('耳机 B · 未核实');
  expect(container.textContent).toContain('历史快照');
  act(() => root.render(<PolicyChecks checks={view.policy_checks} items={view.items} isEn={false} stale={false} />));
  expect(container.textContent).toContain('耳机 A · 未核实');
  act(() => root.render(<PolicyChecks checks={view.policy_checks} items={view.items} isEn={false} stale={false} citations={[{ ...citations[0], version_id: 'v2' }]} />));
  expect(container.textContent).toContain('耳机 A · 未核实');
  act(() => root.render(<PolicyChecks checks={view.policy_checks} items={view.items} isEn={false} stale={false} citations={[{ ...citations[0], excerpt: '' }]} />));
  expect(container.textContent).toContain('耳机 A · 未核实');
  act(() => root.unmount());
});

test('retains compatibility with older snapshots without policy checks', () => {
  expect(parseShoppingView({ ...payload, policy_checks: undefined })!.policy_checks).toEqual([]);
});

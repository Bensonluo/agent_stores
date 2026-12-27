import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ShoppingPanel } from '@/components/ShoppingPanel';
import { parseShoppingView } from '@/lib/shopping-ui';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const candidate = {
  sku_id: 'A', name: 'Model A', unit_price_minor: 5500, available_quantity: 3,
  max_order_quantity: 1, category_id: 'sample', attributes: { design: 'portable' },
};
const hint = {
  kind: 'purpose', category_id: 'sample', basis: 'semantic', evidence: 'easy to carry',
  attribute: 'design', actual: 'portable', preferred: ['portable'], avoid: [], status: 'matched',
};

function viewFor(checks: unknown[], extra: object = {}) {
  const item = { ...candidate, need_checks: checks, ...extra };
  return parseShoppingView({
    mode: 'mock', stage: 'shopping', purchase_id: 'sample', version: 0,
    blocks: [{ type: 'catalog', items: [item] }],
  })!;
}

test.each([false, true])('catalog facts and tentative suitability stay distinct, English=%s', isEn => {
  const view = viewFor([
    hint,
    { ...hint, kind: 'preference', evidence: 'desk setup', preferred: [], avoid: ['portable'], status: 'conflict' },
    { ...hint, kind: 'audience', evidence: 'school', attribute: 'age', actual: null, status: 'unknown' },
  ]);
  const container = document.createElement('div');
  const root = createRoot(container);
  const props = { isEn, stale: false, busy: false, onChoose: jest.fn(), onRefresh: jest.fn(), onPreview: jest.fn() };
  try {
    act(() => root.render(<ShoppingPanel view={view} {...props} />));
    const item = container.querySelector('[data-shopping-item]')!;
    const positive = item.querySelector('[data-fit="matched"]')!.textContent!;
    expect(positive).toContain(isEn ? 'Possible fit' : '可能相符');
    expect(positive).toContain('easy to carry');
    expect(positive).toContain('portable');
    expect(item.querySelector('[data-fit="conflict"]')!.textContent).toContain(isEn ? 'Possible mismatch' : '可能不符');
    expect(item.querySelector('[data-fit="unknown"]')!.textContent).toContain(isEn ? 'Unverified' : '待核实');
    expect(item.querySelector('button')!.disabled).toBe(false);
    const blocked = viewFor([hint], { requirement_conflicts: [{ attribute: 'size', expected: '1', actual: '2' }] });
    act(() => root.render(<ShoppingPanel view={blocked} {...props} />));
    expect(item.querySelector('button')!.disabled).toBe(true);
    expect(item.querySelector('[role="note"]')).not.toBeNull();
  } finally {
    act(() => root.unmount());
  }
});

test('ignores out-of-scope, contradictory and malformed fit claims without losing the item', () => {
  const view = viewFor([
    { ...hint, category_id: 'other' },
    { ...hint, actual: 'different' },
    { ...hint, attribute: 'unlisted' },
    { ...hint, avoid: ['portable'] },
    { ...hint, preferred: ['fixed'] },
    { ...hint, kind: 'requirement' },
    { ...hint, evidence: '  ' },
    null,
  ]);
  expect(view.items[0].need_checks).toBeUndefined();
  expect(view.items[0].attributes).toEqual(candidate.attributes);
});

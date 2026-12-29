import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ShoppingPanel } from '@/components/ShoppingPanel';
import { parseShoppingView } from '@/lib/shopping-ui';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const specs = Object.fromEntries(Array.from({ length: 17 }, (_, i) => ['spec' + i, 'yes']));
const listings = [
  { sku_id: 'SKU-00000032', attributes: {} },
  { sku_id: 'SKU-MA', attributes: { ...specs, 店铺: '青禾数码', 商户: 'demo-store' } },
  { sku_id: 'SKU-MB', attributes: { 店铺: '青禾数码', 商户: 'shop-b' } },
];

function snapshot(products: { sku_id: string; attributes: Record<string, string> }[]) {
  const items = products.map(row => ({
    ...row, name: 'K3', available_quantity: 3, max_order_quantity: 3, unit_price_minor: row.sku_id === 'SKU-MB' ? 2200 : 1099,
  }));
  const lines = items.map((item, i) => ({
    ...item, quantity: i + 1, orderable: true, subtotal_minor: item.unit_price_minor * (i + 1),
  }));
  return {
    mode: 'mock', stage: 'shopping', blocks: [{ type: 'catalog', items }],
    bundles: [{ label: 'K3', lines, total_minor: lines.reduce((n, row) => n + row.subtotal_minor, 0),
      budget_minor: 10000, within_budget: true, missing: [] }],
  };
}

function render(raw: ReturnType<typeof snapshot>, isEn = false) {
  const container = document.createElement('div');
  const root = createRoot(container);
  const view = parseShoppingView(raw)!;
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false}
    onChoose={() => {}} onRefresh={() => {}} />));
  const result = container.cloneNode(true) as HTMLDivElement;
  act(() => root.unmount());
  return result;
}

test.each([true, false])('groups by seller key even when names match, english=%s', isEn => {
  const raw = snapshot(listings);
  // Old bundle lines can lack the appended merchant fields.
  raw.bundles[0].lines[1].attributes = {};
  const panel = render(raw, isEn);
  const bundle = panel.querySelector('[data-shopping-bundle]')!;
  expect(bundle.querySelectorAll('li')[1].textContent).toContain('青禾数码 · demo-store');
  expect(bundle.querySelectorAll('li')[2].textContent).toContain('青禾数码 · shop-b');
  const summary = bundle.querySelector('[data-bundle-sellers]')!;
  expect(summary.textContent).toContain(isEn ? 'Estimated subtotals by seller' : '按店铺预估小计');
  expect(Array.from(summary.querySelectorAll('div'), row => row.textContent)).toEqual([
    '青禾数码 · demo-store¥32.97', '青禾数码 · shop-b¥66.00',
  ]);
  expect(bundle.textContent).toContain('¥98.97');
});

test('seller mismatch drops only the conflicting option and keeps the original option index', () => {
  const raw = snapshot(listings);
  const option = raw.bundles[0];
  raw.bundles.unshift({ ...option, lines: option.lines.map(row => row.sku_id === 'SKU-MB'
    ? { ...row, attributes: { 商户: 'shop-c' } } : row) });
  expect(parseShoppingView(raw)?.bundles.map(bundle => bundle.option_index)).toEqual([1]);
});

test('hides opaque keys and omits a partial seller breakdown for unknown sellers', () => {
  const key = 'abc1234567890abcde';
  const raw = snapshot([listings[0], listings[2], { sku_id: 'SKU-MC', attributes: { 商户: key } }]);
  const panel = render(raw);
  expect(panel.textContent).not.toContain(key);
  expect(panel.querySelector('[data-bundle-sellers]')).toBeNull();
  expect(panel.querySelector('[data-shopping-bundle]')?.textContent).toContain('¥87.96');
});

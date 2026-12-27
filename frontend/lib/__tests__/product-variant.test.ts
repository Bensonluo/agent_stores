import { productVariant } from '../product-variant';

test.each([false, true])('shows a provider-defined axis even alongside a shared specification, English=%s', isEn => {
  const base = { 品牌: 'Brand', 系列: 'Series', 规格: '标准装', 类型: '日用' };
  const first = productVariant({ ...base, 香型: '柠檬' }, 'sku-1', isEn);
  const second = productVariant({ ...base, 香型: '薰衣草' }, 'sku-2', isEn);
  expect(first).toContain('柠檬');
  expect(second).toContain('薰衣草');
  expect(first).toContain('标准装');
  expect(first).not.toMatch(/Brand|Series|sku-/);
});

test('gives context to numeric values and unknown axes, preserving the leading catalog attribute', () => {
  expect(productVariant({ 品牌: 'A', 系列: 'B', 鞋码: '40' }, 'sku')).toBe('鞋码：40');
  const label = productVariant({ brand: 'A', series: 'B', Shape: 'Round', size: 'M', color: '白色', layout: '68键' }, 'sku', true);
  expect(label).toContain('Shape: Round');
  expect(label).toContain('White');
  expect(label.split(' / ')).toHaveLength(3);
});

test('keeps concise translated values when the variant is self-explanatory', () => {
  expect(productVariant({ 颜色: '黑色', color: '黑色', 配列: '87键' }, 'sku', true)).toBe('Black / 87 keys');
  expect(productVariant({ 颜色: '白色' }, 'sku')).toBe('白色');
});

test('uses the SKU when older snapshots have no readable variant', () => {
  for (const attributes of [undefined, null, [], { 品牌: 'A', 系列: 'B', 型号: 'C' },
    { color: ' ', broken: {}, oversized: 'x'.repeat(101) }]) {
    expect(productVariant(attributes, 'sku')).toBe('sku');
  }
});

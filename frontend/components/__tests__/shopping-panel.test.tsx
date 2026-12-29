import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ReadableStream as NativeReadableStream } from 'node:stream/web';
import { TextDecoder, TextEncoder } from 'node:util';
import { ShoppingPanel } from '@/components/ShoppingPanel';
import { ChatInterfaceUpdated } from '@/components/ChatInterfaceUpdated';
import { LanguageProvider } from '@/lib/i18n/context';
import { parseShoppingView } from '@/lib/shopping-ui';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true, TextDecoder, TextEncoder });

const raw = {
  mode: 'mock', purchase_id: '33333333-3333-4333-8333-333333333333', stage: 'shopping', version: 0,
  shopping_context: { fields: {
    budget: { value: '400元以内', source: 'explicit', evidence: '400元以内' },
    preferences: { value: '浅色', source: 'inferred', evidence: '' },
  } },
  blocks: [{ type: 'catalog', items: [
    { sku_id: 'A', name: '耳机 A', unit_price_minor: 25000, available_quantity: 2, max_order_quantity: 2, attributes: { '连接': '蓝牙' } },
    { sku_id: 'B', name: '耳机 B', unit_price_minor: 30000, available_quantity: 1, max_order_quantity: 1, attributes: { '连接': '有线' } },
  ] }],
  bundles: [{ label: '方案 A', total_minor: 25000, budget_minor: 40000, within_budget: true, missing: [],
    lines: [{ sku_id: 'A', name: '耳机 A', quantity: 1, unit_price_minor: 25000, subtotal_minor: 25000, orderable: true }] }],
  comparison: { items: [
    { sku_id: 'A', unit_price_minor: 25000, attributes: [{ name: '连接', value: '蓝牙' }], unknown: ['续航'] },
    { sku_id: 'B', unit_price_minor: 30000, attributes: [{ name: '连接', value: '有线' }], unknown: ['续航'] },
  ] },
};

test.each([false, true])('marks a named comparison item above the known budget, english=%s', isEn => {
  const view = parseShoppingView({ ...raw, shopping_context: { ...raw.shopping_context, budget_minor: 25000 } })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  expect(container.querySelector('[data-shopping-item="A"]')?.textContent).not.toContain(isEn ? 'Above your stated budget' : '超出当前预算');
  expect(container.querySelector('[data-shopping-item="B"]')?.textContent).toContain(isEn ? 'Above your stated budget' : '超出当前预算');
  act(() => root.unmount());
});

test.each([false, true])('flags conflicting known attributes and requires acknowledgement, english=%s', isEn => {
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog', items: [
    raw.blocks[0].items[0],
    { ...raw.blocks[0].items[1], requirement_conflicts: [{ attribute: '连接', expected: '蓝牙', actual: '有线' }] },
  ] }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const preview = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onPreview={preview} />));
  const first = container.querySelector('[data-shopping-item="A"]')!;
  const second = container.querySelector('[data-shopping-item="B"]')!;
  expect(first.querySelector('[role="note"]')).toBeNull();
  expect(second.querySelector('[role="note"]')?.textContent).toContain('蓝牙');
  expect(second.querySelector('[role="note"]')?.textContent).toContain('有线');
  const button = second.querySelector('button')!;
  expect(button.disabled).toBe(true);
  act(() => (second.querySelector('[role="note"] input') as HTMLInputElement).click());
  expect(button.disabled).toBe(false);
  act(() => button.click());
  expect(preview).toHaveBeenCalledWith('B', 1);
  const changed = { ...view, context: { fields: { must_have: { value: '蓝牙', source: 'explicit' as const, evidence: '必须蓝牙' } } } };
  act(() => root.render(<ShoppingPanel view={changed} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onPreview={preview} />));
  expect(second.querySelector('button')!.disabled).toBe(true);
  act(() => root.unmount());
});

test('a combination containing a flagged item explains and allows an explicit acknowledgement', () => {
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog', items: [
    { ...raw.blocks[0].items[0], requirement_conflicts: [{ attribute: '连接', expected: '蓝牙', actual: '有线' }] },
  ] }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const choose = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={choose} onRefresh={() => {}} />));
  const bundle = container.querySelector('[data-shopping-bundle]')!;
  const add = Array.from(bundle.querySelectorAll('button')).find(button => button.textContent?.includes('加入购物车'))!;
  expect(add.disabled).toBe(true);
  expect(bundle.textContent).toContain('你要求 蓝牙');
  act(() => (bundle.querySelector('input[type="checkbox"]') as HTMLInputElement).click());
  expect(add.disabled).toBe(false);
  act(() => add.click());
  expect(choose).toHaveBeenCalledTimes(1);
  act(() => root.unmount());
});

test('shows an unverified notice when no candidate has a mapped requirement match', () => {
  const view = parseShoppingView({ ...raw, shopping_context: { fields: {
    must_have: { value: '主动降噪', source: 'explicit', evidence: '主动降噪' },
  } } })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  expect(container.textContent).toContain('尚未逐项核实所有必要条件');
  expect(container.textContent).toContain('主动降噪');
  act(() => root.unmount());
});

test('shows saved requirements, actual candidate facts and a calculated bundle', () => {
  const view = parseShoppingView(raw)!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const choose = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={choose} onRefresh={() => {}} />));
  expect(container.textContent).toContain('400元以内');
  expect(container.textContent).toContain('待确认');
  expect(container.textContent).toContain('蓝牙');
  expect(container.querySelector('[data-shopping-item="A"]')!.textContent!.match(/连接:/g)).toHaveLength(1);
  expect(container.textContent).toContain('续航: 未提供');
  expect(container.textContent).toContain('¥250.00');
  expect(container.textContent).toContain('此方案尚未加入购物车');
  act(() => container.querySelector('button')!.click());
  expect(choose).toHaveBeenCalledWith(view.bundles[0], 0);
  act(() => root.unmount());
});

test('does not mark known catalog fields missing in older comparisons', () => {
  const comparison = { items: raw.comparison.items.map(item => ({
    ...item, unknown: ['价格', '库存', '限购', '续航'],
  })) };
  const view = parseShoppingView({ ...raw, comparison })!;
  expect(view.comparison.map(item => item.unknown)).toEqual([['续航'], ['续航']]);
});

test('deduplicates identical SKU facts independent of attribute and warning order', () => {
  const conflicts = [
    { attribute: '连接', expected: '蓝牙', actual: '有线' },
    { attribute: '颜色', expected: '白色', actual: '黑色' },
  ];
  const first = { ...raw.blocks[0].items[0], attributes: { 连接: '有线', 颜色: '黑色' }, requirement_conflicts: conflicts };
  const second = { ...first, attributes: { 颜色: '黑色', 连接: '有线' }, requirement_conflicts: [...conflicts].reverse() };
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog', items: [first] }, { type: 'catalog', items: [second] }] })!;
  expect(view.items).toHaveLength(1);
  expect(view.items[0].snapshot_inconsistent).not.toBe(true);
});

test.each(['attributes', 'conflicts'])('isolates duplicate SKU with inconsistent %s and offers a fresh search', variant => {
  const first = { ...raw.blocks[0].items[0], requirement_conflicts: [] };
  const second = variant === 'attributes'
    ? { ...first, attributes: { 连接: '有线' } }
    : { ...first, requirement_conflicts: [{ attribute: '连接', expected: '有线', actual: '蓝牙' }] };
  const view = parseShoppingView({ ...raw, blocks: [
    { type: 'catalog', items: [first, raw.blocks[0].items[1]] }, { type: 'catalog', items: [second] },
  ] })!;
  expect(view.items.find(item => item.sku_id === 'A')?.snapshot_inconsistent).toBe(true);
  expect(view.items.find(item => item.sku_id === 'B')?.snapshot_inconsistent).not.toBe(true);
  expect(view.comparison.map(item => item.sku_id)).not.toContain('A');
  const container = document.createElement('div');
  const root = createRoot(container);
  const refresh = jest.fn();
  const compare = jest.fn();
  const choose = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false}
    onChoose={choose} onRefresh={refresh} onCompare={compare} onPreview={() => {}} />));
  const inconsistent = container.querySelector('[data-shopping-item="A"]')!;
  const valid = container.querySelector('[data-shopping-item="B"]')!;
  expect(inconsistent.textContent).toContain('信息不一致');
  expect(inconsistent.textContent).not.toContain('¥250.00');
  expect(inconsistent.querySelector<HTMLInputElement>('input[aria-label^="选择比较"]')!.disabled).toBe(true);
  expect(valid.querySelector<HTMLInputElement>('input[aria-label^="选择比较"]')!.disabled).toBe(false);
  const bundle = container.querySelector('[data-shopping-bundle]')!;
  expect([...bundle.querySelectorAll('button')].find(button => button.textContent?.includes('加入购物车'))!.disabled).toBe(true);
  act(() => [...inconsistent.querySelectorAll('button')].find(button => button.textContent === '重新查询商品')!.click());
  expect(refresh).toHaveBeenCalledWith('catalog', 'A');
  act(() => root.unmount());
});

test('inconsistent replacement facts cannot be applied or used in a combination', () => {
  const first = raw.blocks[0].items[0];
  const duplicate = { ...first, attributes: { 连接: '有线' } };
  const cartBlock = { type: 'cart', cart: { lines: [{ sku_id: 'OLD', name: '旧商品', quantity: 1 }] } };
  const view = parseShoppingView({ ...raw, stage: 'cart', blocks: [
    { type: 'catalog', items: [first, raw.blocks[0].items[1]] }, { type: 'catalog', items: [duplicate] }, cartBlock,
  ], replacement_preview: {
    old_sku_id: 'OLD', new_sku_id: 'A', old_name: '旧商品', new_name: '耳机 A', quantity: 1,
    preview: { before_minor: 20000, delta_minor: 5000, after_minor: 25000, scope: 'unknown',
      remaining_minor: null, orderable: true, changes: [{ sku_id: 'OLD', before_qty: 1, after_qty: 0 }, { sku_id: 'A', before_qty: 0, after_qty: 1 }] },
  } })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false}
    onChoose={() => {}} onRefresh={() => {}} onPreviewReplacement={() => {}} onApplyReplacement={() => {}}
    onPreviewBundleReplacement={() => {}} />));
  const item = container.querySelector('[data-shopping-item="A"]')!;
  expect(item.querySelector<HTMLSelectElement>('select')!.disabled).toBe(true);
  expect([...container.querySelectorAll('button')].find(button => button.textContent === '确认替换')!.disabled).toBe(true);
  const bundle = container.querySelector('[data-shopping-bundle]')!;
  const old = bundle.querySelector<HTMLSelectElement>('select[aria-label="方案1中要替换的商品"]')!;
  const replacement = bundle.querySelector<HTMLSelectElement>('select[aria-label="方案1的替代商品"]')!;
  act(() => { old.value = 'A'; old.dispatchEvent(new Event('change', { bubbles: true })); });
  act(() => { replacement.value = 'B'; replacement.dispatchEvent(new Event('change', { bubbles: true })); });
  expect([...bundle.querySelectorAll('button')].find(button => button.textContent === '方案中换一件')!.disabled).toBe(true);
  expect([...bundle.querySelectorAll('button')].find(button => button.textContent === '将此方案加入购物车')!.disabled).toBe(true);
  act(() => root.unmount());
});

test('marks provider-identified dynamically generated categories only', () => {
  const dynamic = { ...raw, blocks: [{ type: 'catalog', items: [
    { ...raw.blocks[0].items[0], catalog_origin: 'generated_category' },
    raw.blocks[0].items[1],
  ] }] };
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={parseShoppingView(dynamic)!} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  expect(container.querySelector('[data-shopping-item="A"]')?.textContent).toContain('演示中按需生成的类目');
  expect(container.querySelector('[data-shopping-item="B"]')?.textContent).not.toContain('按需生成');
  act(() => root.unmount());
});

test.each([false, true])('empty and out-of-range quantities explain the limit and recover, english=%s', isEn => {
  const view = parseShoppingView(raw)!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const preview = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onPreview={preview} />));
  const card = container.querySelector('[data-shopping-item="A"]')!;
  const input = card.querySelector<HTMLInputElement>('input[type="number"]')!;
  const change = (value: string) => act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, value);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    return undefined;
  });
  for (const value of ['', '0', '-1', '1.5', '3']) {
    change(value);
    expect(input.value).toBe(value);
    expect(card.querySelector('button')!.disabled).toBe(true);
    expect(input.getAttribute('aria-describedby')).toEqual(card.querySelector('[role="status"]')!.id);
    expect(card.textContent).toContain(isEn ? '1 to 2' : '1 到 2');
  }
  change('2');
  expect(input.hasAttribute('aria-describedby')).toBe(false);
  act(() => card.querySelector('button')!.click());
  expect(preview).toHaveBeenCalledWith('A', 2);
  act(() => root.unmount());
});

test('single item preview uses the chosen quantity and cannot run on a stale result', () => {
  const view = parseShoppingView(raw)!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const preview = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onPreview={preview} />));
  const input = container.querySelector<HTMLInputElement>('input[aria-label="耳机 A数量"]')!;
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, '2');
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
  const button = Array.from(container.querySelectorAll('button')).find(el => el.textContent === '试算这款')!;
  act(() => button.click());
  expect(preview).toHaveBeenCalledWith('A', 2);
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale busy={false} onChoose={() => {}} onRefresh={() => {}} onPreview={preview} />));
  expect(Array.from(container.querySelectorAll('button')).find(el => el.textContent === '试算这款')!.disabled).toBe(true);
  act(() => root.unmount());
});

test.each([false, true])('a narrowed preview offers an active way back, english=%s', isEn => {
  const view = parseShoppingView({ ...raw, candidate_page_message_id: 11,
    blocks: [{ type: 'catalog', items: raw.blocks[0].items.slice(0, 1) }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const restore = jest.fn();
  const render = (stale: boolean) => act(() => root.render(
    <ShoppingPanel view={view} isEn={isEn} stale={stale} busy={false} onChoose={() => {}} onRefresh={() => {}}
      onCompare={jest.fn()} onRestoreCandidates={restore} />
  ));
  const back = () => Array.from(container.querySelectorAll('button')).find(button =>
    button.textContent === (isEn ? 'Back to candidates' : '返回候选列表'));
  render(false);
  expect(container.textContent).toContain(isEn ? 'Item estimate' : '单品试算');
  expect(container.textContent).not.toContain(isEn ? 'Compare selected items' : '比较所选商品');
  expect(container.querySelector('[data-shopping-bundle] button')?.textContent)
    .toBe(isEn ? 'Add to cart' : '加入购物车');
  act(() => back()!.click());
  expect(restore).toHaveBeenCalledTimes(1);
  render(true);
  expect(back()).toBeUndefined();
  act(() => root.unmount());
});

test('comparison requires two or three currently shown selections', () => {
  const view = parseShoppingView(raw)!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const compare = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onCompare={compare} />));
  const button = Array.from(container.querySelectorAll('button')).find(el => el.textContent!.includes('比较所选商品'))!;
  expect(button.disabled).toBe(true);
  const checks = container.querySelectorAll<HTMLInputElement>('input[type=checkbox]');
  act(() => { checks[0].click(); checks[1].click(); });
  expect(button.disabled).toBe(false);
  act(() => button.click());
  expect(compare).toHaveBeenCalledWith(['A', 'B']);
  act(() => root.unmount());
});

test.each([false, true])('comparison accepts a flagged item without implying it meets requirements, english=%s', isEn => {
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog', items: [
    raw.blocks[0].items[0],
    { ...raw.blocks[0].items[1], requirement_conflicts: [{ attribute: '连接', expected: '蓝牙', actual: '有线' }] },
  ] }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const compare = jest.fn();
  const preview = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false}
    onChoose={() => {}} onRefresh={() => {}} onCompare={compare} onPreview={preview} />));
  const good = container.querySelector('[data-shopping-item="A"]')!;
  const flagged = container.querySelector('[data-shopping-item="B"]')!;
  const chooseLabel = isEn ? 'Select for comparison' : '选择比较';
  const goodChoice = good.querySelector<HTMLInputElement>(`input[aria-label^="${chooseLabel}"]`)!;
  const flaggedChoice = flagged.querySelector<HTMLInputElement>(`input[aria-label^="${chooseLabel}"]`)!;
  expect(goodChoice.getAttribute('aria-label')).toContain(' A');
  expect(flaggedChoice.getAttribute('aria-label')).toContain(' B');
  expect(container.textContent).toContain(isEn ? 'Comparing does not mean they meet your requirements' : '比较不代表符合要求');
  act(() => { goodChoice.click(); flaggedChoice.click(); });
  const compareButton = [...container.querySelectorAll('button')].find(button => button.textContent?.includes(chooseLabel === '选择比较' ? '比较所选商品' : 'Compare selected items'))!;
  expect(compareButton.disabled).toBe(false);
  act(() => compareButton.click());
  expect(compare).toHaveBeenCalledWith(['A', 'B']);
  expect(good.querySelector('button')!.disabled).toBe(false);
  expect(flagged.querySelector('button')!.disabled).toBe(true);
  expect(flagged.textContent).toContain('蓝牙');
  expect(flagged.textContent).toContain('有线');
  act(() => (flagged.querySelector('[role="note"] input') as HTMLInputElement).click());
  act(() => flagged.querySelector('button')!.click());
  expect(preview).toHaveBeenCalledWith('B', 1);
  act(() => root.unmount());
});

test('replacement preview and application are explicit and stale snapshots cannot apply', () => {
  const cartBlock = { type: 'cart', cart: { lines: [{ sku_id: 'OLD', name: '旧耳机', quantity: 1 }] } };
  const view = parseShoppingView({ ...raw, stage: 'cart', blocks: [...raw.blocks, cartBlock] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const preview = jest.fn();
  const apply = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onPreviewReplacement={preview} onApplyReplacement={apply} />));
  const select = container.querySelector<HTMLSelectElement>('select[aria-label="用耳机 A替换购物车商品"]')!;
  act(() => { select.value = 'OLD'; select.dispatchEvent(new Event('change', { bubbles: true })); });
  const button = Array.from(container.querySelectorAll('button')).find(el => el.textContent === '预览替换')!;
  act(() => button.click());
  expect(preview).toHaveBeenCalledWith('OLD', 'A', 1);
  expect(apply).not.toHaveBeenCalled();
  const result = parseShoppingView({ ...raw, stage: 'cart', blocks: [...raw.blocks, cartBlock], replacement_preview: {
    old_sku_id: 'OLD', new_sku_id: 'A', old_name: '旧耳机', new_name: '耳机 A', quantity: 1,
    preview: { before_minor: 20000, delta_minor: 5000, after_minor: 25000, scope: 'unknown',
      remaining_minor: null, orderable: true, changes: [{ sku_id: 'OLD', before_qty: 1, after_qty: 0 }, { sku_id: 'A', before_qty: 0, after_qty: 1 }] },
  } })!;
  act(() => root.render(<ShoppingPanel view={result} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onPreviewReplacement={preview} onApplyReplacement={apply} />));
  expect(container.textContent).toContain('变化：+¥50.00');
  const applyButton = Array.from(container.querySelectorAll('button')).find(el => el.textContent === '确认替换')!;
  act(() => applyButton.click());
  expect(apply).toHaveBeenCalledTimes(1);
  act(() => root.render(<ShoppingPanel view={result} isEn={false} stale busy={false} onChoose={() => {}} onRefresh={() => {}} onPreviewReplacement={preview} onApplyReplacement={apply} />));
  expect(Array.from(container.querySelectorAll('button')).find(el => el.textContent === '确认替换')!.disabled).toBe(true);
  act(() => root.unmount());
});

test.each([false, true])('replacement budgets use full new line cost and preserve the cart, english=%s', isEn => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const apply = jest.fn();
  const cart = { type: 'cart', cart: { lines: [
    { sku_id: 'OLD', name: '旧商品', quantity: 2, subtotal_minor: 30000 },
    { sku_id: 'KEEP', name: '保留商品', quantity: 1, subtotal_minor: 40000 },
  ] } };
  const render = (scope: string, budget: number | null, remaining: number | null, current = budget, items = raw.blocks[0].items) => {
    const view = parseShoppingView({ ...raw, stage: 'cart', blocks: [{ type: 'catalog', items }, cart],
      shopping_context: { ...raw.shopping_context, budget_minor: current },
      replacement_preview: {
        old_sku_id: 'OLD', new_sku_id: 'A', old_name: '旧商品', new_name: '耳机 A', quantity: 2, budget_minor: budget,
        preview: { before_minor: 70000, delta_minor: 20000, after_minor: 90000, scope, remaining_minor: remaining,
          orderable: true, changes: [{ sku_id: 'OLD', before_qty: 2, after_qty: 0 }, { sku_id: 'A', before_qty: 0, after_qty: 2 }] },
      },
    })!;
    act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onApplyReplacement={apply} />));
    return container.querySelector<HTMLButtonElement>('[data-replacement-preview] button');
  };
  const text = () => container.querySelector('[data-replacement-preview]')?.textContent;
  expect(render('added', 30000, -20000)?.disabled).toBe(true);
  expect(text()).toContain(isEn ? 'New items over budget: ¥200.00' : '新增商品超出预算：¥200.00');
  expect(text()).toContain(isEn ? 'Replacement items: ¥500.00' : '替代商品合计：¥500.00');
  expect(render('added', 50000, 0)?.disabled).toBe(false);
  expect(render('cart', 50000, -40000)?.disabled).toBe(true);
  expect(text()).toContain(isEn ? 'Cart over budget: ¥400.00' : '整车超出预算：¥400.00');
  expect(render('unknown', 50000, null)?.disabled).toBe(true);
  expect(text()).toContain(isEn ? 'whether the budget applies' : '预算只包含新增商品');
  expect(render('unknown', 30000, null)?.disabled).toBe(true);
  expect(render('unknown', 90000, null)?.disabled).toBe(false);
  expect(render('unknown', null, null, 50000)?.disabled).toBe(true);
  expect(render('unknown', 90000, null, 90000, [])?.disabled).toBe(true);
  expect(render('added', 50000, 30000)).toBeNull();
  expect(apply).not.toHaveBeenCalled();
  act(() => root.unmount());
});

test.each([false, true])('replacement preview identifies both variants, english=%s', isEn => {
  const item = { ...raw.blocks[0].items[0], name: '同款耳机', attributes: { '颜色': '白色' } };
  const cartBlock = { type: 'cart', cart: { lines: [{ sku_id: 'OLD', name: '同款耳机', quantity: 1, attributes: { '颜色': '黑色' } }] } };
  const view = parseShoppingView({ ...raw, stage: 'cart', blocks: [{ type: 'catalog', items: [item] }, cartBlock], replacement_preview: {
    old_sku_id: 'OLD', new_sku_id: 'A', old_name: '同款耳机', new_name: '同款耳机', quantity: 1,
    preview: { before_minor: 20000, delta_minor: 5000, after_minor: 25000, scope: 'unknown',
      remaining_minor: null, orderable: true, changes: [] },
  } })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  expect(container.querySelector('[data-replacement-preview]')?.textContent).toContain(isEn ? '同款耳机 · Black → 同款耳机 · White × 1' : '同款耳机 · 黑色 → 同款耳机 · 白色 × 1');
  act(() => root.unmount());
});

test('an unadded combination can preview changing one item without adding it', () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const replace = jest.fn();
  const choose = jest.fn();
  act(() => root.render(<ShoppingPanel view={parseShoppingView(raw)!} isEn={false} stale={false} busy={false}
    onChoose={choose} onRefresh={() => {}} onPreviewBundleReplacement={replace} />));
  const oldItem = container.querySelector<HTMLSelectElement>('select[aria-label="方案1中要替换的商品"]')!;
  const newItem = container.querySelector<HTMLSelectElement>('select[aria-label="方案1的替代商品"]')!;
  act(() => { oldItem.value = 'A'; oldItem.dispatchEvent(new Event('change', { bubbles: true })); });
  act(() => { newItem.value = 'B'; newItem.dispatchEvent(new Event('change', { bubbles: true })); });
  const button = Array.from(container.querySelectorAll('button')).find(el => el.textContent === '方案中换一件')!;
  act(() => button.click());
  expect(replace).toHaveBeenCalledWith(0, 'A', 'B');
  expect(choose).not.toHaveBeenCalled();
  act(() => root.unmount());
});

test.each([false, true])('an unavailable combination explains how to recover (English: %s)', (isEn) => {
  const unavailable = { ...raw, bundles: [{ ...raw.bundles[0], lines: [{ ...raw.bundles[0].lines[0], orderable: false }] }] };
  const container = document.createElement('div');
  const root = createRoot(container);
  const refresh = jest.fn();
  act(() => root.render(<ShoppingPanel view={parseShoppingView(unavailable)!} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={refresh} />));
  const buttons = Array.from(container.querySelectorAll('button'));
  expect(buttons[0].disabled).toBe(true);
  expect(container.textContent).toContain(isEn ? 'Adjust the quantity or replace unavailable items' : '调整数量或替换当前不可用的商品');
  act(() => buttons[1].click());
  expect(refresh).toHaveBeenCalledWith('availability');
  act(() => root.unmount());
});

test('an existing cart is kept when adding a combination', () => {
  const withCart = { ...raw, stage: 'cart', blocks: [...raw.blocks, { type: 'cart', cart: { lines: [{ sku_id: 'OLD', quantity: 1 }] } }] };
  const container = document.createElement('div');
  const root = createRoot(container);
  const choose = jest.fn();
  act(() => root.render(<ShoppingPanel view={parseShoppingView(withCart)!} isEn={false} stale={false} busy={false} onChoose={choose} onRefresh={() => {}} />));
  const button = container.querySelector<HTMLButtonElement>('button')!;
  expect(button.disabled).toBe(false);
  expect(button.textContent).toBe('将此方案加入购物车');
  expect(container.textContent).toContain('保留购物车已有商品');
  act(() => button.click());
  expect(choose).toHaveBeenCalledWith(expect.objectContaining({ label: '方案 A' }), 0);
  act(() => root.unmount());
});

test.each([false, true])('shows cart totals and checks merged availability (English: %s)', (isEn) => {
  const withPreview = { ...raw, stage: 'cart', blocks: [...raw.blocks, { type: 'cart', cart: { lines: [{ sku_id: 'A', quantity: 2 }] } }],
    bundles: [{ ...raw.bundles[0], cart_preview: {
      before_minor: 50000, delta_minor: 25000, after_minor: 75000, scope: 'cart',
      remaining_minor: -35000, orderable: false, changes: [{ sku_id: 'A', before_qty: 2, after_qty: 3 }],
    } }] };
  const view = parseShoppingView(withPreview)!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const refresh = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={refresh} />));
  expect(container.textContent).toContain(isEn ? 'Existing cart: ¥500.00' : '原购物车：¥500.00');
  expect(container.textContent).toContain(isEn ? 'Estimated cart after adding: ¥750.00' : '合并后商品预估：¥750.00');
  expect(container.textContent).toContain(isEn ? 'Over budget: ¥350.00' : '超出预算：¥350.00');
  expect(container.textContent).toContain('2 → 3');
  expect(container.querySelector('button')!.disabled).toBe(true);
  act(() => Array.from(container.querySelectorAll('button'))[1].click());
  expect(refresh).toHaveBeenCalledWith('availability');
  act(() => root.unmount());
});

test('historical snapshots cannot activate a bundle and inconsistent totals are ignored', () => {
  const view = parseShoppingView(raw)!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn stale busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  expect(container.textContent).toContain('Previous snapshot');
  expect(container.querySelector('button')!.disabled).toBe(true);
  const broken = { ...raw, bundles: [{ ...raw.bundles[0], total_minor: 1 }] };
  expect(parseShoppingView(broken)?.bundles).toHaveLength(0);
  act(() => root.unmount());
});

test('a bundle based on previous needs stays visible but asks for recalculation', () => {
  const view = parseShoppingView({ ...raw, bundles_stale: true })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const refresh = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={refresh} />));
  const buttons = Array.from(container.querySelectorAll('button'));
  expect(buttons[0].disabled).toBe(true);
  expect(container.textContent).toContain('请重新核算后选择');
  act(() => buttons[1].click());
  expect(refresh).toHaveBeenCalledTimes(1);
  act(() => root.unmount());
});

test.each([false, true])('streamed bundle sends the chosen SKUs with the correct cart action (existing cart: %s)', async (hasCart) => {
  const originalFetch = globalThis.fetch;
  localStorage.clear();
  localStorage.setItem('portfolio-locale', 'zh');
  const scope = { session_id: 317, session_key: '11111111-1111-4111-8111-111111111111' };
  const sent: { message: string; shopping_action?: unknown }[] = [];
  const json = (value: unknown) => ({ ok: true, status: 200, json: async () => value }) as Response;
  globalThis.fetch = jest.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost');
    if (url.pathname === '/health') return json({ status: 'healthy' });
    if (url.pathname.endsWith('/guest/bootstrap')) return json({ visitor_id: '22222222-2222-4222-8222-222222222222', expires_at: '2099-01-01T00:00:00Z', session: { id: scope.session_id, session_key: scope.session_key } });
    if (url.pathname.endsWith('/guest/history')) return json({ ...scope, messages: [] });
    if (url.pathname.endsWith('/guest/chat/stream')) {
      sent.push(JSON.parse(String(init.body)));
      const ui = sent.length === 1 ? (hasCart ? { ...raw, stage: 'cart', blocks: [...raw.blocks, { type: 'cart', cart: { lines: [{ sku_id: 'OLD', quantity: 1 }] } }] } : raw) : { ...raw, stage: 'cart', blocks: [], shopping_context: null, bundles: [], comparison: null };
      const receipt = { message_id: sent.length, ...scope, status: 'completed', ui };
      const body = sent.length === 1 ? '这是建议。' : '购物车：耳机 A [A] × 1，小计 ¥250.00';
      const bytes = new TextEncoder().encode(`data: ${body}\n\nevent: completion\ndata: ${JSON.stringify(receipt)}\n\ndata: [DONE]\n\n`);
      return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: new NativeReadableStream({ start(controller) { controller.enqueue(bytes); controller.close(); } }) } as unknown as Response;
    }
    throw new Error(`Unexpected request ${url.pathname}`);
  });
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  try {
    await act(async () => root.render(<LanguageProvider><ChatInterfaceUpdated /></LanguageProvider>));
    const input = container.querySelector<HTMLInputElement>('input[aria-label="消息"]')!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, '帮我配一套');
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="发送消息"]')!.click());
    expect(container.querySelector('[data-shopping-panel]')?.textContent).toContain('方案 A');
    const button = Array.from(container.querySelectorAll('button')).find(el => el.textContent === '将此方案加入购物车')!;
    await act(async () => button.click());
    expect(sent).toHaveLength(2);
    expect(sent[1]).toEqual(expect.objectContaining({
      message: '将方案 1 加入购物车。',
      shopping_action: { action: 'add_bundle', purchase_id: raw.purchase_id, message_id: 1, version: 0, bundle_index: 0 },
    }));
    expect(container.querySelector('[data-shopping-panel]')?.textContent).toContain('历史快照');
    expect(Array.from(container.querySelectorAll<HTMLButtonElement>('[data-shopping-panel] button')).find(el => el.textContent === '将此方案加入购物车')?.disabled).toBe(true);
    expect(container.textContent).toContain('购物车：耳机 A [A] × 1');
  } finally {
    await act(async () => root.unmount());
    container.remove();
    globalThis.fetch = originalFetch;
  }
});

test('a later policy answer ages policy evidence but leaves the shopping choice usable', async () => {
  const originalFetch = globalThis.fetch;
  localStorage.clear();
  localStorage.setItem('portfolio-locale', 'zh');
  const scope = { session_id: 317, session_key: '11111111-1111-4111-8111-111111111111' };
  let turns = 0;
  const json = (value: unknown) => ({ ok: true, status: 200, json: async () => value }) as Response;
  globalThis.fetch = jest.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), 'http://localhost');
    if (url.pathname === '/health') return json({ status: 'healthy' });
    if (url.pathname.endsWith('/guest/bootstrap')) return json({ visitor_id: '22222222-2222-4222-8222-222222222222', expires_at: '2099-01-01T00:00:00Z', session: { id: scope.session_id, session_key: scope.session_key } });
    if (url.pathname.endsWith('/guest/history')) return json({ ...scope, messages: [] });
    if (url.pathname.endsWith('/guest/chat/stream')) {
      turns += 1;
      const ui = turns === 1 ? { ...raw, policy_checks: [{ sku_id: 'A', requirement: '可退货', status: 'met', source_type: 'faq', source_id: 'return', version_id: 'v1' }] } : undefined;
      const receipt = { message_id: turns, ...scope, status: 'completed', ...(ui ? { ui } : {}) };
      const citations = turns === 1 ? `event: citations\ndata: ${JSON.stringify({ citations: [{ source_type: 'faq', faq_id: 'return', version_id: 'v1', excerpt: '可退货', section_path: [], source_document_ids: [], source_version_ids: [], source_chunk_ids: [] }] })}\n\n` : '';
      const bytes = new TextEncoder().encode(`data: ${turns === 1 ? '这是建议。' : '新政策可能不同。'}\n\n${citations}event: completion\ndata: ${JSON.stringify(receipt)}\n\ndata: [DONE]\n\n`);
      return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: new NativeReadableStream({ start(controller) { controller.enqueue(bytes); controller.close(); } }) } as unknown as Response;
    }
    throw new Error(`Unexpected request ${url.pathname}`);
  });
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  try {
    await act(async () => root.render(<LanguageProvider><ChatInterfaceUpdated /></LanguageProvider>));
    const input = container.querySelector<HTMLInputElement>('input[aria-label="消息"]')!;
    const send = async (message: string) => {
      await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, message);
        input.dispatchEvent(new Event('input', { bubbles: true }));
      });
      await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="发送消息"]')!.click());
    };
    await send('选购并查询政策');
    expect(container.textContent).toContain('耳机 A · 有依据符合');
    await send('现在政策有变化吗');
    expect(container.textContent).toContain('耳机 A · 上次核验符合');
    expect(container.textContent).toContain('决定前请先核实当前政策');
    const add = Array.from(container.querySelectorAll<HTMLButtonElement>('button')).find(button => button.textContent === '将此方案加入购物车')!;
    expect(add.disabled).toBe(false);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    globalThis.fetch = originalFetch;
  }
});

test.each([false, true])('required policy gates add and replace, english=%s', isEn => {
  const citation = { source_type: 'faq' as const, faq_id: 'return', version_id: 'v1', excerpt: 'item policy', section_path: [], source_document_ids: [], source_version_ids: [], source_chunk_ids: [] };
  const product = { ...raw, shopping_context: { ...raw.shopping_context, policy_requirement: '可退货' },
    policy_checks: [{ sku_id: 'A', requirement: '可退货', status: 'unknown' }],
    replacement_preview: { old_sku_id: 'OLD', new_sku_id: 'A', old_name: '旧耳机', new_name: '耳机 A', quantity: 1,
      preview: { before_minor: 20000, delta_minor: 5000, after_minor: 25000, scope: 'unknown',
        remaining_minor: null, orderable: true, changes: [{ sku_id: 'OLD', before_qty: 1, after_qty: 0 }, { sku_id: 'A', before_qty: 0, after_qty: 1 }] } },
  };
  const container = document.createElement('div');
  const root = createRoot(container);
  const onChoose = jest.fn();
  const onApplyReplacement = jest.fn();
  const render = (payload: typeof product, citations = [citation]) => act(() => root.render(<ShoppingPanel
    view={parseShoppingView(payload)!} isEn={isEn} stale={false} busy={false} citations={citations}
    onChoose={onChoose} onRefresh={() => {}} onApplyReplacement={onApplyReplacement} />));
  const buttons = () => Array.from(container.querySelectorAll<HTMLButtonElement>('button'));
  const add = () => buttons().find(button => button.textContent === (isEn ? 'Add this combination to cart' : '将此方案加入购物车'))!;
  const apply = () => buttons().find(button => button.textContent === (isEn ? 'Apply replacement' : '确认替换'))!;
  try {
    render(product);
    expect(add().disabled).toBe(true);
    expect(apply().disabled).toBe(true);
    expect(container.textContent).toContain(isEn ? 'First verify' : '请先核实商品');
    const evidence = { sku_id: 'A', requirement: '可退货', status: 'excluded', source_type: 'faq', source_id: 'return', version_id: 'v1' };
    render({ ...product, policy_checks: [evidence] });
    expect(add().disabled).toBe(true);
    expect(apply().disabled).toBe(true);
    render({ ...product, policy_checks: [{ ...evidence, status: 'met' }] }, []);
    expect(add().disabled).toBe(true);
    expect(apply().disabled).toBe(true);
    render({ ...product, policy_checks: [{ ...evidence, status: 'met' }] });
    expect(add().disabled).toBe(false);
    expect(apply().disabled).toBe(false);
    act(() => add().click());
    act(() => apply().click());
    expect(onChoose).toHaveBeenCalledTimes(1);
    expect(onApplyReplacement).toHaveBeenCalledTimes(1);
    render({ ...product, shopping_context: { ...raw.shopping_context, policy_requirement: '' } });
    expect(add().disabled).toBe(false);
    expect(apply().disabled).toBe(false);
  } finally {
    act(() => root.unmount());
  }
});

test('a validated bundle retains its original server position when earlier options are invalid', () => {
  const brokenFirst = { ...raw.bundles[0], total_minor: 1 };
  const view = parseShoppingView({ ...raw, bundles: [brokenFirst, raw.bundles[0]] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const choose = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={choose} onRefresh={() => {}} />));
  act(() => container.querySelector('button')!.click());
  expect(choose).toHaveBeenCalledWith(view.bundles[0], 1);
  act(() => root.unmount());
});

test('an available but over-budget combination requires a budget or product change', () => {
  const view = parseShoppingView({ ...raw, bundles: [{ ...raw.bundles[0], cart_preview: {
    before_minor: 50000, delta_minor: 25000, after_minor: 75000, scope: 'cart',
    remaining_minor: -35000, orderable: true, changes: [{ sku_id: 'A', before_qty: 2, after_qty: 3 }],
  } }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const choose = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={choose} onRefresh={() => {}} />));
  const add = Array.from(container.querySelectorAll('button')).find(button => button.textContent === '将此方案加入购物车')!;
  expect(add.disabled).toBe(true);
  expect(container.textContent).toContain('请先调整预算或商品');
  act(() => add.click());
  expect(choose).not.toHaveBeenCalled();
  act(() => root.unmount());
});

test.each([false, true])('an empty cart gives the same remaining budget under either scope, english=%s', isEn => {
  const view = parseShoppingView({ ...raw, bundles: [{ ...raw.bundles[0], cart_preview: {
    before_minor: 0, delta_minor: 25000, after_minor: 25000, scope: 'unknown',
    remaining_minor: null, orderable: true, changes: [{ sku_id: 'A', before_qty: 0, after_qty: 1 }],
  } }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  const cart = container.querySelector('[data-cart-preview]')!;
  expect(cart.textContent).toContain(isEn ? 'Budget remaining: ¥150.00' : '预算剩余：¥150.00');
  expect(cart.textContent).not.toContain(isEn ? 'Not yet confirmed' : '待确认');
  act(() => root.unmount());
});

test('an ambiguous budget scope asks for clarification before adding', () => {
  const view = parseShoppingView({ ...raw, bundles: [{ ...raw.bundles[0], cart_preview: {
    before_minor: 50000, delta_minor: 25000, after_minor: 75000, scope: 'unknown',
    remaining_minor: null, orderable: true, changes: [{ sku_id: 'A', before_qty: 2, after_qty: 3 }],
  } }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  const add = Array.from(container.querySelectorAll('button')).find(button => button.textContent === '将此方案加入购物车')!;
  expect(add.disabled).toBe(true);
  expect(container.textContent).toContain('请告诉助手预算只包含新增商品，还是包含整个购物车');
  act(() => root.unmount());
});

test('cart displays variant and subtotal with a checkout action', () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const cart = { ...raw, stage: 'cart', blocks: [{ type: 'cart', cart: { lines: [
    { sku_id: 'A', name: '耳机', quantity: 1, subtotal_minor: 21200, attributes: { '颜色': '黑色' } },
    { sku_id: 'B', name: '耳机', quantity: 1, subtotal_minor: 21200, attributes: { '颜色': '白色' } },
  ] } }] };
  const checkout = jest.fn();
  act(() => root.render(<ShoppingPanel view={parseShoppingView(cart)!} isEn={false} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onCheckout={checkout} />));
  expect(container.textContent).toContain('耳机 · 黑色');
  expect(container.textContent).toContain('耳机 · 白色');
  expect(container.textContent).toContain('小计：¥424.00');
  const button = Array.from(container.querySelectorAll('button')).find(element => element.textContent === '去结算')!;
  act(() => button.click());
  expect(checkout).toHaveBeenCalledTimes(1);
  act(() => root.unmount());
});


test.each([
  [false, '也可以继续询问其他型号、颜色或规格。'],
  [true, 'You can also ask about other models, colors, or specifications.'],
])('shows a localized hint for exploring other options, english=%s', (isEn, hint) => {
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={parseShoppingView(raw)!} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  expect(container.textContent).toContain(hint);
  act(() => root.unmount());
});

// Visitor journey regression: review consent is scoped to a specific action and option.
test('a preview check cannot select an add or replacement acknowledgement', () => {
  const flagged = { ...raw.blocks[0].items[0], requirement_conflicts: [{ attribute: '连接', expected: '有线', actual: '蓝牙' }] };
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog', items: [flagged] }],
    bundles: [raw.bundles[0], { ...raw.bundles[0], label: '方案 B' }],
    replacement_preview: { old_sku_id: 'OLD', new_sku_id: 'A', old_name: '旧商品', new_name: '耳机 A', quantity: 1,
      preview: { before_minor: 20000, delta_minor: 5000, after_minor: 25000, scope: 'unknown',
        remaining_minor: null, orderable: true, changes: [{ sku_id: 'OLD', before_qty: 1, after_qty: 0 }, { sku_id: 'A', before_qty: 0, after_qty: 1 }] } },
  })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  const choose = jest.fn(), replace = jest.fn();
  act(() => root.render(<ShoppingPanel view={view} isEn={false} stale={false} busy={false} onChoose={choose} onApplyReplacement={replace} onRefresh={() => {}} onPreview={() => {}} />));
  const preview = container.querySelector<HTMLInputElement>('[data-shopping-item] [role="note"] input')!;
  const checks = container.querySelectorAll<HTMLInputElement>('[data-shopping-bundle] input[type=checkbox]');
  const add = container.querySelectorAll<HTMLButtonElement>('[data-shopping-bundle] button');
  const apply = container.querySelector<HTMLButtonElement>('[data-replacement-preview] button')!;
  act(() => preview.click());
  expect(checks[0].checked).toBe(false);
  expect(add[0].disabled).toBe(true);
  expect(apply.disabled).toBe(true);
  act(() => checks[0].click());
  expect(add[0].disabled).toBe(false);
  expect(checks[1].checked).toBe(false);
  expect(add[1].disabled).toBe(true);
  expect(apply.disabled).toBe(true);
  act(() => container.querySelector<HTMLInputElement>('[data-replacement-preview] input')!.click());
  expect(apply.disabled).toBe(false);
  expect(choose).not.toHaveBeenCalled();
  expect(replace).not.toHaveBeenCalled();
  act(() => root.unmount());
});

test('mapped attributes, unsupported facts and conflicts stay distinct in the original comparison order', () => {
  const condition = { attribute: '连接', allowed_values: ['蓝牙'], evidence: '必须蓝牙', expected: '蓝牙' };
  const items = [
    { ...raw.blocks[0].items[1], requirement_conditions: [condition], requirement_conflicts: [{ attribute: '连接', expected: '蓝牙', actual: '有线' }] },
    { ...raw.blocks[0].items[0], requirement_conditions: [condition] },
    { ...raw.blocks[0].items[0], sku_id: 'C', attributes: { 颜色: '白色' }, requirement_conditions: [condition] },
    { ...raw.blocks[0].items[0], sku_id: 'D', requirement_conditions: [{ ...condition, scope_sku_id: 'A' }] },
  ];
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog', items }],
    shopping_context: { fields: { must_have: { value: '蓝牙', source: 'explicit', evidence: '必须蓝牙' } } },
  })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} onCompare={() => {}} />));
  const cards = [...container.querySelectorAll<HTMLElement>('[data-shopping-item]')];
  expect(cards.map(item => item.dataset.shoppingItem)).toEqual(['B', 'A', 'C', 'D']);
  expect(cards.map(item => item.dataset.requirementState)).toEqual(['conflict', 'matched-attributes', 'unverified', 'unverified']);
  expect(cards[0].querySelector<HTMLInputElement>('input[aria-label^="Select for comparison"]')!.disabled).toBe(false);
  expect(cards[1].textContent).toContain('Connectivity: Bluetooth');
  expect(cards[2].textContent).toContain('Color:White');
  act(() => root.unmount());
});

test.each([false, true])('distinguishes compared SKUs from other candidates without changing positions, english=%s', isEn => {
  const [first, second] = raw.blocks[0].items;
  const other = { ...first, name: '耳机 C', sku_id: 'C' };
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog', items: [first, other, second] }] })!;
  const container = document.createElement('div');
  const root = createRoot(container);
  act(() => root.render(<ShoppingPanel view={view} isEn={isEn} stale={false} busy={false} onChoose={() => {}} onRefresh={() => {}} />));
  const cards = Array.from(container.querySelectorAll('[data-shopping-item]'));
  expect(cards.map(card => card.getAttribute('data-shopping-item'))).toEqual(['A', 'C', 'B']);
  expect(cards[0].textContent).toContain(isEn ? 'In this comparison · 2 in stock' : '本次比价 · 可售 2 件');
  expect(cards[1].textContent).toContain(isEn ? 'Other candidate' : '其他候选');
  expect(cards[2].textContent).toContain(isEn ? 'In this comparison · 1 in stock' : '本次比价 · 可售 1 件');
  act(() => root.unmount());
});

test('only visible product titles generate impressions and only known ranking facts render', async () => {
  const old = window.IntersectionObserver;
  const visible = jest.fn().mockResolvedValue(undefined);
  const titles: Element[] = [];
  let notify!: IntersectionObserverCallback;
  class Observer {
    constructor(callback: IntersectionObserverCallback) { notify = callback; }
    observe(element: Element) { titles.push(element); }
    disconnect() { titles.length = 0; }
  }
  window.IntersectionObserver = Observer as unknown as typeof IntersectionObserver;
  const container = document.createElement('div');
  const root = createRoot(container);
  const view = parseShoppingView({ ...raw, blocks: [{ type: 'catalog',
    items: raw.blocks[0].items.map(item => ({ ...item, ranking_signals: ['exact', 'unknown', 'budget'] })),
  }] })!;
  const emit = (ratio: number, target = titles[0]) => notify([{
    target, intersectionRatio: ratio, isIntersecting: ratio > 0,
  } as IntersectionObserverEntry], {} as IntersectionObserver);
  try {
    const render = (stale: boolean) => act(() => root.render(
      <ShoppingPanel view={view} isEn={false} stale={stale} busy={false}
        onView={visible} onChoose={jest.fn()} onRefresh={jest.fn()} />
    ));
    render(false);
    expect(container.querySelector('[data-ranking]')?.textContent).toBe('匹配依据 · 名称或编号一致 · 预算内');
    const bundleTitle = container.querySelector('[data-shopping-bundle] [data-view-sku="A"]')!;
    expect(titles).toContain(bundleTitle);
    emit(0.49);
    expect(visible).not.toHaveBeenCalled();
    emit(0.5, bundleTitle);
    emit(1);
    expect(visible).toHaveBeenCalledTimes(1);
    expect(visible).toHaveBeenCalledWith(['A']);
    render(true);
    expect(titles.length).toBe(0);
    expect(container.querySelector('[data-ranking]')).toBeNull();
  } finally {
    act(() => root.unmount());
    window.IntersectionObserver = old;
  }
});

test('compares actual shortlisted prices and refresh rates only on a current snapshot', () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const view = parseShoppingView({...raw, bundles: [], shopping_context: {...raw.shopping_context, budget_minor:40000},
    blocks:[{type:'catalog',items:raw.blocks[0].items.map((item,i)=>({...item,category_id:'monitor',
      unit_price_minor:i?25000:30000,attributes:{刷新率:i?'60Hz':'144Hz'},
      need_checks:[{category_id:'monitor',attribute:'刷新率',kind:'purpose',evidence:'打游戏',preferred:['144Hz'],avoid:[],actual:i?'60Hz':'144Hz',basis:'semantic',status:i?'unknown':'matched'}]
    }))}]})!;
  const show=(stale:boolean)=>act(()=>root.render(<ShoppingPanel view={view} isEn={false} stale={stale} busy={false} onChoose={jest.fn()} onRefresh={jest.fn()}/>));
  show(false);
  const copy=container.querySelector('[data-tradeoff]')?.textContent;
  expect(copy).toContain('省 ¥50.00');
  expect(copy).toContain('144Hz');
  expect(copy).toContain('60Hz');
  show(true);
  expect(container.querySelector('[data-tradeoff]')).toBeNull();
  act(()=>root.unmount());
});

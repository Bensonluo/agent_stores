/** RichText renders the assistant reply markdown subset without an HTML surface. */
import { act, StrictMode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { RichText } from '@/components/RichText';
import { ShoppingReply } from '@/components/ShoppingReply';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

let root: Root | undefined;
let container: HTMLDivElement;

function render(text: string): void {
  container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => {
    root!.render(
      <StrictMode>
        <RichText text={text} />
      </StrictMode>
    );
  });
}

beforeEach(() => {
  root = undefined;
});

afterEach(() => {
  if (root) {
    act(() => root!.unmount());
  }
  container.remove();
});

describe('RichText', () => {
  it('renders **bold** spans as <strong> without the asterisks', () => {
    render('My pick: **Hengrui Nova N0001** at **¥212**.');
    const strongs = Array.from(container.querySelectorAll('strong'));
    expect(strongs.map((node) => node.textContent)).toEqual(['Hengrui Nova N0001', '¥212']);
    expect(container.textContent).toContain('My pick: Hengrui Nova N0001 at ¥212.');
    expect(container.textContent).not.toContain('**');
  });

  it('groups consecutive - / • lines into a single list', () => {
    render('Options:\n- **Nova N0001** — ¥212\n- Vertex V0003 — ¥240\n• Third option');
    const lists = container.querySelectorAll('ul');
    expect(lists).toHaveLength(1);
    const items = Array.from(lists[0].querySelectorAll('li'));
    expect(items).toHaveLength(3);
    expect(items[0].textContent).toBe('Nova N0001 — ¥212');
    expect(items[0].querySelector('strong')).not.toBeNull();
    expect(items[2].textContent).toBe('Third option');
  });

  it('splits paragraphs on blank lines and preserves inner line breaks', () => {
    render('Line one\nLine two\n\nSecond paragraph');
    const paras = container.querySelectorAll('p');
    expect(paras).toHaveLength(2);
    expect(paras[0].textContent).toBe('Line one\nLine two');
    expect(paras[1].textContent).toBe('Second paragraph');
  });

  it('leaves a stray unbalanced ** as literal text', () => {
    render('Price **¥212 and rising');
    expect(container.querySelector('strong')).toBeNull();
    expect(container.textContent).toContain('Price **¥212 and rising');
  });

  it('never interprets HTML-looking content as markup', () => {
    render('Try <img src=x onerror=alert(1)> and <script>alert(2)</script>');
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('script')).toBeNull();
    expect(container.textContent).toContain('<img src=x onerror=alert(1)>');
  });

  it('renders an empty string as an empty container', () => {
    render('');
    expect(container.textContent).toBe('');
    expect(container.querySelectorAll('p, ul')).toHaveLength(0);
  });

  it('renders a comparison table with bold values and a scrollable container', () => {
    render('对比：\n\n| 项目 | Option A | Option B |\n| --- | :---: | ---: |\n| 价格 | **¥214** | ¥225 |\n| 特点 | 有线\\|无线 | 蓝牙 |\n\n小结');
    const table = container.querySelector('table')!;
    expect(table).not.toBeNull();
    expect(table.parentElement?.className).toContain('overflow-x-auto');
    expect(Array.from(table.querySelectorAll('th')).map(node => node.textContent)).toEqual(['项目', 'Option A', 'Option B']);
    expect(Array.from(table.querySelectorAll('td')).map(node => node.textContent)).toEqual(['价格', '¥214', '¥225', '特点', '有线|无线', '蓝牙']);
    expect(table.querySelector('strong')?.textContent).toBe('¥214');
    expect(container.querySelectorAll('p')).toHaveLength(2);
  });

  it('handles tables without leading or trailing pipes', () => {
    render('Model | Price\n--- | ---\nNova | ¥214');
    expect(container.querySelectorAll('td')).toHaveLength(2);
    expect(container.querySelector('td')?.textContent).toBe('Nova');
  });

  it('leaves invalid or incomplete tables as text', () => {
    render('| Model | Price |\n| -- | --- |\n| Nova | ¥214 |');
    expect(container.querySelector('table')).toBeNull();
    expect(container.textContent).toContain('| -- | --- |');
  });

  it('treats incomplete rows as text and never interprets HTML in cells', () => {
    render('| Model | Price |\n| --- | --- |\n| <img src=x> | ¥214 |\n| incomplete |');
    expect(container.querySelectorAll('td')).toHaveLength(2);
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('td')?.textContent).toBe('<img src=x>');
    expect(container.querySelector('p')?.textContent).toBe('| incomplete |');
  });

  it('renders mixed shopping and policy replies when catalog details are collapsed', () => {
    const text = '推荐两款：\n| 项目 | 黑色 | 白色 |\n| --- | --- | --- |\n| 价格 | ¥214 | ¥225 |\n商品：\n1. 耳机 [SKU-1] ¥214\n2. 耳机 [SKU-2] ¥225\n售后政策：签收后7天内可申请退货。';
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
    act(() => root!.render(<ShoppingReply text={text} hasItems isEn={false} />));
    expect(container.querySelectorAll('table td')).toHaveLength(3);
    expect(container.querySelector('details')?.textContent).toContain('SKU-1');
    expect(container.textContent).toContain('售后政策：签收后7天内可申请退货。');
  });

  it('keeps text visible as a streamed table becomes complete', () => {
    const prefix = '推荐：\n| 规格 | 型号 |\n| --- | --';
    render(prefix);
    expect(container.querySelector('table')).toBeNull();
    expect(container.textContent).toContain('| --- | --');
    act(() => root!.render(<RichText text={prefix + '- |\n| 颜色 | 蓝'} />));
    expect(container.querySelector('table')).not.toBeNull();
    expect(container.textContent).toContain('蓝');
    act(() => root!.render(<RichText text={prefix + '- |\n| 颜色 | 蓝\\|白 |\n\n售后政策：请先核实。'} />));
    expect(Array.from(container.querySelectorAll('td')).map(node => node.textContent)).toEqual(['颜色', '蓝|白']);
    expect(container.textContent).toContain('售后政策：请先核实。');
  });
});

// Visitor journey regression: entries must stack even when the message body is flex.
test('policy text, collapsed catalog and table share one width-constrained answer', () => {
  const text = 'Before\n商品：\n1. Item [SKU-A] ¥25\n|Model|Price|\n|---|---|\n|A|¥25|\nAfter';
  container = document.createElement('div');
  root = createRoot(container);
  act(() => root!.render(<ShoppingReply text={text} hasItems isEn />));
  const answer = container.querySelector<HTMLElement>('[data-shopping-reply]')!;
  expect(container.children).toHaveLength(1);
  expect(answer.classList.contains('min-w-0')).toBe(true);
  expect(answer.querySelector('details')).not.toBeNull();
  expect(answer.querySelector('table')?.parentElement?.classList.contains('overflow-x-auto')).toBe(true);
  expect(answer.textContent).toContain('After');
});

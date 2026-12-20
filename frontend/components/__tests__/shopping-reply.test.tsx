import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ShoppingReply } from '../ShoppingReply';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

test('collapses catalog rows while preserving recommendations and policy answers', () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const text = '推荐耳机\n商品：\n1. 耳机 [SKU-1] 颜色:黑色 ¥100\n2. 耳机 [SKU-2] 颜色:白色 ¥100\n售后政策：暂不支持拆封退货';
  act(() => root.render(<ShoppingReply text={text} hasItems isEn={false} />));
  expect(container.querySelector('details')?.textContent).toContain('SKU-1');
  expect(container.textContent).toContain('售后政策：暂不支持拆封退货');
  expect(container.textContent).toContain('推荐耳机');
  act(() => root.unmount());
});

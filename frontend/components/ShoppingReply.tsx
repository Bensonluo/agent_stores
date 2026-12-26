'use client';

import { RichText } from './RichText';

/** Collapse catalog rows that are already displayed in the product cards. */
export function ShoppingReply({ text, hasItems, isEn }: { text: string; hasItems: boolean; isEn: boolean }) {
  if (!hasItems) return <RichText text={text} />;
  const lines = text.split('\n');
  const start = lines.findIndex(line => line.trim() === '商品：' || line.trim() === 'Products:');
  if (start < 0) return <RichText text={text} />;
  let end = start + 1;
  while (end < lines.length && /^\d+\. .+\[[^\]]+\]/.test(lines[end])) end++;
  if (end === start + 1) return <RichText text={text} />;
  const before = lines.slice(0, start).join('\n');
  const after = lines.slice(end).join('\n');
  return <div data-shopping-reply className="min-w-0 w-full space-y-2 [overflow-wrap:anywhere]">
    {before && <RichText text={before} />}
    <details className="mt-2 text-xs text-muted-foreground">
      <summary className="cursor-pointer">{isEn ? 'Product details in reply' : '展开商品明细'}</summary>
      <RichText text={lines.slice(start, end).join('\n')} />
    </details>
    {after && <RichText text={after} />}
  </div>;
}

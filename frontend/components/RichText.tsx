/**
 * Minimal markdown-subset renderer for assistant replies.
 *
 * Covers the constrained markup the backend emits in chat replies:
 * `**bold**` inline spans, `- ` / `• ` bullet lines, tables, and paragraphs
 * separated by blank lines. Everything renders through React text
 * nodes, so there is no HTML injection surface.
 */

import { useMemo, type ReactNode } from 'react';

type Block = { kind: 'para'; text: string } | { kind: 'list'; items: string[] }
  | { kind: 'table'; header: string[]; rows: string[][] };

const LIST_LINE = /^(?:[-•])\s+/;
const BOLD = /\*\*([^*]+)\*\*/;

// Recognize only pipe tables with a valid delimiter row. Escaped pipes are
// literal cell content; malformed or incomplete lines remain ordinary text.
function tableCells(line: string): string[] | null {
  let value = line.trim();
  if (!value.includes('|')) return null;
  if (value.startsWith('|')) value = value.slice(1);
  if (/(?<!\\)\|$/.test(value)) value = value.slice(0, -1);
  const cells: string[] = [];
  let cell = '';
  for (let i = 0; i < value.length; i++) {
    if (value[i] === '\\' && value[i + 1] === '|') {
      cell += '|';
      i++;
    } else if (value[i] === '|') {
      cells.push(cell.trim());
      cell = '';
    } else {
      cell += value[i];
    }
  }
  cells.push(cell.trim());
  return cells;
}

function parseBlocks(source: string): Block[] {
  const blocks: Block[] = [];
  let para: string[] = [];
  let list: string[] = [];

  const flushPara = () => {
    if (para.length > 0) {
      blocks.push({ kind: 'para', text: para.join('\n') });
      para = [];
    }
  };
  const flushList = () => {
    if (list.length > 0) {
      blocks.push({ kind: 'list', items: list });
      list = [];
    }
  };

  const lines = source.split('\n');
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index].trimEnd();
    const header = tableCells(line);
    const separator = index + 1 < lines.length ? tableCells(lines[index + 1]) : null;
    if (header && header.length > 1 && separator && separator.length === header.length
        && separator.every(cell => /^:?-{3,}:?$/.test(cell))) {
      flushPara();
      flushList();
      const rows: string[][] = [];
      index++;
      while (index + 1 < lines.length) {
        const row = tableCells(lines[index + 1]);
        if (!row || row.length !== header.length) break;
        rows.push(row);
        index++;
      }
      blocks.push({ kind: 'table', header, rows });
      continue;
    }
    if (LIST_LINE.test(line.trimStart())) {
      flushPara();
      list.push(line.trimStart().replace(LIST_LINE, ''));
    } else if (line.trim() === '') {
      flushPara();
      flushList();
    } else {
      flushList();
      para.push(line);
    }
  }
  flushPara();
  flushList();
  return blocks;
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  // split() with a capturing group interleaves plain and bold parts
  // at even/odd indices.
  return text.split(BOLD).map((part, index) =>
    index % 2 === 1 ? <strong key={`${keyPrefix}-b${index}`}>{part}</strong> : part
  );
}

export function RichText({ text, className }: { text: string; className?: string }) {
  const blocks = useMemo(() => parseBlocks(text), [text]);
  return (
    <div className={`min-w-0 max-w-full [overflow-wrap:anywhere] ${className ?? 'text-sm'}`}>
      {blocks.map((block, index) =>
        block.kind === 'table' ? (
          <div key={`t${index}`} className="my-2 min-w-0 max-w-full overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead><tr>{block.header.map((cell, col) => (
                <th key={col} scope="col" className="min-w-20 max-w-64 border px-2 py-1 align-top">{renderInline(cell, `h${index}-${col}`)}</th>
              ))}</tr></thead>
              <tbody>{block.rows.map((row, rowIndex) => (
                <tr key={rowIndex}>{row.map((cell, col) => (
                  <td key={col} className="min-w-20 max-w-64 border px-2 py-1 align-top">{renderInline(cell, `c${index}-${rowIndex}-${col}`)}</td>
                ))}</tr>
              ))}</tbody>
            </table>
          </div>
        ) : block.kind === 'list' ? (
          <ul
            key={`l${index}`}
            className="my-1 list-disc space-y-1 pl-5 first:mt-0 last:mb-0"
          >
            {block.items.map((item, itemIndex) => (
              <li key={`l${index}-${itemIndex}`}>
                {renderInline(item, `i${index}-${itemIndex}`)}
              </li>
            ))}
          </ul>
        ) : (
          <p key={`p${index}`} className="my-1 whitespace-pre-wrap first:mt-0 last:mb-0">
            {renderInline(block.text, `p${index}`)}
          </p>
        )
      )}
    </div>
  );
}

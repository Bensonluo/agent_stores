'use client';

import type { SourceCitation } from '@/lib/api';

export interface PolicyCheckDisplay {
  sku_id: string;
  requirement: string;
  status: 'met' | 'excluded' | 'unknown';
  source_type?: 'faq' | 'document';
  source_id?: string;
  version_id?: string;
}

export function hasPolicyCitation(check: PolicyCheckDisplay, citations: SourceCitation[]): boolean {
  return Boolean(check.source_id && check.version_id &&
    citations.some(c => c.excerpt.trim() && c.source_type === check.source_type && c.version_id === check.version_id &&
      (c.source_type === 'faq' ? c.faq_id : c.document_id) === check.source_id));
}

export function PolicyChecks({ checks, items, isEn, stale, citations = [] }: {
  checks: PolicyCheckDisplay[];
  items: { sku_id: string; name: string }[];
  isEn: boolean;
  stale: boolean;
  citations?: SourceCitation[];
}) {
  if (!checks.length) return null;
  return <section aria-label={isEn ? 'Policy eligibility' : '政策适用情况'} className="space-y-1 rounded-md border border-border p-2 text-xs">
    <h4 className="font-medium">{isEn ? 'Policy requirement' : '政策条件'}</h4>
    <p>{checks[0].requirement}</p>
    {stale && <p className="text-muted-foreground">{isEn ? 'Previous snapshot; verify the current policy before deciding.' : '历史快照，决定前请先核实当前政策。'}</p>}
    <ul>{checks.map(check => {
      const name = items.find(item => item.sku_id === check.sku_id)?.name ?? check.sku_id;
      const matched = hasPolicyCitation(check, citations);
      const verdict = check.status !== 'unknown' && matched ? check.status : 'unknown';
      const status = verdict === 'met' ? (stale ? (isEn ? 'Previously supported' : '上次核验符合') : (isEn ? 'Supported by evidence' : '有依据符合')) :
        verdict === 'excluded' ? (stale ? (isEn ? 'Previously ineligible' : '上次核验不符合') : (isEn ? 'Not eligible' : '不符合')) :
        (isEn ? 'Not verified' : '未核实');
      return <li key={check.sku_id}>{name} · {status}
        {verdict !== 'unknown' && <span className="text-muted-foreground">{isEn ? ' · See sources in this answer' : ' · 依据见本轮引用'}</span>}
      </li>;
    })}</ul>
    {checks.some(check => check.status === 'unknown' || !hasPolicyCitation(check, citations)) && <p className="text-muted-foreground">{isEn ? 'Unknown items cannot be confirmed to meet this condition.' : '未核实的商品不能确认满足该条件。'}</p>}
  </section>;
}

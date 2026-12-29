'use client';

import { rankLabels } from '@/lib/shopping-ui';
import { useProductViews } from '@/lib/use-product-views';
import type { CartPreview, FitHint, ShoppingBundle, ShoppingBundleLine, ShoppingItem, ShoppingView } from '@/lib/shopping-ui';
import type { SourceCitation } from '@/lib/api';
import { hasPolicyCitation, PolicyChecks } from './PolicyChecks';
import { useId, useState } from 'react';
import { attributeLabel, attributeValue, productVariant, sellerLabel, sellerSubtotals } from '@/lib/product-variant';

const labels = {
  goal: ['购买目的', 'Goal'], budget: ['预算', 'Budget'], budget_scope: ['预算范围', 'Budget scope'], must_have: ['必要条件', 'Must have'],
  preferences: ['偏好', 'Preferences'], open_questions: ['待确认', 'To clarify'],
} as const;
const price = (value: number) => `¥${(value / 100).toFixed(2)}`;
const sellerFields = new Set(['商户', '店铺']);
const scopeLabel = (scope: string, isEn: boolean) =>
  scope === 'added' ? (isEn ? 'New items' : '仅新增商品') :
  scope === 'cart' ? (isEn ? 'Entire cart' : '整个购物车') :
  (isEn ? 'Not yet confirmed' : '待确认');

function budgetIssue(budget: number | null, added: number | null, preview?: CartPreview | null) {
  if (added === null) return 'stale';
  if (budget === null || !preview) return null;
  if (preview.scope === 'unknown') {
    if ((added > budget) !== (preview.after_minor > budget)) return 'scope';
    return added > budget ? 'over' : null;
  }
  return (preview.scope === 'cart' ? preview.after_minor : added) > budget ? 'over' : null;
}

function BundleSellers({ bundle, isEn }: { bundle: ShoppingBundle; isEn: boolean }) {
  const sellers = sellerSubtotals(bundle.lines);
  if (sellers.size < 2) return null;
  return <div data-bundle-sellers className="mt-2 space-y-1 border-t pt-2 text-xs">
    <p className="font-medium">{isEn ? 'Estimated subtotals by seller' : '按店铺预估小计'}</p>
    {Array.from(sellers, ([id, { label, amount }]) => <div key={id} className="flex justify-between gap-2">
      <span className="min-w-0 break-words">{label}</span><span>{price(amount)}</span>
    </div>)}
  </div>;
}

function BudgetBalance({ bundle, isEn }: { bundle: ShoppingBundle; isEn: boolean }) {
  const preview = bundle.cart_preview;
  if (!preview || bundle.budget_minor === null) return null;
  // A budget scope matters only when the two possible totals differ.
  const sameTotal = preview.after_minor === bundle.total_minor;
  const remaining = sameTotal ? bundle.budget_minor - bundle.total_minor : preview.remaining_minor;
  return <>
    {(!sameTotal || preview.scope !== 'unknown') &&
      <p>{isEn ? 'Budget scope: ' : '预算范围：'}{scopeLabel(preview.scope, isEn)}</p>}
    {remaining !== null && <p>{remaining >= 0 ? (isEn ? 'Budget remaining: ' : '预算剩余：') : (isEn ? 'Over budget: ' : '超出预算：')}{price(Math.abs(remaining))}</p>}
  </>;
}

const fitLabels = {
  purpose: ['用途', 'Purpose'],
  audience: ['适用对象', 'Intended user'],
  preference: ['偏好', 'Preference'],
  matched: ['可能相符', 'Possible fit'],
  conflict: ['可能不符', 'Possible mismatch'],
  unknown: ['待核实', 'Unverified'],
} as const;

function FitHints({ checks, isEn }: { checks: FitHint[]; isEn: boolean }) {
  const locale = isEn ? 1 : 0;
  return (
    <ul aria-label={isEn ? 'Estimated fit' : '适配性参考'} className="mt-2 space-y-1 text-xs leading-5 text-muted-foreground">
      {checks.map((check, index) => (
        <li key={index} className="break-words" data-fit={check.status}>
          <span className="font-medium">{fitLabels[check.kind][locale]} · {fitLabels[check.status][locale]}</span>
          {' '}“{check.evidence}”
          {check.actual && <span> · {attributeLabel(check.attribute, isEn)} {attributeValue(check.actual, isEn)}</span>}
        </li>
      ))}
    </ul>
  );
}

function SuggestionBudget({ budget, total, isEn }: { budget?: number; total: number; isEn: boolean }) {
  if (budget === undefined) return null;
  const left = budget - total;
  return <p data-suggestion-budget className="mt-1 flex flex-wrap justify-between gap-x-2 text-xs tabular-nums">
    <span>{isEn ? 'Budget' : '预算'} {price(budget)}</span>
    <span className={left < 0 ? 'font-medium text-amber-700 dark:text-amber-300' : 'font-medium'}>
      {left < 0 ? (isEn ? 'Over budget' : '超出预算') : (isEn ? 'Remaining' : '预算剩余')} {price(Math.abs(left))}
    </span>
  </p>;
}

type PreviewAdvice = (index: number, lines: { sku_id: string; quantity: number }[]) => void;

/** Local choices never mutate the saved recommendation or a cart. */
function AdvicePicker({ bundle, view, isEn, busy, onPreview, onCancel }: {
  bundle: ShoppingBundle; view: ShoppingView; isEn: boolean; busy: boolean;
  onPreview: PreviewAdvice; onCancel: () => void;
}) {
  const [quantities, setQuantities] = useState(() => new Map<string, number>());
  const update = (sku: string, qty: number) => setQuantities(previous => {
    const next = new Map(previous);
    if (qty) next.set(sku, qty); else next.delete(sku);
    return next;
  });
  const picks = bundle.lines.filter(line => quantities.has(line.sku_id));
  const total = picks.reduce((sum, line) => sum + line.unit_price_minor * quantities.get(line.sku_id)!, 0);
  return <fieldset disabled={busy} className="mt-2 min-w-0 space-y-2" data-advice-picker>
    <legend className="text-xs text-muted-foreground">{isEn
      ? 'Choose items and quantities. Checking prices will not change your cart.'
      : '自行勾选商品和数量。核对价格和库存时不会加购。'}</legend>
    {bundle.lines.map(line => {
      const item = view.items.find(row => row.sku_id === line.sku_id)!;
      const max = Math.min(item.available_quantity, item.max_order_quantity, 50);
      const quantity = quantities.get(line.sku_id);
      const seller = sellerLabel(item.attributes, item.sku_id);
      const variant = productVariant(item.attributes, item.sku_id, isEn);
      return <div key={line.sku_id} className="flex flex-wrap items-center justify-between gap-2 border-b pb-2">
        <label className="flex min-w-0 flex-1 items-start gap-2">
          <input type="checkbox" className="mt-1" checked={!!quantity}
            onChange={e => update(line.sku_id, e.target.checked ? 1 : 0)} />
          <span className="min-w-0"><span data-view-sku={line.sku_id}>{line.name}</span>
            <span className="block text-xs text-muted-foreground">
              {[seller, variant !== line.sku_id && variant, price(line.unit_price_minor)].filter(Boolean).join(' · ')}
            </span>
          </span>
        </label>
        {quantity && <select aria-label={line.name + (isEn ? ' quantity' : '数量')} value={quantity}
          onChange={e => update(line.sku_id, Number(e.target.value))}
          className="rounded-md border bg-background px-2 py-1">
          {Array.from({ length: max }, (_, i) => <option key={i + 1} value={i + 1}>{i + 1}</option>)}
        </select>}
      </div>;
    })}
    <p aria-live="polite" className="font-medium tabular-nums">
      {isEn ? 'Selected total' : '已勾选合计'} {price(total)}
    </p>
    <SuggestionBudget budget={bundle.budget_minor ?? undefined} total={total} isEn={isEn} />
    <div className="flex flex-wrap gap-2">
      <button type="button" disabled={!picks.length || bundle.budget_minor === null || total > bundle.budget_minor}
        className="rounded-md bg-primary px-3 py-2 text-primary-foreground disabled:opacity-50"
        onClick={() => onPreview(bundle.option_index, picks.map(({ sku_id }) => ({ sku_id, quantity: quantities.get(sku_id)! })))}>
        {isEn ? 'Check price and stock' : '核对价格和库存'}
      </button>
      <button type="button" className="rounded-md border px-3 py-2" onClick={onCancel}>
        {isEn ? 'Cancel' : '取消'}
      </button>
    </div>
  </fieldset>;
}

function ShoppingSuggestions({ view, isEn, stale, busy, onPreview }: {
  view: ShoppingView; isEn: boolean; stale: boolean; busy: boolean; onPreview?: PreviewAdvice;
}) {
  const [editing, setEditing] = useState<number | null>(null);
  const canPick = (bundle: ShoppingBundle) => !stale && !view.bundles_stale &&
    view.stage === 'shopping' && !view.has_existing_cart && !bundle.missing.length &&
    bundle.within_budget === true && bundle.lines.every(line => line.orderable && view.items.some(item =>
      item.sku_id === line.sku_id && !item.snapshot_inconsistent && item.available_quantity > 0 &&
      item.max_order_quantity > 0 && item.unit_price_minor === line.unit_price_minor));
  const included = new Set(view.bundles.flatMap(option => option.lines.map(line => line.sku_id)));
  const alternatives = view.items.filter(item => !included.has(item.sku_id));
  const product = (row: ShoppingItem | ShoppingBundleLine) => {
    const item = view.items.find(candidate => candidate.sku_id === row.sku_id);
    const attrs = row.attributes ?? item?.attributes;
    const variant = productVariant(attrs, row.sku_id, isEn);
    const seller = sellerLabel(attrs, row.sku_id);
    const unavailable = 'orderable' in row ? !row.orderable : !row.available_quantity;
    return <div data-shopping-item={row.sku_id}>
      <div className="flex items-baseline justify-between gap-2 font-medium">
        <span data-view-sku={item && !item.snapshot_inconsistent ? row.sku_id : undefined}>{row.name}</span>
        <span className="tabular-nums">{price('subtotal_minor' in row ? row.subtotal_minor : row.unit_price_minor)}</span>
      </div>
      <div className="mt-0.5 flex flex-wrap justify-between gap-x-2 text-xs text-muted-foreground">
        <span>{[seller, variant === row.sku_id ? '' : variant].filter(Boolean).join(' · ')}</span>
        {'quantity' in row && <span className="tabular-nums">{price(row.unit_price_minor)} × {row.quantity}</span>}
      </div>
      {unavailable && <p className="text-xs text-amber-700 dark:text-amber-300">{isEn ? 'Insufficient stock' : '当前库存不足'}</p>}
      {item?.snapshot_inconsistent && <p role="note">{isEn ? 'Conflicting details. Ask for an updated listing.' : '商品信息有冲突，请重新核实。'}</p>}
      {item?.requirement_conflicts?.map(conflict => <p key={conflict.attribute} className="text-xs text-amber-700 dark:text-amber-300">
        {attributeLabel(conflict.attribute, isEn)} · {isEn ? 'Requested' : '要求'} {conflict.expected} · {isEn ? 'Listed' : '标注'} {conflict.actual}
      </p>)}
      {!!item?.need_checks?.length && <FitHints checks={item.need_checks} isEn={isEn} />}
    </div>;
  };
  return <>
    <header>
      <h3 className="font-semibold">{isEn ? 'Suggestions only · Nothing added to your cart' : '选购建议 · 本次未加购'}</h3>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">
        {isEn ? 'Adjust your requirements or budget in chat.' : '可以在聊天里调整要求或预算。'}
        {onPreview && view.bundles.some(canPick) && (isEn
          ? ' Choose items from one suggestion to review.'
          : '也可以从一套建议中自行选购。')}
      </p>
      {(stale || view.bundles_stale) && <p className="mt-1 text-xs text-muted-foreground">{isEn
        ? 'Earlier suggestions. Prices and stock may have changed.' : '历史建议，价格和库存可能已变化。'}</p>}
    </header>
    {view.bundles.map(bundle => <article key={bundle.option_index} data-shopping-bundle className="rounded-md border p-3">
      <h4 className="font-semibold">{bundle.label}</h4>
      {onPreview && canPick(bundle) && editing === bundle.option_index
        ? <AdvicePicker bundle={bundle} view={view} isEn={isEn} busy={busy}
            onPreview={onPreview} onCancel={() => setEditing(null)} />
        : <>
            <ul className="mt-1 divide-y">{bundle.lines.map(line => <li key={line.sku_id} className="py-2">{product(line)}</li>)}</ul>
            {!bundle.lines.some(line => view.items.find(item => item.sku_id === line.sku_id)?.snapshot_inconsistent) &&
              <BundleSellers bundle={bundle} isEn={isEn} />}
            <div className="mt-2 rounded-md bg-muted p-2">
              <p className="flex justify-between gap-2 font-semibold"><span>{isEn ? 'Estimated total' : '商品预估合计'}</span>
                <span className="tabular-nums">{price(bundle.total_minor)}</span></p>
              <SuggestionBudget budget={bundle.budget_minor ?? view.context?.budget_minor} total={bundle.total_minor} isEn={isEn} />
            </div>
            {!!bundle.missing.length && <p className="mt-1 text-xs">{isEn ? 'Still needed' : '待补充'} · {bundle.missing.join(isEn ? ', ' : '、')}</p>}
            {onPreview && canPick(bundle) && <button type="button" disabled={busy || editing !== null}
              className="mt-2 rounded-md border px-3 py-2 font-medium disabled:opacity-50"
              onClick={() => setEditing(bundle.option_index)}>{isEn ? 'Choose items' : '自行选购'}</button>}
          </>}
    </article>)}
    {!!alternatives.length && <div className="space-y-2">
      <h4 className="font-medium">{view.bundles.length ? (isEn ? 'Other options' : '其他备选') : (isEn ? 'Individual options' : '单品备选')}</h4>
      {alternatives.map(item => <article key={item.sku_id} className="rounded-md border p-3">
        {product(item)}
        <SuggestionBudget budget={view.context?.budget_minor} total={item.unit_price_minor} isEn={isEn} />
      </article>)}
    </div>}
  </>;
}

function TradeOff({ view, isEn }: { view: ShoppingView; isEn: boolean }) {
  if (view.bundles.length || view.has_existing_cart || view.context?.fields.must_have || view.context?.policy_requirement) return null;
  const [lead, ...rest] = view.items;
  if (!lead?.category_id || !lead.available_quantity || lead.snapshot_inconsistent || lead.requirement_conflicts?.length) return null;
  const matches = lead.need_checks?.filter(c => c.status === 'matched' && c.actual);
  if (!matches?.length || lead.need_checks?.some(c => c.status === 'conflict')) return null;
  const other = rest.filter(item => item.category_id === lead.category_id && !item.snapshot_inconsistent &&
    !item.requirement_conflicts?.length && item.available_quantity && item.unit_price_minor < lead.unit_price_minor)
    .sort((a,b)=>a.unit_price_minor-b.unit_price_minor)[0];
  const budget = view.context?.budget_minor;
  if (budget !== undefined && lead.unit_price_minor > budget) return null;
  const fact = matches.find(c => other?.attributes[c.attribute] && other.attributes[c.attribute] !== c.actual) ?? matches[0];
  const alternative = other?.attributes[fact.attribute];
  return <aside data-tradeoff className="mt-2 rounded-md bg-muted px-3 py-2 text-xs leading-5">
    <strong>{isEn ? 'How they compare' : '选购参考'}</strong>
    <p>{isEn ? 'Option 1' : '第 1 款'} · {attributeLabel(fact.attribute,isEn)} {attributeValue(fact.actual!,isEn)}
      {budget !== undefined && <> · {isEn ? 'Unit price below budget by ' : '单价比预算低 '}{price(budget-lead.unit_price_minor)}</>}</p>
    {other && <p>{isEn ? 'Option ' : '第 '}{view.items.indexOf(other)+1}{isEn ? ' saves ' : ' 款省 '}{price(lead.unit_price_minor-other.unit_price_minor)} · {attributeLabel(fact.attribute,isEn)} {alternative ? attributeValue(alternative,isEn) : isEn ? 'Unverified' : '待核实'}</p>}
  </aside>;
}

export function ShoppingPanel({ view, onView, isEn, stale, canRefresh = true, policyStale = false, citations, busy, onChoose, onRefresh, onPreview, onPreviewAdvice, onCompare, onRestoreCandidates, onPreviewReplacement, onApplyReplacement, onPreviewBundleReplacement, onCheckout, onOpenCart }: {
  view: ShoppingView; isEn: boolean; stale: boolean; busy: boolean;
  onView?: (skus: string[]) => Promise<void>;
  policyStale?: boolean;
  canRefresh?: boolean;
  citations?: SourceCitation[];
  onCheckout?: () => void;
  onOpenCart?: () => void;
  onChoose: (bundle: ShoppingBundle, index: number) => void;
  onRefresh: (reason?: 'availability' | 'catalog', sku?: string) => void;
  onPreview?: (sku: string, quantity: number) => void;
  onPreviewAdvice?: PreviewAdvice;
  onCompare?: (skus: string[]) => void;
  onRestoreCandidates?: () => void;
  onPreviewReplacement?: (oldSku: string, newSku: string, quantity: number) => void;
  onApplyReplacement?: () => void;
  onPreviewBundleReplacement?: (index: number, oldSku: string, newSku: string) => void;
}) {
  const impressionRoot = useProductViews(
    !stale && onView ? view.items.map(item => item.sku_id).join('|') : '', onView,
  );
  const quantityId = useId();
  const [quantities, setQuantities] = useState<Record<string, string>>({});
  const [acknowledged, setAcknowledged] = useState<Record<string, string>>({});
  const [selected, setSelected] = useState<string[]>([]);
  const [oldSkus, setOldSkus] = useState<Record<string, string>>({});
  const [bundleOld, setBundleOld] = useState<Record<number, string>>({});
  const [bundleNew, setBundleNew] = useState<Record<number, string>>({});
  if (view.suggestion_only) {
    return <section ref={impressionRoot} aria-label={isEn ? 'Shopping suggestions' : '选购建议'} data-shopping-panel data-suggestion-only
      className="w-full min-w-0 space-y-3 [overflow-wrap:anywhere] rounded-lg border border-border bg-background p-3 text-sm">
      <ShoppingSuggestions view={view} isEn={isEn} stale={stale || policyStale} busy={busy} onPreview={onPreviewAdvice} />
      <PolicyChecks checks={view.policy_checks} items={view.items} isEn={isEn} stale={stale || policyStale} citations={citations} />
    </section>;
  }
  const canCompare = view.items.length >= 2 && onCompare;
  const selectedVisible = selected.filter(sku => view.items.some(item => item.sku_id === sku && !item.snapshot_inconsistent));
  // Reviewing a candidate is not consent to add it, replace a cart line,
  // or accept the same SKU in another combination.
  type Review = 'preview' | 'replace' | number;
  const reviewKey = (sku: string, action: Review) => JSON.stringify([sku, action]);
  const conflictSignature = (sku: string, action: Review) => JSON.stringify([
    view.purchase_id, view.version, view.context?.fields.must_have,
    view.items.find(item => item.sku_id === sku)?.requirement_conflicts,
    action === 'replace' ? view.replacement_preview :
      typeof action === 'number' ? view.bundles.find(bundle => bundle.option_index === action)?.lines : null,
  ]);
  const acknowledge = (sku: string, action: Review, checked: boolean) => {
    const signature = checked ? conflictSignature(sku, action) : '';
    setAcknowledged(previous => ({ ...previous, [reviewKey(sku, action)]: signature }));
  };
  const needsSkuReview = (sku: string, action: Review = 'preview') => {
    const item = view.items.find(entry => entry.sku_id === sku);
    return item?.snapshot_inconsistent || (Boolean(item?.requirement_conflicts?.length) &&
      acknowledged[reviewKey(sku, action)] !== conflictSignature(sku, action));
  };
  const controlsDisabled = busy || stale || !view.purchase_id || view.version === null;
  const bundleIssue = (bundle: ShoppingBundle) => budgetIssue(bundle.budget_minor, bundle.total_minor, bundle.cart_preview);
  const scopeHint = isEn ? 'Tell the assistant whether the budget applies to new items or the entire cart.' : '请告诉助手预算只包含新增商品，还是包含整个购物车。';
  const budgetHint = isEn ? 'Change the budget or adjust the items before continuing.' : '请先调整预算或商品，再继续操作。';
  const singlePreview = view.can_restore_candidates && view.bundles.length === 1 &&
    view.bundles[0].lines.length === 1 && !view.bundles[0].missing.length;
  const fields = view.advice_preview ? [] : Object.entries(view.context?.fields ?? {});
  const requirement = view.context?.policy_requirement;
  const policyPermits = (sku: string) => {
    if (!requirement) return true;
    const check = view.policy_checks.find(entry => entry.sku_id === sku && entry.requirement === requirement);
    return Boolean(check && check.status === 'met' && hasPolicyCitation(check, citations ?? []));
  };
  const policyHint = isEn ? 'First verify that this item meets your required policy condition, or change the requirement.' : '请先核实商品符合必要政策条件，或调整这项要求。';
  const itemLabel = (sku: string, name: string, attributes?: Record<string, string>) => {
    const item = view.items.find(entry => entry.sku_id === sku);
    const variant = productVariant(attributes, sku, isEn);
    const seller = sellerLabel(attributes ?? item?.attributes, sku);
    return `${name}${seller ? " · " + seller : ""} · ${variant === sku ? productVariant(item?.attributes, sku, isEn) : variant}`;
  };
  const replacement = view.replacement_preview;
  const scope = view.context?.fields.budget_scope;
  const budgetChanged = replacement && (
    (view.context?.budget_minor !== undefined && view.context.budget_minor !== replacement.budget_minor) ||
    (replacement.budget_minor !== null && scope?.source === 'explicit' && scope.value !== replacement.preview.scope)
  );
  const replacementIssue = budgetChanged ? 'stale' : replacement &&
    budgetIssue(replacement.budget_minor, replacement.added_minor, replacement.preview);
  const replacementItem = view.items.find(item => item.sku_id === replacement?.new_sku_id);
  const replacedLine = replacement && view.cart_lines.find(line => line.sku_id === replacement.old_sku_id);
  if (!fields.length && !view.items.length && !view.bundles.length && !view.replacement_preview && !view.cart_lines.length) return null;
  return (
    <section ref={impressionRoot} aria-label={isEn ? 'Shopping overview' : '选购概览'} data-shopping-panel className="w-full min-w-0 space-y-3 [overflow-wrap:anywhere] rounded-lg border border-border bg-background p-3 text-sm">
      <PolicyChecks checks={view.policy_checks} items={view.items} isEn={isEn} stale={stale || policyStale} citations={citations} />
      {fields.length > 0 && <div>
        <h3 className="font-medium">{isEn ? 'Your current needs' : '本次选购需求'}</h3>
        <dl className="mt-2 grid gap-1.5 sm:grid-cols-2">
          {fields.map(([key, field]) => field && <div key={key} className="min-w-0">
            <dt className="text-xs text-muted-foreground">{labels[key as keyof typeof labels]?.[isEn ? 1 : 0] ?? key}{field.source === 'inferred' ? (isEn ? ' · to confirm' : ' · 待确认') : ''}</dt>
            <dd className="break-words">{key === 'budget_scope' ? scopeLabel(field.value, isEn) : field.value}</dd>
          </div>)}
        </dl>
        <p className="mt-2 text-xs text-muted-foreground">{isEn ? 'You can change these by telling the assistant.' : '需要调整时，直接告诉助手即可。'}</p>
      </div>}
      {view.stage === 'cart' && view.cart_lines.length > 0 && <div aria-label={isEn ? 'Cart' : '购物车'}>
        <h3 className="font-medium">{isEn ? 'Your cart' : '购物车'}
          {stale && <span className="ml-2 text-xs text-muted-foreground">{isEn ? 'Previous snapshot' : '历史记录'}</span>}
        </h3>
        <ul className="mt-1 text-xs">{view.cart_lines.map(line => <li key={line.sku_id}>{itemLabel(line.sku_id, line.name, line.attributes)} × {line.quantity}{line.subtotal_minor != null && ` · ${price(line.subtotal_minor)}`}</li>)}</ul>
        {view.cart_lines.every(line => line.subtotal_minor != null) && <p className="mt-1 text-xs">{isEn ? "Subtotal: " : "小计："}{price(view.cart_lines.reduce((sum, line) => sum + (line.subtotal_minor ?? 0), 0))}</p>}
        {onCheckout && !view.advice_preview && <button type="button" disabled={controlsDisabled} onClick={onCheckout} className="mt-2 rounded-md border px-2 py-1 text-xs disabled:opacity-50">{isEn ? 'Review checkout' : '去结算'}</button>}
        {onOpenCart && !stale && !view.advice_preview && <button type="button" disabled={busy} onClick={onOpenCart}
          className="ml-2 mt-2 rounded-md border px-2 py-1 text-xs disabled:opacity-50">{isEn ? 'Edit cart' : '修改购物车'}</button>}
      </div>}
      {view.items.length > 0 && <div>
        <h3 className="font-medium">{view.items.length === 1
          ? (isEn ? 'Product details' : '商品详情')
          : (isEn ? 'Compare candidates' : '对比候选商品')}</h3>
        <p className="mt-1 text-xs text-muted-foreground">{stale ? (isEn ? 'Previous snapshot; ask for current price and availability.' : '历史快照；请先确认最新价格和库存。') : (isEn ? 'Product facts from the simulated catalog.' : '商品信息来自模拟目录。')}</p>
        <p className="mt-1 text-xs text-muted-foreground">{isEn ? 'You can also ask about other models, colors, or specifications.' : '也可以继续询问其他型号、颜色或规格。'}</p>
        {!stale && <TradeOff view={view} isEn={isEn} />}
        {view.context?.fields.must_have && <p className="mt-1 text-xs font-medium" role="note">{isEn ? 'Not every requirement has been verified. Check each item against: ' : '尚未逐项核实所有必要条件，请核对商品是否符合：'}{view.context.fields.must_have.value}</p>}
        <div className="mt-2 grid gap-2" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(14rem, 100%), 1fr))" }}>
          {view.items.map((item, index) => {
            const compared = view.comparison.find(entry => entry.sku_id === item.sku_id);
            const conflicts = item.requirement_conflicts ?? [];
            const mapped = item.requirement_conditions ?? [];
            const matches = mapped.filter(check => check.allowed_values.some(value =>
              value.trim().toLowerCase() === item.attributes[check.attribute]?.trim().toLowerCase()));
            const evidence = item.snapshot_inconsistent ? 'inconsistent' : conflicts.length ? 'conflict'
              : matches.length ? 'matched-attributes' : view.context?.fields.must_have || mapped.length ? 'unverified' : undefined;
            const needsReview = needsSkuReview(item.sku_id);
            const quantityText = quantities[item.sku_id] ?? '1';
            const quantity = Number(quantityText);
            const limit = Math.min(item.available_quantity, item.max_order_quantity, 50);
            const invalidQuantity = !Number.isSafeInteger(quantity) || quantity < 1 || quantity > limit;
            const showQuantityError = invalidQuantity && limit > 0 && !item.snapshot_inconsistent && !stale;
            const replaceLimit = view.cart_lines.find(line => line.sku_id === oldSkus[item.sku_id])?.quantity ?? 0;
            return <article key={item.sku_id} className={`min-w-0 rounded-md border p-2 ${conflicts.length ? 'border-amber-500 bg-amber-50 dark:bg-amber-950/30' : 'border-border'}`} data-shopping-item={item.sku_id} data-requirement-state={evidence}>
            {view.comparison.length > 0 && !item.snapshot_inconsistent &&
              <p className={compared ? 'mb-1 w-fit rounded bg-indigo-100 px-1.5 py-0.5 text-xs font-semibold text-indigo-950 dark:bg-indigo-950 dark:text-indigo-200' : 'mb-1 text-xs text-muted-foreground'}>
                {compared
                  ? (isEn ? `In this comparison · ${item.available_quantity} in stock` : `本次比价 · 可售 ${item.available_quantity} 件`)
                  : (isEn ? 'Other candidate' : '其他候选')}
              </p>}
            <p data-view-sku={item.snapshot_inconsistent ? undefined : item.sku_id} className="break-words font-medium">{index + 1}. {item.name}</p>
            {!stale && !item.snapshot_inconsistent && !!item.ranking_signals?.length &&
              <p data-ranking className="mt-1 text-xs text-muted-foreground">
                {isEn ? 'Match' : '匹配依据'} · {item.ranking_signals.map(k => rankLabels[k][isEn ? 1 : 0]).join(' · ')}
              </p>}
            {sellerLabel(item.attributes, item.sku_id) && <p className="break-words text-xs text-muted-foreground">{isEn ? 'Sold by' : '销售店铺'} · {sellerLabel(item.attributes, item.sku_id)}</p>}
            {evidence === 'unverified' && <p className="mt-1 rounded bg-muted px-2 py-1 text-xs">
              {isEn ? 'Requirement match unverified' : '必要条件待核实'}
            </p>}
            {evidence === 'matched-attributes' && <p className="mt-1 rounded bg-muted px-2 py-1 text-xs">
              {isEn ? 'Matching attributes: ' : '已核对相符的属性：'}{matches.map(check => attributeLabel(check.attribute, isEn)).join(isEn ? ', ' : '、')}
              {matches.length < mapped.length && (isEn ? ' · Other requirements unverified' : ' · 其余条件待核实')}
            </p>}
            {item.snapshot_inconsistent && <div role="note" className="mt-2 rounded border border-amber-600 p-2 text-xs">
              <p>{isEn ? 'This item has conflicting catalog details. Search again before comparing or choosing it.' : '这件商品的信息不一致，请重新查询后再比较或选择。'}</p>
              <button type="button" disabled={busy} onClick={() => onRefresh('catalog', item.sku_id)} className="mt-1 underline disabled:opacity-50">{isEn ? 'Search again' : '重新查询商品'}</button>
            </div>}
            {!item.snapshot_inconsistent && conflicts.length > 0 && <div role="note" className="mt-2 rounded border border-amber-600 p-2 text-xs">
              <p className="font-semibold">{isEn ? 'May conflict with your stated requirements — please check' : '可能不符合你提出的必要条件，请核对'}</p>
              {conflicts.map(conflict => <p key={conflict.attribute}>{attributeLabel(conflict.attribute, isEn)}: {isEn ? 'requested' : '你要求'} {conflict.expected} · {isEn ? 'listed' : '商品标注'} {conflict.actual}</p>)}
              <label className="mt-2 flex items-start gap-1"><input type="checkbox" checked={!needsReview} disabled={controlsDisabled}
                onChange={event => acknowledge(item.sku_id, 'preview', event.target.checked)} />
                {isEn ? 'I have checked this difference and want to continue' : '我已核对差异，仍要继续查看这款'}</label>
            </div>}
            {!item.snapshot_inconsistent && !!item.need_checks?.length && <FitHints checks={item.need_checks} isEn={isEn} />}
            {item.catalog_origin === 'generated_category' && <p className="text-xs text-muted-foreground">{isEn ? 'Category generated for this demo' : '演示中按需生成的类目'}</p>}
            {canCompare && <label className="mt-1 flex items-center gap-1 text-xs">
              <input type="checkbox" checked={selectedVisible.includes(item.sku_id)}
                aria-label={`${isEn ? 'Select for comparison' : '选择比较'} ${item.name} ${item.sku_id}`}
                disabled={controlsDisabled || item.snapshot_inconsistent || (!selectedVisible.includes(item.sku_id) && selectedVisible.length >= 3)}
                onChange={event => setSelected(previous => event.target.checked ?
                  [...previous.filter(sku => view.items.some(row => row.sku_id === sku)), item.sku_id].slice(0, 3) :
                  previous.filter(sku => sku !== item.sku_id))} />
              {isEn ? 'Select for comparison' : '选择比较'}
            </label>}
            <p className="mt-1 text-xs text-muted-foreground">{item.sku_id}</p>
            {!item.snapshot_inconsistent && <p className="mt-1 font-medium">{price(item.unit_price_minor)}</p>}
            {!item.snapshot_inconsistent && view.context?.budget_minor !== undefined && item.unit_price_minor > view.context.budget_minor &&
              <p role="note" className="mt-1 text-xs font-medium text-amber-700 dark:text-amber-300">{isEn ? 'Above your stated budget; adjust the budget before adding this item.' : '超出当前预算，需调整预算后才能加入方案。'}</p>}
            {!item.snapshot_inconsistent && compared && <div className="mt-1 text-xs">
              <p className="font-medium">{isEn ? 'Details for your comparison' : '与你的需求相关'}</p>
              {compared.attributes.filter(attribute => !sellerFields.has(attribute.name)).map(attribute => <p key={attribute.name}>{attributeLabel(attribute.name, isEn)}: {attributeValue(attribute.value, isEn)}</p>)}
              {compared.unknown.map(key => <p key={key} className="text-muted-foreground">{attributeLabel(key, isEn)}: {isEn ? 'Not provided' : '未提供'}</p>)}
            </div>}
            {!item.snapshot_inconsistent && <dl className="mt-1 space-y-0.5 text-xs text-muted-foreground">
              {Object.entries(item.attributes).filter(([key]) => !sellerFields.has(key) && !compared?.attributes.some(attribute => attribute.name === key)).map(([key, value]) => <div key={key} className="flex gap-1 break-words"><dt>{attributeLabel(key, isEn)}:</dt><dd>{attributeValue(value, isEn)}</dd></div>)}
              {showQuantityError && onPreview
                ? <div id={`${quantityId}-${index}`} role="status" className="text-amber-700 dark:text-amber-300">
                    {isEn ? `Enter a whole number from 1 to ${limit}.` : `请输入 1 到 ${limit} 之间的整数。`}
                  </div>
                : <div>{limit > 0 ? (isEn ? 'Available' : '有货') : (isEn ? 'Out of stock' : '暂时缺货')}
                    {limit > 0 && onPreview && !stale && (isEn ? ` · Limit ${limit}` : ` · 最多可选 ${limit} 件`)}
                  </div>}
            </dl>}
            {onPreview && <div className="mt-2 flex flex-wrap items-center gap-2">
              <label className="text-xs">{isEn ? 'Quantity' : '数量'}{' '}
                <input type="number" min={1} max={limit} step={1}
                  value={quantityText} aria-invalid={showQuantityError}
                  aria-describedby={showQuantityError ? `${quantityId}-${index}` : undefined}
                  disabled={controlsDisabled || item.snapshot_inconsistent || limit === 0}
                  onChange={event => {
                    const value = event.target.value;
                    setQuantities(previous => ({ ...previous, [item.sku_id]: value }));
                  }}
                  className="w-14 rounded border bg-background px-1" aria-label={isEn ? `Quantity for ${item.name}` : `${item.name}数量`} />
              </label>
              <button type="button" disabled={controlsDisabled || needsReview || invalidQuantity}
                onClick={() => onPreview(item.sku_id, quantity)}
                className="rounded-md border px-2 py-1 text-xs disabled:opacity-50">
                {isEn ? 'Review this item' : '试算这款'}
              </button>
            </div>}
            {onPreviewReplacement && view.cart_lines.length > 0 && <div className="mt-2 flex flex-wrap gap-1">
              <select value={oldSkus[item.sku_id] ?? ''} disabled={controlsDisabled || item.snapshot_inconsistent}
                aria-label={isEn ? `Cart item to replace with ${item.name}` : `用${item.name}替换购物车商品`}
                onChange={event => setOldSkus(previous => ({ ...previous, [item.sku_id]: event.target.value }))}
                className="max-w-full rounded border bg-background text-xs">
                <option value="">{isEn ? 'Choose cart item' : '选择要替换的商品'}</option>
                {view.cart_lines.filter(line => line.sku_id !== item.sku_id).map(line =>
                  <option key={line.sku_id} value={line.sku_id}>{itemLabel(line.sku_id, line.name, line.attributes)} × {line.quantity}</option>)}
              </select>
              <button type="button" disabled={controlsDisabled || needsReview || invalidQuantity || quantity > replaceLimit}
                onClick={() => onPreviewReplacement(oldSkus[item.sku_id], item.sku_id, quantity)}
                className="rounded-md border px-2 py-1 text-xs disabled:opacity-50">
                {isEn ? 'Review replacement' : '预览替换'}
              </button>
              {!invalidQuantity && replaceLimit > 0 && quantity > replaceLimit && !stale &&
                <p role="status" className="w-full text-xs text-amber-700 dark:text-amber-300">
                  {isEn ? `You can replace up to ${replaceLimit} from this cart line.` : `购物车中这款商品最多可替换 ${replaceLimit} 件。`}
                </p>}
            </div>}
          </article>})}
        </div>
        {canCompare && view.items.some(item => item.requirement_conflicts?.length) && <p role="note" className="mt-2 text-xs text-amber-700 dark:text-amber-300">
          {isEn ? 'You can compare flagged items. Comparing does not mean they meet your requirements; review the differences before continuing.' : '有提示的商品也可以比较；比较不代表符合要求，继续操作前请核对差异。'}
        </p>}
        {canCompare && <button type="button" disabled={controlsDisabled || selectedVisible.length < 2 || selectedVisible.length > 3}
          onClick={() => canCompare(selectedVisible)} className="mt-2 rounded-md border px-2 py-1 text-xs disabled:opacity-50">
          {isEn ? 'Compare selected items' : '比较所选商品'} ({selectedVisible.length}/3)
        </button>}
        {view.can_restore_candidates && onRestoreCandidates && !stale &&
          <button type="button" disabled={controlsDisabled} onClick={onRestoreCandidates}
            className="mt-2 rounded-md border px-2 py-1 text-xs disabled:opacity-50">
            {isEn ? 'Back to candidates' : '返回候选列表'}
          </button>}
        <p className="mt-1 text-xs text-muted-foreground">{isEn ? 'Unlisted specifications are not provided.' : '未列出的规格表示暂无信息。'}</p>
      </div>}
      {replacement && <div data-replacement-preview className="rounded-md border p-2 text-xs">
        <p className="font-medium">{isEn ? 'Replacement preview' : '替换预览'}</p>
        <p>{itemLabel(replacement.old_sku_id, replacement.old_name, replacedLine?.attributes)} → {itemLabel(replacement.new_sku_id, replacement.new_name)} × {replacement.quantity}</p>
        <p>{isEn ? 'Original cart: ' : '原购物车：'}{price(replacement.preview.before_minor)}</p>
        <p>{isEn ? 'Change: ' : '变化：'}{replacement.preview.delta_minor >= 0 ? '+' : '−'}{price(Math.abs(replacement.preview.delta_minor))}</p>
        <p>{isEn ? 'Estimated cart: ' : '替换后商品预估：'}{price(replacement.preview.after_minor)}</p>
        {replacement.added_minor !== null && <p>{isEn ? 'Replacement items: ' : '替代商品合计：'}{price(replacement.added_minor)}</p>}
        {replacementIssue !== 'stale' && replacement.preview.remaining_minor !== null && <p>
          {replacement.preview.scope === 'added'
            ? (replacement.preview.remaining_minor >= 0 ? (isEn ? 'New items budget remaining: ' : '新增商品预算剩余：') : (isEn ? 'New items over budget: ' : '新增商品超出预算：'))
            : (replacement.preview.remaining_minor >= 0 ? (isEn ? 'Cart budget remaining: ' : '整车预算剩余：') : (isEn ? 'Cart over budget: ' : '整车超出预算：'))}
          {price(Math.abs(replacement.preview.remaining_minor))}
        </p>}
        <p>{isEn ? 'Cart unchanged. Checkout confirms the final amount.' : '购物车尚未变化，最终金额以结算报价为准。'}</p>
        {onApplyReplacement && replacementItem && !replacementItem.snapshot_inconsistent && !!replacementItem.requirement_conflicts?.length &&
          <label className="mt-2 flex items-start gap-1">
            <input type="checkbox" checked={!needsSkuReview(replacement.new_sku_id, 'replace')} disabled={controlsDisabled}
              onChange={event => acknowledge(replacement.new_sku_id, 'replace', event.target.checked)} />
            {isEn ? 'I reviewed the differences and want to use this replacement' : '我已核对差异，仍要用这款替换'}
          </label>}
        {onApplyReplacement && <button type="button" disabled={controlsDisabled || needsSkuReview(replacement.new_sku_id, 'replace') || !replacement.preview.orderable || !!replacementIssue || !policyPermits(replacement.new_sku_id)}
          onClick={onApplyReplacement} className="mt-2 rounded-md border px-2 py-1 disabled:opacity-50">
          {isEn ? 'Apply replacement' : '确认替换'}
        </button>}
        {replacementIssue === 'over' && <p className="mt-1 text-muted-foreground">{budgetHint}</p>}
        {replacementIssue === 'scope' && <p className="mt-1 text-muted-foreground">{scopeHint}</p>}
        {replacementIssue === 'stale' && <p className="mt-1 text-muted-foreground">{isEn ? 'Check the item and budget again before replacing.' : '商品或预算信息需要重新核对，请重新预览替换。'}</p>}
        {!policyPermits(replacement.new_sku_id) && <p className="mt-1 text-muted-foreground">{policyHint}</p>}
        {needsSkuReview(replacement.new_sku_id, 'replace') && <p className="mt-1 text-amber-700">{isEn ? 'Review the flagged item above before replacing.' : '请先在上方核对有提示的商品，再确认替换。'}</p>}
      </div>}
      {view.bundles.length > 0 && <div>
        <h3 className="font-medium">{view.bundles.length === 1 && view.bundles[0].lines.length === 1 && !view.bundles[0].missing.length
          ? (isEn ? 'Item estimate' : '单品试算')
          : (isEn ? 'Suggested combinations' : '组合方案')}</h3>
        <div className="mt-2 grid gap-2" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(16rem, 100%), 1fr))" }}>
          {view.bundles.map((bundle, index) => <article key={`${index}-${bundle.label}`} className="min-w-0 rounded-md border border-border p-2" data-shopping-bundle>
            <p className="font-medium">{bundle.label}</p>
            <ul className="mt-1 space-y-1 text-xs">{bundle.lines.map(line => {
              const item = view.items.find(candidate => candidate.sku_id === line.sku_id);
              return <li key={line.sku_id} className="break-words">
                <span data-view-sku={item && !item.snapshot_inconsistent ? line.sku_id : undefined}>{itemLabel(line.sku_id, line.name, line.attributes)}</span>
                {' × '}{line.quantity} · {price(line.subtotal_minor)}{!line.orderable ? (isEn ? ' · unavailable in this quantity' : ' · 当前数量不可用') : ''}
              </li>;
            })}</ul>
            {bundle.lines.filter(line => { const item = view.items.find(row => row.sku_id === line.sku_id); return !item?.snapshot_inconsistent && item?.requirement_conflicts?.length; }).map(line => <div key={line.sku_id} role="note" className="mt-2 rounded border border-amber-600 bg-amber-50 p-2 text-xs dark:bg-amber-950/30">
              <p className="font-semibold">{isEn ? 'Check this item before adding the combination:' : '加入方案前，请核对这件商品：'} {line.name}</p>
              {view.items.find(item => item.sku_id === line.sku_id)?.requirement_conflicts?.map(conflict => <p key={conflict.attribute}>{attributeLabel(conflict.attribute, isEn)}: {isEn ? 'requested' : '你要求'} {conflict.expected} · {isEn ? 'listed' : '商品标注'} {conflict.actual}</p>)}
              <label className="mt-2 flex items-start gap-1"><input type="checkbox" checked={!needsSkuReview(line.sku_id, bundle.option_index)} disabled={controlsDisabled || view.bundles_stale}
                onChange={event => acknowledge(line.sku_id, bundle.option_index, event.target.checked)} />
                {isEn ? 'I have checked this difference and still want to add it' : '我已核对差异，仍要加入这件商品'}</label>
            </div>)}
            {!bundle.lines.some(line => view.items.find(item => item.sku_id === line.sku_id)?.snapshot_inconsistent) &&
              <BundleSellers bundle={bundle} isEn={isEn} />}
            <p className="mt-2 font-medium">{isEn ? 'Estimated items: ' : '商品预估合计：'}{price(bundle.total_minor)}</p>
            {bundle.previous_total_minor != null && bundle.replacement_delta_minor != null && <p className="text-xs text-muted-foreground">
              {isEn ? 'Previous combination: ' : '原方案：'}{price(bundle.previous_total_minor)} · {isEn ? 'Change: ' : '变化：'}{bundle.replacement_delta_minor >= 0 ? '+' : '−'}{price(Math.abs(bundle.replacement_delta_minor))}
            </p>}
            {bundle.budget_minor !== null && <p className="text-xs text-muted-foreground">{isEn ? 'Budget: ' : '核算预算：'}{price(bundle.budget_minor)}</p>}
            {bundle.within_budget !== null && !bundle.cart_preview && <p className="text-xs text-muted-foreground">{bundle.within_budget ? (isEn ? 'Combination items within budget' : '方案商品在预算内') : (isEn ? 'Combination items exceed budget' : '方案商品超过预算')}</p>}
            {bundle.cart_preview && <div data-cart-preview className="mt-2 space-y-1 rounded-md bg-muted p-2 text-xs">
              <p>{isEn ? 'Existing cart: ' : '原购物车：'}{price(bundle.cart_preview.before_minor)}</p>
              <p>{isEn ? 'Change: ' : '商品变化：'}{bundle.cart_preview.delta_minor >= 0 ? '+' : '−'}{price(Math.abs(bundle.cart_preview.delta_minor))}</p>
              <p>{isEn ? 'Estimated cart after adding: ' : '合并后商品预估：'}{price(bundle.cart_preview.after_minor)}</p>
              <BudgetBalance bundle={bundle} isEn={isEn} />
              {bundle.cart_preview.changes.map(change => <p key={change.sku_id}>{itemLabel(change.sku_id, bundle.lines.find(line => line.sku_id === change.sku_id)?.name ?? change.sku_id)} · {change.before_qty} → {change.after_qty}</p>)}
              <p>{isEn ? 'Items only. Checkout will confirm the final amount.' : '以上为商品金额，最终金额以结算报价为准。'}</p>
            </div>}
            {bundle.missing.length > 0 && <p className="text-xs text-muted-foreground">{isEn ? 'Still needed: ' : '待补充：'}{bundle.missing.join('、')}</p>}
            {onPreviewBundleReplacement && view.items.length > 1 && <div className="mt-2 flex flex-wrap gap-1">
              <select value={bundleOld[bundle.option_index] ?? ''} disabled={controlsDisabled || view.bundles_stale}
                aria-label={isEn ? `Item to replace in combination ${index + 1}` : `方案${index + 1}中要替换的商品`}
                onChange={event => setBundleOld(previous => ({ ...previous, [bundle.option_index]: event.target.value }))}
                className="max-w-full rounded border bg-background text-xs">
                <option value="">{isEn ? 'Choose item in combination' : '选择方案中的商品'}</option>
                {bundle.lines.map(line => <option key={line.sku_id} value={line.sku_id}>{itemLabel(line.sku_id, line.name, line.attributes)} × {line.quantity}</option>)}
              </select>
              <select value={bundleNew[bundle.option_index] ?? ''} disabled={controlsDisabled || view.bundles_stale}
                aria-label={isEn ? `Replacement for combination ${index + 1}` : `方案${index + 1}的替代商品`}
                onChange={event => setBundleNew(previous => ({ ...previous, [bundle.option_index]: event.target.value }))}
                className="max-w-full rounded border bg-background text-xs">
                <option value="">{isEn ? 'Choose replacement' : '选择替代商品'}</option>
                {view.items.filter(item => item.sku_id !== bundleOld[bundle.option_index]).map(item =>
                  <option key={item.sku_id} value={item.sku_id}>{itemLabel(item.sku_id, item.name)}</option>)}
              </select>
              <button type="button" disabled={controlsDisabled || view.bundles_stale || Boolean(view.items.find(item => item.sku_id === bundleOld[bundle.option_index])?.snapshot_inconsistent) || needsSkuReview(bundleNew[bundle.option_index] ?? '') || !bundleOld[bundle.option_index] ||
                !bundleNew[bundle.option_index] || bundleOld[bundle.option_index] === bundleNew[bundle.option_index]}
                onClick={() => onPreviewBundleReplacement(bundle.option_index, bundleOld[bundle.option_index], bundleNew[bundle.option_index])}
                className="rounded-md border px-2 py-1 text-xs disabled:opacity-50">
                {isEn ? 'Replace one in preview' : '方案中换一件'}
              </button>
            </div>}
            <button type="button" disabled={controlsDisabled || view.bundles_stale || bundle.lines.some(line => !line.orderable || !policyPermits(line.sku_id) || needsSkuReview(line.sku_id, bundle.option_index)) || bundle.cart_preview?.orderable === false || !!bundleIssue(bundle)} onClick={() => onChoose(bundle, bundle.option_index)} className="mt-2 rounded-md border px-2 py-1 text-xs disabled:opacity-50">{view.advice_preview
              ? (isEn ? 'Confirm and add to cart' : '确认加入购物车')
              : singlePreview
              ? (isEn ? 'Add to cart' : '加入购物车')
              : (isEn ? 'Add this combination to cart' : '将此方案加入购物车')}</button>
            {bundle.lines.some(line => view.items.find(item => item.sku_id === line.sku_id)?.snapshot_inconsistent) ? <p className="mt-1 text-xs text-amber-700">{isEn ? 'Search again to resolve inconsistent item details before adding.' : '请先重新查询信息不一致的商品，再加入方案。'}</p> : bundle.lines.some(line => needsSkuReview(line.sku_id, bundle.option_index)) && <p className="mt-1 text-xs text-amber-700">{isEn ? 'Check the flagged items in this combination before adding.' : '请先核对本方案中有提示的商品。'}</p>}
            {bundleIssue(bundle) === 'over' && <p className="mt-1 text-muted-foreground">{budgetHint}</p>}
            {bundleIssue(bundle) === 'scope' && <p className="mt-1 text-muted-foreground">{scopeHint}</p>}
            {bundle.lines.some(line => !policyPermits(line.sku_id)) && <p className="mt-1 text-xs text-muted-foreground">{policyHint}</p>}
            {view.has_existing_cart && <p className="mt-1 text-xs text-muted-foreground">{isEn ? 'Existing items stay in the cart; matching items add to their quantity.' : '保留购物车已有商品；相同商品的数量会相加。'}</p>}
            {!stale && !view.bundles_stale && (bundle.lines.some(line => !line.orderable) || bundle.cart_preview?.orderable === false) && <p className="mt-1 text-xs text-muted-foreground">
              {isEn ? 'Adjust the quantity or replace unavailable items. ' : '可以调整数量或替换当前不可用的商品。'}
              <button type="button" disabled={busy} onClick={() => onRefresh('availability')} className="underline disabled:opacity-50">{isEn ? 'Adjust and refresh' : '调整并重新核算'}</button>
            </p>}
          </article>)}
        </div>
        {(stale || view.bundles_stale) && <div className="mt-2 text-xs text-muted-foreground">
          <span>{isEn ? 'Your needs or this snapshot may have changed. Refresh before choosing.' : '需求或历史状态可能已变化，请重新核算后选择。'}</span>{' '}
          {canRefresh && <button type="button" disabled={busy} onClick={() => onRefresh()} className="underline disabled:opacity-50">{isEn ? 'Refresh combinations' : '重新核算方案'}</button>}
        </div>}
        <p className="mt-1 text-xs text-muted-foreground">{singlePreview
          ? (isEn ? 'Review the quantity and price before adding this item. You can check out from your cart.' : '核对数量和价格后加入购物车，再从购物车去结算。')
          : isEn ? 'Preview only; this combination has not been added. Prices and availability are checked again at checkout.' : '仅为方案预览，此方案尚未加入购物车；结算前会重新核对价格和库存。'}</p>
      </div>}
    </section>
  );
}

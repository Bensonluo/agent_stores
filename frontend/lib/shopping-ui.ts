/** Validated server snapshots for a shopping conversation. */
import type { PolicyCheckDisplay } from '@/components/PolicyChecks';
export interface ShoppingField { value: string; source: 'explicit' | 'inferred'; evidence: string }
export interface ShoppingContext {
  fields: Partial<Record<'goal' | 'budget' | 'budget_scope' | 'must_have' | 'preferences' | 'open_questions', ShoppingField>>;
  policy_requirement?: string;
  budget_minor?: number;
}
export interface FitHint {
  kind: 'purpose' | 'audience' | 'preference';
  evidence: string;
  attribute: string;
  actual: string | null;
  status: 'matched' | 'conflict' | 'unknown';
}

export const rankLabels = {
  exact: ['名称或编号一致', 'Exact name or ID'],
  title: ['名称匹配', 'Name match'],
  attributes: ['符合筛选规格', 'Matches filters'],
  budget: ['预算内', 'Within budget'],
  saved: ['符合已记住的偏好', 'Matches saved preference'],
  stock: ['有现货', 'In stock'],
} as const;
export type RankSignal = keyof typeof rankLabels;

export interface ShoppingItem {
  category_id?: string;
  ranking_signals?: RankSignal[];
  sku_id: string; name: string; unit_price_minor: number; available_quantity: number;
  max_order_quantity: number; attributes: Record<string, string>;
  catalog_origin?: 'generated_category';
  requirement_conditions?: { attribute: string; allowed_values: string[] }[];
  requirement_conflicts?: { attribute: string; expected: string; actual: string }[];
  need_checks?: FitHint[];
  snapshot_inconsistent?: boolean;
}
export interface ShoppingBundleLine {
  sku_id: string; name: string; quantity: number; unit_price_minor: number;
  subtotal_minor: number; orderable: boolean; attributes?: Record<string, string>;
}
export interface ShoppingBundle {
  option_index: number; label: string; lines: ShoppingBundleLine[]; total_minor: number;
  budget_minor: number | null; within_budget: boolean | null; missing: string[];
  cart_preview?: CartPreview | null;
  previous_total_minor?: number | null;
  replacement_delta_minor?: number | null;
}
export interface CartPreview {
  before_minor: number; delta_minor: number; after_minor: number;
  scope: 'added' | 'cart' | 'unknown'; remaining_minor: number | null; orderable: boolean;
  changes: { sku_id: string; before_qty: number; after_qty: number }[];
}
export interface ReplacementPreview {
  old_sku_id: string; new_sku_id: string; old_name: string; new_name: string;
  quantity: number; budget_minor: number | null; added_minor: number | null; preview: CartPreview;
}
export interface ShoppingComparisonItem {
  sku_id: string; attributes: { name: string; value: string }[]; unknown: string[];
}
export interface ShoppingView {
  purchase_id: string | null; version: number | null;
  suggestion_only?: boolean;
  advice_preview?: boolean;
  stage: string; items: ShoppingItem[]; context: ShoppingContext | null; bundles: ShoppingBundle[];
  has_existing_cart: boolean;
  bundles_stale: boolean;
  comparison: ShoppingComparisonItem[];
  policy_checks: PolicyCheckDisplay[];
  cart_lines: { sku_id: string; name: string; quantity: number; attributes?: Record<string, string>; subtotal_minor?: number }[];
  replacement_preview: ReplacementPreview | null;
  can_restore_candidates?: boolean;
}

const object = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value);
const amount = (value: unknown): value is number => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
const short = (value: unknown): value is string => typeof value === 'string' && value.length > 0 && value.length <= 500;
const keys = ['goal', 'budget', 'budget_scope', 'must_have', 'preferences', 'open_questions'] as const;
const integer = (value: unknown): value is number => typeof value === 'number' && Number.isSafeInteger(value);

function parseAttributes(value: unknown): Record<string, string> {
  const attributes: Record<string, string> = {};
  if (!object(value)) return attributes;
  // Merchant listings append these fields after the product specifications.
  for (const key of [...Object.keys(value).slice(0, 17), '商户', '店铺']) {
    const item = value[key];
    if (short(key) && short(item)) attributes[key] = item;
  }
  return attributes;
}

function parseFitHints(row: Record<string, unknown>, attributes: Record<string, string>): FitHint[] {
  if (!short(row.category_id) || !row.category_id.trim() || !Array.isArray(row.need_checks)) return [];
  const hints: FitHint[] = [];
  for (const check of row.need_checks.slice(0, 8)) {
    // Hard requirements have their own evidence and acknowledgement flow.
    if (!object(check) || check.category_id !== row.category_id || check.basis !== 'semantic' ||
        (check.kind !== 'purpose' && check.kind !== 'audience' && check.kind !== 'preference') ||
        !short(check.attribute) || !check.attribute.trim() ||
        !short(check.evidence) || !check.evidence.trim() || check.evidence.length > 300) continue;
    const actual = Object.hasOwn(attributes, check.attribute) ? attributes[check.attribute] : null;
    if ((check.actual ?? null) !== actual) continue;
    const preferred = check.preferred ?? [];
    const avoid = check.avoid ?? [];
    if (!Array.isArray(preferred) || preferred.length > 8 || !preferred.every(short) ||
        !Array.isArray(avoid) || avoid.length > 8 || !avoid.every(short) ||
        preferred.some(value => avoid.includes(value))) continue;
    let status: FitHint['status'] = 'unknown';
    if (actual && preferred.includes(actual)) status = 'matched';
    if (actual && avoid.includes(actual)) status = 'conflict';
    if (check.status !== status) continue;
    hints.push({ kind: check.kind, evidence: check.evidence, attribute: check.attribute, actual, status });
  }
  return hints;
}

function parseCartPreview(value: unknown, budget: number | null, addedMinor: number | null): CartPreview | null {
  if (!object(value) || !amount(value.before_minor) || !integer(value.delta_minor) || !amount(value.after_minor) ||
      value.before_minor + value.delta_minor !== value.after_minor ||
      !['added', 'cart', 'unknown'].includes(String(value.scope)) || typeof value.orderable !== 'boolean' ||
      !Array.isArray(value.changes) || value.changes.length > 50) return null;
  const subject = value.scope === 'added' ? addedMinor : value.after_minor;
  const expected = budget === null || value.scope === 'unknown' || subject === null ? null : budget - subject;
  if (value.remaining_minor !== expected) return null;
  const changes: CartPreview['changes'] = [];
  const ids = new Set<string>();
  for (const row of value.changes) {
    if (!object(row) || !short(row.sku_id) || ids.has(row.sku_id) || !amount(row.before_qty) || !amount(row.after_qty)) return null;
    ids.add(row.sku_id);
    changes.push({ sku_id: row.sku_id, before_qty: row.before_qty, after_qty: row.after_qty });
  }
  return { before_minor: value.before_minor, delta_minor: value.delta_minor, after_minor: value.after_minor,
    scope: value.scope as CartPreview['scope'], remaining_minor: expected, orderable: value.orderable, changes };
}

export function parseShoppingView(value: unknown): ShoppingView | null {
  if (!object(value) || value.mode !== 'mock' || typeof value.stage !== 'string' || !Array.isArray(value.blocks)) return null;
  if (value.suggestion_only !== undefined && typeof value.suggestion_only !== 'boolean') return null;
  const items: ShoppingItem[] = [];
  for (const block of value.blocks) {
    if (!object(block) || block.type !== 'catalog' || !Array.isArray(block.items)) continue;
    for (const row of block.items.slice(0, 5)) {
      if (!object(row) || !short(row.sku_id) || !short(row.name) || !amount(row.unit_price_minor) ||
          !amount(row.available_quantity) || !amount(row.max_order_quantity) || !object(row.attributes)) continue;
      const attributes = parseAttributes(row.attributes);
      // A condition only covers its mapped attribute. Unmapped needs are not
      // proof of a match, even if the server returned no explicit conflicts.
      const conditions: NonNullable<ShoppingItem['requirement_conditions']> = [];
      if (Array.isArray(row.requirement_conditions)) for (const condition of row.requirement_conditions.slice(0, 8)) {
        if (!object(condition) || !short(condition.attribute) || !short(condition.evidence) ||
            !Array.isArray(condition.allowed_values) || !condition.allowed_values.length ||
            condition.allowed_values.length > 8 || !condition.allowed_values.every(short) ||
            (condition.scope_sku_id != null && condition.scope_sku_id !== row.sku_id) ||
            (condition.scope_category_id != null && condition.scope_category_id !== row.category_id)) continue;
        conditions.push({ attribute: condition.attribute, allowed_values: condition.allowed_values });
      }
      const hints = parseFitHints(row, attributes);
      const candidate: ShoppingItem = {
        ...(short(row.category_id) ? { category_id: row.category_id } : {}),
        ...(hints.length ? { need_checks: hints } : {}),
        ...(conditions.length ? { requirement_conditions: conditions } : {}),
        sku_id: row.sku_id, name: row.name, unit_price_minor: row.unit_price_minor,
        available_quantity: row.available_quantity, max_order_quantity: row.max_order_quantity, attributes,
        ...(Array.isArray(row.ranking_signals) ? {
          ranking_signals: row.ranking_signals.slice(0, 5).filter((k): k is RankSignal =>
            typeof k === 'string' && Object.hasOwn(rankLabels, k)),
        } : {}),
        ...(row.catalog_origin === 'generated_category' ? { catalog_origin: 'generated_category' as const } : {}),
        ...(Array.isArray(row.requirement_conflicts) ? { requirement_conflicts: row.requirement_conflicts.slice(0, 8).filter((entry: unknown): entry is { attribute: string; expected: string; actual: string } =>
          object(entry) && short(entry.attribute) && short(entry.expected) && short(entry.actual)) } : {}),
      };
      const previous = items.find(item => item.sku_id === candidate.sku_id);
      if (!previous) {
        items.push(candidate);
      } else {
        // Block order does not establish freshness. Compare semantic facts,
        // including conflict metadata, and fail closed for this SKU alone.
        const signature = (item: ShoppingItem) => JSON.stringify([
          item.name, item.unit_price_minor, item.available_quantity, item.max_order_quantity,
          item.catalog_origin ?? null,
          Object.entries(item.attributes).sort(([a], [b]) => a.localeCompare(b)),
          (item.requirement_conditions ?? []).map(entry => [entry.attribute, [...entry.allowed_values].sort()])
            .sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b))),
          (item.requirement_conflicts ?? []).map(entry => [entry.attribute, entry.expected, entry.actual])
            .sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b))),
        ]);
        if (signature(previous) !== signature(candidate)) previous.snapshot_inconsistent = true;
        // A stale advisory never invalidates an otherwise usable product.
        if (JSON.stringify(previous.need_checks) !== JSON.stringify(candidate.need_checks)) {
          delete previous.need_checks;
        }
      }
    }
  }
  let context: ShoppingContext | null = null;
  if (object(value.shopping_context) && object(value.shopping_context.fields)) {
    const fields: ShoppingContext['fields'] = {};
    for (const key of keys) {
      const field = value.shopping_context.fields[key];
      if (object(field) && short(field.value) && (key !== 'budget_scope' || ['added', 'cart', 'unknown'].includes(field.value)) && (field.source === 'explicit' || field.source === 'inferred') && typeof field.evidence === 'string') {
        fields[key] = { value: field.value, source: field.source, evidence: field.evidence };
      }
    }
    context = { fields, ...(short(value.shopping_context.policy_requirement) ? { policy_requirement: value.shopping_context.policy_requirement } : {}),
      ...(fields.budget?.source === 'explicit' && amount(value.shopping_context.budget_minor) ? { budget_minor: value.shopping_context.budget_minor } : {}) };
  }
  const bundles: ShoppingBundle[] = [];
  let invalidPreview = false;
  if (Array.isArray(value.bundles)) for (const option of value.bundles.slice(0, 3)) {
    if (!object(option) || !short(option.label) || !Array.isArray(option.lines) || !option.lines.length || option.lines.length > 10 ||
        !amount(option.total_minor) || (option.budget_minor !== null && !amount(option.budget_minor)) ||
        (option.within_budget !== null && typeof option.within_budget !== 'boolean') || !Array.isArray(option.missing) ||
        !option.missing.every(short)) continue;
    if (option.budget_minor === null ? option.within_budget !== null : option.within_budget !== (option.total_minor <= option.budget_minor)) continue;
    const lines: ShoppingBundleLine[] = [];
    for (const row of option.lines) {
      if (!object(row) || !short(row.sku_id) || !short(row.name) || !amount(row.quantity) || row.quantity < 1 ||
          !amount(row.unit_price_minor) || !amount(row.subtotal_minor) || typeof row.orderable !== 'boolean' ||
          row.unit_price_minor * row.quantity !== row.subtotal_minor) break;
      const attributes = parseAttributes(row.attributes);
      const candidate = items.find(item => item.sku_id === row.sku_id);
      const catalog = candidate?.attributes;
      // Older lines omit seller facts. Never join two different sellers by SKU.
      if (catalog?.['商户'] && !candidate?.snapshot_inconsistent) {
        if (attributes['商户'] && attributes['商户'] !== catalog['商户']) break;
        attributes['商户'] = catalog['商户'];
        if (catalog['店铺']) attributes['店铺'] = catalog['店铺'];
      }
      lines.push({ sku_id: row.sku_id, name: row.name, quantity: row.quantity, unit_price_minor: row.unit_price_minor,
        subtotal_minor: row.subtotal_minor, orderable: row.orderable, ...(Object.keys(attributes).length ? { attributes } : {}) });
    }
    if (lines.length !== option.lines.length || lines.reduce((sum, line) => sum + line.subtotal_minor, 0) !== option.total_minor) continue;
    const preview = option.cart_preview == null ? null : parseCartPreview(option.cart_preview, option.budget_minor as number | null, option.total_minor);
    if (option.cart_preview != null && !preview) invalidPreview = true;
    const validReplacement = amount(option.previous_total_minor) && integer(option.replacement_delta_minor) &&
      option.previous_total_minor + option.replacement_delta_minor === option.total_minor;
    bundles.push({ option_index: value.bundles.indexOf(option), label: option.label, lines, total_minor: option.total_minor,
      budget_minor: option.budget_minor as number | null, within_budget: option.within_budget as boolean | null, missing: option.missing as string[], ...(preview ? { cart_preview: preview } : {}),
      ...(validReplacement ? { previous_total_minor: option.previous_total_minor as number, replacement_delta_minor: option.replacement_delta_minor as number } : {}) });
  }
  const comparison: ShoppingComparisonItem[] = [];
  if (object(value.comparison) && Array.isArray(value.comparison.items)) {
    for (const entry of value.comparison.items.slice(0, 3)) {
      if (!object(entry) || !short(entry.sku_id) || !Array.isArray(entry.attributes) || !Array.isArray(entry.unknown)) continue;
      const original = items.find(item => item.sku_id === entry.sku_id);
      if (!original || original.snapshot_inconsistent || original.unit_price_minor !== entry.unit_price_minor) continue;
      const attributes: ShoppingComparisonItem['attributes'] = [];
      for (const attribute of entry.attributes.slice(0, 6)) {
        if (object(attribute) && short(attribute.name) && short(attribute.value) && original.attributes[attribute.name] === attribute.value) {
          attributes.push({ name: attribute.name, value: attribute.value });
        }
      }
      const knownFields = new Set(['价格', '售价', '单价', 'price', 'unit price', 'unit_price', 'unit_price_minor', '库存', 'stock', 'inventory', 'availability', 'available_quantity', '限购', '限购数量', 'purchase limit', 'limit', 'max_order_quantity']);
      const unknown = entry.unknown.filter((key): key is string => short(key) && !(key in original.attributes) && !knownFields.has(key.trim().toLowerCase())).slice(0, 6);
      comparison.push({ sku_id: entry.sku_id, attributes, unknown });
    }
  }
  // An empty but valid commerce view still advances the purchase. Returning it
  // lets the UI retire an older catalog/bundle when a cart or order arrives.
  const has_existing_cart = value.blocks.some(block => object(block) && block.type === 'cart' &&
    (!object(block.cart) || !Array.isArray(block.cart.lines) || block.cart.lines.length > 0));
  const policy_checks: PolicyCheckDisplay[] = [];
  if (Array.isArray(value.policy_checks)) for (const row of value.policy_checks.slice(0, 5)) {
    if (!object(row) || !short(row.sku_id) || !short(row.requirement) ||
        !items.some(item => item.sku_id === row.sku_id) ||
        policy_checks.some(check => check.sku_id === row.sku_id)) continue;
    const cited = (row.source_type === 'faq' || row.source_type === 'document') && short(row.source_id) && short(row.version_id);
    const status = cited && (row.status === 'met' || row.status === 'excluded') ? row.status : 'unknown';
    policy_checks.push({ sku_id: row.sku_id, requirement: row.requirement, status,
      ...(cited ? { source_type: row.source_type as 'faq' | 'document', source_id: row.source_id as string, version_id: row.version_id as string } : {}) });
  }
  const cart_lines: ShoppingView['cart_lines'] = [];
  for (const block of value.blocks) if (object(block) && block.type === 'cart' && object(block.cart) && Array.isArray(block.cart.lines)) {
    for (const line of block.cart.lines.slice(0, 50)) if (object(line) && short(line.sku_id) && short(line.name) && amount(line.quantity) && line.quantity > 0) {
      cart_lines.push({ sku_id: line.sku_id, name: line.name, quantity: line.quantity, ...(object(line.attributes) ? { attributes: line.attributes as Record<string, string> } : {}), ...(amount(line.subtotal_minor) ? { subtotal_minor: line.subtotal_minor } : {}) });
    }
  }
  let replacement_preview: ReplacementPreview | null = null;
  if (object(value.replacement_preview)) {
    const r = value.replacement_preview;
    const budget = r.budget_minor ?? null;
    const item = items.slice(0, 5).find(candidate => candidate.sku_id === r.new_sku_id);
    const cost = item && !item.snapshot_inconsistent && amount(r.quantity) ? item.unit_price_minor * r.quantity : null;
    const added = amount(cost) ? cost : null;
    const preview = budget === null || amount(budget) ? parseCartPreview(r.preview, budget, added) : null;
    if (short(r.old_sku_id) && short(r.new_sku_id) && short(r.old_name) && short(r.new_name) &&
        amount(r.quantity) && r.quantity > 0 && preview && (amount(budget) || (budget === null && preview.scope === 'unknown'))) {
      replacement_preview = { old_sku_id: r.old_sku_id, new_sku_id: r.new_sku_id, old_name: r.old_name,
        new_name: r.new_name, quantity: r.quantity, budget_minor: budget, added_minor: added, preview };
    }
  }
  const can_restore_candidates = integer(value.candidate_page_message_id) && value.candidate_page_message_id > 0;
  // A recommendation never supplies an actionable purchase, even on a mixed snapshot.
  const suggestionOnly = value.suggestion_only === true;
  return {
    ...(suggestionOnly ? { suggestion_only: true } : {}),
    ...(value.advice_preview === true && !suggestionOnly ? { advice_preview: true } : {}),
    purchase_id: !suggestionOnly && short(value.purchase_id) ? value.purchase_id : null,
    version: amount(value.version) ? value.version : null, stage: value.stage,
    items: items.slice(0, 5), context, bundles, has_existing_cart,
    bundles_stale: value.bundles_stale === true || invalidPreview,
    comparison, policy_checks, cart_lines, replacement_preview, can_restore_candidates,
  };
}

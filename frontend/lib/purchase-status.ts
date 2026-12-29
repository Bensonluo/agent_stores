import { parseCommerceApproval, type CommerceApproval } from './api';
import { parseShoppingView, type ShoppingView } from './shopping-ui';

export interface PurchaseLine { sku_id: string; name: string; quantity: number; unit_price_minor: number; subtotal_minor: number; attributes?: Record<string, string> }
export interface PurchaseCart { lines: PurchaseLine[]; subtotal_minor: number }
export interface PurchaseQuote extends PurchaseCart { shipping_minor: number; total_minor: number; expires_at: string }
export interface PurchasePayment { order_id: string; payment_id: string | null; status: string; total_minor: number }
export interface SellerProgress {
  acceptance_overdue?: boolean;
  cancel_reason?: 'cannot_deliver' | 'out_of_stock' | 'other' | 'acceptance_timeout';
  sub_id:string; store_id:string; total_minor:number; revision:number;
  fulfillment:string; after_sale:string; carrier?:string; tracking?:string; rejection?:string;
}
export interface PurchaseStatus {
  sellers?:SellerProgress[]; returnsEnabled?:boolean; sellerUnavailable?:boolean;
  purchase_id: string; version: number; stage: string; shopping: ShoppingView;
  cart: PurchaseCart | null; quote: PurchaseQuote | null; payment: PurchasePayment | null;
  status_message: string | null; approval: CommerceApproval | null;
  blocked_approval_reason?: 'policy_unverified' | 'inactive_purchase';
}

const object = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const amount = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0;
const str = (v: unknown): v is string => typeof v === 'string' && v.length > 0 && v.length <= 500;
const stages = new Set(['shopping', 'cart', 'quoted', 'submitting', 'unknown', 'awaiting_payment', 'processing', 'paid', 'refunded', 'failed', 'expired']);

function parseLines(value: unknown): PurchaseLine[] | null {
  if (!Array.isArray(value) || value.length > 50) return null;
  const lines: PurchaseLine[] = [];
  for (const line of value) {
    if (!object(line) || !str(line.sku_id) || !str(line.name) || !amount(line.quantity) || line.quantity < 1 ||
      !amount(line.unit_price_minor) || !amount(line.subtotal_minor) ||
      line.unit_price_minor * line.quantity !== line.subtotal_minor) return null;
    lines.push({ sku_id: line.sku_id, name: line.name, quantity: line.quantity, unit_price_minor: line.unit_price_minor, subtotal_minor: line.subtotal_minor, ...(object(line.attributes) ? { attributes: line.attributes as Record<string, string> } : {}) });
  }
  return lines;
}

/** Interpret only server-returned snapshots. Never revive approval from chat history. */
export function parsePurchaseStatus(value: unknown, expectedPurchaseId: string): PurchaseStatus | null {
  if (!object(value) || value.purchase_id !== expectedPurchaseId || !amount(value.version) ||
      typeof value.stage !== 'string' || !stages.has(value.stage) || !Array.isArray(value.blocks)) return null;
  const shopping = parseShoppingView(value);
  if (!shopping || shopping.purchase_id !== expectedPurchaseId) return null;
  let cart: PurchaseCart | null = null, quote: PurchaseQuote | null = null, payment: PurchasePayment | null = null;
  let status_message: string | null = null;
  let blocked_approval_reason: PurchaseStatus['blocked_approval_reason'];
  const seen = new Set<string>();
  for (const block of value.blocks) {
    if (!object(block) || typeof block.type !== 'string') continue;
    if (['cart', 'quote', 'payment', 'status'].includes(block.type)) {
      if (seen.has(block.type)) return null;
      seen.add(block.type);
    }
    if (block.type === 'cart' || block.type === 'quote') {
      const data = block.type === 'cart' ? block.cart : block.quote;
      if (!object(data) || data.currency !== 'CNY' || !amount(data.subtotal_minor)) return null;
      const lines = parseLines(data.lines);
      if (!lines || lines.reduce((total, line) => total + line.subtotal_minor, 0) !== data.subtotal_minor) return null;
      if (block.type === 'cart') cart = { lines, subtotal_minor: data.subtotal_minor };
      else {
        if (!amount(data.shipping_minor) || !amount(data.total_minor) || data.subtotal_minor + data.shipping_minor !== data.total_minor ||
            !str(data.expires_at) || !Number.isFinite(Date.parse(data.expires_at))) return null;
        quote = { lines, subtotal_minor: data.subtotal_minor, shipping_minor: data.shipping_minor, total_minor: data.total_minor, expires_at: data.expires_at };
      }
    } else if (block.type === 'payment') {
      if (!str(block.order_id) || (block.payment_id !== null && !str(block.payment_id)) || !str(block.status) ||
          !amount(block.total_minor) || block.currency !== 'CNY') return null;
      payment = { order_id: block.order_id, payment_id: block.payment_id as string | null, status: block.status, total_minor: block.total_minor };
    } else if (block.type === 'status') {
      if (block.stage !== value.stage || !str(block.message)) return null;
      status_message = block.message;
      if (block.blocked_approval_reason != null) {
        if (block.blocked_approval_reason !== 'policy_unverified' && block.blocked_approval_reason !== 'inactive_purchase') return null;
        blocked_approval_reason = block.blocked_approval_reason;
      }
    }
  }
  const approval = value.approval == null ? null : parseCommerceApproval(value.approval);
  if (value.approval != null && (!approval || approval.purchase_id !== expectedPurchaseId ||
      approval.purchase_version !== value.version || approval.stage !== value.stage)) return null;
  if (approval && (blocked_approval_reason || approval.lines.some(line => line.quantity * line.unit_price_minor !== line.subtotal_minor) ||
      (quote && approval.total_minor !== quote.total_minor) ||
      (payment && approval.total_minor !== payment.total_minor))) return null;
  return { purchase_id: expectedPurchaseId, version: value.version, stage: value.stage, shopping, cart, quote, payment, status_message, approval, ...(blocked_approval_reason ? { blocked_approval_reason } : {}) };
}

'use client';

import type { OrderAction, ShoppingAction, SupplyScope } from '@/lib/api';
import { SellerReturns } from './SellerReturns';
import type { PurchaseStatus, SellerProgress } from '@/lib/purchase-status';
import { productVariant, sellerLabel } from '@/lib/product-variant';

// The status endpoint currently supplies Chinese prose. Derive English copy
// from the typed stage, not from the wording of a particular server message.
const stages: Record<string, readonly [string, string]> = {
  shopping: ['选购中，尚未下单。', 'You are still shopping. No order has been placed.'],
  cart: ['购物车已保存，尚未下单。', 'Your cart is saved. No order has been placed.'],
  quoted: ['请核对商品、数量和金额。', 'Review the items, quantities and total before ordering.'],
  submitting: ['正在提交，请稍后查询。', 'Your request is being submitted. Check back before trying again.'],
  unknown: ['状态待核实，请先查询原单。', 'The outcome is unconfirmed. Check this purchase before trying again.'],
  awaiting_payment: ['订单已创建，尚未付款。', 'The simulated order was placed and is awaiting payment.'],
  processing: ['模拟付款处理中，请稍后查询。', 'Simulated payment is processing. Check back before trying again.'],
  paid: ['模拟付款已完成，未真实扣款。', 'Simulated payment completed. No real charge was made.'],
  refunded: ['模拟退款已完成，未发生真实交易。', 'The simulated refund is complete. No real funds moved.'],
  failed: ['模拟操作未完成，请核对当前状态。', 'The simulated operation did not complete. Check its status before trying again.'],
  expired: ['库存预留已过期，请重新选购。', 'The stock reservation expired. Please select your items again.'],
};

function statusText(purchase: PurchaseStatus, isEn: boolean) {
  if (purchase.stage === 'paid' && purchase.sellers && purchase.payment) {
    const refunded = purchase.sellers.reduce((sum, s) =>
      sum + (s.after_sale === 'refunded' ? s.total_minor : 0), 0);
    const net = purchase.payment.total_minor - refunded;
    if (refunded > 0 && net > 0) return isEn
      ? `Partial refund · Refunded ${price(refunded)} · Net paid ${price(net)} (simulated)`
      : `部分退款 · 已退 ${price(refunded)} · 退款后实付 ${price(net)}（模拟）`;
  }
  if (purchase.blocked_approval_reason === 'policy_unverified')
    return isEn ? 'A required policy condition has not been verified. Verify or change it before continuing.' : '必要政策条件仍未核实。请核实或调整要求后再继续。';
  if (purchase.blocked_approval_reason === 'inactive_purchase')
    return isEn ? 'This purchase is no longer active. Its saved details are available for review.' : '这笔购买已不是当前购买，仍可查看保留的详情。';
  if (!purchase.approval && purchase.stage === 'quoted')
    return isEn ? 'This quote is no longer available for confirmation. Refresh it before ordering.' : '报价已过期或不可用，请重新核算后再确认。';
  if (!purchase.approval && purchase.stage === 'awaiting_payment')
    return isEn ? 'This order is unpaid. Its payment confirmation is unavailable. Check the original order.' : '这笔订单尚未付款，付款确认暂不可用，请核实原订单。';
  if (!isEn && purchase.status_message) return purchase.status_message;
  return (stages[purchase.stage] ?? stages.unknown)[isEn ? 1 : 0];
}

const price = (minor: number) => `¥${(minor / 100).toFixed(2)}`;
const actionStyle = 'rounded-md border px-2 py-1 disabled:opacity-50';

export function PurchaseStatusCard({ purchase, isEn, busy, onAction, onReturn, onRefresh, onEdit, supplyScope = 'mixed' }: {
  onReturn?:(row:SellerProgress,reason:string)=>Promise<void>;
  onRefresh?: () => void;
  onEdit?: (message: string, action: ShoppingAction) => void;
  supplyScope?: SupplyScope;
  purchase: PurchaseStatus; isEn: boolean; busy: boolean;
  onAction: (message: string, action: OrderAction) => void;
}) {
  const { purchase_id, stage, cart, quote, payment, version } = purchase;
  const resumeCart = stage === 'cart' && !!cart?.lines.length;
  const editable = onEdit && !payment && purchase.blocked_approval_reason !== 'inactive_purchase'
    && ['cart', 'quoted', 'failed'].includes(stage) && cart?.lines.length ? cart.lines : null;
  const wrongSource = editable?.some(line => {
    const store = line.attributes?.['商户'];
    return supplyScope === 'merchant' ? !store || store === 'demo-store'
      : supplyScope === 'virtual' && (!!store || line.sku_id.startsWith('SKU-M'));
  });
  const canQuote = !wrongSource && !purchase.approval && !purchase.blocked_approval_reason && (resumeCart || stage === 'quoted');
  const quoteLabel = resumeCart ? (isEn ? 'Continue to checkout' : '继续结算') : (isEn ? 'Refresh this quote' : '为这笔重新报价');
  return (
    <section data-checked-purchase data-purchase-status-result tabIndex={-1} className="w-full min-w-0 rounded-lg border p-3 text-sm [overflow-wrap:anywhere]">
      <div className="flex items-center justify-between gap-2">
        <h3 className="font-medium">{isEn ? 'Current purchase status' : '当前购买状态'}</h3>
        {onRefresh && <button type="button" className={actionStyle} disabled={busy} onClick={onRefresh}>
          {isEn ? 'Refresh status' : '刷新进度'}
        </button>}
      </div>
      <p>{statusText(purchase, isEn)}</p>
      {editable && <div data-cart-editor className="my-2 divide-y rounded-md border px-3">
        {editable.map((line, index) => {
          const update = (quantity: number) => {
            if (!quantity && !window.confirm(isEn ? `Remove ${line.name} from your cart?` : `从购物车移除「${line.name}」？`)) return;
            const label = quantity === 0
              ? (isEn ? `Remove cart item ${index + 1}.` : `移除购物车第 ${index + 1} 项。`)
              : (isEn ? `Set cart item ${index + 1} to ${quantity}.` : `将购物车第 ${index + 1} 项改为 ${quantity} 件。`);
            onEdit?.(label, {action: 'edit_cart_line', purchase_id, version, sku_id: line.sku_id, quantity});
          };
          return <div className="py-2" key={line.sku_id}>
            <div className="flex justify-between gap-2">
              <strong>{line.name}</strong><span>{price(line.subtotal_minor)}</span>
            </div>
            <p className="text-xs text-muted-foreground">{[sellerLabel(line.attributes, line.sku_id), productVariant(line.attributes, line.sku_id, isEn)].filter(Boolean).join(' · ')}</p>
            <div className="mt-2 flex items-center gap-3">
              <button type="button" className={actionStyle} disabled={busy || line.quantity === 1}
                aria-label={(isEn ? 'Decrease ' : '减少') + line.name} onClick={() => update(line.quantity - 1)}>−</button>
              <span>{line.quantity}</span>
              <button type="button" className={actionStyle} disabled={busy || line.quantity >= 50}
                aria-label={(isEn ? 'Increase ' : '增加') + line.name} onClick={() => update(line.quantity + 1)}>+</button>
              <button type="button" disabled={busy} className="ml-auto py-1 text-xs underline"
                aria-label={(isEn ? 'Remove ' : '移除') + line.name} onClick={() => update(0)}>{isEn ? 'Remove' : '移除'}</button>
            </div>
          </div>;
        })}
      </div>}
      {editable && quote && <p className="text-xs">{isEn ? 'Editing the cart invalidates this quote.' : '修改购物车后，原报价将失效。'}</p>}
      {wrongSource && <p role="status" className="my-2 text-sm">{isEn
        ? 'Some items are outside the selected source. Remove them or choose All products before checkout.'
        : '购物车中有其他货源的商品，请移除这些商品或切换到「全部商品」后再结算。'}</p>}
      {!editable && !purchase.sellers?.length && (quote?.lines ?? cart?.lines ?? []).map(line =>
        <p key={line.sku_id}>{line.name} · {productVariant(line.attributes, line.sku_id, isEn)} × {line.quantity} · {price(line.subtotal_minor)}</p>)}
      {quote && (!purchase.sellers?.length || quote.shipping_minor > 0) && <p>{isEn ? 'Shipping: ' : '配送费：'}{price(quote.shipping_minor)} · {isEn ? 'Total: ' : '总计：'}{price(quote.total_minor)}</p>}
      {payment && <p>{isEn ? 'Order' : '订单'} {payment.order_id} · {isEn ? 'Original total ' : '原订单金额 '}{price(payment.total_minor)}</p>}
      <SellerReturns purchase={purchase} isEn={isEn} busy={busy} onReturn={onReturn}/>
      {!payment && cart && !quote && <p>{isEn ? 'Cart subtotal: ' : '购物车小计：'}{price(cart.subtotal_minor)}</p>}
      {canQuote && <p className="mt-1 text-xs text-muted-foreground">
        {isEn ? 'Review a fresh quote before confirming. This will not place an order.' : '下一步仅核算报价，确认后才会下单。'}
      </p>}
      {!purchase.blocked_approval_reason && (stage === 'shopping' || (stage === 'cart' && !resumeCart)) &&
        <p className="mt-1 text-xs text-muted-foreground">{isEn ? 'Tell the assistant which items to add.' : '请告诉助手要加入购物车的商品。'}</p>}
      <div className="mt-2 flex flex-wrap gap-2">
        {canQuote && <button type="button" className={actionStyle} disabled={busy}
          onClick={() => onAction(quoteLabel, { action: 'refresh_quote', purchase_id, purchase_version: version })}>{quoteLabel}</button>}
        {editable && editable.length > 1 && <button type="button" className={actionStyle} disabled={busy}
          onClick={() => {
            if (window.confirm(isEn ? 'Remove all items from this cart?' : '确定移除购物车中的所有商品？'))
              onEdit?.(isEn ? 'Clear my cart.' : '清空购物车。', { action: 'clear_cart', purchase_id, version });
          }}>{isEn ? 'Clear cart' : '清空购物车'}</button>}
        <button type="button" className={actionStyle} disabled={busy}
          onClick={() => onAction(isEn ? 'View return policy for this order.' : '查看这笔订单的退货政策。', { action: 'view_return_policy', purchase_id })}>
          {isEn ? 'View return policy' : '查看退货政策'}
        </button>
        {stage === 'paid' && !purchase.sellerUnavailable && !purchase.sellers?.some(s => ['shipped','completed'].includes(s.fulfillment) || ['requested','returning','refunded'].includes(s.after_sale)) && <button type="button" className={actionStyle} disabled={busy}
          onClick={() => onAction(isEn ? 'Request a full-order refund.' : '申请整单退款。', { action: 'request_full_refund', purchase_id })}>
          {isEn ? 'Request full-order refund' : '申请整单退款'}
        </button>}
      </div>
    </section>
  );
}

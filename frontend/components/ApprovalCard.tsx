'use client';

import { type CommerceApproval } from '@/lib/api';
import { productVariant, sellerLabel } from '@/lib/product-variant';

/**
 * Structured purchase confirmation card.
 *
 * Every rendered amount, line and deadline comes from the server's
 * structured approval payload (durable quote confirmation). When the
 * assistant's reply text disagrees with the card, the card wins — the
 * component never parses or trusts model prose.
 */
export type ApprovalCardStatus = 'active' | 'done' | 'pending' | 'unavailable' | 'dismissed';

export interface ApprovalCardProps {
  approval: CommerceApproval;
  status: ApprovalCardStatus;
  busy: boolean;
  /** Injected epoch ms so countdown rendering stays deterministic in tests. */
  now: number;
  isEn: boolean;
  onConfirm: (approval: CommerceApproval) => void;
  onCancel: (approval: CommerceApproval) => void;
  onCheck?: (purchaseId: string) => void;
}

export function approvalKey(approval: CommerceApproval): string {
  return `${approval.purchase_id}:${approval.action}:${approval.generation}:${approval.purchase_version}:${approval.quote_hash}`;
}

function formatMinor(minor: number): string {
  return `¥${(minor / 100).toFixed(2)}`;
}

function countdown(expiresAt: string, now: number): number {
  const remaining = Math.floor((Date.parse(expiresAt) - now) / 1000);
  return remaining > 0 ? remaining : 0;
}

function mmss(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  return `${String(minutes).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
}

export function ApprovalCard({ approval, status, busy, now, isEn, onConfirm, onCancel, onCheck }: ApprovalCardProps) {
  const sellers = new Map<string, { label: string; amount: number }>();
  for (const line of approval.lines) {
    const seller = sellerLabel(line.attributes, line.sku_id);
    if (!seller) continue;
    const id = line.attributes?.['商户'] || seller;
    const previous = sellers.get(id);
    sellers.set(id, {
      label: line.attributes?.['店铺'] ? seller : previous?.label ?? seller,
      amount: (previous?.amount ?? 0) + line.subtotal_minor,
    });
  }
  const orderCard = approval.action === 'confirm_order';
  const deadline = orderCard ? approval.expires_at : approval.reservation_expires_at;
  const remaining = deadline ? countdown(deadline, now) : 0;
  const expired = Boolean(deadline) && status === 'active' && remaining <= 0;
  const disabled = status !== 'active' || busy || expired;
  const title = approval.action === 'confirm_order'
    ? (isEn ? 'Confirm your order' : '请确认本次下单')
    : (isEn ? 'Confirm payment' : '请确认支付');

  return (
    <div
      data-approval-card={approvalKey(approval)}
      data-approval-status={expired ? 'expired' : status}
      role="group"
      aria-label={title}
      className={`w-full min-w-0 max-w-full rounded-lg border p-3 ${status === 'active' && !expired ? 'border-primary/40 bg-background' : 'border-border bg-muted opacity-60'}`}
    >
      <p className="text-sm font-medium">{title}</p>
      <div className="mt-2 max-w-full overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-muted-foreground">
              <th scope="col" className="text-left font-normal">{isEn ? 'Item' : '商品'}</th>
              <th scope="col" className="text-right font-normal">{isEn ? 'Qty' : '数量'}</th>
              <th scope="col" className="text-right font-normal">{isEn ? 'Unit price' : '单价'}</th>
              <th scope="col" className="text-right font-normal">{isEn ? 'Subtotal' : '小计'}</th>
            </tr>
          </thead>
          <tbody>
            {approval.lines.map(line => (
              <tr key={line.sku_id} data-approval-line={line.sku_id}>
                <td className="min-w-16 py-0.5 pr-1 [overflow-wrap:anywhere]">{line.name || line.sku_id}<span className="block font-medium">{sellerLabel(line.attributes, line.sku_id)}</span><span className="block text-muted-foreground">{productVariant(line.attributes, line.sku_id, isEn)}</span></td>
                <td className="whitespace-nowrap py-0.5 pl-1 text-right">{line.quantity}</td>
                <td className="whitespace-nowrap py-0.5 pl-1 text-right">{formatMinor(line.unit_price_minor)}</td>
                <td className="whitespace-nowrap py-0.5 pl-1 text-right">{formatMinor(line.subtotal_minor)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {sellers.size > 1 && <div className="my-2 space-y-1 border-y py-2 text-xs" data-seller-summary>
        <b>{isEn ? 'One payment · seller subtotals' : '合并付款 · 按店铺列出小计'}</b>
        {Array.from(sellers, ([seller, { label, amount }]) => <p className="flex justify-between gap-2" key={seller}><span className="break-words">{label}</span><span>{formatMinor(amount)}</span></p>)}
      </div>}
      <p className="mt-2 text-sm font-medium">
        {isEn ? 'Total: ' : '合计：'}
        <span data-approval-total>{formatMinor(approval.total_minor)}</span>
      </p>
      {status === 'active' && <p className="mt-1 text-xs text-muted-foreground" data-approval-meta>
        {orderCard
          ? (expired
            ? (isEn ? 'Quote expired — request a new quote before ordering.' : '报价已过期，请重新试算后再下单。')
            : (isEn ? `Quote expires in ${mmss(remaining)}` : `报价 ${mmss(remaining)} 后过期`))
          : deadline
            ? (expired
              ? (isEn ? 'Stock reservation expired — start a new purchase.' : '库存预留已过期，请重新购买。')
              : (isEn ? `Stock reserved for ${mmss(remaining)}` : `库存保留 ${mmss(remaining)}`))
            : (isEn ? 'Order created; awaiting payment.' : '订单已创建，等待支付。')}
      </p>}
      <p className="mt-1 text-xs text-muted-foreground">
        {isEn
          ? 'Amounts come from the server-confirmed quote and prevail over the reply text.'
          : '金额来自服务端确认的报价，与回复文字不符时以本卡为准。'}
      </p>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={disabled}
          onClick={() => onConfirm(approval)}
          aria-label={orderCard ? (isEn ? "Confirm order" : "确认下单") : (isEn ? "Confirm payment" : "确认支付")}
          data-approval-confirm
          className="rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:cursor-default disabled:opacity-50"
        >
          {orderCard ? (isEn ? "Confirm order" : "确认下单") : (isEn ? "Confirm payment" : "确认支付")}
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => onCancel(approval)}
          aria-label={orderCard ? (isEn ? 'Not now' : '暂不下单') : (isEn ? 'Pay later' : '暂不支付')}
          data-approval-cancel
          className="rounded-md border px-3 py-1.5 text-sm disabled:cursor-default disabled:opacity-50"
        >
          {orderCard ? (isEn ? 'Not now' : '暂不下单') : (isEn ? 'Pay later' : '暂不支付')}
        </button>
        {status === 'done' && (
          <span className="text-xs text-muted-foreground" data-approval-done>
            {isEn ? 'Completed' : '已完成'}
          </span>
        )}
        {status === 'pending' && (
          <span className="text-xs text-muted-foreground" data-approval-pending>
            {isEn ? 'Status unconfirmed. Check this purchase before continuing.' : '操作状态待核实，请查询这笔购买后再继续。'}
          </span>
        )}
        {status === 'unavailable' && (
          <span className="text-xs text-muted-foreground" data-approval-unavailable>
            {isEn ? 'This confirmation is no longer available. Check this purchase.' : '当前确认已失效，请查询这笔购买的状态。'}
          </span>
        )}
        {status === 'dismissed' && (
          <span className="text-xs text-muted-foreground" data-approval-cancelled>
            {isEn ? 'Closed; check the conversation for the result.' : '已收起，请查看对话中的处理结果。'}
          </span>
        )}
        {onCheck && (expired || status === 'pending' || status === 'unavailable') && (
          <button type="button" disabled={busy} data-approval-check
            onClick={() => onCheck(approval.purchase_id)}
            className="rounded-md border px-3 py-1.5 text-sm disabled:opacity-50">
            {isEn ? 'Check this purchase' : '查询这笔购买'}
          </button>
        )}
      </div>
    </div>
  );
}

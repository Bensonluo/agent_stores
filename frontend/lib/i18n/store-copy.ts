/** Bilingual copy for the Agent Store landing page.
 *
 * Both trees are rendered into the static HTML and gated by CSS on
 * html[data-locale] (pinned before first paint by the bootstrap in
 * `lib/i18n/context.tsx`; manual EN / 中文 toggle in the nav). This keeps
 * first paint in the visitor's locale with zero hydration swap. Keep both
 * trees structurally identical — the page test asserts key parity so a
 * missing translation fails the suite.
 *
 * Rich paragraphs with inline emphasis are stored as segment arrays
 * (`{ t, b }` = text + bold); everything else is plain strings. */

import type { Locale } from './context';
import type { ChatApiStatus } from '../chat-display';

export interface CopySegment {
  t: string;
  b?: boolean;
}

export interface StoreCopy {
  nav: { demo: string; trust: string; service: string; merchant: string; code: string };
  toggle: { toEn: string; toZh: string };
  hero: {
    kicker: string;
    sub: string;
    lede: CopySegment[];
    ctaPrimary: string;
    ctaSupport: string;
    note: string;
  };
  demo: {
    chatHead: string;
    /** Live connection status — mirrors the island's health probe, never a
     * hardcoded "online". */
    status: Record<ChatApiStatus, string>;
  };
  trust: {
    h: string;
    p: string;
    cards: { title: string; body: CopySegment[] }[];
  };
  service: {
    h: string;
    p: string;
    cards: { title: string; body: string }[];
    cta: string;
  };
  bounds: {
    h: string;
    items: { v: string; k: string }[];
  };
  footer: {
    demo: string;
    code: string;
    builtBy: string;
    legal: string;
  };
}

const zh: StoreCopy = {
  nav: {
    demo: '开始对话',
    trust: '购物流程',
    service: '售后帮助',
    code: '开源代码',
    merchant: '商户工作台',
  },
  toggle: { toEn: 'EN', toZh: '中文' },
  hero: {
    kicker: 'AI 购物与售后助手',
    sub: '从选购到售后，一个对话完成',
    lede: [
      { t: '说出预算和偏好，比较商品、搭配组合。' },
      { t: '看清报价再决定是否下单', b: true },
      { t: '，也可以直接询问订单和退货问题。' },
    ],
    ctaPrimary: '开始选购',
    ctaSupport: '咨询售后',
    note: '无需注册 · 模拟商品与支付，不发生真实交易',
  },
  demo: {
    chatHead: '购物与售后对话',
    status: { checking: '连接中…', online: '在线', offline: '暂不可用' },
  },
  trust: {
    h: '每一步，由你决定',
    p: '从选择商品到核实订单，交易记录和确认步骤始终可见。',
    cards: [
      {
        title: '比较与试算',
        body: [
          { t: '比较规格、价格和预算。' },
          { t: '随时更换单品，保留原有购物车', b: true },
          { t: '。' },
        ],
      },
      {
        title: '报价与确认',
        body: [
          { t: '核对实际报价金额后再下单，' },
          { t: '付款另需一次确认', b: true },
          { t: '。' },
        ],
      },
      {
        title: '异常时先核对，不重复执行',
        body: [
          { t: '连接中断时，' },
          { t: '先查询原单状态', b: true },
          { t: '，再决定下一步。' },
        ],
      },
    ],
  },
  service: {
    h: '售后接着办',
    p: '无需先购物也能咨询政策，有订单时直接接续处理。',
    cards: [
      {
        title: '查看订单',
        body: '查看自己的订单和付款状态，了解当前进展。',
      },
      {
        title: '咨询政策',
        body: '查看退货运费等政策及来源，选购前也能询问。',
      },
      {
        title: '申请模拟退款',
        body: '在订单中查看可用的退款方式。按店售后开放时，可以单独选择一家店申请。',
      },
      {
        title: '登记人工协助',
        body: '复杂问题可登记工单，记录当前对话和订单背景。',
      },
    ],
    cta: '开始售后咨询',
  },
  bounds: {
    h: '开发者信息与验证范围',
    items: [
      { v: '本地回归', k: '覆盖选购、确认与售后流程' },
      { v: '≤ 5', k: '每轮商品候选上限' },
      { v: '20 / 30', k: '单轮步骤 / 模型调用上限' },
      { v: '300s', k: '报价有效期' },
    ],
  },
  footer: {
    demo: '在线体验',
    code: '工程实现（GitHub）',
    builtBy: 'Built by Peng Luo · benluo.art',
    legal: '© 2026 Agent Store — 演示项目：模拟商品目录与模拟支付，不产生真实交易',
  },
};

const en: StoreCopy = {
  nav: {
    demo: 'Start a chat',
    trust: 'How it works',
    service: 'Support',
    code: 'Source code',
    merchant: 'Merchant workspace',
  },
  toggle: { toEn: 'EN', toZh: '中文' },
  hero: {
    kicker: 'AI shopping and support assistant',
    sub: 'Shopping and support, in one conversation',
    lede: [
      { t: 'Share your budget and preferences to compare products and build a bundle. ' },
      { t: 'Review the quote before ordering', b: true },
      { t: ', or go straight to questions about orders and returns.' },
    ],
    ctaPrimary: 'Start shopping',
    ctaSupport: 'Ask for support',
    note: 'No sign-up required · simulated catalog and payments, no real transactions',
  },
  demo: {
    chatHead: 'Shopping and support chat',
    status: { checking: 'checking…', online: 'online', offline: 'unavailable' },
  },
  trust: {
    h: 'You decide at every step',
    p: 'From choosing products to checking orders, you can see the confirmation steps and transaction status.',
    cards: [
      {
        title: 'Compare and estimate',
        body: [
          { t: 'Compare specifications, prices and budget. ' },
          { t: 'Swap an item while keeping the rest of your cart', b: true },
          { t: '.' },
        ],
      },
      {
        title: 'Quote and confirmation',
        body: [
          { t: 'Review the price before placing an order. ' },
          { t: 'Payment requires a separate confirmation', b: true },
          { t: '.' },
        ],
      },
      {
        title: 'Check before retrying',
        body: [
          { t: 'If the connection drops, ' },
          { t: 'check the original order status', b: true },
          { t: ' before deciding what to do next.' },
        ],
      },
    ],
  },
  service: {
    h: 'Support in the same conversation',
    p: 'Ask about policies without placing an order, or get help with an existing one.',
    cards: [
      {
        title: 'Check an order',
        body: 'Review the current status and payment of orders from your session.',
      },
      {
        title: 'Ask about policies',
        body: 'Check return shipping and policy sources before or after shopping.',
      },
      {
        title: 'Request a simulated refund',
        body: 'Review refund options on your order. When available, request a return for just one store.',
      },
      {
        title: 'Request human assistance',
        body: 'Complex issues can be recorded as support tickets with conversation and order context for follow-up.',
      },
    ],
    cta: 'Ask for support',
  },
  bounds: {
    h: 'Developer information and verification',
    items: [
      { v: 'Local tests', k: 'cover shopping, confirmations and support' },
      { v: '≤ 5', k: 'product candidates per turn' },
      { v: '20 / 30', k: 'steps / model calls per turn' },
      { v: '300s', k: 'quote validity' },
    ],
  },
  footer: {
    demo: 'Live demo',
    code: 'The code (GitHub)',
    builtBy: 'Built by Peng Luo · benluo.art',
    legal: '© 2026 Agent Store — a demo: simulated catalog and mock payments, no real transactions',
  },
};

export const storeCopy: Record<Locale, StoreCopy> = { zh, en };

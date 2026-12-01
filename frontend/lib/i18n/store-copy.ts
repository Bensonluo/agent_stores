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

export interface FlowStep {
  label: string;
  gate: boolean;
}

export interface StoreCopy {
  nav: { demo: string; trust: string; service: string; code: string };
  toggle: { toEn: string; toZh: string };
  hero: {
    kicker: string;
    sub: string;
    lede: CopySegment[];
    ctaPrimary: string;
    ctaGhost: string;
    note: string;
  };
  flow: {
    buyTag: string;
    serviceTag: string;
    buySteps: FlowStep[];
    serviceSteps: FlowStep[];
  };
  demo: {
    h: string;
    p: string;
    chatHead: string;
    caption: string;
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
    demo: '在线体验',
    trust: '为什么可信',
    service: '智能客服',
    code: '工程实现',
  },
  toggle: { toEn: 'EN', toZh: '中文' },
  hero: {
    kicker: 'AGENT STORE · OPEN SOURCE',
    sub: '从选购到售后，一个对话完成',
    lede: [
      { t: '说出你的需求，Agent 会搜索、比较并整理推荐。' },
      { t: '下单、付款和退款，都由你确认后执行', b: true },
      { t: '；订单查询、政策解答和人工协助，也能在同一段对话里完成。' },
    ],
    ctaPrimary: '开始体验 ↓',
    ctaGhost: '查看开源实现 →',
    note: '产品演示 · 模拟商品与支付，不发生真实交易',
  },
  flow: {
    buyTag: '购物',
    serviceTag: '售后',
    buySteps: [
      { label: '搜索', gate: false },
      { label: '比较', gate: false },
      { label: '报价', gate: false },
      { label: '◉ 确认下单', gate: true },
      { label: '创建订单', gate: false },
      { label: '◉ 确认付款', gate: true },
    ],
    serviceSteps: [
      { label: '订单查询', gate: false },
      { label: '政策解答', gate: false },
      { label: '◉ 确认退款', gate: true },
      { label: '人工协助', gate: false },
    ],
  },
  demo: {
    h: '无需注册，直接体验',
    p: '试试「送女友一副降噪耳机，预算 400 元以内」。你可以查看推荐、调整选择，再决定是否下单。',
    chatHead: 'Agent Store · 购物助手',
    caption: '实际产品界面 · 关键操作由你确认',
    status: { checking: '连接中…', online: '在线', offline: '暂不可用' },
  },
  trust: {
    h: '关键操作，由你确认',
    p: '每项关键操作都有明确的状态和确认步骤。商品、订单与支付信息以交易系统记录为准。',
    cards: [
      {
        title: '先说明，再执行',
        body: [
          { t: '下单和付款分别确认。申请退款时，系统会列出订单与金额，' },
          { t: '等你针对该订单再次确认', b: true },
          { t: '。页面中的订单状态来自交易系统。' },
        ],
      },
      {
        title: '价格提醒，不会自动下单',
        body: [
          { t: '设定目标价格，符合条件时收到一次提醒。' },
          { t: '是否购买由你决定', b: true },
          { t: '，提醒到期后自动失效。' },
        ],
      },
      {
        title: '异常时先核对，不重复执行',
        body: [
          { t: '连接中断或结果未知时，系统先核对原订单、支付或退款，' },
          { t: '不会直接再提交一次', b: true },
          { t: '。重复确认也不会创建额外订单或退款。' },
        ],
      },
    ],
  },
  service: {
    h: '从订单查询到人工协助',
    p: '在同一段对话里查询订单、了解政策、申请退款或转接人工，无需反复说明背景。',
    cards: [
      {
        title: '订单进展，一目了然',
        body: '从订单记录还原关键节点，当前状态和处理进展清楚可见；只能查看自己的订单。',
      },
      {
        title: '政策回答，附上出处',
        body: '退货、退款和配送问题附具体政策来源，方便核对，而不是只给一句笼统答案。',
      },
      {
        title: '退款申请，确认后办理',
        body: '「我要退款」只是提出申请。系统会列出订单和金额，等你再次确认；订单状态变化或确认过期后，需要重新申请。',
      },
      {
        title: '需要人工时，顺畅交接',
        body: '复杂问题可生成工单，并保留当前对话和订单背景，减少重复描述。',
      },
    ],
    cta: '试试「退货政策是什么」或「我要退款」↓',
  },
  bounds: {
    h: '实现约束与验证结果',
    items: [
      { v: '8,347', k: '本地测试通过 · 94.61% 覆盖率' },
      { v: '≤ 5', k: '每轮商品候选上限' },
      { v: '20 / 30', k: '单轮步骤 / 模型调用上限' },
      { v: '300s', k: '报价有效期' },
      { v: '5 / 30d', k: '降价提醒数量 / 有效期' },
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
    demo: 'Live demo',
    trust: 'Why trust it',
    service: 'Support',
    code: 'The code',
  },
  toggle: { toEn: 'EN', toZh: '中文' },
  hero: {
    kicker: 'AGENT STORE · OPEN SOURCE',
    sub: 'Shopping and support, in one conversation',
    lede: [
      { t: 'Tell it what you need, and it will search, compare, and recommend. ' },
      { t: 'Ordering, payment, and refunds proceed only with your confirmation', b: true },
      { t: '; order lookup, policy answers, and human support are part of the same conversation.' },
    ],
    ctaPrimary: 'Try the demo ↓',
    ctaGhost: 'View the source →',
    note: 'Product demo · simulated catalog and payments, no real transactions',
  },
  flow: {
    buyTag: 'Shop',
    serviceTag: 'Support',
    buySteps: [
      { label: 'Search', gate: false },
      { label: 'Compare', gate: false },
      { label: 'Quote', gate: false },
      { label: '◉ Confirm order', gate: true },
      { label: 'Order created', gate: false },
      { label: '◉ Confirm payment', gate: true },
    ],
    serviceSteps: [
      { label: 'Order lookup', gate: false },
      { label: 'Policy answers', gate: false },
      { label: '◉ Confirm refund', gate: true },
      { label: 'Human support', gate: false },
    ],
  },
  demo: {
    h: 'No sign-up. Just start.',
    p: 'Try “noise-cancelling earbuds as a gift, under ¥400.” Browse the recommendations, adjust your selection, and decide whether to place an order.',
    chatHead: 'Agent Store · Shopping assistant',
    caption: 'Live product interface · you confirm the important actions',
    status: { checking: 'checking…', online: 'online', offline: 'unavailable' },
  },
  trust: {
    h: 'You approve the important actions',
    p: 'Every important action has a clear status and confirmation step. Product, order, and payment details come from the commerce system.',
    cards: [
      {
        title: 'Confirmation before execution',
        body: [
          { t: 'Ordering and payment are confirmed separately. For a refund, you see the order and amount, ' },
          { t: 'then confirm that specific order', b: true },
          { t: '. The order status on screen comes from the commerce system.' },
        ],
      },
      {
        title: 'Price alerts, not automatic orders',
        body: [
          { t: 'Set a target price and receive one notification when it is met. ' },
          { t: 'You decide whether to buy', b: true },
          { t: '; expired alerts simply stop.' },
        ],
      },
      {
        title: 'Check before retrying',
        body: [
          { t: 'After a disconnect or an unknown outcome, the system checks the original order, payment, or refund ' },
          { t: 'rather than submitting it again', b: true },
          { t: '. Repeated confirmations do not create extra orders or refunds.' },
        ],
      },
    ],
  },
  service: {
    h: 'From order questions to human support',
    p: 'Look up an order, review a policy, request a refund, or contact a person in the same conversation — without repeating the background.',
    cards: [
      {
        title: 'A clear order timeline',
        body: 'Key events are rebuilt from order records, so the current status and progress are easy to follow. You can only view your own orders.',
      },
      {
        title: 'Policy answers with sources',
        body: 'Answers about returns, refunds, and delivery include the relevant policy source, so you can check the details yourself.',
      },
      {
        title: 'Request first, confirm to proceed',
        body: '“I want a refund” only creates a request. You review the order and amount before confirming. If the order changes or the confirmation expires, you start again.',
      },
      {
        title: 'A smooth handoff to a person',
        body: 'Complex issues can open a support ticket with the conversation and order context attached, so there is less to explain again.',
      },
    ],
    cta: 'Try “what is the return policy” or “I want a refund” ↓',
  },
  bounds: {
    h: 'Implementation limits and verification',
    items: [
      { v: '8,347', k: 'tests passed locally · 94.61% coverage' },
      { v: '≤ 5', k: 'product candidates per turn' },
      { v: '20 / 30', k: 'steps / model calls per turn' },
      { v: '300s', k: 'quote validity' },
      { v: '5 / 30d', k: 'price alerts / validity' },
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

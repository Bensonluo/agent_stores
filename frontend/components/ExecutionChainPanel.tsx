'use client';

/**
 * Live execution-chain panel for the CS agent demo.
 *
 * Renders pipeline trace events (multiplexed onto the chat SSE stream by the
 * backend) as per-turn stage cards: 意图/槽位/检索/记忆/声明门控/工具链/转人工,
 * plus client-measured turn metrics (TTFT, total, chunks, events).
 * Pure presentational + one pure reducer — all streaming lives in the chat
 * component that feeds it.
 */

import { Activity, Gauge, Loader2 } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import type { TraceEvent } from '@/lib/api';
import { useLanguage } from '@/lib/i18n/context';

// —— stage metadata ——————————————————————————————————————————————

type StageIcon = typeof Activity;

const STAGE_META: Record<string, { label: [string, string]; icon: StageIcon }> = {
  'cs.guardrail_input': { label: ['输入护栏', 'Input Guardrail'], icon: Activity },
  'cs.intent': { label: ['意图识别', 'Intent'], icon: Activity },
  'cs.slots': { label: ['槽位抽取', 'Slot Filling'], icon: Activity },
  'cs.faq': { label: ['FAQ 快速路径', 'FAQ Fast Path'], icon: Activity },
  'cs.retrieval': { label: ['混合检索', 'Hybrid Retrieval'], icon: Activity },
  'cs.memory': { label: ['记忆召回', 'Memory Recall'], icon: Activity },
  'cs.claim_gate': { label: ['声明门控', 'Claim Gate'], icon: Activity },
  'cs.agent': { label: ['Agent 工具循环', 'Agent Tool Loop'], icon: Activity },
  'cs.tool': { label: ['工具执行', 'Tool Execution'], icon: Activity },
  'cs.generation': { label: ['LLM 生成', 'LLM Generation'], icon: Activity },
  'cs.direct': { label: ['直答生成', 'Direct Response'], icon: Activity },
  'cs.handoff': { label: ['转人工', 'Human Handoff'], icon: Activity },
  'cs.pipeline': { label: ['管道入口', 'Pipeline Entry'], icon: Activity },
  'cs.pipeline.stream': { label: ['流式管道', 'Streaming Pipeline'], icon: Activity },
  'cs.persistence': { label: ['会话持久化', 'Persistence'], icon: Activity },
  'cs.policy_gate': { label: ['政策条件核验', 'Policy eligibility'], icon: Activity },
  'cs.checkout': { label: ['核对报价', 'Quote review'], icon: Activity },
  'cs.preview': { label: ['试算金额', 'Price preview'], icon: Activity },
  'cs.cart_edit': { label: ['修改购物车', 'Cart update'], icon: Activity },
  'cs.cart_intent': { label: ['核对购物车变更', 'Cart intent check'], icon: Activity },
  'cs.selection': { label: ['核对所选商品', 'Product selection'], icon: Activity },
  'cs.confirm': { label: ['核验用户确认', 'Confirmation check'], icon: Activity },
  'cs.order_assistance': { label: ['订单与售后', 'Order assistance'], icon: Activity },
  'cs.query_rewrite': { label: ['改写检索问题', 'Query rewrite'], icon: Activity },
  'cs.cache': { label: ['查询回答缓存', 'Answer cache'], icon: Activity },
  'cs.semantic_cache': { label: ['语义缓存', 'Semantic cache'], icon: Activity },
};


const TOOL_META: Record<string, [string, string]> = {
  // Shopping tools
  commerce_graph_context: ['商品图谱语义查询', 'Product Graph Context'],
  commerce_graph_upsert: ['图谱更新', 'Graph Upsert'],
  commerce_discover_catalog: ['商品类目发现', 'Catalog Discovery'],
  commerce_propose_category: ['动态铸类', 'Dynamic Category Mint'],
  commerce_search_products: ['商品搜索', 'Product Search'],
  commerce_get_product: ['商品详情查询', 'Product Detail'],
  commerce_update_cart_lines: ['更新购物车', 'Update Cart'],
  commerce_update_shopping_context: ['更新选购需求', 'Update shopping needs'],
  commerce_edit_cart: ['修改购物车', 'Edit cart'],
  commerce_get_order_timeline: ['回查订单流程', 'Order timeline'],
  commerce_list_recent_orders: ['查询最近订单', 'Recent orders'],
  commerce_save_preference: ['保留偏好', 'Save preference'],
  commerce_forget_preference: ['清除偏好', 'Forget preference'],
  commerce_compare_products: ['比较商品', 'Compare products'],
  commerce_refund_order: ['申请整单退款', 'Request full refund'],
  commerce_prepare_checkout: ['生成报价', 'Prepare Quote'],
  commerce_purchase_status: ['查询购买状态', 'Purchase Status'],
  commerce_commit_checkout: ['确认下单', 'Commit Checkout'],
  commerce_mock_pay: ['模拟付款', 'Mock Payment'],
  commerce_remember_unsupported_domain: ['记录目录外领域', 'Remember Unsupported Domain'],
  // Support / knowledge tools
  search_knowledge_base: ['知识库检索', 'Knowledge Search'],
  escalate_to_human: ['转人工', 'Escalate to Human'],
  process_refund: ['处理退款', 'Process Refund'],
  process_return: ['处理退货', 'Process Return'],
  query_order_status: ['订单状态查询', 'Order Status'],
  track_shipping: ['物流跟踪', 'Shipping Tracking'],
  submit_complaint: ['提交投诉', 'Submit Complaint'],
  get_recent_orders: ['最近订单查询', 'Recent Orders'],
};

function toolTitle(stage: string, detail: unknown): [string, string] | undefined {
  if (stage !== 'cs.tool' || !isRecord(detail)) return undefined;
  const tool = typeof detail.tool === 'string' ? detail.tool.trim() : '';
  if (!tool) return undefined;
  return Object.prototype.hasOwnProperty.call(TOOL_META, tool)
    ? TOOL_META[tool]
    : [tool, tool];
}

export interface StageCard {
  key: number;
  stage: string;
  status: 'running' | 'done' | 'error' | 'incomplete' | 'info';
  spanId?: number;
  parentSpanId?: number;
  sequence?: number;
  tool?: string;
  ms?: number;
  title?: [string, string];
  details: Record<string, unknown>[];
}

export interface TurnStats {
  ttftMs: number | null;
  totalMs: number | null;
  chunkCount: number;
  eventCount: number;
  stagesDone: number;
}

export const EMPTY_STATS: TurnStats = {
  ttftMs: null,
  totalMs: null,
  chunkCount: 0,
  eventCount: 0,
  stagesDone: 0,
};

/** Merge one trace event into the stage-card list (pure). */
export function applyTraceEvent(
  cards: StageCard[],
  ev: TraceEvent,
  nextKey: { n: number },
): StageCard[] {
  const tool = ev.stage === 'cs.tool' ? textValue(ev.detail?.tool) : '';
  let previous: StageCard | undefined;
  if (ev.span_id !== undefined) {
    previous = cards.find(card => card.spanId === ev.span_id);
    if (previous && (previous.stage !== ev.stage || ev.status === 'start' ||
        previous.status === 'done' || previous.status === 'error' ||
        (ev.sequence !== undefined && ev.sequence <= (previous.sequence ?? 0)))) return cards;
  } else if (ev.status !== 'start') {
    // Legacy streams cannot disambiguate simultaneous invocations of the
    // same tool. Never let an untagged frame change an identified span.
    const matches = cards.filter(card => card.spanId === undefined && card.stage === ev.stage &&
      (card.status === 'running' || card.status === 'info') && (!tool || card.tool === tool));
    if (matches.length === 1) previous = matches[0];
  }
  const card: StageCard = previous ? { ...previous } : {
    key: nextKey.n++,
    stage: ev.stage,
    spanId: ev.span_id,
    parentSpanId: ev.parent_span_id,
    tool,
    status: ev.status === 'detail' ? 'info' : 'running',
    details: [],
  };
  card.sequence = ev.sequence;
  card.title ??= toolTitle(ev.stage, ev.detail);
  if (ev.status === 'detail') card.details = [...card.details, ev.detail ?? {}];
  if (ev.status === 'end' || ev.status === 'error') {
    card.status = ev.status === 'error' || ev.detail?.ok === false ? 'error' : 'done';
    card.ms = ev.ms;
    if (ev.stage === 'cs.generation' && ev.detail?.step !== undefined) {
      card.details = [...card.details, ev.detail];
    }
  }
  return previous ? cards.map(item => item === previous ? card : item) : [...cards, card];
}

interface TraceTurn {
  turn: number;
  replyId: string;
  question: string;
  stages: StageCard[];
  stats: TurnStats;
}

type TraceUpdate =
  | { type: 'reset' }
  | { type: 'begin'; replyId: string; question: string }
  | { type: 'event'; replyId: string; event: TraceEvent }
  | { type: 'firstToken'; replyId: string; ms: number }
  | { type: 'finish'; replyId: string; ms: number; chunks: number };

/** Only the latest five turns of the current browser session have live
 * evidence. Restoring persisted messages never reconstructs missing traces. */
export function updateTraceHistory(turns: TraceTurn[], update: TraceUpdate): TraceTurn[] {
  if (update.type === 'reset') return [];
  const latest = turns[0];
  if (update.type === 'begin') {
    return [{
      turn: (latest?.turn ?? 0) + 1,
      replyId: update.replyId,
      question: update.question.slice(0, 100),
      stages: [],
      stats: EMPTY_STATS,
    }, ...turns.slice(0, 4)];
  }
  if (!latest || latest.replyId !== update.replyId || latest.stats.totalMs !== null) return turns;
  let stages = latest.stages;
  const stats = { ...latest.stats };
  if (update.type === 'event') {
    stages = applyTraceEvent(stages, update.event, { n: stages.length + 1 });
    stats.eventCount += 1;
    stats.stagesDone = stages.filter(stage => stage.status === 'done').length;
  } else if (update.type === 'firstToken') {
    stats.ttftMs = update.ms;
  } else {
    stages = stages.map(card => card.status === 'running' ? { ...card, status: 'incomplete' } : card);
    stats.chunkCount = update.chunks;
    stats.totalMs = update.ms;
  }
  return [{ ...latest, stages, stats }, ...turns.slice(1)];
}

function fmtMs(ms: unknown): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0) return '';
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
}

// —— per-stage detail rendering ————————————————————————————————————

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function stringItems(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item: unknown): item is string => typeof item === 'string' && item.trim().length > 0)
    : [];
}

function textValue(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback;
}

function countValue(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function positiveCount(value: unknown): number | null {
  const count = countValue(value);
  return count !== null && count > 0 ? count : null;
}

function isScalar(value: unknown): value is string | number | boolean {
  return typeof value === 'string' || typeof value === 'boolean' ||
    (typeof value === 'number' && Number.isFinite(value));
}

const TASK_LABELS: Record<string, [string, string]> = {
  shopping: ['选购', 'Shopping'],
  policy: ['政策咨询', 'Policy'],
  policy_gate: ['核验政策条件', 'Eligibility check'],
  support: ['客服', 'Support'],
  order_status: ['订单状态', 'Order status'],
  recent_orders: ['最近订单', 'Recent orders'],
  guidance: ['操作指引', 'Guidance'],
};

function DetailView({ stage, d, isEn }: { stage: string; d: Record<string, unknown>; isEn: boolean }) {
  if (stage === 'cs.intent') {
    const conf = typeof d.confidence === 'number' && Number.isFinite(d.confidence) &&
      d.confidence >= 0 && d.confidence <= 1 ? Math.round(d.confidence * 100) : null;
    const tasks = stringItems(d.tasks).filter(task => Object.hasOwn(TASK_LABELS, task));
    return (
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-indigo-500">
          {textValue(d.intent, '?')}
        </span>
        {conf != null && (
          <span className="text-muted-foreground">
            {isEn ? 'confidence' : '置信度'} <span className="font-mono">{conf}%</span>
          </span>
        )}
        {tasks.length > 1 && (
          <p className="w-full">{tasks.map(task => TASK_LABELS[task][isEn ? 1 : 0]).join(' · ')}</p>
        )}
      </div>
    );
  }
  if (stage === 'cs.generation') {
    const step = countValue(d.step);
    const limit = positiveCount(d.max_steps);
    const tokens = countValue(d.total_tokens);
    if (step === null) return null;
    return (
      <div className="text-xs text-muted-foreground">
        {isEn ? 'Planner step ' : '规划步骤 '}{step + 1}{limit ? ` / ${limit}` : ''}
        {tokens !== null && ` · ${tokens} tokens`}
      </div>
    );
  }
  if (stage === 'cs.slots') {
    const filledEntries = Object.entries(isRecord(d.filled_slots) ? d.filled_slots : {});
    const fieldsKnown = (d.filled_slots === undefined || isRecord(d.filled_slots)) &&
      filledEntries.every(([, value]) => isScalar(value)) &&
      (d.pending_slots === undefined || (Array.isArray(d.pending_slots) && d.pending_slots.every(value => typeof value === 'string')));
    const filled = filledEntries
      .filter(([, value]) => isScalar(value));
    const pending = stringItems(d.pending_slots);
    return (
      <div className="flex flex-wrap gap-1.5 text-xs">
        {filled.map(([k, v]) => (
          <span key={k} className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-600">
            {k}={String(v).slice(0, 18)}
          </span>
        ))}
        {pending.map((k) => (
          <span key={k} className="rounded-full bg-amber-500/15 px-2 py-0.5 text-amber-600">
            {k}?
          </span>
        ))}
        {!filled.length && !pending.length && (
          <span className="text-muted-foreground">
            {fieldsKnown ? (isEn ? 'no slots' : '无槽位') : (isEn ? 'slot details unavailable' : '槽位信息未知')}
          </span>
        )}
      </div>
    );
  }
  if (stage === 'cs.retrieval') {
    const sources = stringItems(d.sources);
    return (
      <div className="text-xs">
        <div className="flex items-center gap-2">
          <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-sky-600">
            {textValue(d.mode, '?')}
          </span>
          <span className="text-muted-foreground">
            {isEn ? `${countValue(d.docs) ?? '?'} hits` : `命中 ${countValue(d.docs) ?? '?'} 条`}
          </span>
        </div>
        {sources.length > 0 && (
          <div className="mt-1 flex flex-col gap-0.5 font-mono text-[10px] text-muted-foreground">
            {sources.map((s, i) => (
              <span key={i} className="truncate">↳ {s}</span>
            ))}
          </div>
        )}
      </div>
    );
  }
  if (stage === 'cs.claim_gate') {
    if (d.action === 'rewrite') {
      return (
        <div className="rounded-md border border-red-500/40 bg-red-500/10 p-2 text-xs">
          <div className="mb-1 font-medium text-red-600">
            {isEn ? 'Claim intercepted' : '声明拦截'} · {textValue(d.reason)}
          </div>
          <div className="font-mono text-[11px] text-muted-foreground line-through decoration-red-500/70">
            {textValue(d.clause)}
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-emerald-600">↳ {textValue(d.grounded)}</div>
        </div>
      );
    }
    const facts = countValue(d.facts);
    return (
      <div className="flex items-center gap-1.5 text-xs text-emerald-600">
        {facts === null ? (isEn ? 'fact count unavailable' : '事实数量未知') : isEn
          ? `${facts} curated facts verified`
          : `${facts} 条策展事实校验通过`}
      </div>
    );
  }
  if (stage === 'cs.agent' || stage === 'cs.tool') {
    const tools = stringItems(d.tools);
    const toolsKnown = d.tools === undefined || (Array.isArray(d.tools) && d.tools.every(value => typeof value === 'string'));
    return (
      <div className="flex flex-wrap items-center gap-1 text-xs">
        {tools.length ? (
          tools.map((t, i) => (
            <span key={i} className="flex items-center gap-1">
              {i > 0 && <span className="text-muted-foreground">→</span>}
              <span className="rounded bg-violet-500/15 px-1.5 py-0.5 font-mono text-violet-600">{t}</span>
            </span>
          ))
        ) : (
          <span className="text-muted-foreground">
            {toolsKnown ? (isEn ? 'no tools called' : '未调用工具') : (isEn ? 'tool details unavailable' : '工具调用信息未知')}
          </span>
        )}
      </div>
    );
  }
  if (stage === 'cs.handoff') {
    return (
      <div className="text-xs">
        <span className="rounded bg-orange-500/15 px-1.5 py-0.5 text-orange-600">
          {isEn ? 'Ticket' : '工单'} #{positiveCount(d.ticket_id) ?? '—'}
        </span>{' '}
        <span className="text-muted-foreground">
          {isEn ? 'queue position' : '排队位置'} {positiveCount(d.queue_position) ?? '—'}
        </span>
      </div>
    );
  }
  if (stage === 'cs.memory') {
    return (
      <div className="text-xs text-muted-foreground">
        {isEn
          ? `${countValue(d.facts) ?? '?'} cross-session facts recalled`
          : `召回 ${countValue(d.facts) ?? '?'} 条跨会话记忆`}
      </div>
    );
  }
  if (stage === 'cs.faq') {
    return (
      <div className="text-xs">
        <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-emerald-600">
          {d.hit === true ? `hit:${textValue(d.faq_id, '?')}` : d.hit === false ? 'miss → RAG' : '?'}
        </span>
      </div>
    );
  }
  if (stage === 'cs.guardrail_input') {
    return (
      <div className="text-xs">
        {d.blocked === true ? (
          <span className="text-red-600">
            {isEn ? 'Blocked' : '拦截'}：{stringItems(d.violations)[0] ?? ''}
          </span>
        ) : d.redacted === true ? (
          <span className="text-amber-600">{isEn ? 'PII redacted' : 'PII 已脱敏'}</span>
        ) : (
          <span className="text-muted-foreground">
            {d.blocked === false ? (isEn ? 'passed' : '通过') : (isEn ? 'status unavailable' : '状态未知')}
          </span>
        )}
      </div>
    );
  }
  return null;
}

function StageCardView({ card, isEn }: { card: StageCard; isEn: boolean }) {
  const meta = Object.prototype.hasOwnProperty.call(STAGE_META, card.stage) ? STAGE_META[card.stage] : undefined;
  const Icon = meta?.icon ?? Activity;
  return (
    <div
      className={`rounded-lg border p-2.5 transition-colors ${card.parentSpanId ? 'ml-3' : ''} ${
        card.status === 'error'
          ? 'border-red-500/40 bg-red-500/5'
          : card.status === 'running'
            ? 'border-indigo-500/40 bg-indigo-500/5'
            : 'border-black/10 bg-black/[0.02] dark:border-white/10 dark:bg-white/[0.02]'
      }`}
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-sm font-medium">
          <Icon size={14} className="text-indigo-500" />
          {card.title?.[isEn ? 1 : 0] ?? meta?.label[isEn ? 1 : 0] ?? card.stage}
        </div>
        <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
          {card.status === 'running' && <Loader2 size={12} className="animate-spin text-indigo-500" />}
          {card.status === 'incomplete' && <span>{isEn ? 'Result unavailable' : '未收到结果'}</span>}
          {card.status === 'error' && <span className="text-red-600">{isEn ? 'Failed' : '未成功'}</span>}
          {card.ms != null && <span className="font-mono">{fmtMs(card.ms)}</span>}
        </div>
      </div>
      {card.details.length > 0 && (
        <div className="mt-1.5 flex flex-col gap-1.5">
          {card.details.map((d, i) => (
            <DetailView key={i} stage={card.stage} d={d} isEn={isEn} />
          ))}
        </div>
      )}
    </div>
  );
}

// —— panel ——————————————————————————————————————————————————————————

export function ExecutionChainPanel({
  stages,
  stats,
  turn,
  turns,
  onSelect,
  summaryData,
}: {
  stages: StageCard[];
  stats: TurnStats;
  turn: number;
  turns?: TraceTurn[];
  onSelect?: (turn: number) => void;
  summaryData?: {
    needs?: string;
    changes?: string;
    answer?: string;
    citationCount: number;
    stage?: string;
    version?: number | null;
    previousStage?: string;
    previousVersion?: number | null;
    incomplete?: boolean;
  };
}) {
  const { locale } = useLanguage();
  const isEn = locale === 'en';
  const summary: string[] = [];
  const status: Record<string, [string, string]> = {
    shopping: ['选购中', 'Browsing'],
    cart: ['购物车尚未下单', 'Items in cart; no order placed'],
    quoted: ['报价待确认', 'Quote awaiting confirmation'],
    awaiting_payment: ['订单已创建，等待付款', 'Order created, awaiting payment'],
    paid: ['模拟付款已完成', 'Simulated payment completed'],
    refunded: ['模拟退款已完成', 'Simulated refund completed'],
    unknown: ['交易结果待核实', 'Transaction status needs checking'],
    submitting: ['交易正在提交', 'Transaction is being submitted'],
    processing: ['交易处理中', 'Transaction is processing'],
    expired: ['库存预留过期', 'Stock reservation expired'],
    failed: ['交易未完成', 'Transaction did not complete'],
  };
  if (summaryData?.incomplete)
    summary.push(isEn ? 'The final result was not received. Check the purchase before repeating an operation.' : '未收到本轮完成回执。如涉及购买，请先核实状态。');
  else if (summaryData?.stage && Object.hasOwn(status, summaryData.stage)) {
    const { stage, version, previousStage, previousVersion } = summaryData;
    const current = status[stage][isEn ? 1 : 0];
    const changed = previousStage && previousStage !== stage && Object.hasOwn(status, previousStage);
    const before = changed ? status[previousStage][isEn ? 1 : 0] + ' → ' : '';
    const revision = previousVersion != null && version != null && previousVersion < version
      ? ' · v' + previousVersion + ' → v' + version : '';
    summary.push(before + current + revision);
  }

  const handoff = [...stages].reverse().find(stage => stage.stage === 'cs.handoff')?.details.at(-1);
  if (handoff?.outcome === 'queued' && positiveCount(handoff.ticket_id))
    summary.push(isEn ? 'A support ticket was registered.' : '已登记客服工单。');
  else if (handoff?.outcome === 'failed')
    summary.push(isEn ? 'The support ticket could not be registered.' : '客服工单登记失败。');

  if (stages.some(stage => stage.status === 'error'))
    summary.push(isEn ? 'A step could not finish. Check the details below.' : '有步骤未完成，请查看下方详情。');
  if (summaryData?.changes)
    summary.push((isEn ? 'Changed in this turn: ' : '本轮需求变化：') + summaryData.changes);
  else if (summaryData?.needs)
    summary.push((isEn ? 'Current needs: ' : '当前需求：') + summaryData.needs);
  if (summaryData && summaryData.citationCount > 0)
    summary.push((isEn ? 'Sources in the answer' : '本轮回答附有来源') + ' · ' + summaryData.citationCount);
  if (stages.some(stage => stage.stage === 'cs.intent' && stage.status === 'done'))
    summary.push(isEn ? 'The request was routed.' : '已识别并分配本轮请求。');
  if (!summaryData?.incomplete && stages.some(stage => stage.stage === 'cs.persistence' && stage.status === 'done'))
    summary.push(isEn ? 'The response was saved.' : '本轮回复已保存。');

  return (
    <Card className="flex h-[699px] min-w-0 flex-col lg:h-[calc(100dvh-12rem)] lg:min-h-[699px]">
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle>{isEn ? 'Execution Chain' : '执行链路'}</CardTitle>
          <span className="text-xs text-muted-foreground">
            {turns && turns.length > 0 && turn !== turns[0].turn ? (isEn ? 'Earlier turn' : '历史记录') :
              (isEn ? `Turn ${turn}` : `第 ${turn} 轮`)}
          </span>
        </div>
        {turns && turns.length > 0 && onSelect && (
          <select
            className="w-full min-w-0 max-w-full truncate rounded-md border bg-background px-2 py-1.5 text-sm"
            aria-label={isEn ? 'Review recent turns' : '回看最近执行记录'}
            value={turn}
            onChange={event => onSelect(Number(event.currentTarget.value))}
          >
            {turns.map(item => (
              <option value={item.turn} key={item.replyId}>
                {isEn ? `Turn ${item.turn}` : `第 ${item.turn} 轮`} · {item.question}
              </option>
            ))}
          </select>
        )}
      </CardHeader>
      <CardContent className="flex min-h-0 flex-1 flex-col gap-3">
        <div key={turn} className="min-h-0 flex-1 space-y-2 overflow-y-auto pr-1 [overflow-wrap:anywhere]">
          {summary.length > 0 && <div className="rounded-lg border p-3 text-sm" aria-label={isEn ? 'This turn' : '本轮发生了什么'}>
            <p className="font-medium">{isEn ? 'This turn' : '本轮发生了什么'}</p>
            <ul className="mt-1 space-y-1">{summary.slice(0, 4).map(item => <li key={item}>{item}</li>)}</ul>
            {summaryData?.answer && <details className="mt-2">
              <summary className="cursor-pointer text-xs">{isEn ? 'View the answer behind this result' : '查看本轮回答及选择理由'}</summary>
              <p className="mt-1 max-h-40 overflow-y-auto whitespace-pre-wrap text-xs">{summaryData.answer}</p>
            </details>}
          </div>}
          {stages.length === 0 && (
            <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
              {turn === 0 && (isEn ? 'Send a message to watch each stage run live' : '发送一条消息，观察每一阶段的实时执行')}
              {turn > 0 && stats.totalMs === null && (isEn ? 'Waiting for the first event' : '等待首个执行事件')}
              {stats.totalMs !== null && (isEn ? 'No execution events received' : '本轮未收到执行事件')}
            </div>
          )}
          {stages.map((c) => (
            <StageCardView key={c.key} card={c} isEn={isEn} />
          ))}
        </div>

        {/* Turn metrics */}
        <div className="rounded-lg border p-3">
          <div className="mb-2 flex items-center gap-2 text-sm font-medium">
            <Gauge className="h-4 w-4 text-indigo-500" />
            {isEn ? 'Turn Metrics' : '本轮指标'}
          </div>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs sm:grid-cols-3 lg:grid-cols-2 xl:grid-cols-3">
            {[
              [isEn ? 'TTFT' : 'TTFT 首字', stats.ttftMs != null ? fmtMs(stats.ttftMs) : '—'],
              [isEn ? 'Total' : '总时长', stats.totalMs != null ? fmtMs(stats.totalMs) : '—'],
              [isEn ? 'Chunks' : '内容块', String(stats.chunkCount)],
              [isEn ? 'Events' : '管线事件', String(stats.eventCount)],
              [isEn ? 'Stages done' : '完成阶段', String(stats.stagesDone)],
            ].map(([k, v]) => (
              <div key={k} className="flex items-center justify-between gap-2">
                <dt className="text-muted-foreground">{k}</dt>
                <dd className="font-mono">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </CardContent>
    </Card>
  );
}

"use client";

import { PurchaseStatusCard } from "./PurchaseStatusCard";
import { useChatDraft } from "@/lib/use-chat-draft";

import { Fragment, useState, useReducer, useEffect, useLayoutEffect, useCallback, useRef } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import {
  Send,
  Bot,
  User,
  AlertCircle,
  Wifi,
  WifiOff,
  Mic,
  Radio,
  Shield,
  AlertTriangle,
  ThumbsUp,
  ThumbsDown,
} from "lucide-react";
import { motion } from "framer-motion";
import {
  type ChatCompletion,
  type CommerceApproval,
  type ApprovalAction,
  type ShoppingAction,
  type SupplyScope,
  type OrderAction,
  type CommerceWatch,
  type SourceCitation,
  type TraceEvent,
} from "@/lib/api";
import {
  GuestApi,
  GUEST_EXPIRED,
  guestScope,
  type GuestIdentity,
  type GuestScope,
} from "@/lib/guest-api";
import { ChatStreamError } from "@/lib/api";
import {
  stripDataChannels,
  turnStatusKeyFor,
  turnStatusPhrase,
  type ChatApiStatus,
  type TurnStatusKey,
} from "@/lib/chat-display";
import { SourceCitations } from "./SourceCitations";
import { ShoppingReply } from "./ShoppingReply";
import { useLanguage } from "@/lib/i18n/context";
import { VoiceButton, VoiceButtonMode } from "./VoiceButton";
import {
  ApprovalCard,
  approvalKey,
  type ApprovalCardStatus,
} from "./ApprovalCard";
import { WatchCard, watchKey, type WatchCardStatus } from "./WatchCard";
import { ShoppingPanel } from "./ShoppingPanel";
import type { ShoppingView } from "@/lib/shopping-ui";
import type { PurchaseStatus } from "@/lib/purchase-status";
import {
  ExecutionChainPanel,
  updateTraceHistory,
  EMPTY_STATS,
} from "./ExecutionChainPanel";

type ReplyStatus = "unknown" | "streaming" | "completed" | "failed";
type FailureReason =
  | "conversation_busy"
  | "authentication"
  | "forbidden"
  | "session"
  | "conflict"
  | "human"
  | "rate_limit"
  | "server"
  | "unavailable"
  | "network"
  | "interrupted"
  | "invalid"
  | "aborted"
  | "unknown";

/** One structured confirmation card; keyed by purchase + action so a stage
 * advance adds the next action's card instead of a duplicate control. */
interface ApprovalEntry {
  key: string;
  data: CommerceApproval;
  status: ApprovalCardStatus;
  messageLocalId?: string;
}

/** One price-watch ask card; keyed by watch_id — the server delivers each
 * ask exactly once, and the key keeps a re-delivery from stacking cards. */
interface WatchEntry {
  key: string;
  data: CommerceWatch;
  status: WatchCardStatus;
}

interface Message {
  id: string;
  status?: ReplyStatus;
  failure?: FailureReason;
  /** Server-stated retry window (seconds) for rate-limit failures. */
  retryAfter?: number;
  messageId?: number;
  rating?: 1 | -1;
  feedbackPending?: boolean;
  feedbackFailure?: FailureReason;
  scope?: GuestScope;
  /** Stream text arrived, but the server never confirmed persisting this turn. */
  unconfirmed?: boolean;
  role: "user" | "assistant";
  content: string;
  timestamp?: string;
  isVoice?: boolean;
  isWelcome?: boolean;
  intent?: string;
  guardrailBlocked?: boolean;
  guardrailViolations?: string[];
  citations?: SourceCitation[];
  shopping?: ShoppingView | null;
  recent_orders?: ChatCompletion["recent_orders"];
}

const WELCOME_EN =
  "Welcome to Agent Store. Tell me your needs, budget, and preferences to compare products and preview a bundle. You can also ask about returns or look up your simulated orders. Orders, payment, and full-order refunds require your confirmation.";
const WELCOME_ZH =
  "欢迎来到 Agent Store。告诉我用途、预算和偏好，我会帮你比较商品、试算组合，也可以直接咨询售后或查询你的模拟订单。下单、付款和整单退款都需要你确认。";

const EXAMPLES = [
  { zh: "400 元内选一副降噪耳机，拆封试听能退吗？", en: "Help me choose noise-cancelling headphones under ¥400. Can I return them after opening?" },
  { zh: "预算 1200 元，配一台显示器和键盘。", en: "Choose a monitor and keyboard within a ¥1,200 budget." },
  { zh: "无理由退货的运费谁承担？", en: "Who pays return shipping for a change-of-mind return?" },
] as const;

// Retain the component and transport for a future product decision, but keep
// price watches out of the public chat even if an older server sends a card.
const SHOW_PRICE_WATCH_CARDS = false;

const STATUS_TEXT_EN = {
  checking: "Checking...",
  online: "Connected to Agent Store",
  offline: "Agent Store unavailable",
} as const;

const STATUS_TEXT_ZH = {
  checking: "检查中...",
  online: "已连接 Agent Store",
  offline: "Agent Store 当前不可用",
} as const;

const VOICE_LABELS_EN = { manual: "Manual", auto: "Auto" } as const;
const VOICE_LABELS_ZH = { manual: "手动录音", auto: "自动模式" } as const;

const STATUS_BAR_EN = {
  manual: "Click the microphone to start / stop recording",
  auto: "Click the button to start VAD auto-detection",
  offline: "API connection unavailable",
  notice:
    "The API connection is unavailable. Check the service before sending another request. For business actions, verify their processing status before resubmitting.",
} as const;

const STATUS_BAR_ZH = {
  manual: "点击麦克风开始/停止录音",
  auto: "点击按钮启动VAD自动语音检测",
  offline: "API 连接不可用",
  notice:
    "当前无法连接 API。请检查服务后再发送请求；涉及业务操作时，请先核实处理状态，再决定是否重新提交。",
} as const;

const PLACEHOLDER_EN = {
  online: "Type a message or use voice...",
  offline: "Type a message...",
} as const;

const PLACEHOLDER_ZH = {
  online: "输入消息或使用语音...",
  offline: "输入消息…",
} as const;

const FAILURE_TEXT: Record<"en" | "zh", Record<FailureReason, string>> = {
  en: {
    conversation_busy: "This conversation is being handled in another page. Wait for it to finish, then refresh.",
    authentication: "Authentication failed. Sign in to continue.",
    forbidden: "You do not have permission to access this conversation.",
    session: "This conversation is unavailable.",
    conflict: "This conversation changed while you were away. Refresh it before continuing.",
    human: "A human agent is handling this conversation.",
    rate_limit: "Too many requests. Wait before sending another request.",
    unavailable: "The service is temporarily unavailable. Try again shortly.",
    server: "The service could not finish the reply.",
    network: "The network connection was interrupted.",
    interrupted: "The reply was interrupted before it finished.",
    invalid: "The service did not return a valid reply.",
    aborted: "Stopped receiving the reply.",
    unknown:
      "The request failed. Its processing status could not be confirmed.",
  },
  zh: {
    conversation_busy: "此会话正在其他页面处理，请等待完成后刷新会话。",
    authentication: "身份验证失败，请登录后继续。",
    forbidden: "您无权访问此会话。",
    session: "当前会话不可用。",
    conflict: "会话状态已变化，请刷新后继续。",
    human: "人工客服正在处理本会话。",
    rate_limit: "请求过于频繁，请稍后再发送请求。",
    unavailable: "服务暂时不可用，请稍后再试。",
    server: "服务未能完成回复。",
    network: "网络连接中断。",
    interrupted: "回复在完成前中断。",
    invalid: "服务未返回有效回复。",
    aborted: "已停止接收回复。",
    unknown: "请求失败，无法确认处理状态。",
  },
};

// Retry only visitor setup. A failed chat turn or purchase must never be replayed.
const guestRetryDelays = [1, 2, 4, 8, 12, 15, 15, 15];
type GuestRetry = { attempt: number; retryNow: () => void };
async function connectGuest(signal: AbortSignal, showRetry: (value: GuestRetry | null) => void) {
  const deadline = Date.now() + 90_000;
  for (let attempt = 0; ; attempt++) {
    try {
      return await GuestApi.bootstrap(signal);
    } catch (error) {
      if (signal.aborted || attempt >= guestRetryDelays.length || !(error instanceof ChatStreamError) ||
          !(error.kind === "network" || (error.kind === "http" && [502, 503, 504].includes(error.status ?? 0)))) throw error;
      const delay = Math.max(guestRetryDelays[attempt], error.retryAfterSeconds ?? 0) * 1000;
      if (Date.now() + delay > deadline) throw error;
      await new Promise<void>(resolve => {
        const resume = () => {
          window.clearTimeout(timer);
          signal.removeEventListener("abort", resume);
          resolve();
        };
        const timer = window.setTimeout(resume, delay);
        signal.addEventListener("abort", resume, { once: true });
        showRetry({ attempt: attempt + 1, retryNow: resume });
      });
      if (signal.aborted || Date.now() > deadline) throw error;
      showRetry(null);
    }
  }
}

function failureReason(error: unknown): FailureReason {
  if (!error || typeof error !== "object" || !("kind" in error))
    return "unknown";
  if (error.kind === "http") {
    const status = "status" in error ? error.status : undefined;
    if (status === 401) return "authentication";
    if (status === 403) return "forbidden";
    if (status === 404) return "session";
    if (status === 409) return "conflict";
    if (status === 423) return "human";
    if (status === 429) return "rate_limit";
    if (status === 503) return "unavailable";
    return "server";
  }
  switch (error.kind) {
    case "conversation_busy":
      return "conversation_busy";
    case "server_error":
      return "server";
    case "network":
      return "network";
    case "interrupted":
      return "interrupted";
    case "invalid_response":
      return "invalid";
    case "aborted":
      return "aborted";
    default:
      return "unknown";
  }
}

const FEEDBACK_FAILURE_TEXT: Record<
  "en" | "zh",
  Record<FailureReason, string>
> = {
  en: {
    conversation_busy: "This conversation is busy. Try again shortly.",
    authentication: "Your visitor session expired. Start again before rating.",
    forbidden: "You do not have permission to rate this reply.",
    session: "This reply is unavailable for feedback.",
    conflict: "This conversation changed. Refresh before rating.",
    human: "A human agent took over this conversation.",
    rate_limit: "Too many feedback requests. Try again later.",
    unavailable: "Rating is temporarily unavailable. Try again shortly.",
    server: "Feedback could not be saved. Try again.",
    network:
      "Feedback was not confirmed. Check your connection before trying again.",
    interrupted: "Feedback submission was interrupted. Try again.",
    invalid: "Feedback was not confirmed by the service. Try again.",
    aborted: "Feedback submission was interrupted. Try again.",
    unknown: "Feedback could not be confirmed. Try again.",
  },
  zh: {
    conversation_busy: "会话正在处理中，请稍后重试。",
    authentication: "访客会话已失效，请重新开始后评价。",
    forbidden: "您无权评价这条回复。",
    session: "当前回复无法提交评价。",
    conflict: "会话状态已变化，请刷新后再评价。",
    human: "人工客服已接管本会话。",
    rate_limit: "评价请求过于频繁，请稍后再试。",
    unavailable: "评价功能暂时不可用，请稍后再试。",
    server: "评价未能保存，请重试。",
    network: "尚未确认评价已保存，请检查连接后重试。",
    interrupted: "评价提交中断，请重试。",
    invalid: "服务未确认评价结果，请重试。",
    aborted: "评价提交中断，请重试。",
    unknown: "无法确认评价结果，请重试。",
  },
};

function isFeedbackEligible(
  message: Message,
): message is Message & { messageId: number } {
  return (
    message.role === "assistant" &&
    message.status === "completed" &&
    !message.isWelcome &&
    !message.guardrailBlocked &&
    Boolean(message.content.trim()) &&
    typeof message.messageId === "number" &&
    Number.isSafeInteger(message.messageId) &&
    message.messageId > 0
  );
}

export function ChatInterfaceUpdated({
  showExecutionChain = false,
  embeddedInStore = false,
  isolatedDemo = false,
  entryRequest,
  onApiStatusChange,
  onStockChange,
}: {
  showExecutionChain?: boolean;
  /** The public storefront supplies its own title and connection status. */
  embeddedInStore?: boolean;
  isolatedDemo?: boolean;
  entryRequest?: { kind: "chat" | "shop" | "support"; id: number; prompt?: string };
  /** Reports the live health-probe result upward — the landing header's
   * status line renders the real state instead of a hardcoded "online". */
  onStockChange?: () => void;
  onApiStatusChange?: (status: ChatApiStatus) => void;
}) {
  const { locale } = useLanguage();
  const isEn = locale === "en";

  const [messages, setMessages] = useState<Message[]>([
    {
      id: "welcome",
      role: "assistant",
      status: "unknown",
      content: isEn ? WELCOME_EN : WELCOME_ZH,
      isWelcome: true,
    },
  ]);
  const { input, setInput, chooseExample, clearSupportPrefill, draftPreserved } = useChatDraft();
  const inputRef = useRef<HTMLInputElement>(null);
  const handledEntry = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!entryRequest || handledEntry.current === entryRequest.id) return;
    handledEntry.current = entryRequest.id;
    if (entryRequest.kind === "support") {
      const example = EXAMPLES[2];
      chooseExample(isEn ? example.en : example.zh, "support-entry");
    } else if (entryRequest.kind === "shop" && entryRequest.prompt) {
      chooseExample(entryRequest.prompt);
      inputRef.current?.scrollIntoView({ block: "center" });
    } else if (entryRequest.kind === "shop") {
      clearSupportPrefill();
    }
    inputRef.current?.focus({ preventScroll: true });
  }, [entryRequest, isEn, chooseExample, clearSupportPrefill]);
  const [isLoading, setIsLoading] = useState(false);
  const [waitingLonger, setWaitingLonger] = useState(false);
  useEffect(() => {
    if (!isLoading) return;
    const timer = window.setTimeout(() => setWaitingLonger(true), 12000);
    return () => window.clearTimeout(timer);
  }, [isLoading]);
  // Live agent status derived from trace events; null hides the line.
  // Visible step status keeps a 30s tool-calling turn from feeling frozen.
  const [turnStatusKey, setTurnStatusKey] = useState<TurnStatusKey | null>(null);
  const [apiStatus, setApiStatus] = useState<ChatApiStatus>("checking");
  // Lift the probe verdict to the host page (the landing header's status
  // line) — it renders the real state instead of a hardcoded "online".
  useEffect(() => {
    onApiStatusChange?.(apiStatus);
  }, [apiStatus, onApiStatusChange]);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [voiceDraftNotice, setVoiceDraftNotice] = useState(false);
  const [supplyScope, setSupplyScope] = useState<SupplyScope>("mixed");
  const supplyKey = isolatedDemo ? "agent-store:demo-source" : "agent-store:source";
  const [guest, setGuest] = useState<GuestIdentity | null>(null);
  const guestRef = useRef<GuestIdentity | null>(null);
  // Keep the scope, not a snapshot of the text: the visitor can keep editing
  // while a refresh or a subsequent connection retry is in flight.
  const refreshDraftOwner = useRef<GuestIdentity | null>(null);
  const clearGuestDraft = useCallback(() => {
    refreshDraftOwner.current = null;
    setInput("");
    setVoiceDraftNotice(false);
  }, [setInput]);
  const [guestLoading, setGuestLoading] = useState(true);
  const [guestRetry, setGuestRetry] = useState<GuestRetry | null>(null);
  const [guestError, setGuestError] = useState<
    "expired" | "unavailable" | "history" | null
  >(null);
  const guestRequest = useRef<AbortController | null>(null);
  const historyRequests = useRef(new Set<AbortController>());
  const feedbackRequests = useRef(new Map<string, AbortController>());
  const [voiceMode, setVoiceMode] = useState<VoiceButtonMode>("manual");
  const [approvals, setApprovals] = useState<ApprovalEntry[]>([]);
  const [approvalNow, setApprovalNow] = useState<number>(() => Date.now());
  const [watches, setWatches] = useState<WatchEntry[]>([]);
  const [shopping, setShopping] = useState<{ view: ShoppingView; stale: boolean; messageId: number | null } | null>(null);
  const shoppingRef = useRef(shopping);
  useLayoutEffect(() => {
    shoppingRef.current = shopping;
  }, [shopping]);
  const [checkedPurchase, setCheckedPurchase] = useState<PurchaseStatus | null>(null);
  const [purchaseCheckError, setPurchaseCheckError] = useState(false);
  const [purchaseCheckTarget, setPurchaseCheckTarget] = useState<{ purchaseId?: string; orderId?: string; empty?: boolean } | null>(null);
  const purchaseCheck = useRef<AbortController | null>(null);
  const purchaseVersions = useRef(new Map<string, number>());

  // Stick-to-bottom scrolling for the bounded chat viewport: new turns and
  // stream chunks keep the latest reply in view, but a reader who scrolled
  // up is never yanked back down.
  const messagesScrollRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef(true);
  const [showLatest, setShowLatest] = useState(false);
  const programmaticScrollRef = useRef<number | null>(null);

  const handleMessagesScroll = useCallback(() => {
    const el = messagesScrollRef.current;
    if (!el) return;
    if (programmaticScrollRef.current !== null && Math.abs(el.scrollTop - programmaticScrollRef.current) < 2) {
      programmaticScrollRef.current = null;
      return;
    }
    programmaticScrollRef.current = null;
    stickToBottomRef.current =
      el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    setShowLatest(!stickToBottomRef.current);
  }, []);

  useEffect(() => {
    const el = messagesScrollRef.current;
    if (el && stickToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
      // Keep the latest answer visible when its associated cards are taller
      // than the message viewport. A reader who scrolls up stays in control.
      const answers = el.querySelectorAll<HTMLElement>('[data-message-role="assistant"]');
      const latest = answers[answers.length - 1];
      if (latest && latest.getBoundingClientRect().top < el.getBoundingClientRect().top) {
        el.scrollTop += latest.getBoundingClientRect().top - el.getBoundingClientRect().top - 8;
      }
      programmaticScrollRef.current = el.scrollTop;
    }
  }, [messages, isLoading, approvals, watches, shopping]);

  // One shared ticker drives active quote and stock-reservation deadlines.
  const hasLiveExpiringCard = approvals.some(
    (entry) =>
      entry.status === "active" &&
      (entry.data.action === "confirm_order" || Boolean(entry.data.reservation_expires_at)),
  );
  useEffect(() => {
    if (!hasLiveExpiringCard) return;
    const timer = setInterval(() => setApprovalNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [hasLiveExpiringCard]);

  // A freshly delivered approval card: append once per purchase+action and
  // grey out earlier action cards of the same purchase (state advanced).
  const acceptApproval = useCallback((approval: CommerceApproval, dismissedKey?: string, messageLocalId?: string, preserveOtherPurchases = false) => {
    setApprovals((previous) => {
      const key = approvalKey(approval);
      const advanced = approval.action === "confirm_payment";
      const next = previous.map((entry) =>
        entry.key === key
          ? entry.status === "active" || entry.status === "pending" || entry.status === "unavailable" ||
              (entry.status === "dismissed" && key !== dismissedKey) ||
              entry.data.quote_hash !== approval.quote_hash || entry.data.generation !== approval.generation
            ? { ...entry, data: approval, status: "active" as ApprovalCardStatus, messageLocalId }
            : entry
          : (entry.status === "active" || entry.status === "pending") && !(preserveOtherPurchases && entry.data.purchase_id !== approval.purchase_id)
            ? { ...entry, status: (entry.data.purchase_id === approval.purchase_id && advanced && entry.data.action === "confirm_order" ? "done" : "unavailable") as ApprovalCardStatus }
            : entry,
      );
      if (next.some((entry) => entry.key === key)) return next;
      return [
        ...next,
        { key, data: approval, status: "active" as ApprovalCardStatus, messageLocalId },
      ];
    });
  }, []);

  // A freshly delivered price-watch ask: append once per watch rule. The
  // server claims each ask exactly once; the key is the defensive second line.
  const acceptWatch = useCallback((watch: CommerceWatch) => {
    setWatches((previous) => {
      const key = watchKey(watch);
      if (previous.some((entry) => entry.key === key)) return previous;
      return [
        ...previous,
        { key, data: watch, status: "active" as WatchCardStatus },
      ];
    });
  }, []);

  // Execution-chain panel state (only exercised when showExecutionChain)
  const [traceTurns, dispatchTrace] = useReducer(updateTraceHistory, []);
  const [selectedTurn, setSelectedTurn] = useState<number | null>(null);
  const selectedTrace = traceTurns.find(item => item.turn === selectedTurn) ?? traceTurns[0];
  const conversationStarted = useRef(false);
  const mounted = useRef(true);
  const nextRequestId = useRef(0);
  const activeRequest = useRef<{
    id: number;
    controller: AbortController;
  } | null>(null);

  useEffect(() => {
    mounted.current = true;
    const historyPending = historyRequests.current;
    const feedbackPending = feedbackRequests.current;
    return () => {
      mounted.current = false;
      const request = activeRequest.current;
      activeRequest.current = null;
      request?.controller.abort();
      guestRequest.current?.abort();
      guestRequest.current = null;
      purchaseCheck.current?.abort();
      purchaseCheck.current = null;
      historyPending.forEach((controller) => controller.abort());
      feedbackPending.forEach((controller) => controller.abort());
    };
  }, []);

  const resetMessages = () =>
    setMessages([
      {
        id: "welcome",
        role: "assistant",
        status: "unknown",
        content: "",
        isWelcome: true,
      },
    ]);
  const startGuest = useCallback(async (existing?: GuestIdentity) => {
    if (guestRequest.current) return;
    const controller = new AbortController();
    guestRequest.current = controller;
    setGuestLoading(true);
    setGuestError(null);
    setGuestRetry(null);
    try {
      const identity = existing ?? await connectGuest(controller.signal, setGuestRetry);
      if (!mounted.current || controller.signal.aborted) return;
      const previous = refreshDraftOwner.current;
      if (previous && (
        previous.visitor_id !== identity.visitor_id ||
        previous.session.id !== identity.session.id ||
        previous.session.session_key !== identity.session.session_key
      )) clearGuestDraft();
      refreshDraftOwner.current = null;
      guestRef.current = identity;
      // Retain only the scope of this tab's conversation, never cart contents or credentials.
      let savedScope: SupplyScope = "mixed";
      try {
        const stored = sessionStorage.getItem(supplyKey);
        if (stored === identity.session.id + ":virtual") savedScope = "virtual";
        if (!isolatedDemo && stored === identity.session.id + ":merchant") savedScope = "merchant";
      } catch { /* Private browsing can disable storage. */ }
      setSupplyScope(savedScope);
      setGuest(identity);
      setGuestLoading(false);
      if (guestRequest.current === controller) guestRequest.current = null;
      historyRequests.current.add(controller);
      const scope = guestScope(identity);
      const history = await GuestApi.getChatHistory(
        scope,
        50,
        controller.signal,
      );
      if (
        !mounted.current ||
        controller.signal.aborted ||
        conversationStarted.current ||
        guestRef.current?.session.session_key !== scope.session_key
      )
        return;
      const turns: Message[] = history.messages.flatMap((message, index) =>
        message.role === "user" || message.role === "assistant"
          ? [
              {
                ...message,
                id: `history-${index}`,
                role: message.role,
                scope,
                status:
                  message.status === "completed"
                    ? "completed"
                    : message.status === "failed"
                      ? "failed"
                      : "unknown",
                messageId: message.message_id,
                rating:
                  message.user_rating === 1 || message.user_rating === -1
                    ? message.user_rating
                    : undefined,
              },
            ]
          : [],
      );
      if (turns.length) setMessages(previous => [...previous.filter(message => message.isWelcome), ...turns]);
      for (const message of history.messages) {
        const snapshot = message.shopping;
        if (snapshot?.purchase_id && snapshot.version !== null) {
          const knownVersion = purchaseVersions.current.get(snapshot.purchase_id) ?? -1;
          purchaseVersions.current.set(snapshot.purchase_id, Math.max(knownVersion, snapshot.version));
        }
      }
      // A recent answer may describe an older order. The active purchase is
      // a server fact; history alone cannot determine which cart is current.
      let active: Awaited<ReturnType<typeof GuestApi.getActivePurchase>> | undefined;
      try { active = await GuestApi.getActivePurchase(scope, controller.signal); }
      catch { active = undefined; }
      if (!mounted.current || controller.signal.aborted || conversationStarted.current ||
          guestRef.current?.session.session_key !== scope.session_key) return;
      const snapshotMessage = active
        ? [...history.messages].reverse().find(message => message.shopping?.purchase_id === active.purchase_id)
        : active === undefined ? [...history.messages].reverse().find(message => message.shopping &&
            ["shopping", "cart", "quoted"].includes(message.shopping.stage)) : undefined;
      const snapshot = snapshotMessage?.shopping ?? active?.shopping;
      if (snapshot) setShopping({ view: snapshot, stale: true, messageId: snapshotMessage?.message_id ?? null });
    } catch (error) {
      if (!mounted.current || controller.signal.aborted || conversationStarted.current) return;
      if (failureReason(error) === "authentication") {
        clearGuestDraft();
        guestRef.current = null;
        setGuest(null);
        setGuestError("expired");
      } else {
        // History can fail independently after the visitor identity is valid.
        setGuestError(guestRef.current ? "history" : "unavailable");
      }
    } finally {
      historyRequests.current.delete(controller);
      if (guestRequest.current === controller) {
        guestRequest.current = null;
        if (mounted.current) setGuestLoading(false);
      }
    }
  }, [clearGuestDraft, isolatedDemo, supplyKey]);
  useEffect(() => {
    const onExpired = (event: Event) => {
      const old = (event as CustomEvent<GuestScope>).detail;
      const current = guestRef.current;
      if (
        !current ||
        old?.session_id !== current.session.id ||
        old.session_key !== current.session.session_key
      )
        return;
      guestRef.current = null;
      setGuest(null);
      setGuestError("expired");
      activeRequest.current?.controller.abort();
      activeRequest.current = null;
      feedbackRequests.current.forEach((controller) => controller.abort());
      feedbackRequests.current.clear();
      historyRequests.current.forEach((controller) => controller.abort());
      setIsLoading(false);
      setTurnStatusKey(null);
      dispatchTrace({ type: "reset" });
      setSelectedTurn(null);
      clearGuestDraft();
      resetMessages();
      setApprovals([]);
      setShopping(null);
      purchaseCheck.current?.abort();
      purchaseCheck.current = null;
      setCheckedPurchase(null);
      setPurchaseCheckError(false);
      setPurchaseCheckTarget(null);
      purchaseVersions.current.clear();
    };
    window.addEventListener(GUEST_EXPIRED, onExpired);
    void Promise.resolve().then(() => {
      if (mounted.current) return startGuest();
    });
    return () => {
      window.removeEventListener(GUEST_EXPIRED, onExpired);
    };
  }, [startGuest, clearGuestDraft]);

  const restartGuest = () => {
    if (activeRequest.current || guestRequest.current) return;
    if (guestRef.current) refreshDraftOwner.current = guestRef.current;
    else clearGuestDraft();
    guestRef.current = null;
    setGuest(null);
    conversationStarted.current = false;
    feedbackRequests.current.forEach((controller) => controller.abort());
    feedbackRequests.current.clear();
    historyRequests.current.forEach((controller) => controller.abort());
    resetMessages();
    setTurnStatusKey(null);
    dispatchTrace({ type: "reset" });
    setSelectedTurn(null);
    setApprovals([]);
    setShopping(null);
    purchaseCheck.current?.abort();
    purchaseCheck.current = null;
    setCheckedPurchase(null);
    setPurchaseCheckError(false);
    setPurchaseCheckTarget(null);
    purchaseVersions.current.clear();
    void startGuest();
  };

  const checkPurchaseStatus = useCallback(async (purchaseId?: string, orderId?: string) => {
    const identity = guestRef.current;
    if (!identity || activeRequest.current) return;
    purchaseCheck.current?.abort();
    const controller = new AbortController();
    purchaseCheck.current = controller;
    const scope = guestScope(identity);
    setPurchaseCheckError(false);
    setCheckedPurchase(null);
    setPurchaseCheckTarget({ purchaseId, orderId });
    // Confirmations stay frozen until the requested purchase is verified.
    setApprovals(previous => previous.map(entry =>
      entry.data.purchase_id === purchaseId && entry.status === "active"
        ? { ...entry, status: "unavailable" as ApprovalCardStatus }
        : entry,
    ));
    try {
      const result = purchaseId
        ? await GuestApi.getPurchaseStatus(scope, purchaseId, controller.signal)
        : await GuestApi.getActivePurchase(scope, controller.signal);
      if (!mounted.current || controller.signal.aborted || purchaseCheck.current !== controller ||
          guestRef.current?.session.session_key !== scope.session_key) return;
      if (!result || (!purchaseId && (result.stage === "shopping" || ["paid", "refunded", "expired"].includes(result.stage)))) {
        setPurchaseCheckTarget({ empty: true });
        setShopping(previous => previous?.view.has_existing_cart ? { ...previous, stale: true } : previous);
        return;
      }
      const id = result.purchase_id;
      const knownVersion = purchaseVersions.current.get(id);
      if ((orderId && result.payment?.order_id !== orderId) ||
          (knownVersion !== undefined && result.version < knownVersion)) {
        setPurchaseCheckError(true);
        return;
      }
      purchaseVersions.current.set(id, result.version);
      setShopping(previous => previous?.view.purchase_id === id && previous.view.version !== result.version
        ? { ...previous, stale: true } : previous);
      setCheckedPurchase(result);
      setApprovals(previous => previous.map(entry =>
        entry.data.purchase_id === id && (entry.status === "active" || entry.status === "pending" || entry.status === "unavailable")
          ? { ...entry, status: (result.stage === "paid" || result.stage === "refunded" ||
              (entry.data.action === "confirm_order" && ["awaiting_payment", "processing"].includes(result.stage)))
              ? "done" as ApprovalCardStatus : "unavailable" as ApprovalCardStatus }
          : entry,
      ));
      if (result.approval) {
        setApprovalNow(Date.now());
        acceptApproval(result.approval, undefined, undefined, true);
      }
    } catch {
      if (mounted.current && !controller.signal.aborted && purchaseCheck.current === controller) setPurchaseCheckError(true);
    } finally {
      if (purchaseCheck.current === controller) purchaseCheck.current = null;
    }
  }, [acceptApproval]);

  useEffect(() => {
    if (!purchaseCheckTarget || (!checkedPurchase && !purchaseCheckError && !purchaseCheckTarget.empty)) return;
    const el = messagesScrollRef.current;
    const result = el?.querySelector<HTMLElement>('[data-purchase-status-result]');
    if (!el || !result) return;
    result.focus({ preventScroll: true });
    el.scrollTop += result.getBoundingClientRect().top - el.getBoundingClientRect().top - 8;
    programmaticScrollRef.current = el.scrollTop;
    // Keep both the heading and the composer visible below the sticky mobile header.
    const panel = el.closest<HTMLElement>("#chat-start");
    if (panel && window.innerWidth < 640) {
      panel.scrollIntoView?.({ block: "start", behavior: "instant" });
      return;
    }
    const bounds = result.getBoundingClientRect();
    if (bounds.top < 0 || bounds.bottom > window.innerHeight) result.scrollIntoView?.({ block: "nearest" });
  }, [checkedPurchase, purchaseCheckError, purchaseCheckTarget]);

  // Recheck after a reconnect so a stale offline badge does not linger.
  useEffect(() => {
    if (guestLoading) return;
    let cancelled = false;
    const checkApiStatus = async () => {
      try {
        await GuestApi.healthCheck();
        if (!cancelled) setApiStatus("online");
      } catch {
        if (!cancelled) setApiStatus("offline");
      }
    };

    checkApiStatus();
    const interval = setInterval(checkApiStatus, 30000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [guestLoading]);

  const processMessage = useCallback(
    async (userQuery: string, isVoice = false, dismissedKey?: string, approvalAction?: ApprovalAction, shoppingAction?: ShoppingAction, orderAction?: OrderAction) => {
      // This ref closes the same-event gap before React applies disabled controls.
      const identity = guestRef.current;
      if (
        !userQuery.trim() ||
        !mounted.current ||
        activeRequest.current ||
        !identity
      )
        return;
      const scope = guestScope(identity);
      const request = {
        id: ++nextRequestId.current,
        controller: new AbortController(),
      };
      activeRequest.current = request;
      purchaseCheck.current?.abort();
      purchaseCheck.current = null;
      setCheckedPurchase(null);
      setPurchaseCheckTarget(null);
      setPurchaseCheckError(false);
      const assistantId = `reply-${request.id}`;
      const isCurrent = () =>
        mounted.current && activeRequest.current?.id === request.id;
      const updateReply = (patch: Partial<Message>) => {
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId ? { ...message, ...patch } : message,
          ),
        );
      };

      conversationStarted.current = true;
      setGuestError(null);
      stickToBottomRef.current = true;
      setShowLatest(false);
      setMessages((previous) => [
        ...previous,
        {
          id: `question-${request.id}`,
          role: "user",
          content: userQuery,
          timestamp: new Date().toISOString(),
          isVoice,
        },
        {
          id: assistantId,
          role: "assistant",
          content: "",
          status: "streaming",
          scope,
          timestamp: new Date().toISOString(),
        },
      ]);
      setWaitingLonger(false);
      setIsLoading(true);
      setVoiceError(null);

      const startedAt = performance.now();
      let firstTokenAt: number | null = null;
      let chunkCount = 0;
      if (showExecutionChain) {
        setSelectedTurn(null);
        dispatchTrace({ type: "begin", replyId: assistantId, question: userQuery });
      }

      const markUnverified = () => {
        // An interrupted deferral only concerns the clicked card. Leave
        // another cart usable while the visitor checks this purchase.
        if (dismissedKey && orderAction) {
          setShopping(previous => previous?.view.purchase_id === orderAction.purchase_id
            ? { ...previous, stale: true } : previous);
          return;
        }
        setShopping(previous => previous ? { ...previous, stale: true } : previous);
        setApprovals(previous => previous.map(entry => entry.status === "active"
          ? { ...entry, status: "pending" as ApprovalCardStatus } : entry));
      };
      try {
        let assistantResponse = "";
        let completion: ChatCompletion | undefined;
        const onTraceEvent = (event: TraceEvent) => {
          if (!isCurrent()) return;
          if (showExecutionChain)
            dispatchTrace({ type: "event", replyId: assistantId, event });
          const statusKey = turnStatusKeyFor(event);
          if (statusKey) setTurnStatusKey(statusKey);
        };
        const onCitations = (citations: SourceCitation[]) => {
          if (isCurrent()) updateReply({ citations });
        };

        const onCompletion = (receipt: ChatCompletion) => {
          if (isCurrent()) {
            // The persisted turn and its purchase snapshot are independent:
            // an older snapshot must not replace newer state, but the answer
            // itself still completed successfully.
            completion = receipt;
            const incomingId = receipt.shopping?.purchase_id ?? receipt.approval?.purchase_id;
            const incomingVersion = receipt.shopping?.version ?? receipt.approval?.purchase_version;
            if (dismissedKey && orderAction && incomingId !== orderAction.purchase_id) {
              markUnverified();
              return;
            }
            const previousShopping = shoppingRef.current;
            const historicalOrder = !!receipt.shopping && !!previousShopping &&
              previousShopping.view.purchase_id !== receipt.shopping.purchase_id &&
              ["shopping", "cart", "quoted"].includes(previousShopping.view.stage) &&
              ["awaiting_payment", "processing", "paid", "refunded", "expired", "failed"].includes(receipt.shopping.stage);
            if (incomingId && incomingVersion != null) {
              const knownVersion = purchaseVersions.current.get(incomingId);
              if (knownVersion !== undefined && incomingVersion < knownVersion) return;
              purchaseVersions.current.set(incomingId, incomingVersion);
            }
            if (dismissedKey && receipt.shopping) {
              setApprovals(previous => previous.map(entry =>
                entry.key === dismissedKey && entry.status === "pending"
                  ? { ...entry, status: "dismissed" as ApprovalCardStatus } : entry));
            }
            if (receipt.approval) {
              setApprovalNow(Date.now());
              acceptApproval(receipt.approval, dismissedKey, assistantId, historicalOrder);
            }
            if (!receipt.shopping && (approvalAction || shoppingAction || (orderAction && orderAction.action !== "view_return_policy"))) markUnverified();
            if (SHOW_PRICE_WATCH_CARDS && receipt.watch) acceptWatch(receipt.watch);
            if (receipt.shopping) {
              const receivedShopping = receipt.shopping;
              if (["awaiting_payment", "paid", "expired", "failed", "refunded"].includes(receivedShopping.stage)) {
                onStockChange?.();
              }
              setShopping(previous => {
                // Viewing or paying a different, already-created order must
                // not replace the current cart's recoverable snapshot.
                if (previous && previous.view.purchase_id !== receivedShopping.purchase_id &&
                    ["shopping", "cart", "quoted"].includes(previous.view.stage) &&
                    ["awaiting_payment", "processing", "paid", "refunded", "expired", "failed"].includes(receivedShopping.stage)) return previous;
                return { view: receivedShopping, stale: false, messageId: receipt.message_id };
              });
              updateReply({ shopping: receipt.shopping });
              const { purchase_id, stage } = receipt.shopping;
              if (purchase_id) {
                setApprovals(previous => previous.map(entry =>
                  entry.status === "dismissed" || entry.status === "done"
                    ? entry
                    : entry.data.purchase_id !== purchase_id
                      ? historicalOrder ? entry : { ...entry, status: "unavailable" as ApprovalCardStatus }
                    : stage === "paid" || stage === "refunded" ||
                      (entry.data.action === "confirm_order" && (stage === "awaiting_payment" || stage === "processing"))
                      ? { ...entry, status: "done" as ApprovalCardStatus }
                      : stage === "unknown" || stage === "submitting" ||
                        (entry.data.action === "confirm_payment" && stage === "processing")
                        ? { ...entry, status: "pending" as ApprovalCardStatus }
                        : stage === "failed" || stage === "expired" ||
                          ((stage === "quoted" || stage === "awaiting_payment") && !receipt.approval) ||
                          (entry.data.action === "confirm_order" && (stage === "cart" || stage === "shopping"))
                          ? { ...entry, status: "unavailable" as ApprovalCardStatus }
                          : entry,
                ));
              }
            }
          }
        };

        for await (const chunk of GuestApi.streamChat(
          userQuery,
          supplyScope === "mixed" ? scope : { ...scope, supplyScope },
          onTraceEvent,
          onCitations,
          request.controller.signal,
          onCompletion,
          approvalAction,
          shoppingAction,
          orderAction,
        )) {
          if (!isCurrent()) return;
          if (firstTokenAt == null) {
            firstTokenAt = performance.now();
            // Answer tokens are streaming: the status line's job is done.
            setTurnStatusKey(null);
            if (showExecutionChain)
              dispatchTrace({ type: "firstToken", replyId: assistantId, ms: firstTokenAt - startedAt });
          }
          chunkCount += 1;
          assistantResponse += chunk;
          updateReply({ content: assistantResponse });
        }
        if (!isCurrent()) return;
        if (!completion) markUnverified();
        if (assistantResponse.trim()) {
          // The completion receipt is the server's proof that the turn was
          // persisted. Text without it stays readable but never reads as received.
          updateReply(
            completion
              ? { status: "completed", messageId: completion.message_id, recent_orders: completion.recent_orders }
              : { status: "unknown", unconfirmed: true },
          );
        } else {
          updateReply({ status: "failed", failure: "invalid", citations: [] });
        }
      } catch (error) {
        if (isCurrent()) {
          markUnverified();
          if (failureReason(error) === "authentication")
            window.dispatchEvent(
              new CustomEvent(GUEST_EXPIRED, { detail: scope }),
            );
          else
            updateReply({
              status: "failed",
              failure: failureReason(error),
              retryAfter:
                error instanceof ChatStreamError
                  ? error.retryAfterSeconds
                  : undefined,
              citations: [],
            });
        }
      } finally {
        if (isCurrent()) {
          setIsLoading(false);
          setTurnStatusKey(null);
          if (showExecutionChain) {
            dispatchTrace({
              type: "finish",
              replyId: assistantId,
              chunks: chunkCount,
              ms: performance.now() - startedAt,
            });
          }
          activeRequest.current = null;
        }
      }
    },
    [acceptApproval, acceptWatch, showExecutionChain, onStockChange, supplyScope],
  );

  // Approval cards reuse the ordinary chat channel: the buttons send a
  // pre-filled confirmation/cancellation phrase, and the agent's existing
  // stage-gated tools decide what actually executes. No new endpoint.
  const handleApprovalConfirm = useCallback(
    (approval: CommerceApproval) => {
      if (activeRequest.current) return;
      // A click does not prove that an order or payment succeeded. Wait for
      // the authoritative state before offering another attempt.
      setApprovals((previous) =>
        previous.map((entry) =>
          entry.key === approvalKey(approval) && entry.status === "active"
            ? { ...entry, status: "pending" as ApprovalCardStatus }
            : entry,
        ),
      );
      // The phrase quotes the card's own total, so the instruction the agent
      // sees is card-derived — never model-narrated text.
      const amount = `¥${(approval.total_minor / 100).toFixed(2)}`;
      const phrase =
        approval.action === "confirm_order"
          ? isEn
            ? `Confirm order: place the order exactly as shown on the confirmation card (total ${amount}).`
            : `确认下单：按确认卡上的商品和金额下单（合计 ${amount}）。`
          : isEn
            ? `Confirm payment: pay the order amount shown on the confirmation card (${amount}).`
            : `确认支付：支付确认卡上的订单金额（${amount}）。`;
      const { action, purchase_id, purchase_version, generation, quote_hash, total_minor, currency } = approval;
      void processMessage(phrase, false, undefined, { action, purchase_id, purchase_version, generation, quote_hash, total_minor, currency });
    },
    [isEn, processMessage],
  );

  const handleApprovalCancel = useCallback(
    (approval: CommerceApproval) => {
      if (activeRequest.current) return;
      setApprovals((previous) =>
        previous.map((entry) =>
          entry.key === approvalKey(approval) && entry.status === "active"
            ? { ...entry, status: "pending" as ApprovalCardStatus }
            : entry,
        ),
      );
      const phrase = approval.action === "confirm_payment"
        ? isEn
          ? "I won't pay now. Please show the current status of this unpaid order."
          : "暂不支付，请查看这笔未付款订单的当前状态。"
        : isEn
          ? "Not placing this order now."
          : "暂不下单。";
      void processMessage(phrase, false, approvalKey(approval), undefined, undefined, {
        action: approval.action === "confirm_payment" ? "defer_payment" : "defer_checkout",
        purchase_id: approval.purchase_id,
        purchase_version: approval.purchase_version,
      });
    },
    [isEn, processMessage],
  );

  // The watch card's order button reuses the ordinary chat channel too: the
  // phrase quotes the card's own SKU and live price, and the agent's
  // existing quote → confirm gates decide what actually executes.
  const handleWatchOrder = useCallback(
    (watch: CommerceWatch) => {
      if (activeRequest.current) return;
      setWatches((previous) =>
        previous.map((entry) =>
          entry.key === watchKey(watch) && entry.status === "active"
            ? { ...entry, status: "ordered" as WatchCardStatus }
            : entry,
        ),
      );
      const price = `¥${(watch.current_price_minor / 100).toFixed(2)}`;
      const phrase = isEn
        ? `Order from my price-watch card: ${watch.sku_id}${watch.sku_name ? ` (${watch.sku_name})` : ""} at the watched price ${price} — please prepare a quote for my confirmation.`
        : `按降价提醒下单：${watch.sku_name || watch.sku_id} [${watch.sku_id}]，当前价 ${price}，请先给我报价确认。`;
      void processMessage(phrase);
    },
    [isEn, processMessage],
  );

  // Dismissal is local-only: the server already recorded the ask as
  // delivered, so no turn (and no LLM call) is spent on declining it.
  const handleWatchDismiss = useCallback((watch: CommerceWatch) => {
    setWatches((previous) =>
      previous.map((entry) =>
        entry.key === watchKey(watch) && entry.status === "active"
          ? { ...entry, status: "dismissed" as WatchCardStatus }
          : entry,
      ),
    );
  }, []);

  const handleFeedback = useCallback(
    async (localId: string, messageId: number, rating: 1 | -1) => {
      const identity = guestRef.current;
      if (!mounted.current || !identity) return;
      const scope = guestScope(identity);
      const key = `${scope.session_key}:${messageId}`;
      if (feedbackRequests.current.has(key)) return;
      const controller = new AbortController();
      feedbackRequests.current.set(key, controller);
      const updateFeedback = (patch: Partial<Message>) => {
        if (
          mounted.current &&
          guestRef.current?.session.session_key === scope.session_key
        )
          setMessages((previous) =>
            previous.map((message) =>
              message.id === localId &&
              message.messageId === messageId &&
              message.scope?.session_key === scope.session_key
                ? { ...message, ...patch }
                : message,
            ),
          );
      };
      updateFeedback({ feedbackPending: true, feedbackFailure: undefined });
      try {
        await GuestApi.submitFeedback(
          messageId,
          rating,
          scope,
          controller.signal,
        );
        updateFeedback({ rating });
      } catch (error) {
        updateFeedback({ feedbackFailure: failureReason(error) });
      } finally {
        if (feedbackRequests.current.get(key) === controller)
          feedbackRequests.current.delete(key);
        updateFeedback({ feedbackPending: false });
      }
    },
    [],
  );

  const handleSend = () => {
    if (
      !input.trim() ||
      activeRequest.current ||
      !guestRef.current ||
      guestLoading
    )
      return;
    void processMessage(input);
    setInput("");
    setVoiceDraftNotice(false);
  };

  const handleStopReceiving = () => {
    activeRequest.current?.controller.abort();
  };

  const handleKeyDown = (event: React.KeyboardEvent) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      handleSend();
    }
  };

  const handleVoiceTranscription = useCallback(
    (text: string) => {
      if (!mounted.current || !text.trim() || !guestRef.current) return;
      if (activeRequest.current) {
        setInput((previous) =>
          previous ? `${previous} ${text.trim()}` : text.trim(),
        );
        setVoiceDraftNotice(true);
        return;
      }
      void processMessage(text, true);
    },
    [processMessage, setInput],
  );

  const handleVoiceError = useCallback((message: string) => {
    if (mounted.current) setVoiceError(message);
  }, []);

  const getStatusIcon = () => {
    switch (apiStatus) {
      case "checking":
        return <AlertCircle className="h-4 w-4 text-yellow-500" />;
      case "online":
        return <Wifi className="h-4 w-4 text-green-500" />;
      case "offline":
        return <WifiOff className="h-4 w-4 text-red-500" />;
    }
  };

  const getStatusText = () => {
    const dict = isEn ? STATUS_TEXT_EN : STATUS_TEXT_ZH;
    return dict[apiStatus];
  };

  const voiceLabels = isEn ? VOICE_LABELS_EN : VOICE_LABELS_ZH;
  const statusBar = isEn ? STATUS_BAR_EN : STATUS_BAR_ZH;
  const voiceModeControls = (
    <div className="flex items-center gap-1 text-xs" role="group" aria-label={isEn ? "Voice recording mode" : "录音方式"}>
      <Button
        variant={voiceMode === "manual" ? "default" : "outline"}
        size="sm"
        aria-pressed={voiceMode === "manual"}
        onClick={() => setVoiceMode("manual")}
        className={embeddedInStore ? "h-6 px-2" : "h-7"}
      >
        {!embeddedInStore && <Mic className="mr-1 h-3 w-3" />}
        {voiceLabels.manual}
      </Button>
      <Button
        variant={voiceMode === "auto" ? "default" : "outline"}
        size="sm"
        aria-pressed={voiceMode === "auto"}
        onClick={() => setVoiceMode("auto")}
        className={embeddedInStore ? "h-6 px-2" : "h-7"}
      >
        {!embeddedInStore && <Radio className="mr-1 h-3 w-3" />}
        {voiceLabels.auto}
      </Button>
    </div>
  );
  const placeholder = isEn ? PLACEHOLDER_EN : PLACEHOLDER_ZH;
  const voiceLanguage = isEn ? "en-US" : "zh-CN";

  // Keep a separate read-only entry for every purchase, even after a newer
  // purchase starts. Each link is anchored to the latest receipt for that ID.
  const purchaseReceipts = new Map<string, string>();
  for (const message of messages) {
    const purchaseId = message.shopping?.purchase_id;
    if (purchaseId) purchaseReceipts.set(purchaseId, message.id);
  }
  const renderApprovals = (entries: ApprovalEntry[]) => entries.length > 0 && (
    <div data-approval-section className="flex justify-start">
      <div className="w-full min-w-0 space-y-2">
        {entries.map(entry => (
          <ApprovalCard key={entry.key} approval={entry.data} status={entry.status}
            busy={isLoading} now={approvalNow} isEn={isEn}
            onConfirm={handleApprovalConfirm} onCancel={handleApprovalCancel}
            onCheck={checkPurchaseStatus} />
        ))}
      </div>
    </div>
  );

  return (
    <div
      className={
        showExecutionChain ? "grid min-w-0 grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]" : undefined
      }
    >
      <Card
        className={
          showExecutionChain
            ? "flex h-[699px] min-w-0 flex-col lg:h-[calc(100dvh-12rem)] lg:min-h-[699px]"
            : embeddedInStore ? "rounded-none border-0 bg-transparent shadow-none" : undefined
        }
      >
        {!embeddedInStore && <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle>
              {isEn
                ? "Shopping & support"
                : "购物与客服"}
            </CardTitle>
            <div className="flex flex-wrap items-center gap-3">
              {voiceModeControls}

              {/* API status */}
              <div className="flex items-center gap-2 text-sm text-muted-foreground">
                {getStatusIcon()}
                <span>{getStatusText()}</span>
              </div>
            </div>
          </div>
        </CardHeader>}
        <CardContent
          className={
            showExecutionChain ? "flex min-h-0 flex-1 flex-col" : embeddedInStore ? "p-0" : undefined
          }
        >
          {guestLoading && guestRetry && (
            <div role="status" className="mb-3 text-sm">
              {isEn
                ? `Temporarily disconnected. Retrying automatically (${guestRetry.attempt}/${guestRetryDelays.length}).`
                : `暂时无法连接，正在自动重试（${guestRetry.attempt}/${guestRetryDelays.length}）。`}{" "}
              <button type="button" className="underline" onClick={guestRetry.retryNow}>
                {isEn ? "Retry now" : "立即重试"}
              </button>
            </div>
          )}
          {guestLoading && !guestRetry && (
            <p role="status" className="mb-3 text-sm">
              {isEn
                ? "Opening your visitor conversation…"
                : "正在打开您的访客会话…"}
            </p>
          )}
          {guestError === "history" && guest && (
            <div role="alert" className="mb-3 text-sm">
              {isEn ? "Past messages could not be loaded. You can still send a new message." : "历史消息暂时加载失败，仍可发送新消息。"}{" "}
              <button type="button" disabled={isLoading || guestLoading} className="underline"
                onClick={() => void startGuest(guest)}>
                {isEn ? "Retry history" : "重新加载历史"}
              </button>
            </div>
          )}
          {guestError && guestError !== "history" && (
            <p role="alert" className="mb-3 text-sm text-red-600">
              {guestError === "expired"
                ? isEn
                  ? "Your visitor session expired. Start again; previous requests will not be resent."
                  : "访客会话已失效。请重新开始，原请求不会自动重发。"
                : isEn
                  ? "Couldn’t open your conversation. Your draft is still here. Please try again."
                  : "暂时无法打开对话，已保留输入内容，请稍后重试。"}
            </p>
          )}
          {!guest && !guestLoading && (
            <Button
              variant="outline"
              className="mb-3"
              disabled={isLoading}
              onClick={guestError === "expired" ? restartGuest : () => void startGuest()}
            >
              {guestError === "expired"
                ? (isEn ? "Start a new visitor session" : "重新开始访客会话")
                : (isEn ? "Retry connection" : "重新连接")}
            </Button>
          )}

          <div
            className={
              showExecutionChain
                ? "flex min-h-0 flex-1 flex-col rounded-lg border"
                : embeddedInStore ? "flex h-[clamp(390px,calc(100dvh-150px),720px)] min-h-0 flex-col sm:h-[500px]" : "flex h-[500px] flex-col rounded-lg border"
            }
          >
            {/* Messages */}
            <div
              ref={messagesScrollRef}
              onScroll={handleMessagesScroll}
              className="min-w-0 flex-1 overflow-y-auto p-3 sm:p-4 space-y-4"
            >
              {messages.map((message, messageIndex) => (
                <Fragment key={message.id}>
                <motion.div
                  data-message-id={message.id}
                  data-message-role={message.role}
                  data-message-status={
                    message.role === "assistant" ? message.status : undefined
                  }
                  aria-busy={message.status === "streaming" || undefined}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.2 }}
                  className={`flex min-w-0 gap-2 sm:gap-3 ${message.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  {message.role === "assistant" && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary">
                      <Bot className="h-4 w-4 text-primary-foreground" />
                    </div>
                  )}
                  <div
                    className={`min-w-0 [overflow-wrap:anywhere] ${message.isWelcome ? "flex-1" : "max-w-[90%] sm:max-w-[80%]"} rounded-lg px-3 py-2 sm:px-4 ${
                      message.role === "user"
                        ? "bg-primary text-primary-foreground"
                        : "bg-muted"
                    }`}
                  >
                    <div className="flex min-w-0 items-start gap-2">
                      {message.isVoice && message.role === "user" && (
                        <Mic className="mt-0.5 h-3 w-3 shrink-0 opacity-70" />
                      )}
                      {message.isWelcome ? (
                        <div id="chat-examples" className="min-w-0 w-full" style={{ scrollMarginTop: 80 }}>
                          <p className="whitespace-pre-wrap text-sm">{isEn ? WELCOME_EN : WELCOME_ZH}</p>
                          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                            {EXAMPLES.map((example, index) => (
                              <button key={example.zh} type="button" className={`min-w-0 rounded-md border bg-background px-3 py-2 text-left text-xs leading-relaxed transition-colors hover:border-primary hover:bg-card focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${index === 2 ? "sm:col-span-2" : ""}`}
                                onClick={() => { chooseExample(isEn ? example.en : example.zh); inputRef.current?.focus(); }}>
                                {isEn ? example.en : example.zh}
                              </button>
                            ))}
                          </div>
                        </div>
                      ) : message.role === "assistant" ? (
                        <ShoppingReply text={stripDataChannels(message.content)} hasItems={Boolean(message.shopping?.items.length)} isEn={isEn} />
                      ) : (
                        <p className="whitespace-pre-wrap text-sm">{message.content.replace(/^(请将方案 [1-3] 加入购物车)（方案凭据 \d{1,16}，版本 \d{1,10}）$/, '$1').replace(/^(Add combination [1-3] to cart) \(snapshot \d{1,16}, version \d{1,10}\)$/, '$1')}</p>
                      )}
                    </div>
                    {/* Guardrail blocked indicator */}
                    {message.role === "assistant" &&
                      message.guardrailBlocked && (
                        <div className="mt-1 flex items-center gap-1 text-xs text-orange-600">
                          <Shield className="h-3 w-3" />
                          <span>
                            {isEn
                              ? `Blocked by safety guardrail: ${message.guardrailViolations?.join(", ")}`
                              : `已被安全门禁拦截: ${message.guardrailViolations?.join(", ")}`}
                          </span>
                        </div>
                      )}
                    {/* Intent metadata */}
                    {message.role === "assistant" &&
                      message.intent &&
                      !message.guardrailBlocked && (
                        <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
                          {message.intent !== "unknown" && (
                            <span className="rounded bg-muted px-1.5 py-0.5">
                              {message.intent}
                            </span>
                          )}
                        </div>
                      )}
                    {message.role === "assistant" &&
                      !message.guardrailBlocked && (
                        <SourceCitations
                          citations={message.citations ?? []}
                          isEn={isEn}
                        />
                      )}
                    {message.role === "assistant" &&
                      message.status === "streaming" && (
                        <p
                          role="status"
                          className="mt-2 text-xs text-muted-foreground"
                        >
                          {isEn ? "Receiving reply…" : "正在接收回复…"}
                        </p>
                      )}
                    {message.role === "assistant" &&
                      message.status === "completed" && (
                        <p
                          role="status"
                          className="mt-2 text-xs text-muted-foreground"
                        >
                          {isEn ? "Reply received" : "回复接收完成"}
                        </p>
                      )}
                    {message.role === "assistant" &&
                      message.status === "unknown" &&
                      !message.isWelcome &&
                      !message.unconfirmed && (
                        <p className="mt-2 text-xs text-muted-foreground">
                          {isEn
                            ? "History · completion status unknown"
                            : "历史记录 · 完成状态未知"}
                        </p>
                      )}
                    {message.role === "assistant" && message.unconfirmed && (
                      <p className="mt-2 text-xs text-muted-foreground">
                        {isEn
                          ? "Reply delivered, but the server did not confirm saving it. Verify the outcome before relying on it."
                          : "回复已送达，但服务端未确认保存结果。请先核实后再依赖该回复。"}
                      </p>
                    )}
                    {message.role === "assistant" &&
                      message.status === "failed" && (
                        <div>
                          <p
                            role="alert"
                            className="mt-2 text-xs text-red-600 dark:text-red-400"
                          >
                            {message.failure === "rate_limit" &&
                            message.retryAfter ? (
                              isEn
                                ? `Too many requests — try again in ${message.retryAfter}s.`
                                : `请求过于频繁，请 ${message.retryAfter} 秒后再试。`
                            ) : (
                              FAILURE_TEXT[isEn ? "en" : "zh"][
                                message.failure ?? "unknown"
                              ]
                            )}{" "}
                            {message.failure !== "conversation_busy" && (isEn
                              ? "Business processing status is unconfirmed. No automatic retry was made. Verify the status before resubmitting."
                              : "业务处理状态尚未确认，本次未自动重试。请先核实处理状态，再决定是否重新提交。")}
                          </p>
                          {(message.failure === "conflict" || message.failure === "conversation_busy") && (
                            <Button
                              variant="outline"
                              size="sm"
                              className="mt-1"
                              onClick={restartGuest}
                            >
                              {isEn
                                ? "Refresh conversation"
                                : "刷新会话"}
                            </Button>
                          )}
                        </div>
                      )}
                    {isFeedbackEligible(message) && (
                      <div className="mt-2">
                        {guest ? (
                          <div
                            role="group"
                            aria-label={
                              isEn ? "Rate this reply" : "评价这条回复"
                            }
                            aria-busy={Boolean(message.feedbackPending)}
                            className="flex items-center gap-1"
                          >
                            <button
                              type="button"
                              aria-label={isEn ? "Helpful" : "有帮助"}
                              title={isEn ? "Helpful" : "有帮助"}
                              aria-pressed={message.rating === 1}
                              disabled={
                                message.feedbackPending || message.rating === 1
                              }
                              onClick={() => {
                                void handleFeedback(
                                  message.id,
                                  message.messageId,
                                  1,
                                );
                              }}
                              className={`rounded p-1 ${message.rating === 1 ? "text-green-600" : "text-muted-foreground hover:text-green-600"} disabled:cursor-default`}
                            >
                              <ThumbsUp className="h-4 w-4" />
                            </button>
                            <button
                              type="button"
                              aria-label={isEn ? "Not helpful" : "没帮助"}
                              title={isEn ? "Not helpful" : "没帮助"}
                              aria-pressed={message.rating === -1}
                              disabled={
                                message.feedbackPending || message.rating === -1
                              }
                              onClick={() => {
                                void handleFeedback(
                                  message.id,
                                  message.messageId,
                                  -1,
                                );
                              }}
                              className={`rounded p-1 ${message.rating === -1 ? "text-red-600" : "text-muted-foreground hover:text-red-600"} disabled:cursor-default`}
                            >
                              <ThumbsDown className="h-4 w-4" />
                            </button>
                          </div>
                        ) : (
                          <p
                            role={
                              message.feedbackFailure === "authentication"
                                ? "alert"
                                : undefined
                            }
                            className="text-xs text-muted-foreground"
                          >
                            {
                              FEEDBACK_FAILURE_TEXT[isEn ? "en" : "zh"]
                                .authentication
                            }
                          </p>
                        )}
                        {message.feedbackPending && (
                          <p
                            role="status"
                            className="text-xs text-muted-foreground"
                          >
                            {isEn ? "Saving feedback…" : "正在保存评价…"}
                          </p>
                        )}
                        {message.feedbackFailure &&
                          !(
                            message.feedbackFailure === "authentication" &&
                            !guest
                          ) && (
                            <p
                              role="alert"
                              className="text-xs text-red-600 dark:text-red-400"
                            >
                              {
                                FEEDBACK_FAILURE_TEXT[isEn ? "en" : "zh"][
                                  message.feedbackFailure
                                ]
                              }
                            </p>
                          )}
                      </div>
                    )}
                    {message.timestamp && (
                      <p className="mt-1 text-xs opacity-70">
                        {new Date(message.timestamp).toLocaleTimeString()}
                      </p>
                    )}
                  </div>
                  {message.role === "user" && !message.isVoice && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary">
                      <User className="h-4 w-4 text-primary-foreground" />
                    </div>
                  )}
                </motion.div>
                {message.shopping && (
                  <ShoppingPanel
                    view={message.shopping}
                    onView={message.scope && message.messageId
                      ? (skus) => GuestApi.recordViews(message.scope!, message.messageId!, skus)
                      : undefined}
                    stale={shopping?.stale !== false || shopping.messageId !== message.messageId}
                    canRefresh={shopping?.messageId === message.messageId}
                    policyStale={messages.slice(messageIndex + 1).some(next => next.role === "assistant")}
                    citations={message.citations}
                    isEn={isEn}
                    busy={isLoading}
                    onOpenCart={() => void checkPurchaseStatus()}
                    onCheckout={() => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          !shopping.view.purchase_id || shopping.view.version === null) return;
                      void processMessage(isEn ? "Checkout" : "结算", false, undefined, undefined, undefined, {
                        action: "refresh_quote", purchase_id: shopping.view.purchase_id, purchase_version: shopping.view.version,
                      });
                    }}
                    onRefresh={(reason, sku) => { void processMessage(reason === 'catalog' && sku
                      ? (isEn ? `Please look up item ${sku} again, check its current specifications and price, and keep my current shopping requirements.` : `请重新查询商品 ${sku}，核对最新规格和价格，并保留当前选购需求。`)
                      : reason === 'availability'
                      ? (isEn ? "Please adjust quantities or replace unavailable items, then refresh the combinations for my current needs." : "请调整数量或替换当前不可用的商品，根据我的需求重新核算组合方案。")
                      : (isEn ? "Please refresh the combinations for my current needs." : "请根据我当前的需求重新核算方案。")); }}
                    onPreviewAdvice={(index, lines) => {
                      if (!shopping || shopping.stale || !shopping.view.suggestion_only ||
                          !shopping.messageId || shopping.messageId !== message.messageId) return;
                      void processMessage(isEn ? "Check the items I selected." : "核对我勾选的商品。", false, undefined, undefined, {
                        action: "preview_advice", message_id: shopping.messageId,
                        bundle_index: index, lines,
                      });
                    }}
                    onChoose={(_bundle, index) => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          shopping.view.version === null || shopping.messageId === null || !shopping.view.purchase_id) return;
                      const actionText = shopping.view.advice_preview
                        ? (isEn ? "Add the items I selected to my cart." : "确认将我勾选的商品加入购物车。")
                        : (isEn ? `Add combination ${index + 1} to cart.` : `将方案 ${index + 1} 加入购物车。`);
                      void processMessage(actionText, false, undefined, undefined, {
                        action: "add_bundle", purchase_id: shopping.view.purchase_id,
                        version: shopping.view.version, message_id: shopping.messageId, bundle_index: index,
                      });
                    }}
                    onPreview={(sku, quantity) => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          shopping.view.version === null || shopping.messageId === null || !shopping.view.purchase_id) return;
                      void processMessage(isEn ? "Review this item." : "试算这款商品。", false, undefined, undefined, {
                        action: "preview_single", purchase_id: shopping.view.purchase_id,
                        version: shopping.view.version, message_id: shopping.messageId, sku_id: sku, quantity,
                      });
                    }}
                    onRestoreCandidates={() => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          shopping.view.version === null || shopping.messageId === null || !shopping.view.purchase_id) return;
                      void processMessage(isEn ? "Back to candidates." : "返回候选列表。", false, undefined, undefined, {
                        action: "restore_candidates", purchase_id: shopping.view.purchase_id,
                        version: shopping.view.version, message_id: shopping.messageId,
                      });
                    }}
                    onCompare={(skus) => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          shopping.view.version === null || shopping.messageId === null || !shopping.view.purchase_id) return;
                      void processMessage(isEn ? "Compare these items." : "比较这些商品。", false, undefined, undefined, {
                        action: "compare_items", purchase_id: shopping.view.purchase_id,
                        version: shopping.view.version, message_id: shopping.messageId, sku_ids: skus,
                      });
                    }}
                    onPreviewReplacement={(oldSku, newSku, quantity) => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          shopping.view.version === null || shopping.messageId === null || !shopping.view.purchase_id) return;
                      void processMessage(isEn ? "Review this replacement." : "预览替换。", false, undefined, undefined, {
                        action: "preview_replacement", purchase_id: shopping.view.purchase_id,
                        version: shopping.view.version, message_id: shopping.messageId,
                        old_sku_id: oldSku, new_sku_id: newSku, quantity,
                      });
                    }}
                    onApplyReplacement={() => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          shopping.view.version === null || shopping.messageId === null || !shopping.view.purchase_id) return;
                      void processMessage(isEn ? "Apply this replacement." : "确认替换。", false, undefined, undefined, {
                        action: "apply_replacement", purchase_id: shopping.view.purchase_id,
                        version: shopping.view.version, message_id: shopping.messageId,
                      });
                    }}
                    onPreviewBundleReplacement={(index, oldSku, newSku) => {
                      if (!shopping || shopping.stale || shopping.messageId !== message.messageId ||
                          shopping.view.version === null || shopping.messageId === null || !shopping.view.purchase_id) return;
                      void processMessage(isEn ? "Review this adjusted combination." : "预览调整后的方案。", false, undefined, undefined, {
                        action: "preview_bundle_replacement", purchase_id: shopping.view.purchase_id,
                        version: shopping.view.version, message_id: shopping.messageId,
                        bundle_index: index, old_sku_id: oldSku, new_sku_id: newSku, quantity: 1,
                      });
                    }}
                  />
                )}
                {message.recent_orders && (
                  <div data-recent-orders role="group" aria-label={isEn ? "Recent orders" : "最近订单"}
                    className="flex w-full min-w-0 flex-wrap gap-2">
                    {message.recent_orders.map(({ purchase_id, order_id }) => (
                      <button key={purchase_id} type="button" disabled={isLoading}
                        className="min-w-0 max-w-full rounded-md border px-3 py-2 text-left text-sm hover:border-primary disabled:opacity-50"
                        onClick={() => void checkPurchaseStatus(purchase_id, order_id)}>
                        {isEn ? "View this order" : "查看这笔订单"}
                        <span className="block font-mono text-xs text-muted-foreground [overflow-wrap:anywhere]">{order_id}</span>
                      </button>
                    ))}
                  </div>
                )}
                {message.shopping?.purchase_id && purchaseReceipts.get(message.shopping.purchase_id) === message.id &&
                  !message.recent_orders?.some(order => order.purchase_id === message.shopping?.purchase_id) &&
                  checkedPurchase?.purchase_id !== message.shopping.purchase_id &&
                  (["paid", "refunded", "awaiting_payment", "expired", "failed"].includes(message.shopping.stage) ||
                    (shopping?.stale && shopping.messageId === message.messageId &&
                      ["shopping", "cart", "quoted", "awaiting_payment", "submitting", "processing", "unknown"].includes(message.shopping.stage))) && (
                    <div data-purchase-receipt={message.shopping.purchase_id}
                      data-purchase-recovery={!["paid", "refunded"].includes(message.shopping.stage) ? true : undefined}
                      className="w-full rounded-lg border p-3 text-sm">
                      {!["paid", "refunded"].includes(message.shopping.stage) &&
                        <p>{["shopping", "cart"].includes(message.shopping.stage) ? (isEn ? "Your saved cart may have changed. Check it before continuing." : "购物车状态可能已变化，请先查询后继续。") : (isEn ? "The previous purchase status could have changed. Check it before continuing." : "之前的购买状态可能已经变化，请先查询再继续。")}</p>}
                      <button type="button" disabled={isLoading}
                        data-purchase-recovery-check
                        className="rounded-md border px-3 py-1.5 disabled:opacity-50"
                        onClick={() => { if (message.shopping?.purchase_id) void checkPurchaseStatus(message.shopping.purchase_id); }}>
                        {["paid", "refunded", "awaiting_payment"].includes(message.shopping.stage)
                          ? (isEn ? "View this order" : "查看这笔订单")
                          : (isEn ? "Check purchase status" : "查询购买状态")}
                      </button>
                    </div>
                )}
                {renderApprovals(approvals.filter(entry => entry.messageLocalId === message.id))}
                </Fragment>
              ))}
              {shopping?.stale && shopping.messageId === null && shopping.view.purchase_id &&
                checkedPurchase?.purchase_id !== shopping.view.purchase_id &&
                <div data-purchase-recovery className="w-full rounded-lg border p-3 text-sm">
                  <p>{isEn ? "Your purchase may have changed. Check it before continuing." : "购买状态可能已变化，请先查询后继续。"}</p>
                  <button type="button" data-purchase-recovery-check disabled={isLoading}
                    onClick={() => { if (shopping.view.purchase_id) void checkPurchaseStatus(shopping.view.purchase_id); }}>
                    {isEn ? "Check purchase status" : "查询购买状态"}
                  </button>
                </div>}
              {checkedPurchase && (
                <PurchaseStatusCard purchase={checkedPurchase} isEn={isEn} busy={isLoading}
                  supplyScope={supplyScope}
                  onRefresh={() => void checkPurchaseStatus(checkedPurchase.purchase_id, checkedPurchase.payment?.order_id)}
                  onEdit={(text, action) => void processMessage(text, false, undefined, undefined, action)}
                  onReturn={async (row,reason) => {
                    const identity = guestRef.current;
                    if (!identity || activeRequest.current) throw new Error();
                    await GuestApi.requestStoreReturn(guestScope(identity), checkedPurchase.purchase_id, row, reason);
                    if (guestRef.current === identity) await checkPurchaseStatus(checkedPurchase.purchase_id);
                  }}
                  onAction={(message, action) => { void processMessage(message, false, undefined, undefined, undefined, action); }} />
              )}
              {purchaseCheckTarget?.empty && <p role="status" data-purchase-status-result tabIndex={-1} className="rounded-lg border p-3 text-sm">
                {isEn ? "Your cart is empty. Tell me what you need, or open Recent orders to check a past purchase." : "购物车还是空的。可以告诉我想买什么，已下单的商品请查看最近订单。"}
              </p>}
              {purchaseCheckTarget && !purchaseCheckTarget.empty && !checkedPurchase && !purchaseCheckError && <p role="status" className="text-sm">{isEn ? "Checking this purchase…" : "正在查询这笔购买…"}</p>}
              {purchaseCheckTarget && purchaseCheckError && <div data-purchase-status-result tabIndex={-1} className="rounded-lg border p-3 text-sm">
                <p role="alert">{isEn ? "Unable to check this purchase. Please try again." : "暂时无法核对这笔购买，请稍后重试。"}</p>
                <button type="button" className="mt-2 rounded-md border px-2 py-1" disabled={isLoading} onClick={() => void checkPurchaseStatus(purchaseCheckTarget.purchaseId, purchaseCheckTarget.orderId)}>
                  {isEn ? "Retry this lookup" : "重新查询这笔购买"}
                </button>
              </div>}
              {renderApprovals(approvals.filter(entry => !entry.messageLocalId &&
                !(entry.status === "unavailable" && entry.data.action === "confirm_order" &&
                  shopping?.view.purchase_id === entry.data.purchase_id && !shopping.stale &&
                  ["shopping", "cart"].includes(shopping.view.stage) &&
                  (shopping.view.version ?? -1) > entry.data.purchase_version) && !approvals.some(newer =>
                newer.data.purchase_id === entry.data.purchase_id && newer.data.action === entry.data.action &&
                (newer.data.purchase_version > entry.data.purchase_version ||
                  (newer.data.purchase_version === entry.data.purchase_version && newer.data.generation > entry.data.generation))
              )))}
              {SHOW_PRICE_WATCH_CARDS && watches.length > 0 && (
                <div data-watch-section className="flex justify-start">
                  <div className="space-y-2">
                    {watches.map((entry) => (
                      <WatchCard
                        key={entry.key}
                        watch={entry.data}
                        status={entry.status}
                        busy={isLoading}
                        isEn={isEn}
                        onOrder={handleWatchOrder}
                        onDismiss={handleWatchDismiss}
                      />
                    ))}
                  </div>
                </div>
              )}
              {isLoading && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="flex gap-3"
                >
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary">
                    <Bot className="h-4 w-4 text-primary-foreground" />
                  </div>
                  <div className="flex items-center gap-2 rounded-lg bg-muted px-4 py-2">
                    {waitingLonger && <span className="text-sm text-muted-foreground" role="status">
                      {isEn ? "Still working. You can wait or stop receiving the reply." : "仍在处理中，可以继续等待，也可以停止接收。"}
                    </span>}
                    {turnStatusKey ? (
                      <span
                        data-testid="turn-status"
                        className="text-sm text-muted-foreground"
                      >
                        {turnStatusPhrase(turnStatusKey, isEn)}
                        <span className="animate-pulse">…</span>
                      </span>
                    ) : (
                      <>
                        <div className="h-2 w-2 animate-bounce rounded-full bg-muted-foreground" />
                        <div className="h-2 w-2 animate-bounce rounded-full bg-muted-foreground delay-100" />
                        <div className="h-2 w-2 animate-bounce rounded-full bg-muted-foreground delay-200" />
                      </>
                    )}
                  </div>
                </motion.div>
              )}
            </div>

            {showLatest && <button type="button" className="self-center text-xs underline" onClick={() => {
              const el = messagesScrollRef.current;
              if (!el) return;
              const latest = el.querySelectorAll<HTMLElement>('[data-message-role="assistant"]');
              el.scrollTop = el.scrollHeight;
              const answer = latest[latest.length - 1];
              if (answer && answer.getBoundingClientRect().top < el.getBoundingClientRect().top)
                el.scrollTop += answer.getBoundingClientRect().top - el.getBoundingClientRect().top - 8;
              programmaticScrollRef.current = el.scrollTop;
              stickToBottomRef.current = true;
              setShowLatest(false);
            }}>{isEn ? "Back to latest" : "回到最新"}</button>}
            {/* Input */}
            <div id="chat-input" className={`border-t ${embeddedInStore ? "p-3" : "p-4"}`} style={{ scrollMarginTop: 80 }}>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <label className="flex items-center gap-1.5 text-muted-foreground">
                  {isEn ? "Source" : "货源"}
                  <select data-supply-scope value={supplyScope} disabled={isLoading || guestLoading || !guest}
                    onChange={e => {
                      const next = e.target.value as SupplyScope;
                      setSupplyScope(next);
                      try {
                        if (guest) sessionStorage.setItem(supplyKey, guest.session.id + ":" + next);
                      } catch { /* Keep this page's in-memory selection. */ }
                    }}
                    className="rounded-md border bg-background px-2 py-1 text-foreground disabled:opacity-60">
                    <option value="mixed">{isEn ? "All products" : "全部商品"}</option>
                    {!isolatedDemo && <option value="merchant">{isEn ? "Independent stores only" : "仅入驻商户"}</option>}
                    <option value="virtual">{isEn ? "Virtual catalog only" : "仅虚拟商品"}</option>
                  </select>
                </label>
                <button type="button" data-open-cart disabled={isLoading || guestLoading || !guest}
                  onClick={() => void checkPurchaseStatus()} className="ml-auto rounded-md border px-2 py-1 text-xs disabled:opacity-50">{isEn ? "Cart" : "购物车"}</button>
                <button type="button" disabled={isLoading || guestLoading || !guest} onClick={() => void processMessage(isEn ? "Show my recent orders and their statuses." : "查看我的最近订单和各自状态。 ")} className="rounded-md border px-2 py-1 text-xs disabled:opacity-50">{isEn ? "Recent orders" : "查看最近订单"}</button>
              </div>
              {supplyScope !== "mixed" && <p role="status" className="mb-2 text-xs text-muted-foreground">
                {supplyScope === "merchant"
                  ? (isEn ? "Only listings from independent stores. No generated items." : "只查入驻商户上架的商品，不用虚拟商品补齐。")
                  : (isEn ? "Only generated product listings." : "只查虚拟目录中的商品。")}
                {isEn ? " Your existing cart is unchanged." : "已有购物车会保留。"}
              </p>}
              <div className="flex flex-wrap items-center gap-2">
                {/* Voice Button */}
                <VoiceButton
                  mode={voiceMode}
                  sessionId={guest?.session.id}
                  stream={true}
                  language={voiceLanguage}
                  disabled={isLoading || guestLoading || !guest}
                  onTranscription={handleVoiceTranscription}
                  onError={handleVoiceError}
                  className="shrink-0"
                />

                {/* Text Input */}
                <input
                  ref={inputRef}
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={handleKeyDown}
                  aria-label={isEn ? "Message" : "消息"}
                  placeholder={
                    apiStatus === "online"
                      ? placeholder.online
                      : placeholder.offline
                  }
                  className="min-w-[4rem] flex-1 rounded-md border bg-background px-3 py-2 text-base sm:text-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                />

                {/* Send Button */}
                <Button
                  onClick={handleSend}
                  disabled={
                    isLoading || guestLoading || !guest || !input.trim()
                  }
                  aria-label={isEn ? "Send message" : "发送消息"}
                  size="icon"
                >
                  <Send className="h-4 w-4" />
                </Button>
                {isLoading && (
                  <Button
                    onClick={handleStopReceiving}
                    variant="outline"
                    size="sm"
                    aria-label={isEn ? "Stop receiving" : "停止接收"}
                  >
                    {isEn ? "Stop receiving" : "停止接收"}
                  </Button>
                )}
              </div>

              {draftPreserved && (
                <p role="status" className="mt-2 text-xs text-muted-foreground">
                  {isEn ? "Your draft is safe. Clear it to use an example." : "已保留你的草稿。清空输入框后可以使用示例。"}
                </p>
              )}
              {voiceDraftNotice && (
                <p role="status" className="mt-2 text-xs text-muted-foreground">
                  {isLoading
                    ? isEn
                      ? "A reply is still arriving. Your speech was saved as a draft."
                      : "上条回复接收中，语音已保留为草稿。"
                    : isEn
                      ? "Your speech was saved as a draft. Review it and send when ready."
                      : "语音已保留为草稿，请确认后手动发送。"}
                </p>
              )}
              {voiceError && (
                <p role="alert" className="mt-2 text-xs text-red-600">
                  {isEn ? "Voice error: " : "语音错误："}
                  {voiceError}
                </p>
              )}

              {/* Status bar */}
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                {embeddedInStore ? (
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-muted-foreground">{isEn ? "Voice input" : "语音输入"}</span>
                    {voiceModeControls}
                  </div>
                ) : <p className="text-xs text-muted-foreground">
                  {voiceMode === "manual" ? statusBar.manual : statusBar.auto}
                </p>}
                {!embeddedInStore && apiStatus === "offline" && (
                  <p className="text-xs text-orange-600">
                    <strong>{isEn ? "API unavailable" : "API 不可用"}</strong> -{" "}
                    {statusBar.offline.replace(/^.*- /, "")}
                  </p>
                )}
              </div>
            </div>
          </div>

          {/* Connection notice is independent of per-request failures. */}
          {apiStatus === "offline" && (
            <div className="mt-4 rounded-lg border border-orange-200 bg-orange-50 p-3">
              <p className="text-xs text-orange-800">
                <strong>{isEn ? "Note:" : "注意:"}</strong>{" "}
                {statusBar.notice.replace(/^注意: |^Note: /, "")}
              </p>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Live execution-chain panel (demo cockpit mode only) */}
      {showExecutionChain && (
        <ExecutionChainPanel
          stages={selectedTrace?.stages ?? []}
          stats={selectedTrace?.stats ?? EMPTY_STATS}
          turn={selectedTrace?.turn ?? 0}
          turns={traceTurns}
          onSelect={setSelectedTurn}
          summaryData={(() => {
            const message = messages.find(item => item.id === selectedTrace?.replyId);
            // Restored chat history has no live trace or turn metrics to summarize.
            if (!message?.id.startsWith("reply-") || message.status === "streaming") return undefined;
            if (message.status !== "completed") return { citationCount: 0, incomplete: true };
            const context = message.shopping?.context;
            const fields = context?.fields;
            const needs = [fields?.goal?.value, fields?.budget?.value, fields?.must_have?.value,
              context?.policy_requirement].filter(Boolean).join(" · ");
            const purchaseId = message.shopping?.purchase_id;
            const priorReplies = purchaseId ? messages.slice(0, messages.indexOf(message)).reverse()
              .filter(item => item.status === "completed" && item.shopping?.purchase_id === purchaseId) : [];
            const priorView = priorReplies[0]?.shopping;
            const previousContext = priorReplies.find(item => item.shopping?.context)?.shopping?.context;
            const previous = previousContext?.fields;
            const labels = isEn
              ? { goal: "Goal", budget: "Budget", budget_scope: "Budget scope", must_have: "Requirements", preferences: "Preferences" }
              : { goal: "目的", budget: "预算", budget_scope: "预算范围", must_have: "必要条件", preferences: "偏好" };
            const changedFields = previous && fields
              ? (Object.keys(labels) as (keyof typeof labels)[]).filter(key => previous[key]?.value !== fields[key]?.value)
                .map(key => labels[key] + " " + (fields[key]?.value ?? (isEn ? "cleared" : "已清除")) + (fields[key]?.source === "inferred" ? (isEn ? " (to confirm)" : "（待确认）") : ""))
              : [];
            if (previousContext && context && previousContext.policy_requirement !== context.policy_requirement)
              changedFields.push((isEn ? "Policy requirement " : "政策条件 ") + (context.policy_requirement ?? (isEn ? "cleared" : "已清除")));
            return {
              needs,
              changes: changedFields.join(" · "),
              answer: stripDataChannels(message.content),
              citationCount: message.citations?.length ?? 0,
              stage: message.shopping?.stage,
              version: message.shopping?.version,
              previousStage: priorView?.stage,
              previousVersion: priorView?.version,
            };
          })()}
        />
      )}
    </div>
  );
}

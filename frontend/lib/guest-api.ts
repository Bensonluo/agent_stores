import { API_ENDPOINTS, ApiClient, ChatStreamError, isUuid as uuid, parseRecentOrders, parseSourceCitations, retryAfterFrom, type ChatCompletion, type ApprovalAction, type ShoppingAction, type SupplyScope, type OrderAction, type ChatHistoryResponse, type ChatMessage, type SourceCitation, type TraceEvent } from './api';
import { parseShoppingView } from './shopping-ui';
import { parsePurchaseStatus, type PurchaseStatus, type SellerProgress } from './purchase-status';

export const GUEST_EXPIRED = 'rag-guest-expired';
// The demo has a dedicated static page. Never retry its requests on the public store.
function guestBase() {
  const demo = typeof window !== 'undefined' && /\/merchant\/shop(?:\/(?:index\.html)?)?$/.test(window.location.pathname);
  return API_ENDPOINTS.CHAT.slice(0, -'/chat'.length) + (demo ? '/demo/guest' : '/guest');
}
const HEADERS = { 'Content-Type': 'application/json', 'X-Rag-Guest': '1' };
export interface GuestScope { session_id: number; session_key: string }
export interface GuestIdentity { visitor_id: string; expires_at: string; session: { id: number; session_key: string } }
export type GuestMessage = ChatMessage;
export interface GuestHistory extends ChatHistoryResponse { session_key: string; messages: GuestMessage[] }
const record = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const id = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v > 0;
const invalid = (): never => { throw new ChatStreamError('invalid_response'); };
const validScope = (v: GuestScope) => id(v.session_id) && uuid(v.session_key);
export const guestScope = (v: GuestIdentity): GuestScope => ({ session_id: v.session.id, session_key: v.session.session_key });
let bootstrapFlight: Promise<GuestIdentity> | null = null;

function expired(scope: GuestScope) { if (typeof window !== 'undefined') window.dispatchEvent(new CustomEvent(GUEST_EXPIRED, { detail: scope })); }
function withSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(new ChatStreamError('aborted')); return; }
    const abort = () => reject(new ChatStreamError('aborted'));
    signal.addEventListener('abort', abort, { once: true });
    promise.then(value => { signal.removeEventListener('abort', abort); if (signal.aborted) reject(new ChatStreamError('aborted')); else resolve(value); }, error => { signal.removeEventListener('abort', abort); reject(error); });
  });
}

export class GuestApi {
  private static async request(path: string, init: RequestInit = {}, signal?: AbortSignal, scope?: GuestScope): Promise<unknown> {
    let response: Response;
    try { response = await fetch(`${guestBase()}${path}`, { ...init, credentials: 'include', cache: 'no-store', signal, headers: HEADERS }); }
    catch { throw new ChatStreamError(signal?.aborted ? 'aborted' : 'network'); }
    if (signal?.aborted) { void response.body?.cancel().catch(() => {}); throw new ChatStreamError('aborted'); }
    if (!response.ok) { void response.body?.cancel().catch(() => {}); if (response.status === 401 && scope) expired(scope); throw new ChatStreamError('http', response.status, retryAfterFrom(response)); }
    if (response.status === 204) return null;
    try { const result: unknown = await response.json(); if (signal?.aborted) throw new ChatStreamError('aborted'); return result; }
    catch (error) { if (error instanceof ChatStreamError) throw error; return invalid(); }
  }
  static bootstrap(signal?: AbortSignal): Promise<GuestIdentity> {
    // Share only the in-flight allocation. One component's unmount must not cancel
    // another subscriber or retain a principal after cookies have changed.
    if (!bootstrapFlight) {
      const flight = this.request('/bootstrap', { method: 'POST', body: '{}' }).then(value => {
        if (!record(value) || !uuid(value.visitor_id) || typeof value.expires_at !== 'string' || !Number.isFinite(Date.parse(value.expires_at)) || !record(value.session) || !id(value.session.id) || !uuid(value.session.session_key)) return invalid();
        return { visitor_id: value.visitor_id, expires_at: value.expires_at, session: { id: value.session.id, session_key: value.session.session_key } };
      });
      bootstrapFlight = flight;
      void flight.then(() => { if (bootstrapFlight === flight) bootstrapFlight = null; }, () => { if (bootstrapFlight === flight) bootstrapFlight = null; });
    }
    return withSignal(bootstrapFlight, signal);
  }
  static async recordViews(scope: GuestScope, messageId: number, skus: string[]): Promise<void> {
    if (!validScope(scope) || !id(messageId)) return;
    const query = new URLSearchParams({session_id: String(scope.session_id), expected_session_key: scope.session_key});
    await this.request(`/commerce/impressions?${query}`, {
      method: 'POST', keepalive: true,
      body: JSON.stringify({ message_id: messageId, sku_ids: skus }),
    });
  }
  static async healthCheck(): Promise<{ status: string }> {
    let response: Response;
    try { response = await fetch(API_ENDPOINTS.HEALTH, { cache: 'no-store', credentials: 'omit' }); } catch { throw new ChatStreamError('network'); }
    if (!response.ok) throw new ChatStreamError('http', response.status);
    return { status: 'healthy' };
  }
  /** Fetch a particular purchase. A missing purchase never falls back to /active. */
  static async getPurchaseStatus(scope: GuestScope, purchaseId: string, signal?: AbortSignal): Promise<PurchaseStatus> {
    if (!validScope(scope) || !uuid(purchaseId)) return invalid();
    const query = new URLSearchParams({ session_id: String(scope.session_id), expected_session_key: scope.session_key });
    const value = await this.request(`/commerce/purchases/${encodeURIComponent(purchaseId)}?${query}`, {}, signal, scope);
    if (!record(value) || value.session_id !== scope.session_id || value.session_key !== scope.session_key) return invalid();
    const parsed = parsePurchaseStatus(value.ui, purchaseId);
    if (!parsed) return invalid();
    if (value.seller_unavailable === true) parsed.sellerUnavailable = true;
    if (value.seller_orders !== undefined) {
      const rows = value.seller_orders;
      if (!parsed.payment || !Array.isArray(rows) || !rows.length || rows.length > 50 ||
          !rows.every(s => record(s) && typeof s.store_id === 'string' && typeof s.sub_id === 'string' &&
            /^(so|o)_[a-f0-9]{32}$/.test(s.sub_id) && id(s.total_minor) && (s.revision === 0 || id(s.revision)) &&
            ['pending','accepted','shipped','completed'].includes(String(s.fulfillment)) &&
            ['none','requested','returning','refunded','rejected'].includes(String(s.after_sale)) &&
            (s.cancel_reason == null || (s.after_sale === 'refunded' &&
              ['cannot_deliver','out_of_stock','other','acceptance_timeout'].includes(String(s.cancel_reason)))) &&
            (s.acceptance_overdue == null || s.acceptance_overdue === false ||
              (s.acceptance_overdue === true && s.fulfillment === 'pending' && s.after_sale !== 'refunded')) &&
            [s.carrier,s.tracking,s.rejection].every(v => v == null || typeof v === 'string')) ||
          new Set(rows.map(s => s.sub_id)).size !== rows.length ||
          rows.reduce((total,s) => total+s.total_minor,0) !== parsed.payment.total_minor) return invalid();
      parsed.sellers = rows as SellerProgress[];
      parsed.returnsEnabled = value.returns_enabled === true;
    }
    return parsed;
  }
  static async requestStoreReturn(scope: GuestScope, purchaseId: string, row: SellerProgress, reason: string) {
    if (!validScope(scope) || !uuid(purchaseId)) return invalid();
    const query = new URLSearchParams({ session_id: String(scope.session_id), expected_session_key: scope.session_key });
    const result = await this.request(`/commerce/purchases/${encodeURIComponent(purchaseId)}/returns?${query}`, {
      method: 'POST', body: JSON.stringify({sub_id:row.sub_id,revision:row.revision,reason}),
    }, undefined,scope);
    if (!record(result) || result.session_key !== scope.session_key || result.session_id !== scope.session_id || result.purchase_id !== purchaseId) return invalid();
  }
  static async getActivePurchase(scope: GuestScope, signal?: AbortSignal): Promise<PurchaseStatus | null> {
    if (!validScope(scope)) return invalid();
    const query = new URLSearchParams({ session_id: String(scope.session_id), expected_session_key: scope.session_key });
    const value = await this.request(`/commerce/purchases/active?${query}`, {}, signal, scope);
    if (!record(value) || value.session_id !== scope.session_id || value.session_key !== scope.session_key) return invalid();
    if (value.ui === null) return null;
    if (!record(value.ui) || !uuid(value.ui.purchase_id)) return invalid();
    return parsePurchaseStatus(value.ui, value.ui.purchase_id) ?? invalid();
  }
  static async getChatHistory(scope: GuestScope, limit = 50, signal?: AbortSignal): Promise<GuestHistory> {
    if (!validScope(scope)) return invalid();
    const query = new URLSearchParams({ session_id: String(scope.session_id), expected_session_key: scope.session_key, limit: String(limit) });
    const value = await this.request(`/history?${query}`, {}, signal, scope);
    if (!record(value) || value.session_id !== scope.session_id || value.session_key !== scope.session_key || !Array.isArray(value.messages)) return invalid();
    const counts = new Map<number, number>();
    for (const row of value.messages) if (record(row) && id(row.message_id)) counts.set(row.message_id, (counts.get(row.message_id) ?? 0) + 1);
    // Historical shopping facts are read-only snapshots, never purchase controls.
    const messages = value.messages.map((row): GuestMessage => {
      if (!record(row) || typeof row.role !== 'string' || !['user', 'assistant', 'system'].includes(row.role) || typeof row.content !== 'string') return invalid();
      const messageId = id(row.message_id) && counts.get(row.message_id) === 1 ? row.message_id : undefined;
      const status = typeof row.status === 'string' && ['pending', 'processing', 'completed', 'failed'].includes(row.status) ? row.status as GuestMessage['status'] : undefined;
      const completedReply = row.role === 'assistant' && status === 'completed';
      const shopping = completedReply ? parseShoppingView(row.ui) : null;
      const recent_orders = completedReply ? parseRecentOrders(row.recent_orders) : undefined;
      return { role: row.role as GuestMessage['role'], content: row.content, message_id: messageId, status, ...(typeof row.timestamp === 'string' ? { timestamp: row.timestamp } : {}), ...(messageId && (row.user_rating === 1 || row.user_rating === 0 || row.user_rating === -1) ? { user_rating: row.user_rating } : {}), ...(shopping ? { shopping } : {}), ...(recent_orders ? { recent_orders } : {}), citations: parseSourceCitations(row.citations) };
    });
    return { session_id: scope.session_id, session_key: scope.session_key, messages };
  }
  static async *streamChat(message: string, scope: GuestScope & { supplyScope?: SupplyScope }, onTrace?: (event: TraceEvent) => void, onCitations?: (items: SourceCitation[]) => void, signal?: AbortSignal, onCompletion?: (receipt: ChatCompletion) => void, approvalAction?: ApprovalAction, shoppingAction?: ShoppingAction, orderAction?: OrderAction): AsyncGenerator<string> {
    if (!validScope(scope)) return invalid();
    try { yield* ApiClient.streamChat(message, scope.session_id, onTrace, onCitations, signal, onCompletion, { endpoint: `${guestBase()}/chat/stream`, headers: HEADERS, credentials: 'include', expectedSessionKey: scope.session_key, supplyScope: scope.supplyScope, approvalAction, shoppingAction, orderAction }); }
    catch (error) { if (error instanceof ChatStreamError && error.status === 401) expired(scope); throw error; }
  }
  static async submitFeedback(messageId: number, rating: -1 | 0 | 1, scope: GuestScope, signal?: AbortSignal): Promise<void> {
    if (!id(messageId) || !validScope(scope) || ![-1, 0, 1].includes(rating)) return invalid();
    const value = await this.request('/feedback', { method: 'POST', body: JSON.stringify({ message_id: messageId, rating, expected_session_key: scope.session_key }) }, signal, scope);
    if (!record(value) || value.success !== true || value.message_id !== messageId || value.rating !== rating || value.session_id !== scope.session_id || value.session_key !== scope.session_key) return invalid();
  }
  static async clearHistory(scope: GuestScope, signal?: AbortSignal): Promise<void> {
    if (!validScope(scope)) return invalid();
    const query = new URLSearchParams({ session_id: String(scope.session_id), expected_session_key: scope.session_key });
    await this.request(`/history?${query}`, { method: 'DELETE' }, signal, scope);
  }
}

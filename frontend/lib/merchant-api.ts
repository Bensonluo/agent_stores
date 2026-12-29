const base =
  (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/+$/, "") + "/api/v1";
export type Access = string | { token: string; store: string; demo?: string };
export type Identity = {
  id?: string;
  name: string;
  role: string;
  source: string;
  dataset: string;
  actor: string;
  write: boolean;
};
export class StoreError extends Error {
  constructor(
    public status: number,
    msg: string,
  ) {
    super(msg);
  }
}
export async function request<T>(
  access: Access,
  path: string,
  method = "GET",
  body?: unknown,
  key?: string,
): Promise<T> {
  const token = typeof access === "string" ? access : access.token;
  const demo = typeof access !== "string" && access.demo;
  const res = await fetch(
    base + (demo ? "/demo/merchant" : token ? "/merchant" : "") + path,
    {
      method,
      cache: "no-store",
      credentials: demo ? "include" : "omit",
      signal: AbortSignal.timeout(12000),
      headers: {
        ...(typeof access === "string"
          ? {}
          : { "X-Merchant-Store": access.store }),
        ...(demo ? { "X-Rag-Guest": "1", "X-Demo-Dataset": demo } : {}),
        ...(token && !demo ? { Authorization: "Bearer " + token } : {}),
        ...(key ? { "Idempotency-Key": key } : {}),
        ...(body ? { "Content-Type": "application/json" } : {}),
      },
      body: body ? JSON.stringify(body) : undefined,
    },
  );
  const data = await res.json();
  if (!res.ok)
    throw new StoreError(
      res.status,
      typeof data.detail === "string" ? data.detail : "INVALID",
    );
  return data;
}

export async function demoSession(
  method: "GET" | "POST" | "DELETE",
  dataset?: string,
): Promise<{ dataset: string; expires_at: string } | null> {
  const res = await fetch(base + "/demo/session", {
    method,
    credentials: "include",
    cache: "no-store",
    signal: AbortSignal.timeout(15000),
    headers: {
      "X-Rag-Guest": "1",
      ...(dataset ? { "X-Demo-Dataset": dataset } : {}),
    },
  });
  if (!res.ok) throw new StoreError(res.status, "DEMO_SESSION");
  if (method === "DELETE") return null;
  const data = await res.json();
  if (data === null) return null;
  if (
    typeof data?.dataset !== "string" ||
    !data.dataset ||
    !Number.isFinite(Date.parse(data.expires_at))
  )
    throw new Error("Invalid demo session");
  return data;
}

export type DemoOffer = {
  sku: string;
  name: string;
  price: number;
  available: number;
};

export async function demoOffers(dataset: string, sku: string | null): Promise<DemoOffer[]> {
  const query = sku === null ? "" : "?sku=" + encodeURIComponent(sku);
  const res = await fetch(base + "/demo/offers" + query, {
    credentials: "include",
    cache: "no-store",
    headers: { "X-Rag-Guest": "1", "X-Demo-Dataset": dataset },
    signal: AbortSignal.timeout(10000),
  });
  if (!res.ok) throw new StoreError(res.status, "DEMO_OFFERS");
  return (await res.json()).items;
}

export async function recordShelfViews(dataset: string, sku: string | null, skus: string[]) {
  const query = sku === null ? "" : "?sku=" + encodeURIComponent(sku);
  const res = await fetch(base + "/demo/offers/impressions" + query, {
    method: "POST", credentials: "include", keepalive: true,
    headers: { "Content-Type": "application/json", "X-Rag-Guest": "1", "X-Demo-Dataset": dataset },
    body: JSON.stringify({ sku_ids: skus }),
  });
  if (!res.ok) throw new StoreError(res.status, "DEMO_IMPRESSIONS");
}

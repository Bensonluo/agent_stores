import { useState, useEffect, useRef, type FormEvent } from "react";
import Dashboard, { OrderTasks, type Report } from "./Dashboard";
import Commands from "./Commands";
import { History, type Movement } from "./History";
import { Boxes, LayoutDashboard, Star, RefreshCw, Search } from "lucide-react";
import {
  request,
  StoreError,
  type Identity,
  type Access,
} from "@/lib/merchant-api";
export type Translate = (zh: string, en: string) => string;
export type Item = {
  sku: string;
  name: string;
  available: number;
  initial: number;
  adjusted: number;
  held: number;
  processing: number;
  cap: number;
  origin: string;
  listed: boolean;
  price: number;
  attributes: Record<string, string>;
  version: number;
  revision: number;
  anomaly: boolean;
};
export type Category = {
  id: string;
  name: string;
  variant: string;
  values: string[];
  attrs: { name: string; values: string[] }[];
};
type Data = {
  items: Item[];
  favorites: string[];
  as_of: string;
  cursor?: string;
  backlog: boolean;
  missing?: number;
  counts?: Record<string, number>;
  tasks?: Report["tasks"];
  overdue?: number;
};
type Props = {
  token: Access;
  me: Identity;
  t: Translate;
  logout: (reason: string) => void;
};
export const money = (n: number) => "¥" + (n / 100).toFixed(2);
export default function Workspace({ token, me, t, logout }: Props) {
  const [correction, setCorrection] = useState<Movement>();
  const [path, go] = useState(() =>
    typeof token !== "string" && token.demo && window.location.hash === "#orders"
      ? "/orders"
      : "/overview",
  ),
    [seq, refresh] = useState(0),
    [cats, setCats] = useState<Category[]>([]);
  const [page, setPage] = useState<{ path: string; data: Data | Report }>(),
    [selected, select] = useState(""),
    [err, error] = useState(""),
    [busy, working] = useState(false);
  const [prev, setPrev] = useState<string[]>([]),
    [focus, setFocus] = useState("");
  const result = page?.path === path ? page.data : undefined;
  const data = result && "items" in result ? result : undefined;
  const dashboard = path.startsWith("/dashboard");
  const historyView =
    path.startsWith("/orders") || path.startsWith("/movements");
  const visit = (url: string) => navigate(url, [...prev, path]);
  const home = path === "/overview";
  const params = new URLSearchParams(path.split("?")[1]);
  const rows = data?.items ?? [];
  const item = !historyView && rows.find((i) => i.sku === selected);
  function navigate(url: string, back: string[] = []) {
    select("");
    setCorrection(undefined);
    setFocus("");
    go(url);
    setPrev(back);
    refresh((s) => s + 1);
  }
  function fail(e: unknown) {
    if (e instanceof StoreError && [401, 403].includes(e.status))
      logout(t("请重新登录并确认权限", "Sign in again and check access"));
    else
      error(
        t(
          "读取失败，数据可能已过期，请刷新",
          "Data unavailable or stale. Refresh to retry.",
        ),
      );
  }
  const onFail = useRef(fail);
  onFail.current = fail;
  useEffect(() => {
    let alive = true;
    request<{ items: Category[] }>(token, "/categories")
      .then((r) => {
        if (alive) setCats(r.items);
      })
      .catch((e) => {
        if (alive) onFail.current(e);
      });
    return () => {
      alive = false;
    };
  }, [token, seq]);
  useEffect(() => {
    let alive = true,
      pending = false;
    async function load() {
      if (pending || document.hidden) return;
      pending = true;
      working(true);
      try {
        const data = await request<Data | Report>(token, path);
        if (alive) {
          setPage({ path, data });
          error("");
        }
      } catch (e) {
        if (alive) onFail.current(e);
      } finally {
        pending = false;
        if (alive) working(false);
      }
    }
    void load();
    const timer = setInterval(load, 30000);
    document.addEventListener("visibilitychange", load);
    return () => {
      alive = false;
      clearInterval(timer);
      document.removeEventListener("visibilitychange", load);
    };
  }, [path, token, seq]);
  function search(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const p = new URLSearchParams();
    new FormData(e.currentTarget).forEach((v, k) => {
      if (v) p.set(k, String(v));
    });
    navigate("/inventory?" + p);
  }
  async function pin(i: Item) {
    try {
      await request(
        token,
        "/favorites/" + i.sku,
        data?.favorites.includes(i.sku) ? "DELETE" : "PUT",
      );
      refresh((s) => s + 1);
    } catch (e) {
      fail(e);
    }
  }
  function filtered(s: string) {
    return rows.filter(
      (r) =>
        !s ||
        (s === "low" ? r.available > 0 && r.available <= 5 : !r.available),
    );
  }
  return (
    <main>
      <div className="line">
        <div>
          <h1>{me.name}</h1>
          <small>
            {me.id === "demo-store"
              ? t("演示店铺", "Demo store")
              : t("商户自营", "Merchant store")}{" "}
            ·{" "}
            {me.role === "operator"
              ? t("库管", "Operator")
              : t("查看员", "Viewer")}{" "}
            · {me.write ? t("可操作", "Writable") : t("只读", "Read only")}
          </small>
        </div>
        <div className="line">
          {result && (
            <small>
              {t("更新于", "Updated")}{" "}
              {new Date(result.as_of).toLocaleTimeString()}
            </small>
          )}
          <button disabled={busy} onClick={() => refresh((s) => s + 1)}>
            <RefreshCw size={15} />
            {t("刷新", "Refresh")}
          </button>
        </div>
      </div>
      <nav>
        <button aria-pressed={home} onClick={() => navigate("/overview")}>
          <LayoutDashboard size={17} />
          {t("今日工作", "Overview")}
        </button>
        <button
          aria-pressed={dashboard}
          onClick={() => navigate("/dashboard?days=7")}
        >
          {t("经营看板", "Sales")}
        </button>
        <button
          aria-pressed={path.startsWith("/inventory")}
          onClick={() => navigate("/inventory")}
        >
          <Boxes size={17} />
          {t("商品与库存", "Inventory")}
        </button>
        <button
          aria-pressed={path.startsWith("/orders")}
          onClick={() => navigate("/orders")}
        >
          {t("订单与退款", "Orders")}
        </button>
        <button
          aria-pressed={path.startsWith("/movements")}
          onClick={() => navigate("/movements")}
        >
          {t("库存流水", "Movements")}
        </button>
      </nav>
      {err && <p role="alert">{err}</p>}
      {result?.backlog && (
        <p role="alert">
          {t("有到期待核对订单，请刷新", "Expiry pending. Refresh.")}
        </p>
      )}
      {!dashboard && !historyView && (
        <Commands
          me={me}
          token={token}
          t={t}
          cats={cats}
          disabled={busy || !!err || !data || !!data.backlog}
          item={item || undefined}
          correction={correction}
          clear={() => setCorrection(undefined)}
          done={(sku) => {
            setPage(undefined);
            navigate("/inventory?q=" + encodeURIComponent(sku));
            select(sku);
          }}
          fail={fail}
        />
      )}
      {dashboard ? (
        result &&
        "totals" in result && (
          <Dashboard
            access={token}
            data={result}
            t={t}
            demo={me.id === "demo-store"}
            visit={visit}
            change={(n) => navigate("/dashboard?days=" + n)}
            inspect={(sku) => {
              visit("/inventory?q=" + encodeURIComponent(sku));
              select(sku);
            }}
          />
        )
      ) : historyView ? (
        <History
          key={path}
          access={me.write ? token : undefined}
          blocked={busy || !!err}
          refresh={() => refresh((s) => s + 1)}
          correct={
            me.write
              ? (m) => {
                  visit("/inventory?q=" + m.sku_id);
                  select(m.sku_id);
                  setCorrection(m);
                }
              : undefined
          }
          path={path}
          items={rows}
          visit={visit}
          t={t}
        />
      ) : (
        <>
          {home ? (
            <>
              {data?.tasks && (
                <OrderTasks tasks={data.tasks} overdue={data.overdue} t={t} visit={visit} />
              )}
              <h2>
                {t("重点规格", "Focus")} · {rows.length}{" "}
                {data?.missing ? t("部分商品不可用", "Some unavailable") : ""}
              </h2>
              <div className="numbers">
                {["empty", "low"].map((s, i) => (
                  <button
                    key={s}
                    aria-pressed={focus === s}
                    onClick={() => {
                      select("");
                      setFocus(focus === s ? "" : s);
                    }}
                  >
                    {i
                      ? t("低库存 · 1–5 件", "Low · 1–5 units")
                      : t("缺货", "Out of stock")}
                    <b>{data ? filtered(s).length : "—"}</b>
                  </button>
                ))}
                {["awaiting_payment", "processing"].map((s, i) => (
                  <button key={s} onClick={() => visit("/orders?status=" + s)}>
                    {i
                      ? t("全店处理中", "Processing")
                      : t("全店待付", "Pending orders")}
                    <b>{data ? data.counts?.[s] || 0 : "—"}</b>
                  </button>
                ))}
              </div>
              <p>
                {t("已关注和近期有变动的规格", "Favorites and recent changes")}
              </p>
            </>
          ) : (
            <form className="line filters" key={path} onSubmit={search}>
              <input
                name="q"
                aria-label="SKU"
                placeholder={t("商品名称、品牌或 SKU", "Name, brand or SKU")}
                defaultValue={params.get("q") || ""}
              />
              <select
                name="category"
                aria-label={t("类目", "Category")}
                defaultValue={params.get("category") || ""}
              >
                <option value="">{t("全部类目", "All categories")}</option>
                {cats.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
              {me.id === "demo-store" && (
                <select
                  name="origin"
                  aria-label={t("来源", "Source")}
                  defaultValue={params.get("origin") || ""}
                >
                  <option value="">{t("全部来源", "All sources")}</option>
                  <option value="generated">
                    {t("自动生成", "Generated")}
                  </option>
                  <option value="merchant">{t("商户自建", "Merchant")}</option>
                </select>
              )}
              <select
                name="state"
                aria-label={t("库存", "Stock")}
                defaultValue={params.get("state") || ""}
              >
                <option value="">{t("包含缺货", "All stock")}</option>
                <option value="empty">{t("缺货", "Out of stock")}</option>
                <option value="low">{t("低库存", "Low stock")}</option>
              </select>
              <button className="primary">
                <Search size={16} />
                {t("查询", "Search")}
              </button>
            </form>
          )}
          {item && (
            <section className="detail">
              <div className="line">
                <h2>
                  {item.name} · {item.sku}
                </h2>
                <button onClick={() => select("")}>{t("收起", "Close")}</button>
              </div>
              <p>
                {Object.entries(item.attributes)
                  .map(([k, v]) => k + " " + v)
                  .join(" · ")}
              </p>
              <h2>
                {t("可售", "Available")} {item.available}　{money(item.price)}
              </h2>
              <p>
                {t("初始", "Initial")} {item.initial}　
                {t("订单净变动", "Order net")}{" "}
                {item.available - item.initial - item.adjusted}　
                {t("人工调整", "Adjustments")} {item.adjusted}　
                {t("限购", "Limit")} {item.cap}
              </p>
              <div className="line">
                {typeof token !== "string" && token.demo && item.origin === "merchant" && item.listed && (
                  <a className="buyerPreview" href={`${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/merchant/shop/?sku=${encodeURIComponent(item.sku)}`}>
                    {t("买家预览", "Buyer preview")}
                  </a>
                )}
                <button onClick={() => visit("/orders?sku=" + item.sku)}>
                  {t("相关订单", "Orders")}
                </button>
                <button onClick={() => visit("/movements?sku=" + item.sku)}>
                  {t("库存流水", "Movements")}
                </button>
              </div>
              {item.anomaly && (
                <p role="alert">{t("余额异常", "Inconsistent stock")}</p>
              )}
            </section>
          )}
          <section>
            <div className="gridrow heading">
              <span>{t("商品 / 规格", "Product / SKU")}</span>
              <span>{t("单价", "Price")}</span>
              <span>{t("可售", "Available")}</span>
              <span>{t("待付款", "Reserved")}</span>
              <span>{t("处理中", "Processing")}</span>
              <span>{t("限购", "Limit")}</span>
            </div>
            {filtered(focus).map((i) => (
              <div
                key={i.sku}
                className={"gridrow " + (selected === i.sku ? "chosen" : "")}
              >
                <div className="product">
                  <button
                    aria-label={t("关注", "Save") + i.sku}
                    aria-pressed={data?.favorites.includes(i.sku)}
                    onClick={() => pin(i)}
                  >
                    <Star size={16} />
                  </button>
                  <button
                    onClick={() => {
                      setCorrection(undefined);
                      select(i.sku);
                      window.scrollTo(0, 0);
                    }}
                  >
                    <b>{i.name}</b>
                    <small>
                      {i.sku} ·{" "}
                      {i.origin === "merchant"
                        ? i.listed
                          ? t("已上架", "Listed")
                          : t("未上架", "Hidden")
                        : t("自动生成", "Generated")}
                    </small>
                    <small>
                      {Object.values(i.attributes).slice(0, 4).join(" / ")}
                    </small>
                  </button>
                </div>
                <span>{money(i.price)}</span>
                <span className={i.available <= 5 ? "warn" : "stock"}>
                  <em>{t("可售", "Available")} </em>
                  {i.available}
                </span>
                <span>
                  <em>{t("待付", "Held")} </em>
                  {i.held}
                </span>
                <span>
                  <em>{t("处理中", "Processing")} </em>
                  {i.processing}
                </span>
                <span>
                  <em>{t("限购", "Limit")} </em>
                  {i.cap}
                </span>
              </div>
            ))}
            {data && !filtered(focus).length && (
              <div className="empty">
                {home ? (
                  <button onClick={() => navigate("/inventory")}>
                    {t(
                      "浏览商品，添加关注",
                      "Browse inventory to add favorites",
                    )}
                  </button>
                ) : data.cursor ? (
                  t(
                    "此批暂无匹配，可继续查询",
                    "No match in this batch. Continue scanning.",
                  )
                ) : (
                  t("暂无匹配", "No results")
                )}
              </div>
            )}
          </section>
        </>
      )}
      <div className="line pager">
        {prev.length > 0 && (
          <button
            onClick={() => navigate(prev[prev.length - 1], prev.slice(0, -1))}
          >
            {t("上一页", "Previous")}
          </button>
        )}
        {data?.cursor && (
          <button
            onClick={() => {
              params.set("cursor", data.cursor!);
              navigate(path.split("?")[0] + "?" + params, [...prev, path]);
              window.scrollTo(0, 0);
            }}
          >
            {t("下一页", "Next")}
          </button>
        )}
      </div>
    </main>
  );
}

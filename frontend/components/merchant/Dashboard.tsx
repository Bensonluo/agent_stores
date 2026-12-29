import Advisor from "./Advisor";
import type { Access } from "@/lib/merchant-api";
import Conversion, { type Funnel } from "./Conversion";
import { money, type Translate } from "./Workspace";
import { ChartNoAxesColumn, PackageOpen, ArrowUpRight } from "lucide-react";

type Sales = {
  orders: number;
  gross: number;
  units: number;
  refunds: number;
  refund_orders: number;
  estimated: number;
};
type Product = { name: string; sku: string };
export type Report = {
  funnel?: Funnel;
  totals: Sales & { net: number };
  daily: (Sales & { date: string })[];
  tasks: Record<string, number>;
  overdue?: number;
  top: (Product & { units: number; gross: number })[];
  alerts: (Product & { available: number })[];
  checked: number;
  low: number;
  empty: number;
  as_of: string;
  backlog: boolean;
};

export function OrderTasks({
  tasks,
  overdue,
  t,
  visit,
}: Pick<Report, "tasks" | "overdue"> & {
  t: Translate;
  visit: (url: string) => void;
}) {
  return (
    <div data-order-tasks>
      <h2>{t("当前待办", "Open now")}</h2>
      {!!overdue && (
        <button className="late-order" onClick={() => visit("/orders?fulfillment=overdue")}>
          {t("付款满 24 小时仍未接单", "Still unaccepted 24 hours after payment")} · {overdue}
          <ArrowUpRight size={16} aria-hidden />
        </button>
      )}
      <div className="numbers">
        {[
          ["pending", t("待接单", "To accept")],
          ["accepted", t("待发货", "To ship")],
          ["shipped", t("已发货", "Shipped")],
          ["requested", t("售后待审核", "Return requests")],
          ["returning", t("退货待验收", "To inspect")],
        ].map(([k, label], idx) => (
          <button
            key={k}
            onClick={() =>
              visit(
                "/orders?" + (idx < 3 ? "fulfillment" : "after_sale") + "=" + k,
              )
            }
          >
            {label}
            <b>{tasks[k] || 0}</b>
          </button>
        ))}
      </div>
    </div>
  );
}

export default function Dashboard({
  data,
  access,
  t,
  change,
  visit,
  inspect,
  demo,
}: {
  access: Access;
  data: Report;
  t: Translate;
  change: (days: number) => void;
  visit: (url: string) => void;
  inspect: (sku: string) => void;
  demo: boolean;
}) {
  const { totals: s, daily, top, tasks, alerts } = data;
  const peak = Math.max(1, ...daily.flatMap((d) => [d.gross, d.refunds]));
  const gross = t("销售额", "Gross sales"),
    refund = t("退款额", "Refunds");
  const range = daily[0].date + " – " + daily[daily.length - 1].date + " UTC";
  return (
    <section className="dashboard">
      <div className="line">
        <h2>{range}</h2>
        <div className="line">
          {[1, 7, 31].map((n) => (
            <button
              aria-pressed={daily.length === n}
              key={n}
              onClick={() => change(n)}
            >
              {n === 1
                ? t("今天", "Today")
                : t("近 " + n + " 天", "Last " + n + " days")}
            </button>
          ))}
        </div>
      </div>
      <div className="sales">
        {[
          [t("净销售额", "Net sales"), money(s.net)],
          [gross, money(s.gross)],
          [refund, money(s.refunds)],
          [t("支付订单", "Paid orders"), s.orders],
          [t("售出件数", "Units sold"), s.units],
          [t("退款订单", "Refunded orders"), s.refund_orders],
        ].map(([key, v]) => (
          <div key={key}>
            <small>{key}</small>
            <b>{v}</b>
          </div>
        ))}
      </div>
      <small>
        {t(
          "销售按付款日，退款按退款日。净销售额为两者之差，件数为退款前销量。",
          "Sales and units use the payment date. Net sales deduct refunds issued in this period.",
        )}
      </small>
      {!!s.estimated && (
        <p>
          {t(
            "历史退款单缺少付款时间，按创建日估算",
            "Historical payment dates estimated from order dates",
          )}{" "}
          · {s.estimated}
        </p>
      )}
      {data.funnel && (
        <Advisor
          key={range}
          access={access}
          days={daily.length}
          t={t}
          inspect={inspect}
        />
      )}
      {data.funnel && <Conversion data={data.funnel} t={t} inspect={inspect} />}
      <section className="detail">
        <div className="line">
          <h2>{t("每日趋势", "Daily trends")}</h2>
          <small className="legend">
            <i />
            {gross}
            <i />
            {refund}
          </small>
        </div>
        <div className="trend">
          {daily.map((d, i) => (
            <div
              key={d.date}
              className="column"
              title={
                d.date +
                " · " +
                gross +
                " " +
                money(d.gross) +
                " · " +
                refund +
                " " +
                money(d.refunds)
              }
            >
              <div className="bars">
                <i style={{ height: (d.gross / peak) * 100 + "%" }} />
                <i style={{ height: (d.refunds / peak) * 100 + "%" }} />
              </div>
              <small>
                {daily.length < 8 || i % 5 === 0 ? d.date.slice(5) : " "}
              </small>
            </div>
          ))}
        </div>
        <details>
          <summary>{t("每日明细", "Daily amounts")}</summary>
          {daily.map((d) => (
            <div className="line" key={d.date}>
              <time>{d.date}</time>
              <span>
                {gross} {money(d.gross)}
              </span>
              <span>
                {refund} {money(d.refunds)}
              </span>
            </div>
          ))}
        </details>
      </section>
      <OrderTasks tasks={tasks} overdue={data.overdue} t={t} visit={visit} />
      <div className="reports">
        <section className="detail">
          <strong>
            <ChartNoAxesColumn size={18} />
            {t("热销商品", "Best sellers")}
          </strong>
          <small>
            {t("按售出件数排序 · 前 10 款", "Top 10 by units sold")}
          </small>
          {!top.length && <p>{t("本期暂无成交", "No sales in this period")}</p>}
          {top.map((p, i) => (
            <button key={p.sku} onClick={() => inspect(p.sku)}>
              <b>{i + 1}</b>
              <span>
                {p.name}
                <small>{p.sku}</small>
              </span>
              <b>
                {p.units}
                {t(" 件", " sold")}
                <small>{money(p.gross)}</small>
              </b>
              <ArrowUpRight size={15} />
            </button>
          ))}
        </section>
        <section className="detail">
          <strong>
            <PackageOpen size={18} />
            {t("库存预警", "Stock alerts")}
          </strong>
          <small>
            {t("检查", "Checked")} {data.checked} · {t("缺货", "Empty")}{" "}
            {data.empty} · {t("剩余 1–5 件", "Low (1–5)")}{" "}
            {data.low - data.empty}
          </small>
          {!alerts.length && (
            <p>{t("当前范围内没有低库存商品", "No low stock in scope")}</p>
          )}
          {alerts.map((p) => (
            <button key={p.sku} onClick={() => inspect(p.sku)}>
              <span>
                {p.name}
                <small>{p.sku}</small>
              </span>
              <b className="warn">
                {t("可售 ", "Available ")}
                {p.available}
              </b>
              <ArrowUpRight size={15} />
            </button>
          ))}
          <small>
            {t(
              "本店在售商品，按余量从低到高显示前 10 款。",
              "Up to 10 listed products with the least stock.",
            )}
            {demo &&
              t(
                "生成商品仅检查关注和近期变动的规格。",
                "Generated items cover favorites and recent changes only.",
              )}
          </small>
        </section>
      </div>
    </section>
  );
}

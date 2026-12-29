import type { Translate } from "./Workspace";

type Counts = {
  views: number;
  searches: number;
  shelf: number;
  visitors: number;
  cart_visitors: number;
  cart_units: number;
  buyers: number;
  reached_cart: number;
  converted: number;
};
export type Funnel = Counts & {
  products: (Counts & { sku: string; name: string })[];
};

const rate = (n: number, base: number) =>
  base ? ((n / base) * 100).toFixed(1) + "%" : "—";

export default function Conversion({
  data: f,
  t,
  inspect,
}: {
  data: Funnel;
  t: Translate;
  inspect: (sku: string) => void;
}) {
  const stages = [
    [
      t("曝光访客", "Visitors reached"),
      f.visitors,
      t("期间去重", "Unique in period"),
    ],
    [
      t("曝光后加购", "Added after viewing"),
      f.reached_cart,
      t("曝光到加购", "View to cart") + " " + rate(f.reached_cart, f.visitors),
    ],
    [
      t("加购后付款", "Paid after adding"),
      f.converted,
      t("加购到付款", "Cart to paid") + " " + rate(f.converted, f.reached_cart),
    ],
  ] as const;
  return (
    <section className="detail conversion">
      <div className="line">
        <h2>{t("商品转化", "Product conversion")}</h2>
        <strong>
          {t("曝光到付款", "View to paid")}{" "}
          <b data-view-to-paid>{rate(f.converted, f.visitors)}</b>
        </strong>
      </div>
      <div className="conversionSteps">
        {stages.map(([title, count, note]) => (
          <div key={title}>
            <span>{title}</span>
            <b data-stage-count>{count}</b>
            <small>{note}</small>
            <div aria-hidden="true">
              <i
                style={{
                  width: f.visitors ? (100 * count) / f.visitors + "%" : 0,
                }}
              />
            </div>
          </div>
        ))}
      </div>
      <div className="conversionFacts">
        <span>
          {t("商品曝光", "Impressions")} <b data-impressions>{f.views}</b>
          <small>
            {t("对话商品卡", "Chat")} {f.searches} ·{" "}
            {t("演示货架", "Demo shelf")} {f.shelf}
          </small>
        </span>
        <span>
          {t("全店加购人数", "All cart visitors")} <b>{f.cart_visitors}</b>
          <small>
            {t("累计加购件数", "Units added")} {f.cart_units}
          </small>
        </span>
        <span>
          {t("全店付款人数", "All buyers")} <b>{f.buyers}</b>
          <small>
            {t("含未记录曝光的付款", "Includes unattributed sales")}
          </small>
        </span>
      </div>
      <small>
        {t(
          "同一访客、同一商品、同一来源每天仅计一次曝光。转化按所选时段内先曝光、再加购、再通过该购物车付款的同一商品计算。退款不冲减付款人数。",
          "One impression per visitor, SKU, source and UTC day. Conversion follows the same item from view to cart to payment in this period. Refunds do not erase payments.",
        )}
      </small>
      <h3>{t("商品表现 · 曝光前 10 款", "Top 10 products by impressions")}</h3>
      {!f.products.length && (
        <p>{t("所选时段暂无商品活动", "No product activity in this period")}</p>
      )}
      {f.products.map((p) => (
        <button key={p.sku} type="button" onClick={() => inspect(p.sku)}>
          <span>
            {p.name}
            <small>{p.sku}</small>
          </span>
          <span>
            {t("曝光", "Views")} {p.views}
            <small>
              {t("访客", "Visitors")} {p.visitors}
            </small>
          </span>
          <span>
            {t("加购人数", "Cart visitors")} {p.cart_visitors}
            <small>
              {t("付款人数", "Buyers")} {p.buyers}
            </small>
          </span>
          <span>
            {t("曝光到付款", "View to paid")} {rate(p.converted, p.visitors)}
            <small>
              {t("转化人数", "Converted")} {p.converted}
            </small>
          </span>
        </button>
      ))}
    </section>
  );
}

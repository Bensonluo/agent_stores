"use client";
import { useEffect, useState } from "react";
import { useLanguage } from "@/lib/i18n/context";
import { useProductViews } from "@/lib/use-product-views";
import { recordShelfViews, demoOffers, type DemoOffer } from "@/lib/merchant-api";
import styles from "@/app/page.module.css";

export default function DemoOffers({
  dataset,
  onAsk,
  stockRevision,
}: {
  dataset: string;
  stockRevision: number;
  onAsk: (prompt: string) => void;
}) {
  const { locale } = useLanguage();
  const zh = locale === "zh";
  const [sku] = useState(() =>
    new URLSearchParams(window.location.search).get("sku"),
  );
  const [offers, setOffers] = useState<DemoOffer[] | null>();
  const [revision, refresh] = useState(0);
  const impressionRoot = useProductViews(
    offers?.map(item => item.sku).join("|") ?? "",
    skus => recordShelfViews(dataset, sku, skus),
  );
  const root = (process.env.NEXT_PUBLIC_BASE_PATH ?? "") + "/merchant/";
  useEffect(() => {
    let active = true;
    const reload = () => {
      if (!document.hidden) refresh((n) => n + 1);
    };
    setOffers(undefined);
    demoOffers(dataset, sku).then(
      (items) => {
        if (active) setOffers(items);
      },
      () => {
        if (active) setOffers(null);
      },
    );
    document.addEventListener("visibilitychange", reload);
    return () => {
      active = false;
      document.removeEventListener("visibilitychange", reload);
    };
  }, [dataset, revision, sku, stockRevision]);

  return (
    <section ref={impressionRoot} className={styles.shelf}>
      <div>
        <h1>
          {sku
            ? zh
              ? "商品预览"
              : "Product preview"
            : zh
              ? "本店商品"
              : "Shop highlights"}
        </h1>
        <button
          type="button"
          disabled={offers === undefined}
          onClick={() => refresh((n) => n + 1)}
        >
          {zh ? "刷新库存" : "Refresh stock"}
        </button>
      </div>
      {offers === undefined ? (
        <p role="status">{zh ? "正在查询库存…" : "Checking stock…"}</p>
      ) : offers === null ? (
        <p role="alert">
          {zh
            ? "商品加载失败，请刷新库存。"
            : "Could not load products. Refresh to retry."}
        </p>
      ) : !offers.length ? (
        <p>
          {sku
            ? zh
              ? "这件商品未上架或已失效。"
              : "This listing is unavailable."
            : zh
              ? "暂无在售商品，可返回工作台上架。"
              : "No listings yet. List an item from the workspace."}
        </p>
      ) : (
        offers.map((item) => {
          const amount = (item.price / 100).toFixed(2);
          return (
            <article key={item.sku}>
              <h2 data-view-sku={item.sku}>{item.name}</h2>
              <p>
                ¥{amount} ·{" "}
                {item.available > 0
                  ? zh
                    ? "可售 " + item.available + " 件"
                    : item.available + " available"
                  : zh
                    ? "已售罄"
                    : "Sold out"}
              </p>
              {item.available > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    onAsk(
                      zh
                        ? `请查询「${item.name}」（${item.sku}）的最新价格和库存，先不要加购。`
                        : `Check the current price and stock for “${item.name}” (${item.sku}). Do not add anything to my cart.`,
                    )
                  }
                >
                  {zh ? "填写询价消息" : "Draft an inquiry"}
                </button>
              )}
            </article>
          );
        })
      )}
      {sku !== null && (
        <a href={root + "shop/"}>{zh ? "查看本店商品" : "Shop highlights"}</a>
      )}
      <p>
        {zh
          ? "发送前可编辑消息。下单和模拟付款需分别确认。"
          : "Review your message before sending. Confirm the order and simulated payment separately."}
      </p>
      <a href={root + "?demo=1#orders"}>
        {zh ? "商户处理订单与退款 →" : "Manage orders and returns →"}
      </a>
    </section>
  );
}

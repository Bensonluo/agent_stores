import { useRef, useState } from "react";
import { request, type Access } from "@/lib/merchant-api";
import { money, type Translate } from "./Workspace";

type Advice = {
  topic: string;
  source: "model" | "rules" | "fallback";
  days: number;
  as_of: string;
  summary: { visitors: number; reached_cart: number; converted: number };
  sales: { gross: number; refunds: number; net: number };
  items: {
    sku: string;
    name: string;
    reason:
      "empty" | "low" | "checkout" | "interest" | "reach" | "unseen" | "demand";
    available?: number;
    shoppers?: number;
    added_units?: number;
    visitors?: number;
    reached_cart?: number;
    converted?: number;
  }[];
};

export default function Advisor({
  access,
  t,
  days,
  inspect,
}: {
  access: Access;
  t: Translate;
  days: number;
  inspect: (sku: string) => void;
}) {
  const [text, setText] = useState("");
  const [useModel, setModel] = useState(false);
  const [answer, setAnswer] = useState<Advice>();
  const [state, setState] = useState<"ready" | "loading" | "failed">("ready");
  const lock = useRef(false);
  const prompts = [
    t("优先看什么？", "What should I check first?"),
    t("哪些商品需求高？", "Which items are in demand?"),
    t("哪些商品要补货？", "Which items need stock?"),
    t("哪里有加购没付款？", "Which carts did not reach checkout?"),
    t("哪些商品没有曝光？", "Which listings lack views?"),
  ];
  async function ask(question: string) {
    if (lock.current || !question.trim()) return;
    lock.current = true;
    setState("loading");
    setText(question);
    setAnswer(undefined);
    try {
      setAnswer(
        await request<Advice>(access, "/assistant", "POST", {
          days,
          question: question.trim(),
          use_model: useModel,
        }),
      );
      setState("ready");
    } catch {
      setState("failed");
    } finally {
      lock.current = false;
    }
  }
  const action = {
    demand: t(
      "加购相对活跃，核对现货与后续供给。",
      "Review on-hand supply against recent cart activity.",
    ),
    empty: t("已售罄，核对可补货量。", "Sold out. Check replenishment."),
    low: t(
      "库存较低，先核对在途和销量。",
      "Check incoming stock and recent sales before restocking.",
    ),
    unseen: t(
      "未记录曝光，核对上架时间、名称与规格。",
      "No recorded views. Review listing age, title and details.",
    ),
    checkout: t(
      "有加购后未付款的访客，检查库存和价格变化。",
      "Some carts did not convert. Check stock and price changes.",
    ),
    interest: t(
      "部分访客看过后未加购，检查规格是否齐全。",
      "Some visitors did not add this item. Review its specifications.",
    ),
    reach: t(
      "核对商品描述与实际规格。",
      "Review the listing against the product specifications.",
    ),
  };
  return (
    <details className="detail advisor">
      <summary>
        {t("经营助手", "Merchant assistant")}
        <small>
          {t(
            "用本店数据排查曝光、加购和库存",
            "Review reach, carts and stock for this shop",
          )}
        </small>
      </summary>
      <div className="line">
        {prompts.map((p) => (
          <button
            type="button"
            key={p}
            disabled={state === "loading"}
            onClick={() => void ask(p)}
          >
            {p}
          </button>
        ))}
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void ask(text);
        }}
      >
        <input
          maxLength={180}
          disabled={state === "loading"}
          aria-label={t("经营问题", "Shop question")}
          placeholder={t(
            "问问近期开单、库存或销售额",
            "Ask about sales, traffic or stock",
          )}
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setAnswer(undefined);
          }}
        />
        <button disabled={!text.trim() || state === "loading"}>
          {state === "loading"
            ? t("分析中…", "Reviewing…")
            : t("查看建议", "Review")}
        </button>
      </form>
      <label>
        <input
          type="checkbox"
          checked={useModel}
          disabled={state === "loading"}
          onChange={(e) => setModel(e.target.checked)}
        />
        {t(
          "用模型排优先级，仅发送匿名信号与样本量区间",
          "Use AI for priority. Only anonymous signals and sample bands are sent.",
        )}
      </label>
      <div aria-live="polite">
        {state === "failed" && (
          <p>{t("读取失败，请重试。", "Could not load. Please try again.")}</p>
        )}
        {answer &&
          (answer.topic === "unknown" ? (
            <p>
              {t(
                "支持查询曝光、加购、付款、库存与销售额。",
                "Ask about views, carts, payments, inventory or sales.",
              )}
            </p>
          ) : (
            <>
              <p>
                {t("所选时段", "Selected period")} · {t("曝光访客", "Visitors")}{" "}
                {answer.summary.visitors} → {t("加购", "Added")}{" "}
                {answer.summary.reached_cart} → {t("付款", "Paid")}{" "}
                {answer.summary.converted}
              </p>
              <p>
                {t("销售额", "Gross")} {money(answer.sales.gross)} ·{" "}
                {t("退款", "Refunded")} {money(answer.sales.refunds)} ·{" "}
                {t("净销售额", "Net")} {money(answer.sales.net)}
              </p>
              {answer.items.map((p) => (
                <button
                  type="button"
                  className="adviceRow"
                  key={p.sku}
                  onClick={() => inspect(p.sku)}
                >
                  <b>{p.name} ↗</b>
                  <span>{action[p.reason]}</span>
                  <span>
                    {p.shoppers !== undefined && (
                      <small>
                        {t("加购人数 ", "Cart visitors ")}
                        {p.shoppers} · {t("累计加购件数 ", "Units added ")}
                        {p.added_units}
                      </small>
                    )}
                    <small>
                      {p.available !== undefined
                        ? t("当前可售 ", "In stock ") + p.available
                        : p.visitors !== undefined
                          ? t(
                              "曝光 → 加购 → 付款  ",
                              "Viewed → added → paid  ",
                            ) +
                            [p.visitors, p.reached_cart, p.converted].join(
                              " → ",
                            )
                          : t("曝光 0", "0 views")}
                    </small>
                  </span>
                </button>
              ))}
              {!answer.items.length && answer.topic !== "sales" && (
                <p>
                  {t(
                    "当前检查范围内没有对应信号。",
                    "No matching signals in this sample.",
                  )}
                </p>
              )}
              <small>
                {answer.source === "fallback"
                  ? t(
                      "模型未能排序，已按规则展示。",
                      "AI unavailable. Showing rule-based priorities.",
                    )
                  : answer.source === "model"
                    ? t(
                        "模型已选出首要建议。",
                        "AI selected the first priority.",
                      )
                    : t("按规则展示。", "Rule-based priorities.")}
                {t(
                  " 参考曝光、加购人数与低库存各前 10 款，以及最近上架的 5 款无曝光商品。累计加购不等于待发货量。小样本仅供排查。点击核对商品，修改需另行确认。",
                  " Checks top 10 by views and cart visitors, up to 10 low-stock items and 5 recent unseen listings. Small samples are inconclusive. Review changes separately.",
                )}
              </small>
            </>
          ))}
      </div>
    </details>
  );
}

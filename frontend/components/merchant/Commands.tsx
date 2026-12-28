import { useEffect, useState, type FormEvent } from "react";
import type { Category, Item, Translate } from "./Workspace";
import type { Movement } from "./History";
import {
  request,
  StoreError,
  type Identity,
  type Access,
} from "@/lib/merchant-api";
type Job = {
  path: string;
  key: string;
  body: Record<string, unknown>;
  label: string;
  sku?: string;
};
type Receipt = {
  sku: string;
  error?: string;
  after_qty?: number;
  listed?: boolean;
};
type Props = {
  me: Identity;
  token: Access;
  t: Translate;
  cats: Category[];
  item?: Item;
  disabled: boolean;
  done: (sku: string) => void;
  correction?: Movement;
  clear: () => void;
  fail: (e: unknown) => void;
};
export default function Commands({
  me,
  token,
  t,
  cats,
  item,
  disabled,
  done,
  correction,
  clear,
  fail,
}: Props) {
  const storage = "merchant.pending." + me.dataset + "." + me.actor;
  const [mode, open] = useState(""),
    [cat, category] = useState(""),
    [job, preview] = useState<Job>(),
    [pending, setPending] = useState<Job>(),
    [busy, lock] = useState(false),
    [message, say] = useState("");
  const current = cats.find((c) => c.id === cat);
  useEffect(() => {
    try {
      const value = sessionStorage.getItem(storage);
      if (value) setPending(JSON.parse(value));
    } catch {
      say(
        t("无法恢复上次操作，请先核对流水", "Review history before proceeding"),
      );
    }
  }, [storage]);
  useEffect(() => {
    open("");
    preview(undefined);
  }, [item?.sku]);
  function cancel() {
    preview(undefined);
    open("");
    clear();
  }
  function prepare(
    path: string,
    body: Job["body"],
    label: string,
    sku?: string,
  ) {
    say("");
    preview({ path, body, label, key: crypto.randomUUID(), sku });
  }
  function draft(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!current) return;
    const fields = Object.fromEntries(new FormData(e.currentTarget));
    const attributes: Record<string, string> = {
      [current.variant]: String(fields.variant),
    };
    if (fields.brand) attributes["品牌"] = String(fields.brand);
    for (const attr of current.attrs || []) {
      const value = fields["a-" + attr.name];
      if (value) attributes[attr.name] = String(value);
    }
    prepare(
      "/products",
      {
        name: fields.name,
        attributes,
        category: cat,
        initial: Number(fields.initial),
        price: Math.round(Number(fields.price) * 100),
        cap: Number(fields.cap),
      },
      t("创建草稿", "Create draft") +
        " · " +
        fields.name +
        " / " +
        fields.variant +
        " · ¥" +
        fields.price +
        " × " +
        fields.initial,
    );
  }
  function adjust(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!item) return;
    const f = Object.fromEntries(new FormData(e.currentTarget));
    const reason = correction ? "correction" : String(f.reason),
      delta = correction
        ? -correction.delta
        : Number(f.quantity) * (["loss", "damage"].includes(reason) ? -1 : 1);
    if (item.available + delta < 0) {
      say(t("调减超过当前可售量", "Insufficient available stock"));
      return;
    }
    prepare(
      "/inventory/" + item.sku + "/adjustments",
      {
        delta,
        reason,
        expected_version: item.version,
        reverses_id: correction?.ref ?? null,
      },
      item.name +
        " · " +
        item.sku +
        " · " +
        reason +
        " · " +
        item.available +
        " → " +
        (item.available + delta),
      item.sku,
    );
  }
  function finish(j: Job, r: Receipt) {
    sessionStorage.removeItem(storage);
    setPending(undefined);
    cancel();
    if (r.error) {
      say(
        r.error +
          " · " +
          t("请刷新后重新确认", "Refresh before confirming again"),
      );
      if (j.sku) done(j.sku);
      return;
    }
    say(
      t("操作成功", "Saved") +
        " · " +
        r.sku +
        (r.after_qty != null
          ? t(" · 提交时可售 ", " · Available at commit ") + r.after_qty
          : r.listed
            ? t(" · 已上架", " · Listed")
            : t(" · 未上架", " · Not listed")),
    );
    done(r.sku);
  }
  async function send(j: Job, check = false) {
    if (busy) return;
    lock(true);
    try {
      if (!check) {
        sessionStorage.setItem(storage, JSON.stringify(j));
        setPending(j);
      }
      const r = check
        ? await request<Receipt>(
            token,
            "/adjustment-receipt",
            "GET",
            undefined,
            j.key,
          )
        : await request<Receipt>(
            token,
            j.path,
            j.path.startsWith("/products/") ? "PUT" : "POST",
            j.body,
            j.key,
          );
      finish(j, r);
    } catch (e) {
      if (e instanceof StoreError && [401, 403].includes(e.status)) {
        fail(e);
        return;
      }
      if (!check && e instanceof StoreError && [409, 422].includes(e.status)) {
        finish(j, { sku: j.sku || "", error: e.message });
        return;
      }
      say(
        t(
          "结果待核对，请保留原请求",
          "Unconfirmed. Keep the original request.",
        ),
      );
    } finally {
      lock(false);
    }
  }
  const [tries, setTries] = useState(0);
  useEffect(() => {
    if (!pending || busy || tries >= 3) return;
    const timer = setTimeout(() => {
      setTries((n) => n + 1);
      void send(pending, true);
    }, [1000, 3000, 8000][tries]);
    return () => clearTimeout(timer);
  }, [pending, busy, tries]);
  const action = job || pending;
  return (
    <div className="commands">
      {message && <p role="status">{message}</p>}
      {action ? (
        <section className="detail">
          <h2>
            {me.name} · {action.label}
          </h2>
          {pending ? (
            <div className="line">
              <button disabled={busy} onClick={() => send(pending, true)}>
                {t("核对回执", "Check receipt")}
              </button>
              <button
                disabled={busy || disabled || !me.write}
                onClick={() => send(pending)}
              >
                {t("按原请求重试", "Retry same request")}
              </button>
            </div>
          ) : (
            <>
              <p>
                {t(
                  "上架和库存变更会影响顾客购买。",
                  "Listing and stock changes affect shoppers.",
                )}
              </p>
              <div className="line">
                <button onClick={cancel}>{t("取消", "Cancel")}</button>
                <button
                  className="primary"
                  disabled={busy || disabled || !me.write}
                  onClick={() => {
                    setTries(0);
                    void send(action);
                  }}
                >
                  {t("确认提交", "Confirm")}
                </button>
              </div>
            </>
          )}
        </section>
      ) : (
        me.write && (
          <>
            <div className="line">
              <button
                className="primary"
                disabled={disabled}
                onClick={() => {
                  clear();
                  open("draft");
                  say("");
                }}
              >
                ＋ {t("创建商品", "New product")}
              </button>
              {item && !item.anomaly && (
                <>
                  <button disabled={disabled} onClick={() => open("adjust")}>
                    {correction
                      ? t("更正原流水", "Reverse entry")
                      : t("调整库存", "Adjust stock")}
                  </button>
                  {item.origin === "merchant" && (
                    <button disabled={disabled} onClick={() => open("edit")}>
                      {t("编辑与改价", "Edit price & details")}
                    </button>
                  )}
                  {item.origin === "merchant" && (
                    <button
                      disabled={disabled}
                      onClick={() =>
                        prepare(
                          "/inventory/" + item.sku + "/listing",
                          { listed: !item.listed, revision: item.revision },
                          (item.listed
                            ? t("下架", "Unlist")
                            : t("上架", "List")) +
                            " · " +
                            item.name +
                            " · " +
                            item.sku,
                          item.sku,
                        )
                      }
                    >
                      {item.listed ? t("下架", "Unlist") : t("上架", "List")}
                    </button>
                  )}
                </>
              )}
            </div>
            {mode === "edit" && item && (
              <form
                className="detail editor"
                onSubmit={(e) => {
                  e.preventDefault();
                  const f = new FormData(e.currentTarget);
                  const body = {
                    name: String(f.get("name")),
                    price: Math.round(Number(f.get("price")) * 100),
                    cap: Number(f.get("cap")),
                    revision: item.revision,
                  };
                  prepare(
                    "/products/" + item.sku,
                    body,
                    item.sku +
                      " · " +
                      body.name +
                      " · ¥" +
                      item.price / 100 +
                      " → ¥" +
                      body.price / 100 +
                      " · " +
                      t("限购", "Limit") +
                      " " +
                      body.cap,
                    item.sku,
                  );
                }}
              >
                <label>
                  {t("商品名称", "Product name")}
                  <input
                    required
                    name="name"
                    maxLength={80}
                    defaultValue={item.name}
                  />
                </label>
                <label>
                  {t("单价（元）", "Price (CNY)")}
                  <input
                    required
                    type="number"
                    min=".01"
                    max="999999.99"
                    step=".01"
                    name="price"
                    defaultValue={item.price / 100}
                  />
                </label>
                <label>
                  {t("单笔限购", "Order limit")}
                  <input
                    required
                    type="number"
                    min="1"
                    max="99"
                    name="cap"
                    defaultValue={item.cap}
                  />
                </label>
                <button type="button" onClick={cancel}>
                  {t("取消", "Cancel")}
                </button>
                <button className="primary">
                  {t("预览修改", "Review changes")}
                </button>
              </form>
            )}
            {mode === "draft" && (
              <form onSubmit={draft} className="detail editor">
                <label>
                  {t("商品名称", "Product name")}
                  <input name="name" required maxLength={80} />
                </label>
                <label>
                  {t("品牌", "Brand")}
                  <input name="brand" required maxLength={50} />
                </label>
                <label>
                  {t("类目", "Category")}
                  <select
                    name="category"
                    value={cat}
                    onChange={(e) => category(e.target.value)}
                    required
                  >
                    <option value="">—</option>
                    {cats.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </label>
                {current && (
                  <>
                    <label>
                      {current.variant}
                      <select key={cat} name="variant">
                        {current.values.map((v) => (
                          <option key={v}>{v}</option>
                        ))}
                      </select>
                    </label>
                    {current.attrs
                      .filter(
                        (a) =>
                          ![current.variant, "品牌", "系列"].includes(a.name),
                      )
                      .slice(0, 16)
                      .map((a) => (
                        <label key={cat + a.name}>
                          {a.name}
                          <select name={"a-" + a.name}>
                            <option value="">—</option>
                            {a.values.map((v) => (
                              <option key={v}>{v}</option>
                            ))}
                          </select>
                        </label>
                      ))}
                  </>
                )}
                <label>
                  {t("单价（元）", "Price (CNY)")}
                  <input
                    name="price"
                    required
                    type="number"
                    min="0.01"
                    max="999999.99"
                    step="0.01"
                  />
                </label>
                <label>
                  {t("初始库存", "Initial stock")}
                  <input
                    name="initial"
                    required
                    type="number"
                    min="0"
                    max="99999"
                  />
                </label>
                <label>
                  {t("单笔限购", "Order limit")}
                  <input
                    name="cap"
                    required
                    type="number"
                    min="1"
                    max="99"
                    defaultValue="5"
                  />
                </label>
                <button type="button" onClick={cancel}>
                  {t("取消", "Cancel")}
                </button>
                <button className="primary">
                  {t("预览草稿", "Review draft")}
                </button>
              </form>
            )}
            {item && mode === "adjust" && (
              <form onSubmit={adjust} className="line">
                {correction ? (
                  <span>
                    {correction.ref} · {-correction.delta}
                  </span>
                ) : (
                  <>
                    <select aria-label={t("原因", "Reason")} name="reason">
                      <option value="restock">{t("补货", "Restock")}</option>
                      <option value="gain">{t("盘盈", "Gain")}</option>
                      <option value="loss">{t("盘亏", "Loss")}</option>
                      <option value="damage">{t("报损", "Damage")}</option>
                    </select>
                    <input
                      aria-label={t("数量", "Quantity")}
                      name="quantity"
                      type="number"
                      defaultValue="1"
                      min="1"
                      max="999"
                      required
                    />
                  </>
                )}
                <button type="button" onClick={cancel}>
                  {t("取消", "Cancel")}
                </button>
                <button>{t("预览变动", "Preview")}</button>
              </form>
            )}
          </>
        )
      )}
    </div>
  );
}

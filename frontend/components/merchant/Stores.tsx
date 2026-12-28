import { useState, useEffect, type FormEvent } from "react";
import { request, StoreError } from "@/lib/merchant-api";
import type { Translate } from "./Workspace";
export type Shop = { id: string; name: string; role?: string };
export type AccessList = { items: Shop[]; admin: boolean };
type Member = { user_id: number; role: string };
type Page<T> = { items: T[]; more: boolean };
export default function Stores({
  token,
  t,
  reload,
  signOut,
}: {
  token: string;
  t: Translate;
  reload: () => Promise<void>;
  signOut: () => void;
}) {
  const [shops, setShops] = useState<Shop[]>([]),
    [shop, setShop] = useState(""),
    [offset, move] = useState(0);
  const [page, setPage] = useState<Page<Member>>(),
    [message, say] = useState(""),
    [busy, lock] = useState(false),
    [seq, refresh] = useState(0);
  function choose(id: string) {
    setPage(undefined);
    move(0);
    setShop(id);
  }
  function error(e: unknown) {
    if (e instanceof StoreError && [401, 403].includes(e.status)) {
      if (e.message !== "READ_ONLY") {
        signOut();
        return;
      }
    }
    const why = e instanceof StoreError ? e.message : "";
    say(
      why === "LAST_OPERATOR"
        ? t("请先授权另一位库管", "Assign another operator first")
        : why === "STORE_EXISTS"
          ? t("店铺编号已使用", "Store ID already used")
          : why === "READ_ONLY"
            ? t("写入未启用", "Writes disabled")
            : t(
                "请核对账号、店铺及服务状态后刷新",
                "Check account, store and service availability",
              ),
    );
  }
  useEffect(() => {
    let active = true;
    request<Page<Shop>>(token, "/admin/stores")
      .then((r) => {
        if (active) {
          setShops(r.items);
          if (!shop && r.items.length) choose(r.items[0].id);
        }
      })
      .catch((e) => {
        if (active) error(e);
      });
    return () => {
      active = false;
    };
  }, [token, seq]);
  useEffect(() => {
    let active = true;
    if (shop)
      request<Page<Member>>(
        token,
        "/admin/stores/" + shop + "/members?offset=" + offset,
      )
        .then((r) => {
          if (active) setPage(r);
        })
        .catch((e) => {
          if (active) error(e);
        });
    return () => {
      active = false;
    };
  }, [token, seq, shop, offset]);
  async function save(e: FormEvent<HTMLFormElement>, create: boolean) {
    e.preventDefault();
    if (busy) return;
    const form = e.currentTarget,
      f = new FormData(form),
      id = String(f.get("id") || shop);
    const uid = Number(f.get("uid")),
      role = String(f.get("role"));
    if (
      !create &&
      !window.confirm(
        t("确认修改店铺权限", "Confirm store access change") +
          " · " +
          shop +
          " / " +
          uid +
          " → " +
          role,
      )
    )
      return;
    lock(true);
    say("");
    try {
      if (create)
        await request(token, "/admin/stores", "POST", {
          store_id: id,
          display_name: f.get("name"),
          operator_user_id: uid,
        });
      else
        await request(
          token,
          "/admin/stores/" + shop + "/members/" + uid,
          "PUT",
          { role },
        );
      form.reset();
      choose(id);
      refresh((n) => n + 1);
      await reload();
      say(t("已保存", "Saved") + " · " + id);
    } catch (e) {
      error(e);
    } finally {
      lock(false);
    }
  }
  return (
    <main>
      <div className="line">
        <h1>{t("店铺与成员", "Stores & access")}</h1>
        <button disabled={busy} onClick={() => refresh((n) => n + 1)}>
          {t("刷新", "Refresh")}
        </button>
      </div>
      <p>
        {t(
          "平台管理员负责开店与授权。查看订单和库存需要获得对应店铺权限。",
          "Admins manage stores and access. Inventory and order access require store membership.",
        )}
      </p>
      {message && <p role="status">{message}</p>}
      <section className="detail">
        <h2>{t("开设店铺", "Add a store")}</h2>
        <form className="editor detail" onSubmit={(e) => save(e, true)}>
          <label>
            {t("店铺名称", "Display name")}
            <input required name="name" maxLength={80} />
          </label>
          <label>
            {t("店铺编号", "Store ID")}
            <input
              required
              name="id"
              placeholder="north-shop"
              minLength={3}
              maxLength={48}
              pattern="[a-z0-9][a-z0-9\-]+[a-z0-9]"
            />
          </label>
          <label>
            {t("首位库管的用户 ID", "First operator user ID")}
            <input required type="number" min="1" name="uid" />
          </label>
          <button disabled={busy} className="primary">
            {t("创建并授权", "Create & assign")}
          </button>
        </form>
        <small>
          {t(
            "编号用小写字母、数字或中间连字符。库管需要已有账号。",
            "Use lowercase letters, digits or internal hyphens. Choose an existing operator account.",
          )}
        </small>
      </section>
      <section className="detail">
        <div className="line">
          <h2>{t("成员权限", "Memberships")}</h2>
          <select
            disabled={busy}
            aria-label={t("管理店铺", "Manage store")}
            value={shop}
            onChange={(e) => choose(e.target.value)}
          >
            {shops.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name} · {s.id}
              </option>
            ))}
          </select>
        </div>
        {page?.items.map((m) => (
          <div className="line member" key={m.user_id}>
            <b>ID {m.user_id}</b>
            <span>
              {m.role === "operator"
                ? t("库管", "Operator")
                : t("查看员", "Viewer")}
            </span>
          </div>
        ))}
        <div className="line">
          {offset > 0 && (
            <button onClick={() => move(offset - 100)}>
              {t("上一页", "Previous")}
            </button>
          )}
          {page?.more && (
            <button onClick={() => move(offset + 100)}>
              {t("下一页", "Next")}
            </button>
          )}
        </div>
        <form className="detail editor" onSubmit={(e) => save(e, false)}>
          <label>
            {t("用户 ID", "User ID")}
            <input type="number" min="1" name="uid" required />
          </label>
          <label>
            {t("新权限", "New access")}
            <select name="role">
              <option value="viewer">{t("查看员", "Viewer")}</option>
              <option value="operator">{t("库管", "Operator")}</option>
              <option value="revoke">{t("撤销权限", "Revoke")}</option>
            </select>
          </label>
          <button className="primary" disabled={!shop || busy}>
            {t("更新成员", "Update member")}
          </button>
        </form>
      </section>
    </main>
  );
}

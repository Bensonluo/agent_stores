"use client";
import { useEffect, useState, type FormEvent } from "react";
import { Store, LogOut, ShoppingBag, ArrowRight, ArrowLeft, ChevronRight } from "lucide-react";
import { useLanguage } from "@/lib/i18n/context";
import {
  demoSession,
  request,
  StoreError,
  type Identity,
} from "@/lib/merchant-api";
import Workspace from "./Workspace";
import Stores, { type AccessList } from "./Stores";
import "./merchant.css";

export default function Merchant() {
  const { locale, setLocale } = useLanguage(),
    t = (a: string, b: string) => (locale === "zh" ? a : b);
  const [session, setSession] = useState<{
      token: string;
      me?: Identity;
      access: AccessList;
      credential: { token: string; store: string; demo?: string };
      expires?: string;
    } | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const root = (process.env.NEXT_PUBLIC_BASE_PATH ?? "") + "/";
  // Static export renders before the browser can attach form and click handlers.
  const [ready, setReady] = useState(false);
  const [available, setAvailable] = useState(false);
  const [disabled, setDisabled] = useState(false);
  const [signingIn, setSigningIn] = useState(false);
  const showLogin = disabled || signingIn;
  const demoId = session?.credential.demo;
  const expired = t(
    "体验已结束，请重新进入演示店铺。",
    "This demo ended. Start a new demo to continue.",
  );
  function logout(reason = "") {
    if (demoId) window.history.replaceState(null, "", root + "merchant/");
    setSigningIn(false);
    setSession(null);
    setError(reason);
  }
  useEffect(() => {
    let active = true;
    setReady(true);
    const resume =
      new URLSearchParams(window.location.search).get("demo") === "1";
    if (resume) setBusy(true);
    demoSession("GET")
      .then(async (data) => {
        if (!active) return;
        setAvailable(!!data);
        if (resume) {
          if (!data) {
            setError(expired);
            return;
          }
          const next = await openDemo(data);
          if (active) setSession(next);
        }
      })
      .catch((err) => {
        if (!active) return;
        if (err instanceof StoreError && err.status === 404) setDisabled(true);
        if (resume) setError(expired);
      })
      .finally(() => {
        if (active && resume) setBusy(false);
      });
    return () => {
      active = false;
    };
  }, []);
  useEffect(() => {
    if (!session?.expires) return;
    const timer = window.setTimeout(
      () => {
        setAvailable(false);
        logout(expired);
      },
      Math.max(0, Date.parse(session.expires) - Date.now()),
    );
    return () => window.clearTimeout(timer);
  }, [session?.expires, expired]);
  async function startDemo() {
    setBusy(true);
    setError("");
    try {
      const data = await demoSession("POST");
      if (!data) throw new Error();
      const next = await openDemo(data);
      window.history.replaceState(null, "", root + "merchant/?demo=1");
      setAvailable(true);
      setSession(next);
    } catch (err) {
      setError(
        err instanceof StoreError && err.status === 429
          ? t(
              "演示店铺暂时已满，请稍后再试。",
              "All demo stores are busy. Please try later.",
            )
          : t(
              "演示店铺暂时不可用，请稍后重试。",
              "The demo is unavailable. Please try again.",
            ),
      );
    } finally {
      setBusy(false);
    }
  }
  async function endDemo() {
    if (
      !demoId ||
      !window.confirm(
        t(
          "结束后将清除本次演示的商品、订单和对话。确认结束？",
          "End this demo and clear its products, orders and chat?",
        ),
      )
    )
      return;
    setBusy(true);
    setError("");
    try {
      await demoSession("DELETE", demoId);
      setAvailable(false);
      logout();
    } catch (err) {
      if (err instanceof StoreError && [401, 409].includes(err.status)) {
        logout(expired);
        setAvailable(false);
      } else
        setError(
          t("未能结束体验，请重试。", "Could not end the demo. Try again."),
        );
    } finally {
      setBusy(false);
    }
  }
  async function enter(
    token: string,
    access: AccessList,
    id: string,
    switching = false,
  ) {
    const credential = { token, store: id };
    const me = id ? await request<Identity>(credential, "/me") : undefined;
    setSession((current) =>
      switching && current?.token !== token
        ? current
        : { token, access, credential, me },
    );
  }
  async function login(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const values = Object.fromEntries(new FormData(e.currentTarget));
    setBusy(true);
    setError("");
    try {
      const { access_token: token } = await request<{ access_token: string }>(
        "",
        "/auth/login",
        "POST",
        values,
      );
      if (!token) throw new Error();
      const access = await request<AccessList>(token, "/stores");
      if (!access.items.length && !access.admin)
        throw new StoreError(403, "MEMBERS_ONLY");
      await enter(token, access, access.admin ? "" : access.items[0].id);
    } catch (err) {
      setError(
        err instanceof StoreError && err.status === 401
          ? t("请核对邮箱和密码", "Check your credentials")
          : err instanceof StoreError && err.status === 403
            ? t("该账号没有商户权限", "No store access")
            : t(
                "商户数据源未启用或暂时不可用",
                "Store unavailable or disabled",
              ),
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="merchant">
      <header>
        <strong>
          <Store size={22} />
          Agent Store
        </strong>
        <span>{t("商户工作台", "Merchant workspace")}</span>
        <small>{t("模拟交易", "Simulation")}</small>
        <button
          className="push"
          disabled={!ready}
          onClick={() => setLocale(locale === "zh" ? "en" : "zh")}
        >
          {locale === "zh" ? "English" : "中文"}
        </button>
        {session &&
          (session.access.admin || session.access.items.length > 1) && (
            <select
              disabled={busy}
              aria-label={t("切换工作区", "Switch workspace")}
              value={session.credential.store}
              onChange={async (e) => {
                setBusy(true);
                try {
                  await enter(
                    session.token,
                    session.access,
                    e.target.value,
                    true,
                  );
                } catch {
                  logout(
                    t(
                      "无法进入该店铺，请重新登录",
                      "Cannot access store. Sign in again.",
                    ),
                  );
                } finally {
                  setBusy(false);
                }
              }}
            >
              {session.access.admin && (
                <option value="">{t("平台管理", "Administration")}</option>
              )}
              {session.access.items.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name} · {s.id}
                </option>
              ))}
            </select>
          )}
        {!session && <a href={root}>{t("返回商城", "Back to shop")}</a>}
        {session && (
          <button disabled={busy} onClick={demoId ? endDemo : () => logout()}>
            <LogOut size={16} />
            {demoId ? t("结束体验", "End demo") : t("退出", "Exit")}
          </button>
        )}
      </header>
      {demoId && (
        <aside className="demoBar">
          <div>
            <strong>{t("独立演示店铺", "Private demo store")}</strong>
            <p>
              {t(
                "仅本浏览器可见 · 本次体验结束时间 ",
                "Only in this browser · Ends at ",
              )}
              {new Date(session!.expires!).toLocaleTimeString(
                locale === "zh" ? "zh-CN" : "en-US",
                { hour: "2-digit", minute: "2-digit" },
              )}
            </p>
            <p>
              {t(
                "上架后，在商品详情中选择「买家预览」。付款后可回到「订单与退款」发货。",
                "List a product, then select Buyer preview. After payment, ship it from Orders.",
              )}
            </p>
          </div>
          <a href={root + "merchant/shop/"}>
            <ShoppingBag size={17} />
            {t("以买家身份购物", "Shop as buyer")}
            <ArrowRight size={16} />
          </a>
        </aside>
      )}
      {session && error && <p role="alert">{error}</p>}
      {!session ? (
        <div className="entry">
          {showLogin ? (
            <form className="signin" method="post" onSubmit={login}>
              <h1>{t("正式商户登录", "Merchant sign in")}</h1>
              <p>
                {t(
                  "使用已获店铺授权的账号查看商品和订单。",
                  "Use an assigned store account to manage inventory and orders.",
                )}
              </p>
              <label>
                {t("邮箱", "Email")}
                <input
                  disabled={!ready}
                  autoFocus={signingIn}
                  type="email"
                  required
                  name="email"
                  autoComplete="username"
                />
              </label>
              <label>
                {t("密码", "Password")}
                <input
                  disabled={!ready}
                  type="password"
                  required
                  name="password"
                  autoComplete="current-password"
                />
              </label>
              {error && <p role="alert">{error}</p>}
              <button className="primary" disabled={!ready || busy}>
                {busy ? "…" : t("进入工作台", "Sign in")}
              </button>
            </form>
          ) : (
            <section className="tryStore">
              <Store size={30} />
              <h1>{t("体验演示店铺", "Try a demo store")}</h1>
              <p>
                {t(
                  "无需注册。上架商品，切换到买家视角下单，再回来发货、处理退款和查看经营看板。",
                  "No account needed. List a product, buy it as a shopper, then return here to ship, refund and check sales.",
                )}
              </p>
              <small>
                {t(
                  "每个浏览器独立体验 60 分钟，结束后清空数据。仅模拟交易，请勿输入真实个人信息。",
                  "Private to this browser for 60 minutes. Data clears when the demo ends. Simulated transactions only. Use fictional details.",
                )}
              </small>
              <button type="button" onClick={startDemo} disabled={!ready || busy}>
                {available
                  ? t("继续体验", "Resume demo")
                  : t("进入演示店铺", "Start demo")}{" "}
                <ArrowRight size={17} />
              </button>
            </section>
          )}
          {!showLogin && error && <p role="alert">{error}</p>}
          {!disabled && (
            <button
              type="button"
              className="switchEntry"
              disabled={!ready || busy}
              onClick={() => {
                setError("");
                setSigningIn(!signingIn);
              }}
            >
              {signingIn ? (
                <>
                  <ArrowLeft size={15} aria-hidden />
                  {t("返回演示店铺", "Back to demo")}
                </>
              ) : (
                <>
                  {t("正式商户登录", "Merchant sign in")}
                  <ChevronRight size={15} aria-hidden />
                </>
              )}
            </button>
          )}
        </div>
      ) : session.me ? (
        <Workspace
          key={session.credential.store}
          me={session.me}
          token={session.credential}
          logout={
            demoId
              ? () => {
                  setAvailable(false);
                  logout(expired);
                }
              : logout
          }
          t={t}
        />
      ) : (
        <Stores
          token={session.token}
          signOut={() => logout()}
          t={t}
          reload={async () => {
            const access = await request<AccessList>(session.token, "/stores");
            setSession((s) =>
              s?.token === session.token ? { ...s, access } : s,
            );
          }}
        />
      )}
    </div>
  );
}

async function openDemo(data: { dataset: string; expires_at: string }) {
  const credential = { token: "", store: "demo-store", demo: data.dataset };
  const me = await request<Identity>(credential, "/me");
  if (me.dataset !== data.dataset || me.id !== credential.store)
    throw new Error();
  return {
    token: "",
    access: { items: [], admin: false },
    me,
    credential,
    expires: data.expires_at,
  };
}

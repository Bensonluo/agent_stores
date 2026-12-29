'use client';

/** The Agent Store landing page body. A client component so the nav toggle
 * and the embedded chat stay interactive. Landing copy is rendered
 * BILINGUALLY: both locale trees ship in the static HTML and CSS gates them
 * on <html data-locale>, which the parse-blocking LOCALE_BOOTSTRAP script
 * pins before first paint. The page therefore paints in the visitor's
 * locale with zero post-hydration reflow — the previous single-tree design
 * swapped zh→en during hydration and measurably shifted the hero (CLS
 * 0.207 on non-zh first visits). The server-exported `page.tsx` keeps the
 * metadata and shells out to this. */

import { Fragment, useCallback, useState, type MouseEvent, type ReactNode } from "react";
import { ChatErrorBoundary } from "@/components/ChatErrorBoundary";
import { ChatInterfaceUpdated } from "@/components/ChatInterfaceUpdated";
import { type ChatApiStatus } from "@/lib/chat-display";
import { LOCALE_BOOTSTRAP, useLanguage, type Locale } from "@/lib/i18n/context";
import {
  storeCopy,
  type CopySegment,
  type StoreCopy,
} from "@/lib/i18n/store-copy";
import styles from "./page.module.css";
import DemoOffers from "@/components/merchant/DemoOffers";

function Segments({ parts }: { parts: CopySegment[] }) {
  return (
    <>
      {parts.map((part, index) =>
        part.b ? <b key={index}>{part.t}</b> : <Fragment key={index}>{part.t}</Fragment>
      )}
    </>
  );
}

/** Renders children once per locale tree on the original element type, so
 * every container keeps its exact box and its nth-child styling. CSS in
 * page.module.css hides the tree that does not match html[data-locale];
 * display:none also drops it from the a11y tree and tab order. */
function Bi({
  as: Tag = "span",
  className,
  role,
  children,
}: {
  as?: "span" | "div" | "h1" | "h2" | "p";
  className?: string;
  /** Passed to BOTH locale trees — the CSS-hidden one is excluded from the
   * accessibility tree, so `role="status"` live regions fire once. */
  role?: "status" | "alert";
  children: (copy: StoreCopy, locale: Locale) => ReactNode;
}) {
  return (
    <>
      <Tag data-locale="zh" lang="zh-CN" className={className} role={role}>
        {children(storeCopy.zh, "zh")}
      </Tag>
      <Tag data-locale="en" lang="en" className={className} role={role}>
        {children(storeCopy.en, "en")}
      </Tag>
    </>
  );
}

type EntryKind = "chat" | "shop" | "support";

export function StoreLanding({ demoShop }: { demoShop?: string }) {
  const { setLocale } = useLanguage();
  // The chat island lifts its health-probe verdict here; the header badge
  // renders the real state instead of a hardcoded "online".
  const [chatStatus, setChatStatus] = useState<ChatApiStatus>("checking");
  const [stockRevision, setStockRevision] = useState(0);
  const refreshStock = useCallback(() => setStockRevision(n => n + 1), []);
  const [entryRequest, setEntryRequest] = useState<{kind: EntryKind; id: number; prompt?: string}>();
  const requestEntry = (kind: EntryKind, event: MouseEvent<HTMLAnchorElement>) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    setEntryRequest((previous) => ({ kind, id: (previous?.id ?? 0) + 1 }));
    // Native hash navigation can take focus back from the composer after
    // the click. Scroll the chat into view and let its entry request focus it.
    document.getElementById("chat-start")?.scrollIntoView({ block: "start" });
  };

  return (
    <div className={styles.root}>
      {/* Runs during parse, before anything below paints: resolve the
       * visitor's locale (stored preference, else system) onto
       * <html data-locale> so the bilingual trees below render in the
       * right language from the first frame. */}
      <script dangerouslySetInnerHTML={{ __html: LOCALE_BOOTSTRAP }} />
      <nav className={styles.bar}>
        <div className={`${styles.wrap} ${styles.barIn}`}>
          <div className={styles.brand}>
            <span className={styles.brandDot} aria-hidden />
            Agent&nbsp;<span className={styles.brandStore}>Store</span>
          </div>
          <Bi as="div" className={styles.barLinks}>
            {(copy, locale) => (
              <>
                <button
                  type="button"
                  className={styles.langToggle}
                  onClick={() => setLocale(locale === "zh" ? "en" : "zh")}
                  aria-label={locale === "zh" ? "Switch to English" : "切换到中文"}
                >
                  {locale === "zh" ? copy.toggle.toEn : copy.toggle.toZh}
                </button>
                <a className={styles.ctaLink} href="#chat-start" onClick={event => requestEntry("chat", event)}>
                  {copy.nav.demo}
                </a>
                <a href="#trust" className={styles.hideM}>
                  {copy.nav.trust}
                </a>
                <a href="#service" className={styles.hideM}>
                  {copy.nav.service}
                </a>
                <a
                  href="https://github.com/Bensonluo/agent_stores"
                  className={styles.hideM}
                >
                  {copy.nav.code}
                </a>
                <a className={styles.merchantLink} href={`${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/merchant/${demoShop ? "?demo=1" : ""}`}>
                  {demoShop ? (locale === "zh" ? "返回工作台" : "Back to store") : copy.nav.merchant}
                </a>
              </>
            )}
          </Bi>
        </div>
      </nav>

      <main>
      {demoShop && <Bi as="p" className={styles.demoNotice}>{(_, locale) => locale === "zh" ? "演示店铺 · 买家视角　订单仅在本次体验中可见。付款后可返回工作台处理订单。" : "Demo shop · Buyer view. Only this demo can see these orders. Return to the workspace after checkout."}</Bi>}
      <section className={styles.hero} id="demo">
        <div className={`${styles.wrap} ${styles.workbench}`}>
          {demoShop ? (
            <DemoOffers dataset={demoShop} stockRevision={stockRevision} onAsk={(prompt) =>
              setEntryRequest(prev => ({ kind: "shop", id: (prev?.id ?? 0) + 1, prompt }))
            } />
          ) : (
          <header className={styles.intro}>
            <Bi as="p" className={styles.kicker}>{(copy) => copy.hero.kicker}</Bi>
            <Bi as="h1" className={styles.heroTitle}>{(copy) => copy.hero.sub}</Bi>
            <Bi as="p" className={styles.lede}>
              {(copy) => <Segments parts={copy.hero.lede} />}
            </Bi>
            <Bi as="div" className={styles.ctaRow}>
              {(copy) => (
                <>
                  <a className={`${styles.btn} ${styles.btnPrimary}`} href="#chat-start" onClick={event => requestEntry("shop", event)}>
                    {copy.hero.ctaPrimary}
                  </a>
                  <a className={`${styles.btn} ${styles.btnGhost}`} href="#chat-start" onClick={event => requestEntry("support", event)}>
                    {copy.hero.ctaSupport}
                  </a>
                </>
              )}
            </Bi>
            <Bi as="p" className={styles.heroNote}>{(copy) => copy.hero.note}</Bi>
          </header>
          )}

          <div id="chat-start" className={styles.chatPanel}>
            <div className={styles.chatHead}>
              <Bi as="h2" className={styles.who}>{(copy) => copy.demo.chatHead}</Bi>
              {/* role=status (implicit aria-live=polite, W3C ARIA22) so
               * screen readers hear the probe verdict change. */}
              <Bi
                as="div"
                role="status"
                className={`${styles.status} ${chatStatus === "online" ? styles.statusOnline : chatStatus === "offline" ? styles.statusOffline : ""}`}
              >
                {(copy) => `● ${copy.demo.status[chatStatus]}`}
              </Bi>
            </div>
            <div className={`${styles.livePad} dark`}>
              <ChatErrorBoundary>
                <ChatInterfaceUpdated embeddedInStore entryRequest={entryRequest} onApiStatusChange={setChatStatus}
                  isolatedDemo={!!demoShop} onStockChange={demoShop ? refreshStock : undefined} />
              </ChatErrorBoundary>
            </div>
          </div>
        </div>
      </section>

      <section className={`${styles.sec} ${styles.trustSec}`} id="trust">
        <div className={styles.wrap}>
          <Bi as="h2" className={styles.secH}>
            {(copy) => copy.trust.h}
          </Bi>
          <Bi as="p" className={styles.secP}>
            {(copy) => copy.trust.p}
          </Bi>
          <Bi as="div" className={styles.cards}>
            {(copy) =>
              copy.trust.cards.map((card) => (
                <div className={styles.card} key={card.title}>
                  <h3>{card.title}</h3>
                  <p>
                    <Segments parts={card.body} />
                  </p>
                </div>
              ))
            }
          </Bi>
        </div>
      </section>

      <section className={`${styles.sec} ${styles.afterSec}`} id="service">
        <div className={styles.wrap}>
          <Bi as="h2" className={styles.secH}>
            {(copy) => copy.service.h}
          </Bi>
          <Bi as="p" className={styles.secP}>
            {(copy) => copy.service.p}
          </Bi>
          <Bi as="div" className={styles.miniCards}>
            {(copy) =>
              copy.service.cards.map((card) => (
                <div className={styles.miniCard} key={card.title}>
                  <h3>{card.title}</h3>
                  <p>{card.body}</p>
                </div>
              ))
            }
          </Bi>
          <Bi as="div" className={styles.loopCtas}>
            {(copy) => (
              <a className={`${styles.btn} ${styles.btnPrimary}`} href="#chat-examples" onClick={event => requestEntry("support", event)}>
                {copy.service.cta}
              </a>
            )}
          </Bi>
        </div>
      </section>

      <section className={styles.boundsSec}>
        <div className={styles.wrap}>
          <Bi as="div">
            {(copy) => (
              <details className={styles.details}>
                <summary>{copy.bounds.h}</summary>
                <div className={styles.bounds}>
                  {copy.bounds.items.map((item) => (
                    <div className={styles.bound} key={item.k}>
                      <span className={styles.v}>{item.v}</span>
                      <span className={styles.k}>{item.k}</span>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </Bi>
        </div>
      </section>
      </main>

      <footer className={styles.footEl}>
        <div className={styles.wrap}>
          <div className={styles.foot}>
            <div>
              <div className={styles.footT}>
                Agent <span>Store</span>
              </div>
            </div>
            <div className={styles.footR}>
              <Bi>{(copy) => <a href="#chat-start" onClick={event => requestEntry("chat", event)}>{copy.footer.demo}</a>}</Bi>
              <Bi>
                {(copy) => (
                  <a href="https://github.com/Bensonluo/agent_stores">
                    {copy.footer.code}
                  </a>
                )}
              </Bi>
              <Bi as="div" className={`${styles.built} ${styles.mono}`}>
                {(copy) => copy.footer.builtBy}
              </Bi>
            </div>
          </div>
          <div className={`${styles.legal} ${styles.mono}`}>
            <Bi>{(copy) => <span>{copy.footer.legal}</span>}</Bi>
            <span>github.com/Bensonluo/agent_stores</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

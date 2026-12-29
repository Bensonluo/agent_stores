"use client";

import { useEffect, useState } from "react";
import { StoreLanding } from "@/app/store-landing";
import { demoSession } from "@/lib/merchant-api";
import { GUEST_EXPIRED } from "@/lib/guest-api";
import { useLanguage } from "@/lib/i18n/context";
import "./merchant.css";

export default function DemoBuyer() {
  const { locale } = useLanguage();
  const [room, setRoom] = useState("");
  const [status, setStatus] = useState<
    "checking" | "open" | "ended" | "offline"
  >("checking");
  useEffect(() => {
    let active = true,
      timer: number | undefined,
      dataset: string | undefined;
    function end() {
      if (active) setStatus("ended");
    }
    async function check() {
      if (document.hidden) return;
      try {
        const session = await demoSession("GET");
        if (!active) return;
        if (!session || (dataset && dataset !== session.dataset)) return end();
        dataset = session.dataset;
        window.clearTimeout(timer);
        timer = window.setTimeout(
          end,
          Math.max(0, Date.parse(session.expires_at) - Date.now()),
        );
        setRoom(session.dataset);
        setStatus("open");
      } catch {
        if (active) setStatus("offline");
      }
    }
    void check();
    document.addEventListener("visibilitychange", check);
    window.addEventListener("pageshow", check);
    window.addEventListener(GUEST_EXPIRED, end);
    return () => {
      active = false;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", check);
      window.removeEventListener("pageshow", check);
      window.removeEventListener(GUEST_EXPIRED, end);
    };
  }, []);
  if (status === "open") return <StoreLanding demoShop={room} />;
  const zh = locale === "zh";
  const message =
    status === "checking"
      ? zh
        ? "正在打开演示店铺…"
        : "Opening the demo store…"
      : status === "offline"
        ? zh
          ? "暂时无法连接演示店铺"
          : "Demo store unavailable"
        : zh
          ? "这次演示已结束，可返回工作台重新体验。"
          : "This demo has ended. Return to the workspace to start again.";
  return (
    <div className="merchant">
      <header>
        <strong role="status">{message}</strong>
        <a
          className="push"
          href={(process.env.NEXT_PUBLIC_BASE_PATH ?? "") + "/merchant/"}
        >
          {zh ? "返回工作台" : "Back to workspace"}
        </a>
      </header>
    </div>
  );
}

"use client";

import { useEffect, useRef } from "react";

// Observe the title, not an arbitrarily tall specification card. A card can
// be mounted below the fold or clipped by the chat panel without being seen.
export function useProductViews(
  key: string,
  report?: (skus: string[]) => Promise<void>,
) {
  const root = useRef<HTMLElement>(null);
  const send = useRef(report);
  useEffect(() => {
    send.current = report;
  }, [report]);
  useEffect(() => {
    if (!key || !root.current || !window.IntersectionObserver) return;
    const panel = root.current;
    const seen = new Set<string>();
    const observer = new IntersectionObserver(
      (entries) => {
        if (document.hidden || !send.current) return;
        const batch: string[] = [];
        for (const entry of entries) {
          const sku = (entry.target as HTMLElement).dataset.viewSku;
          if (
            !sku ||
            !panel.contains(entry.target) ||
            !entry.isIntersecting ||
            entry.intersectionRatio < 0.5 ||
            seen.has(sku)
          )
            continue;
          seen.add(sku);
          batch.push(sku);
        }
        if (batch.length) {
          // Analytics must never expire a session or block a cart operation.
          void send.current(batch).catch(() => {
            for (const sku of batch) seen.delete(sku);
          });
        }
      },
      { threshold: 0.5 },
    );
    function observe() {
      observer.disconnect();
      if (!document.hidden) {
        panel.querySelectorAll("[data-view-sku]").forEach((title) => observer.observe(title));
      }
    }
    // Opening or cancelling the picker replaces titles but keeps the same SKUs.
    const changes = new MutationObserver(observe);
    changes.observe(panel, { childList: true, subtree: true });
    observe();
    document.addEventListener("visibilitychange", observe);
    return () => {
      changes.disconnect();
      observer.disconnect();
      document.removeEventListener("visibilitychange", observe);
    };
  }, [key]);
  return root;
}

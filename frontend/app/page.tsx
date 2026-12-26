import type { Metadata } from "next";
import pkg from "../package.json";
import { StoreLanding } from "./store-landing";

export const metadata: Metadata = {
  // `||` (not `??`): a set-but-empty env var must mean "unset" — new URL("")
  // crashes the static export at page-data collection.
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL || "http://localhost:3000"
  ),
  title: "Agent Store — 从选购到售后的 AI Agent",
  description:
    "从商品搜索、比较与推荐，到订单查询、政策解答、退款和人工协助。下单、付款与退款均需单独确认，异常时先核对原操作，避免重复执行。产品演示使用模拟商品与支付，不产生真实交易。",
  openGraph: {
    title: "Agent Store · Shopping & support in one conversation",
    description:
      "Search, compare, and get recommendations; confirm orders, payments, and refunds; handle order questions and after-sales support in the same conversation. Product demo with simulated catalog and payments.",
    images: ["/images/projects/rag-cover.png"],
    type: "website",
  },
};

/* Machine-facing structured data (English: the lingua franca of crawlers).
 * The version is imported from package.json so it can never drift from the
 * shipped release. */
const jsonLd = {
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  name: "Agent Store",
  applicationCategory: "BusinessApplication",
  operatingSystem: "Web",
  softwareVersion: pkg.version,
  description:
    "An open-source shopping and customer-support agent. It searches and recommends products, requires explicit confirmation for orders, payments, and refunds, checks the original operation after an unclear outcome, and provides policy answers with sources and human support. Product demo with simulated catalog and payments; no real transactions.",
  url: `${process.env.NEXT_PUBLIC_SITE_URL || "http://localhost:3000"}${
    process.env.NEXT_PUBLIC_BASE_PATH ?? ""
  }/`,
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
  isAccessibleForFree: true,
  license: "https://opensource.org/licenses/MIT",
  author: { "@type": "Person", name: "Peng Luo", url: "https://benluo.art/" },
  sameAs: ["https://github.com/Bensonluo/agent_stores"],
};

export default function StorePage() {
  return (
    <>
      <StoreLanding />
      <script
        type="application/ld+json"
        // Structured data for search engines and AI agents reading the page.
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />
    </>
  );
}

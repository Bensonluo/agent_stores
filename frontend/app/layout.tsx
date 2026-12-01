import type { Metadata } from "next";
import "./globals.css";
import { LanguageProvider } from "@/lib/i18n/context";

export const metadata: Metadata = {
  title: "Agent Store — 从选购到售后的 AI Agent",
  description:
    "从商品搜索、比较与推荐，到订单查询、政策解答、退款和人工协助。下单、付款与退款均需单独确认，异常时先核对原操作，避免重复执行。产品演示使用模拟商品与支付，不产生真实交易。",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN" suppressHydrationWarning data-scroll-behavior="smooth">
      <body className="font-sans antialiased">
        <LanguageProvider>{children}</LanguageProvider>
      </body>
    </html>
  );
}

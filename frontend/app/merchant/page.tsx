import type { Metadata } from "next";
import Merchant from "@/components/merchant/Merchant";
export const metadata: Metadata = {
  title: "Agent Store · 商户工作台",
  robots: { index: false, follow: false },
};
export default function MerchantPage() {
  return <Merchant />;
}

const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const base = process.argv[2];
function merchant(part) {
  execFileSync(
    process.execPath,
    [path.join(__dirname, "merchant_smoke.cjs"), base + "merchant/", part],
    { stdio: "inherit", timeout: 50000 },
  );
}
async function main() {
  merchant("stock");
  const browser = await chromium.launch();
  const page = await browser.newPage({
    locale: "zh-CN",
    viewport: { width: 1360, height: 1024 },
  });
  await page.route(
    (url) => url.origin !== new URL(base).origin,
    (r) => r.abort(),
  );
  page.setDefaultTimeout(12000);
  const errors = [];
  page.on("console", (m) => {
    if (m.type() === "error" && errors.length < 3)
      console.log("UI", m.text().slice(0, 160));
  });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400)
      console.log(
        "HTTP",
        r.status(),
        new URL(r.url()).pathname.split("/").slice(0, 5).join("/"),
      );
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const input = page.getByRole("textbox", { name: "消息" });
  const capture = async (name) => {
    if (process.env.MERCHANT_SHOTS)
      await page.screenshot({
        path: path.join(process.env.MERCHANT_SHOTS, "buyer-" + name + ".png"),
      });
  };
  async function turn(action) {
    const pending = page.waitForResponse(
      (r) => r.url().endsWith("/guest/chat/stream"),
      { timeout: 20000 },
    );
    await action();
    const reply = await pending;
    assert.equal(reply.status(), 200);
    console.log("STREAM", reply.status());
    await button("停止接收").waitFor({ state: "hidden", timeout: 145000 });
    console.log("FINISHED");
    console.log(
      "TURN",
      (
        await page
          .locator("[data-message-status]")
          .last()
          .innerText({ timeout: 1500 })
          .catch(() => "")
      ).slice(0, 380),
    );
  }
  async function say(text) {
    console.log("INPUT", text);
    await turn(async () => {
      await input.fill(text);
      await button("发送消息").click();
    });
  }
  const approval = page.locator('[data-approval-status="active"]');
  const status = page.locator("[data-checked-purchase]");
  async function viewOrder() {
    await page
      .getByRole("button", { name: /查看这笔订单/ })
      .last()
      .click();
    await status
      .getByText(/星河店.*469/)
      .first()
      .waitFor();
  }
  try {
    await page.goto(base);
    await input.waitFor();
    await say(
      "帮我搜一下枫叶灵动显示器，白色的。请比较不同店铺的价格和库存，先别加购物车。",
    );
    const offers = page.locator("[data-shopping-item^='SKU-M']");
    await offers.nth(1).waitFor();
    const labels = await offers.allInnerTexts();
    console.log(
      "OFFERS",
      labels.map((s) => s.slice(0, 130)),
    );
    assert(labels.some((l) => l.includes("星河店") && l.includes("469")));
    assert(labels.some((l) => l.includes("demo-store") && l.includes("499")));
    assert(
      labels.every(
        (l) =>
          l.includes("最多可选 4 件") && l.includes("本次比价 · 可售 4 件"),
      ),
    );
    const comparison = await page
      .locator("[data-message-status]")
      .last()
      .innerText();
    assert.match(comparison, /相差 ¥30\.00/);
    assert.equal(comparison.match(/可售 4 件/g)?.length, 2);
    await page
      .locator("[data-message-status]")
      .last()
      .evaluate((el) =>
        el.scrollIntoView({ block: "start", behavior: "instant" }),
      );
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: "instant" }));
    await capture("offers");
    await say(
      "就这两款白色枫叶灵动显示器，星河店的469元和Agent Store的499元各买一台。请加入购物车并结算，等我确认再下单。",
    );
    // A combined request must reach review without another buyer prompt.
    for (const step of ["下单", "支付"]) {
      await approval.locator("[data-approval-confirm]").waitFor();
      const summary = await approval
        .locator("[data-seller-summary]")
        .innerText();
      assert.match(summary, /nova-shop\s*¥469.00/);
      assert.match(summary, /demo-store\s*¥499.00/);
      assert.equal(
        await approval.locator("[data-approval-total]").innerText(),
        "¥968.00",
      );
      assert.equal(await approval.locator("[data-approval-line]").count(), 2);
      const confirm = approval.locator("[data-approval-confirm]");
      assert((await confirm.innerText()).includes(step));
      console.log("APPROVE", step, summary);
      await approval.evaluate((el) =>
        el.scrollIntoView({ block: "center", behavior: "instant" }),
      );
      await capture(step === "下单" ? "quote" : "payment");
      await turn(() => confirm.click());
    }
    merchant("orders");
    await turn(() => button("查看最近订单").click());
    await viewOrder();
    const row = status.locator("section").filter({ hasText: "nova-shop" });
    await row.getByText(/SIM-2026/).waitFor();
    await capture("tracking");
    await row.getByLabel("售后原因").selectOption("quality");
    page.once("dialog", (d) =>
      d.message().includes("nova-shop") && d.message().includes("469")
        ? d.accept()
        : d.dismiss(),
    );
    await row.getByRole("button", { name: "申请本店售后" }).click();
    await row.getByText(/售后审核中/).waitFor();
    merchant("returns");
    await turn(() => button("查看最近订单").click());
    await page
      .getByText(/nova-shop.*demo-store|demo-store.*nova-shop/)
      .filter({ hasText: /部分退款.*已退 ¥469\.00.*¥499\.00/ })
      .last()
      .waitFor();
    await viewOrder();
    await row.getByText(/已退款/).waitFor();
    await status
      .locator("section")
      .filter({ hasText: "demo-store" })
      .getByText(/待接单/)
      .waitFor();
    await status.getByText(/已退 ¥469\.00.*¥499\.00/).waitFor();
    await capture("refund");
    assert.deepEqual(errors, []);
    console.log("PASS live browser buyer flow, tracking and isolated return");
  } catch (e) {
    console.log(
      "BROWSER",
      (await page.locator("body").innerText()).slice(-1350),
      errors,
    );
    await capture("issue");
    throw e;
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e.message.slice(0, 500));
  process.exitCode = 1;
});

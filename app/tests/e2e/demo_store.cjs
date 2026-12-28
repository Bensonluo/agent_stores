const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const base = process.argv[2];
const click = (p, name) => p.getByRole("button", { name, exact: true }).click();
const link = (p, name) => p.getByRole("link", { name, exact: true }).click();
const see = (p, txt) =>
  p
    .getByText(txt, { exact: false })
    .filter({ visible: true })
    .first()
    .waitFor();
const shot = async (p, key) => {
  if (process.env.MERCHANT_SHOTS)
    await p.screenshot({
      path: path.join(process.env.MERCHANT_SHOTS, "demo-" + key + ".png"),
    });
};
async function noOverflow(p) {
  // Streamed HTML can be visible before the responsive stylesheet is ready.
  await p.waitForLoadState("load");
  await p.evaluate(async () => {
    await document.fonts.ready;
  });
  assert.equal(
    await p.evaluate(() => document.documentElement.scrollWidth > innerWidth),
    false,
  );
}
async function enter(p, mobile) {
  await p.goto(base);
  await p.getByRole("link", { name: "商户工作台" }).waitFor();
  await noOverflow(p);
  await shot(p, mobile ? "mobile" : "home");
  await link(p, "商户工作台");
  await see(p, "进入演示店铺");
  await noOverflow(p);
  if (!mobile) await shot(p, "entry");
  await click(p, "进入演示店铺");
  await see(p, "重点规格");
  assert.equal(await p.getByLabel("切换工作区").count(), 0);
  await p.reload();
  await see(p, "重点规格");
  await noOverflow(p);
  await shot(p, mobile ? "workspace-mobile" : "workspace");
}
async function stock(p, expected) {
  await click(p, "商品与库存");
  await p.getByLabel("SKU", { exact: true }).fill("海盐晴空显示器");
  await click(p, "查询");
  const row = p.locator(".gridrow").filter({ hasText: "海盐晴空显示器" });
  const available = await row.locator(".stock, .warn").textContent();
  assert.equal(available.trim(), "可售 " + expected);
  console.log("PASS available", expected);
}
async function report(p, net, paid, refund) {
  await click(p, "经营看板");
  await see(p, "净销售额");
  const values = await p.locator(".sales b").allTextContents();
  assert.deepEqual(
    values.slice(0, 3),
    [net, paid, refund].map((v) => "¥" + v + ".00"),
  );
  console.log("PASS totals", values);
}
async function confirmAction(p, name) {
  p.once("dialog", (d) =>
    d.message().startsWith(name + " · ") ? d.accept() : d.dismiss(),
  );
  await click(p, name);
}
async function end(p) {
  p.once("dialog", (d) => d.accept());
  await click(p, "结束体验");
  await see(p, "进入演示店铺");
}
async function main() {
  const browser = await chromium.launch();
  const errors = [];
  async function page(width) {
    const p = await browser.newPage({
      locale: "zh-CN",
      viewport: { width, height: 920 },
    });
    p.setDefaultTimeout(12500);
    await p.route(
      (url) => url.origin !== new URL(base).origin,
      (r) => r.abort(),
    );
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("response", (r) => {
      if (r.status() >= 400)
        console.log(
          "HTTP",
          r.status(),
          new URL(r.url()).pathname.split("/").slice(0, 6).join("/"),
        );
    });
    return p;
  }
  const a = await page(1360),
    b = await page(375);
  const field = (name, v) => a.locator('[name="' + name + '"]').fill(v);
  try {
    // Simulate the interval before Next.js attaches interactive handlers.
    const initial = await browser.newPage({ javaScriptEnabled: false });
    await initial.goto(base + "merchant/");
    assert.equal(await initial.locator(".tryStore button").isDisabled(), true);
    assert.equal(await initial.locator("form button").isDisabled(), true);
    assert.equal(await initial.locator("input[type=password]").isDisabled(), true);
    await initial.close();
    await enter(a, false);
    await enter(b, true);
    await report(b, 0, 0, 0);
    await click(a, "＋ 创建商品");
    await field("name", "海盐晴空显示器");
    await field("brand", "海盐");
    await a.locator('[name="category"]').selectOption("monitor");
    await a.locator('[name="variant"]').selectOption("白色");
    await field("price", "527");
    await field("initial", "6");
    await click(a, "预览草稿");
    await click(a, "确认提交");
    await see(a, "未上架");
    await click(a, "上架");
    await click(a, "确认提交");
    await see(a, "已上架");
    await shot(a, "published");
    await stock(a, 6);
    await link(a, "以买家身份购物");
    const input = a.getByRole("textbox", { name: "消息" });
    await input.waitFor();
    async function turn(action) {
      const pending = a.waitForResponse(
        (r) => r.url().endsWith("/demo/guest/chat/stream"),
        { timeout: 24000 },
      );
      await action();
      assert.equal((await pending).status(), 200);
      await a
        .getByRole("button", { name: "停止接收" })
        .waitFor({ state: "hidden", timeout: 155000 });
      console.log(
        "TURN",
        (await a.locator("[data-message-status]").last().innerText()).slice(
          0,
          95,
        ),
      );
    }
    async function say(msg) {
      await turn(async () => {
        await input.fill(msg);
        await click(a, "发送消息");
      });
    }
    await say(
      "请搜索海盐晴空显示器，白色，价格527元的那款，先看看库存，不要加购。",
    );
    const offer = a
      .locator("[data-shopping-item^='SKU-M']")
      .filter({ hasText: "海盐晴空显示器" })
      .first();
    await offer.waitFor();
    assert.match(await offer.innerText(), /527/);
    await say(
      "请把刚才的白色海盐晴空显示器，527元的那款，一台加入购物车并结算，等我确认再下单。",
    );
    for (const step of ["下单", "支付"]) {
      const card = a.locator('[data-approval-status="active"]');
      const confirm = card.locator("[data-approval-confirm]");
      await confirm.waitFor();
      assert.match(await card.innerText(), /海盐晴空显示器/);
      assert.equal(
        await card.locator("[data-approval-total]").innerText(),
        "¥527.00",
      );
      assert((await confirm.innerText()).includes(step));
      await card.evaluate((el) =>
        el.scrollIntoView({ block: "center", behavior: "instant" }),
      );
      await shot(a, step === "下单" ? "quote" : "pay");
      await turn(() => confirm.click());
    }
    await link(a, "返回工作台");
    await see(a, "重点规格");
    await report(a, 527, 527, 0);
    await stock(a, 5);
    await click(a, "订单与退款");
    await see(a, "已支付 · ¥527.00");
    await confirmAction(a, "接单");
    await see(a, "待发货");
    await field("carrier", "模拟快递");
    await field("tracking", "DEMO-527");
    await confirmAction(a, "确认发货");
    await see(a, "DEMO-527");
    await confirmAction(a, "确认完成");
    await a
      .locator(".fulfillment")
      .getByText("已完成", { exact: true })
      .waitFor();
    await shot(a, "complete");
    await link(a, "以买家身份购物");
    await input.waitFor();
    await turn(() => click(a, "查看最近订单"));
    await a
      .getByRole("button", { name: /查看这笔订单/ })
      .last()
      .click();
    const row = a
      .locator("[data-checked-purchase] section")
      .filter({ hasText: "DEMO-527" });
    await row.getByLabel("售后原因").selectOption("quality");
    a.once("dialog", (d) =>
      d.message().includes("527") ? d.accept() : d.dismiss(),
    );
    await row.getByRole("button", { name: "申请本店售后" }).click();
    await row.getByText(/售后审核中/).waitFor();
    await link(a, "返回工作台");
    await see(a, "重点规格");
    await click(a, "订单与退款");
    await see(a, "售后原因");
    await confirmAction(a, "同意退货");
    await see(a, "等待退货验收");
    await confirmAction(a, "验收通过，退款并回库");
    await see(a, "已退款并回库");
    await report(a, 0, 527, 527);
    await shot(a, "dashboard");
    await stock(a, 6);
    await shot(a, "restocked");
    await b.reload();
    await see(b, "重点规格");
    await report(b, 0, 0, 0);
    await click(b, "订单与退款");
    await b.locator("section.detail").waitFor({ state: "hidden" });
    await end(b);
    await end(a);
    await a.goto(base + "merchant/shop/");
    await see(a, "这次演示已结束");
    assert.equal(await a.getByRole("textbox", { name: "消息" }).count(), 0);
    await link(a, "返回工作台");
    await see(a, "进入演示店铺");
    await click(a, "English");
    await see(a, "Start demo");
    await noOverflow(a);
    assert.deepEqual(errors, []);
    console.log("PASS demo browser journey");
  } catch (e) {
    for (const p of [a, b])
      console.log((await p.locator("body").innerText()).slice(-630));
    console.log(errors.slice(0, 3));
    await shot(a, "issue");
    throw e;
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error((e.stack || e.message).slice(0, 600));
  process.exitCode = 1;
});

// One independent browser context per merchant and one anonymous shopper.
// All writes target the disposable provider started by merchant_smoke.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const base = process.argv[2];
const mixed = process.argv[3] === "mixed";
const scope = mixed ? "mixed" : "merchant";
const origin = new URL(base).origin;
assert.equal(new URL(base).hostname, "127.0.0.1");
const password = process.env.SMOKE_PASS;
const button = (p, name) => p.getByRole("button", { name, exact: true });
const shown = (p, text) =>
  p.getByText(text).filter({ visible: true }).first().waitFor();
const fill = (p, name, value) => p.locator('[name="' + name + '"]').fill(value);
const shot = async (p, key) => {
  if (process.env.MERCHANT_SHOTS)
    await p.screenshot({
      path: path.join(process.env.MERCHANT_SHOTS, key + ".png"),
    });
};

async function main() {
  const browser = await chromium.launch();
  const errors = [];
  async function open() {
    const p = await browser.newPage({
      locale: "zh-CN",
      viewport: { width: 1320, height: 970 },
    });
    p.setDefaultTimeout(9000);
    await p.route(
      (u) => u.origin !== origin,
      (r) => r.abort(),
    );
    p.on("pageerror", (err) => errors.push(err.name));
    p.on("response", (r) => {
      const url = new URL(r.url());
      if (r.status() >= 400 && url.pathname.startsWith("/api/"))
        errors.push([
          r.status(),
          url.pathname.split("/").slice(0, 5).join("/"),
        ]);
    });
    return p;
  }
  const stores = [
    {
      id: "vision-lab",
      uid: 43,
      label: "晴窗影像",
      name: "晴窗高清摄像头",
      category: "webcam",
      price: "189",
    },
    {
      id: "audio-lab",
      uid: 44,
      label: "远声会议",
      name: "远声会议麦克风",
      category: "microphone",
      price: "99",
    },
  ];
  const upgrade = {
    id: "studio-lab", uid: 45, label: "星图影像", name: "星图超清摄像头",
    category: "webcam", price: "229", resolution: "4K",
  };
  const sellers = mixed ? [...stores, upgrade] : stores;
  async function publish(s) {
    const p = await open();
    p.on("dialog", (d) => d.accept());
    await p.goto(base + "merchant/");
    await button(p, "正式商户登录").click();
    await fill(p, "email", "shop" + s.uid + "@example.org");
    await fill(p, "password", password);
    await button(p, "进入工作台").click();
    await shown(p, s.label);
    await button(p, "＋ 创建商品").click();
    await fill(p, "name", s.name);
    await fill(p, "brand", s.label);
    await p.locator('[name="category"]').selectOption(s.category);
    await p.locator('[name="variant"]').waitFor();
    for (const axis of await p.locator('select[name^="a-"]').all())
      await axis.selectOption({ index: 1 });
    if (s.resolution)
      await p.locator('[name="a-分辨率"]').selectOption(s.resolution);
    await fill(p, "price", s.price);
    await fill(p, "initial", "3");
    await button(p, "预览草稿").click();
    await button(p, "确认提交").click();
    await shown(p, "未上架");
    await button(p, "上架").click();
    await button(p, "确认提交").click();
    await shown(p, "已上架");
    console.log("Published", s.label, s.name);
    return p;
  }

  try {
    const buyer = await open();
    const auth = await buyer.request.post(origin + "/api/v1/auth/login", {
      data: { email: "store@example.org", password },
    });
    assert.equal(auth.status(), 200);
    const admin = (await auth.json()).access_token;
    for (const s of sellers) {
      const res = await buyer.request.post(
        origin + "/api/v1/merchant/admin/stores",
        {
          headers: { Authorization: "Bearer " + admin },
          data: {
            store_id: s.id,
            display_name: s.label,
            operator_user_id: s.uid,
          },
        },
      );
      assert.equal(res.status(), 201);
    }
    const [vision, audio, studio] = await Promise.all(sellers.map(publish));
    await buyer.goto(base);
    const input = buyer.getByRole("textbox", { name: "消息" });
    await buyer.locator("[data-supply-scope]:enabled").waitFor();
    if (!mixed) await buyer.locator("[data-supply-scope]").selectOption(scope);
    assert.equal(await buyer.locator("[data-supply-scope]").inputValue(), scope);
    async function turn(label, act) {
      const [res] = await Promise.all([
        buyer.waitForResponse((r) => r.url().endsWith("/guest/chat/stream"), {
          timeout: 90000,
        }),
        act(),
      ]);
      assert.equal(res.status(), 200);
      assert.equal(res.request().postDataJSON().supply_scope ?? "mixed", scope);
      await button(buyer, "停止接收").waitFor({
        state: "hidden",
        timeout: 150000,
      });
      console.log("Buyer", label);
    }
    async function ask(label, text) {
      await turn(label, async () => {
        await input.fill(text);
        await button(buyer, "发送消息").click();
      });
      assert.equal(await buyer.locator('[data-approval-status="active"]').count(), 0);
      return buyer.locator("[data-message-status]").last().innerText();
    }
    const goal = "远程开视频会议，需要让同事看清我、听清我。预算350元，";
    await ask("advice", goal + (mixed ? "帮我配一套。" : "希望从不同商户配一套，只给建议。"));
    const bundle = buyer
      .locator("[data-suggestion-only] [data-shopping-bundle]")
      .last();
    await bundle.waitFor();
    const summary = await bundle.innerText();
    for (const s of stores) assert(summary.includes(s.name));
    assert(!summary.includes("demo-store"));
    await bundle.evaluate((el) => el.scrollIntoView({ block: "center" }));
    await shot(buyer, "advice");
    if (mixed) {
      await ask("upgrade", "画面必须是4K，帮我换成符合要求的方案，麦克风也要。");
      const higher = await bundle.innerText();
      for (const s of [upgrade.name, stores[1].name, "4K", "¥328.00"])
        assert(higher.includes(s), higher);
      await bundle.evaluate((el) => el.scrollIntoView({ block: "center" }));
      await shot(buyer, "upgrade");
      const gap = await ask("budget", "预算改成300元，之前的要求都保留。");
      assert(gap.includes("4K") && gap.includes("还差 ¥28"), gap);
      assert.equal(await button(buyer, "自行选购").count(), 0);
      await shot(buyer, "budget");
      await ask("revise", "那把画面改回1080P，300元以内即可。");
      const revised = await bundle.innerText();
      for (const s of [stores[0].name, stores[1].name, "1080P", "¥288.00", "¥300.00"])
        assert(revised.includes(s), revised);
    }
    await button(bundle, "自行选购").click();
    const pick = bundle.locator("[data-advice-picker]");
    assert.equal(await pick.locator("input:checked").count(), 0);
    assert(await button(pick, "核对价格和库存").isDisabled());
    const boxes = await pick.getByRole("checkbox").all();
    assert.equal(boxes.length, 2);
    await pick.scrollIntoViewIfNeeded();
    await shot(buyer, "choice");
    for (const box of boxes) await box.check();
    await turn("review", () => button(pick, "核对价格和库存").click());
    await button(buyer, "确认加入购物车").last().scrollIntoViewIfNeeded();
    await shot(buyer, "preview");
    await turn("cart", () => button(buyer, "确认加入购物车").last().click());
    // Return later on a narrow screen. History alone cannot authorize checkout.
    await buyer.setViewportSize({ width: 390, height: 844 });
    await buyer.reload({ waitUntil: "networkidle" });
    await buyer.locator("[data-open-cart]:enabled").waitFor();
    assert.equal(
      await buyer.locator("[data-supply-scope]").inputValue(),
      scope,
    );
    await button(buyer, "购物车").click();
    const saved = buyer.locator("[data-checked-purchase]");
    await shown(saved, "购物车小计：¥288.00");
    assert.equal(await saved.locator("[data-cart-editor] > div").count(), 2);
    assert(await buyer.evaluate(() => document.body.scrollWidth <= innerWidth));
    await shot(buyer, "saved-cart");
    await turn("quote", () => button(saved, "继续结算").click());
    await buyer.setViewportSize({ width: 1320, height: 970 });
    for (const step of ["下单", "支付"]) {
      const active = buyer.locator('[data-approval-status="active"]');
      assert.equal(
        await active.locator("[data-approval-total]").innerText(),
        "¥288.00",
      );
      const subtotals = await active
        .locator("[data-seller-summary]")
        .innerText();
      for (const s of stores)
        assert(
          subtotals.includes(s.label) && subtotals.includes(s.price + ".00"),
        );
      const confirm = active.locator("[data-approval-confirm]");
      assert((await confirm.innerText()).includes(step));
      await turn(step, () => confirm.click());
    }
    for (const p of [vision, audio]) {
      await button(p, "订单与退款").click();
      await shown(p, "待接单");
      assert.equal(await p.locator("section.detail").count(), 1);
    }
    await button(vision, "接单").click();
    await shown(vision, "待发货");
    await audio.getByText("无法履约", { exact: true }).click();
    await audio.getByLabel("取消原因").selectOption("out_of_stock");
    await button(audio, "取消本店订单并退款").click();
    await shown(audio, "已退款");
    await fill(vision, "carrier", "模拟快递");
    await fill(vision, "tracking", "SIM-PILOT");
    await button(vision, "确认发货").click();
    await shown(vision, "模拟快递 · SIM-PILOT");
    await button(vision, "确认完成").click();
    await shown(vision, "已完成");
    console.log("One store cancelled, the other completed");
    await turn("orders", () => button(buyer, "查看最近订单").click());
    const status = buyer.locator("[data-checked-purchase]");
    async function detail() {
      await buyer
        .getByRole("button", { name: /查看这笔订单/ })
        .last()
        .click();
      await shown(status, "SIM-PILOT");
    }
    await detail();
    await shown(status, "商品缺货");
    await shown(status, "退款后实付 ¥189.00");
    await shot(buyer, "partial");
    const own = status
      .locator("section")
      .filter({ hasText: "vision-lab" })
      .last();
    await own.getByLabel("售后原因").selectOption("quality");
    buyer.once("dialog", (d) =>
      d.message().includes("vision-lab") ? d.accept() : d.dismiss(),
    );
    await button(own, "申请本店售后").click();
    await shown(status, "售后审核中");
    await button(vision, "经营看板").click();
    await shown(vision, "净销售额");
    await button(vision, "订单与退款").click();
    await button(vision, "同意退货").click();
    await button(vision, "验收通过，退款并回库").click();
    await shown(vision, "已退款并回库");
    await button(status, "刷新进度").click();
    await own.getByText("已退款", { exact: true }).waitFor();
    await shot(buyer, "refunded");
    if (studio) {
      await button(studio, "经营看板").click();
      await shown(studio, "净销售额");
      const funnel = await studio.locator("[data-stage-count]").allTextContents();
      assert.deepEqual(funnel, ["1", "0", "0"]);
      console.log("Viewed only", upgrade.label, funnel);
      await shot(studio, "dashboard-2");
    }
    for (const [i, p] of [vision, audio].entries()) {
      await button(p, "经营看板").click();
      await shown(p, "净销售额");
      const tiles = await p.locator(".sales b").allTextContents();
      const gross = "¥" + stores[i].price + ".00";
      assert.deepEqual(tiles.slice(0, 3), ["¥0.00", gross, gross]);
      assert.deepEqual(
        await p.locator("[data-stage-count]").allTextContents(),
        ["1", "1", "1"],
      );
      console.log("Dashboard", stores[i].label, tiles);
      await shot(p, "dashboard-" + i);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});

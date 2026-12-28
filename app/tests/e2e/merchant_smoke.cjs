const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch();
  const returns = process.argv[3] === "returns";
  const second = process.argv[3] !== "stock";
  const page = await browser.newPage({
    locale: "zh-CN",
    viewport: second
      ? { width: 375, height: 810 }
      : { width: 1280, height: 940 },
  });
  page.setDefaultTimeout(5000);
  const capture = async (name) => {
    if (process.env.MERCHANT_SHOTS)
      await page.screenshot({
        path: require("node:path").join(
          process.env.MERCHANT_SHOTS,
          name + ".png",
        ),
        fullPage: true,
      });
  };
  page.on("dialog", (dialog) => dialog.accept());
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400) console.log(r.status(), new URL(r.url()).pathname);
  });
  const click = (name) =>
    page.getByRole("button", { name, exact: true }).click();
  const shown = (name) =>
    page
      .getByText(name, { exact: false })
      .filter({ visible: true })
      .first()
      .waitFor();
  const fill = (key, v) => page.locator('[name="' + key + '"]').fill(v);
  try {
    await page.goto(process.argv[2]);
    await page.reload();
    await fill("email", "store@example.org");
    await fill("password", process.env.SMOKE_PASS);
    await click("进入工作台");
    await shown("店铺与成员");
    if (!second) {
      await fill("name", "星河店");
      await fill("id", "nova-shop");
      await page
        .locator("form")
        .filter({ hasText: "创建并授权" })
        .locator('input[name="uid"]')
        .fill("42");
      await click("创建并授权");
      await shown("已保存");
      await shown("ID 42");
      await capture("stores");
    }
    for (const seller of ["demo-store", "nova-shop"]) {
      await page.getByLabel("切换工作区").selectOption(seller);
      await shown("重点规格");
      await page
        .getByRole("heading", {
          name: seller === "demo-store" ? "Agent Store" : "星河店",
          exact: true,
        })
        .waitFor();
      if (!second) {
        await click("＋ 创建商品");
        await fill("name", "枫叶灵动显示器");
        await fill("brand", "枫叶");
        await page.locator('[name="category"]').selectOption("monitor");
        await page.locator('[name="variant"]').selectOption("白色");
        await fill("price", "499");
        await fill("initial", "3");
        await click("预览草稿");
        await click("确认提交");
        await shown("未上架");
        await click("上架");
        await click("确认提交");
        await shown("已上架");
        if (seller === "nova-shop") {
          await click("编辑与改价");
          await fill("price", "469");
          await click("预览修改");
          await click("确认提交");
          await shown("¥469.00");
        }
        await click("调整库存");
        await click("预览变动");
        await click("确认提交");
        await shown("提交时可售 4");
        await page.getByRole("heading", { name: /^可售 4/ }).waitFor();
        if (seller === "nova-shop") await capture("inventory");
      } else {
        await click("订单与退款");
        await shown(
          seller === "demo-store" ? "已支付 · ¥499.00" : "已支付 · ¥469.00",
        );
        assert.equal(await page.locator("section.detail").count(), 1);
        await shown("枫叶灵动显示器");
        if (returns && seller === "nova-shop") {
          await shown("售后原因");
          await click("同意退货");
          await shown("等待退货验收");
          await capture("inspection");
          await click("验收通过，退款并回库");
          await shown("已退款并回库");
          await shown("已退款 · ¥469.00");
          await click("查看库存流水");
          await shown("售后回库");
          await page
            .getByRole("button", { name: /^SKU-M/ })
            .first()
            .click();
          await page.getByRole("button", { name: /枫叶灵动显示器/ }).click();
          await page.getByRole("heading", { name: /^可售 4/ }).waitFor();
          await click("经营看板");
          await shown("净销售额");
          await shown("可售 4");
          assert.deepEqual(await page.locator(".sales b").allTextContents(), [
            "¥0.00",
            "¥469.00",
            "¥469.00",
            "1",
            "1",
            "1",
          ]);
          await capture("sales-mobile");
          await click("近 31 天");
          await page.locator(".column").nth(30).waitFor();
          assert.equal(
            await page.evaluate(
              () => document.documentElement.scrollWidth > innerWidth,
            ),
            false,
          );
          await click("今天");
          await page.locator(".column:only-child").waitFor();
          await click("近 7 天");
          await page.locator(".column").nth(6).waitFor();
          await page.setViewportSize({ width: 1280, height: 940 });
          await capture("sales");
          await page.locator(".reports button").last().click();
          await page.getByRole("heading", { name: /^可售 4/ }).waitFor();
          continue;
        }
        await shown("待接单");
        if (returns && seller === "demo-store") {
          await click("经营看板");
          await shown("净销售额");
          assert.deepEqual(await page.locator(".sales b").allTextContents(), [
            "¥499.00",
            "¥499.00",
            "¥0.00",
            "1",
            "1",
            "0",
          ]);
          await page.getByRole("button", { name: /待接单/ }).click();
          await shown("已支付 · ¥499.00");
        }
        if (seller === "nova-shop") {
          await click("接单");
          await shown("待发货");
          await fill("carrier", "模拟快递");
          await fill("tracking", "SIM-2026");
          await click("确认发货");
          await shown("模拟快递 · SIM-2026");
          await click("确认完成");
          await page
            .locator(".fulfillment")
            .getByText("已完成", { exact: true })
            .waitFor();
          await capture("fulfillment");
        }
        await click("查看库存流水");
        await shown("下单占用");
        await page
          .getByRole("button", { name: /^SKU-M/ })
          .first()
          .click();
        await shown("已上架");
        await page.getByRole("button", { name: /枫叶灵动显示器/ }).click();
        await page.getByRole("heading", { name: /^可售 3/ }).waitFor();
      }
    }
    if (second) {
      await click("English");
      await shown("Inventory");
    }
    assert.equal(
      await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth,
      ),
      false,
    );
    assert.deepEqual(errors, []);
    await click(second ? "Exit" : "退出");
    console.log("PASS", process.argv[3], page.viewportSize());
  } catch (e) {
    console.log((await page.locator("body").innerText()).slice(0, 650), errors);
    throw e;
  } finally {
    await browser.close();
  }
})();

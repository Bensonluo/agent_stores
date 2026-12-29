"""Guest cart controls use the same versioned purchase for HTTP and streaming."""

import pytest

from app.tests.e2e.purpose_eval import OFFERS, store
from app.tests.unit.services.commerce.test_advice_choice import cart, confirm, offer, preview, send


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("clear", [False, True])
async def test_guest_edit_does_not_plan_or_checkout(tmp_path, stream, clear):
    async with store(False, tmp_path, OFFERS) as shop:
        proposal = await offer(shop)
        quote = await send(shop, preview(proposal, full=True))
        added = await send(shop, confirm(quote))
        before = await cart(shop)
        assert len(before) == 2
        pid = added["ui"]["purchase_id"]
        first, second = before
        remove = {
            "action": "edit_cart_line",
            "purchase_id": pid,
            "version": added["ui"]["version"],
            "sku_id": first,
            "quantity": 0,
        }
        result = await send(shop, remove, stream=stream, extra={"message": "移除购物车第 1 项。"})
        assert result["ui"]["stage"] == "cart" and await cart(shop) == {second: 1}
        await send(shop, {**remove, "sku_id": second}, stream=stream)
        assert await cart(shop) == {second: 1}
        version = result["ui"]["version"]
        last = (
            {"action": "clear_cart", "purchase_id": pid, "version": version}
            if clear
            else {**remove, "sku_id": second, "version": version}
        )
        done = await send(shop, last, stream=stream, extra={"message": "清空购物车。"})
        assert done["ui"]["stage"] == "shopping" and not await cart(shop)
        assert not done["ui"].get("approval") and len(shop.llm.tool_messages) == 1
        assert await shop.core.database.read(
            lambda db: all(
                db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0] == 0
                for table in ("quotes", "orders", "payments")
            )
        )

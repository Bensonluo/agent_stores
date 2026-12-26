"""The active endpoint never treats a historical order as a current cart."""

from typing import Any

import pytest

from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _order,
    _pay,
    _quoted,
    _scope,
    _status,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize("final_state", ["paid", "expired"])
async def test_active_endpoint_distinguishes_history_from_current(shop, final_state):
    client = shop.browsers.first
    browser = await _boot(client)

    async def active() -> dict[str, Any] | None:
        result = await client.get(
            "/api/v1/guest/commerce/purchases/active", headers=_BROWSER, params=_scope(browser)
        )
        assert result.status_code == 200
        ui = result.json()["ui"]
        assert ui is None or isinstance(ui, dict)
        return ui

    assert await active() is None
    quote = await _quoted(shop, client, browser)
    shown = await active()
    assert shown is not None and shown["purchase_id"] == quote["purchase_id"]
    other = shop.browsers.second
    foreign = await _boot(other)
    other_active = await other.get(
        "/api/v1/guest/commerce/purchases/active", headers=_BROWSER, params=_scope(foreign)
    )
    assert other_active.status_code == 200 and other_active.json()["ui"] is None
    old = await _order(shop, client, browser, quote)
    if final_state == "paid":
        old = await _pay(shop, client, browser, old)
    else:
        shop.clock.advance(901)
    assert await active() is None
    assert _ui((await _status(client, browser, old["purchase_id"])).json())["stage"] == final_state
    async with shop.service.sessions() as db:
        owner = (await db.get(ChatSession, _scope(browser)["session_id"])).user_id
    fresh = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner, fresh.purchase_id, [CartLineSelection(sku_id="ANC-03", quantity=1)], fresh.version
    )
    shown = await active()
    assert shown is not None and shown["purchase_id"] == cart.purchase_id
    assert shown["stage"] == "cart"

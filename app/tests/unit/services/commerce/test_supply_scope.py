"""Verify one source selection across HTTP, streaming, planning and cart writes."""

import asyncio

import pytest

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import CartLineSelection
from app.services.commerce.supply import current_scope, supply_scope
from app.tests.e2e.purpose_eval import CASES, OFFERS, script, store, unchanged
from app.tests.evaluation.test_guest_commerce_flow import _BROWSER, _scope, _turn_payload


async def ask(shop, text, source, stream=False):
    response = await shop.client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(shop.browser),
            "message": text,
            "supply_scope": source,
            "include_completion": True,
        },
    )
    assert response.status_code == 200, response.text[:200]
    return _turn_payload(response, stream=stream)


@pytest.mark.parametrize("stream", [False, True])
async def test_scope_applies_to_advice_and_no_synthetic_fill(tmp_path, stream):
    async with store(False, tmp_path, OFFERS) as shop:
        task = CASES["cross"]
        shop.llm.plans = [script(task), script(task)]
        payload, _ = await ask(shop, task.text, "merchant", stream)
        lines = payload["ui"]["bundles"][0]["lines"]
        assert len({i["attributes"]["商户"] for i in lines}) == 2
        await shop.core.database.write(
            lambda db: db.execute("UPDATE merchant_products SET listed=0 WHERE category_id='mouse'")
        )
        shop.llm.plans = [script(task), None]
        payload, text = await ask(shop, task.text, "merchant", stream)
        assert not payload["ui"]["bundles"] and "入驻商户" in text
        assert all((await unchanged(shop)).values())
        assert current_scope() == "mixed"


async def test_request_isolation_and_cart_after_source_change(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:

        async def fetch(source):
            with supply_scope(source):
                await asyncio.sleep(0)
                page = await shop.purchases.port.search_products(1, "鼠标", page_size=10)
                return page.items

        virtual, merchant, mixed = await asyncio.gather(
            *(fetch(s) for s in ("virtual", "merchant", "mixed"))
        )
        assert merchant and all(i.attributes.get("商户") for i in merchant)
        assert virtual and not any(i.attributes.get("商户") for i in virtual)
        assert any(i.attributes.get("商户") for i in mixed)
        assert current_scope() == "mixed"
        pid = (await shop.purchases.start(1)).purchase_id
        line = CartLineSelection(sku_id=virtual[0].sku_id, quantity=1)
        with supply_scope("merchant"), pytest.raises(ValidationError, match="货源"):
            await shop.purchases.update_cart_lines(1, pid, [line], 0)
        cart = await shop.purchases.update_cart_lines(1, pid, [line], 0)
        with supply_scope("merchant"), pytest.raises(ValidationError, match="货源"):
            await shop.purchases.prepare_checkout(1, pid, cart.version)
        assert (await shop.purchases.status(1, pid)).stage == "cart"
        assert (await shop.purchases.prepare_checkout(1, pid, cart.version)).stage == "quoted"


@pytest.mark.parametrize("source", ["merchant", "virtual"])
async def test_named_search_respects_scope(tmp_path, source):
    async with store(False, tmp_path, OFFERS) as shop:
        shop.llm.plans = [{"tool": "search_products", "arguments": {"query": "鼠标"}}, None]
        payload, _ = await ask(shop, "找几款鼠标", source)
        items = payload["ui"]["blocks"][0]["items"]
        assert items and all(
            bool(i["attributes"].get("商户")) == (source == "merchant") for i in items
        )
        if source == "merchant":
            from app.services.commerce.supply import scoped_tools
            from app.services.commerce.tools import create_commerce_tools
            from app.services.dialogue.tools import ToolRegistry

            with supply_scope("merchant"):
                registry = create_commerce_tools(shop.purchases, 1, [], None)
                assert isinstance(registry, ToolRegistry)
                assert scoped_tools(registry).get_tool_by_name("commerce_propose_category") is None

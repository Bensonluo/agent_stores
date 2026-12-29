"""A visitor picks the subset. The recommendation is never an add-to-cart credential."""

import pytest
from sqlalchemy import select

from app.models.database.guest import GuestVisitor
from app.models.schemas.commerce import CartLineSelection
from app.tests.e2e.basket_eval import clean
from app.tests.e2e.purpose_eval import CASES, OFFERS, script, store, unchanged
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _chat,
    _scope,
    _turn_payload,
)


async def offer(shop, *, stream=False, budget=300):
    task = CASES["desk"]
    shop.llm.plans = [script(task)]
    reply = await _chat(
        shop.client, shop.browser, task.text.replace("300", str(budget)), stream=stream
    )
    data, _ = _turn_payload(reply, stream=stream)
    assert data["ui"]["suggestion_only"] and not data["ui"]["purchase_id"]
    return data


def preview(data, *, quantity=1, full=False):
    offered = data["ui"]["bundles"][0]["lines"]
    return {
        "action": "preview_advice",
        "message_id": data["message_id"],
        "bundle_index": 0,
        "lines": [
            {"sku_id": line["sku_id"], "quantity": quantity}
            for line in (offered if full else offered[:1])
        ],
    }


def confirm(review):
    return {
        "action": "add_bundle",
        "message_id": review["message_id"],
        "bundle_index": 0,
        "purchase_id": review["ui"]["purchase_id"],
        "version": review["ui"]["version"],
    }


async def send(shop, action, *, stream=False, extra=None):
    response = await shop.client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(shop.browser),
            "message": "核对勾选的商品"
            if action["action"] == "preview_advice"
            else "确认加入购物车",
            "include_completion": True,
            "shopping_action": action,
            **(extra or {}),
        },
    )
    return _turn_payload(response, stream=stream)[0]


async def cart(shop):
    return await shop.core.database.read(
        lambda db: {
            r["sku_id"]: r["quantity"] for r in db.execute("SELECT sku_id,quantity FROM cart_lines")
        }
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("full", [False, True])
async def test_pick_then_check_then_add_only_those_items_once(tmp_path, stream, full):
    async with store(False, tmp_path, OFFERS) as shop:
        data = await offer(shop, stream=stream)
        assert all((await unchanged(shop)).values())
        picks = preview(data, quantity=2, full=full)
        review = await send(shop, picks, stream=stream)
        assert review["ui"]["advice_preview"] and not review["ui"].get("approval")
        assert not review["ui"]["bundles_stale"]
        bundle = review["ui"]["bundles"][0]
        assert bundle["cart_preview"]["before_minor"] == 0
        assert bundle["cart_preview"]["after_minor"] == bundle["total_minor"] <= 30000
        assert await shop.core.database.read(clean)
        action = confirm(review)
        receipt = await send(shop, action, stream=stream)
        assert receipt["ui"]["stage"] == "cart" and not receipt["ui"].get("approval")
        expected = {p["sku_id"]: p["quantity"] for p in picks["lines"]}
        assert await cart(shop) == expected
        await send(shop, action, stream=stream)
        assert await cart(shop) == expected
        assert len(shop.llm.tool_messages) == 1
        assert await shop.core.database.read(
            lambda db: all(
                db.execute("SELECT COUNT(*) FROM " + t).fetchone()[0] == 0
                for t in ("quotes", "orders", "payments", "stock_deltas")
            )
        )


@pytest.mark.parametrize(
    "bad", ["sku", "duplicate", "index", "budget", "limit", "message", "stale"]
)
async def test_invalid_or_outdated_selection_has_no_cart(tmp_path, bad):
    async with store(False, tmp_path, OFFERS) as shop:
        data = await offer(shop, budget=140)
        action = preview(data)
        if bad == "sku":
            action["lines"][0]["sku_id"] = OFFERS[-3][0]
        elif bad == "duplicate":
            action["lines"] *= 2
        elif bad == "index":
            action["bundle_index"] = 2
        elif bad == "budget":
            action = preview(data, quantity=2, full=True)
        elif bad == "limit":
            action = preview(data, quantity=3)
        elif bad == "message":
            action["message_id"] += 1
        else:
            await _chat(shop.client, shop.browser, "好的")
        receipt = await send(shop, action)
        assert not (receipt.get("ui") or {}).get("advice_preview")
        assert all((await unchanged(shop)).values())


@pytest.mark.parametrize("change", ["price=price+10", "initial=0", "store_id='other'", "listed=0"])
@pytest.mark.parametrize("after", [False, True])
async def test_recheck_items_before_review_and_commit(tmp_path, change, after):
    async with store(False, tmp_path, OFFERS) as shop:
        action = preview(await offer(shop))
        sku = action["lines"][0]["sku_id"]
        if after:
            action = confirm(await send(shop, action))
        await shop.core.database.write(
            lambda db: db.execute(
                "UPDATE merchant_products SET " + change + " WHERE sku_id=?", (sku,)
            )
        )
        receipt = await send(shop, action)
        assert not (receipt.get("ui") or {}).get("advice_preview")
        assert await shop.core.database.read(clean)


async def test_bare_ack_is_not_cart_confirmation(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        review = await send(shop, preview(await offer(shop)))
        follow = await _chat(shop.client, shop.browser, "好的")
        assert follow.json()["ui"]["suggestion_only"]
        await send(shop, confirm(review))
        assert await shop.core.database.read(clean)


@pytest.mark.parametrize("after", [False, True])
async def test_changed_scope_excludes_merchant_items(tmp_path, after):
    async with store(False, tmp_path, OFFERS) as shop:
        action = preview(await offer(shop))
        if after:
            action = confirm(await send(shop, action))
        receipt = await send(shop, action, extra={"supply_scope": "virtual"})
        assert not (receipt.get("ui") or {}).get("advice_preview")
        assert await shop.core.database.read(clean)


async def test_without_merchants_generated_inventory_remains_selectable(tmp_path):
    async with store(False, tmp_path, []) as shop:
        action = preview(await offer(shop, budget=3000), full=True)
        assert len(action["lines"]) == 2
        assert all(not line["sku_id"].startswith("SKU-M") for line in action["lines"])
        scope = {"supply_scope": "virtual"}
        review = await send(shop, action, extra=scope)
        assert review["ui"]["advice_preview"] and await shop.core.database.read(clean)
        await send(shop, confirm(review), extra=scope)
        assert await cart(shop) == {line["sku_id"]: 1 for line in action["lines"]}


async def test_existing_cart_merges_only_after_explicit_confirmation(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        first = await send(shop, preview(await offer(shop)))
        await send(shop, confirm(first))
        before = await cart(shop)
        review = await send(shop, preview(await offer(shop)))
        totals = review["ui"]["bundles"][0]["cart_preview"]
        assert totals["after_minor"] == 2 * totals["before_minor"] > 0
        assert await cart(shop) == before
        await send(shop, confirm(review))
        assert await cart(shop) == {sku: qty * 2 for sku, qty in before.items()}


async def test_ambiguous_budget_cannot_hide_overage_with_previous_cart(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        first = await send(shop, preview(await offer(shop), full=True))
        await send(shop, confirm(first))
        before = await cart(shop)
        review = await send(shop, preview(await offer(shop, budget=140)))
        assert not (review.get("ui") or {}).get("advice_preview")
        assert "预算" in review["content"]
        assert await cart(shop) == before


async def test_cart_change_after_preview_blocks_confirmation(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        review = await send(shop, preview(await offer(shop)))
        action = confirm(review)
        async with shop.sessions() as db:
            owner = await db.scalar(select(GuestVisitor.user_id))
        other = CartLineSelection(sku_id=OFFERS[-3][0], quantity=1)
        await shop.purchases.update_cart_lines(
            owner, action["purchase_id"], [other], action["version"]
        )
        await send(shop, action)
        assert await cart(shop) == {other.sku_id: 1}

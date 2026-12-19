"""A replacement preview cannot alter or silently replace a saved cart."""

import pytest

from app.core.exceptions import ConflictError
from app.models.database.message import Message
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import CartBlock, CartLineSelection, CatalogBlock
from app.services.commerce.replace_item_action import (
    apply_replacement,
    preview_bundle_replacement,
    preview_replacement,
)
from app.tests.unit.services.commerce.test_watch_preference_wiring import (
    OWNER,
    SESSION_ID,
    SESSION_KEY,
    RecordingPlanner,
    make_conversation,
)


async def test_preview_apply_replacement_preserves_other_items_and_rejects_replay():
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(OWNER, purchase.purchase_id, [
            CartLineSelection(sku_id="ANC-02", quantity=1), CartLineSelection(sku_id="MAT-03", quantity=1),
        ], purchase.version)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        new_sku = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0].sku_id
        async with talk.coordinator.sessions() as db:
            row = Message(session_id=SESSION_ID, role=MessageRole.ASSISTANT, content="候选",
                          message_metadata={"commerce_ui": shown.model_dump(mode="json")})
            db.add(row)
            await db.commit()
            message_id = row.id
        action = {"message_id": message_id, "purchase_id": purchase.purchase_id, "version": cart.version,
                  "old_sku_id": "ANC-02", "new_sku_id": new_sku, "quantity": 1}
        preview = await preview_replacement(talk, OWNER, SESSION_ID, cart, action)
        assert preview.replacement_preview is not None
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == cart.version
        async with talk.coordinator.sessions() as db:
            row = Message(session_id=SESSION_ID, role=MessageRole.ASSISTANT, content="预览",
                          message_metadata={"commerce_ui": preview.model_dump(mode="json")})
            db.add(row)
            await db.commit()
            preview_id = row.id
        application = {"message_id": preview_id, "purchase_id": purchase.purchase_id, "version": cart.version}
        changed = await apply_replacement(talk, OWNER, SESSION_ID, cart, application)
        lines = next(b.cart.lines for b in changed.blocks if isinstance(b, CartBlock))
        assert {line.sku_id for line in lines} == {new_sku, "MAT-03"}
        with pytest.raises(ConflictError):
            await apply_replacement(talk, OWNER, SESSION_ID, changed, application)
    finally:
        await engine.dispose()


async def test_conversation_preview_then_apply_replacement_requires_two_actions():
    from app.services.chat.persistence import ChatMessagePersister

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(OWNER, purchase.purchase_id, [
            CartLineSelection(sku_id="ANC-02", quantity=1), CartLineSelection(sku_id="MAT-03", quantity=1),
        ], purchase.version)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        new_sku = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0].sku_id
        async with talk.coordinator.sessions() as db:
            row = Message(session_id=SESSION_ID, role=MessageRole.ASSISTANT, content="候选",
                          message_metadata={"commerce_ui": shown.model_dump(mode="json")})
            db.add(row)
            await db.commit()
            message_id = row.id
        preview_action = {"action": "preview_replacement", "message_id": message_id,
                          "purchase_id": purchase.purchase_id, "version": cart.version,
                          "old_sku_id": "ANC-02", "new_sku_id": new_sku, "quantity": 1}
        preview = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "预览替换", shopping_action=preview_action)
        assert preview.ui and preview.ui.replacement_preview and preview.receipt
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == cart.version
        apply_action = {"action": "apply_replacement", "message_id": preview.receipt.message_id,
                        "purchase_id": purchase.purchase_id, "version": cart.version}
        result = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "确认替换", shopping_action=apply_action)
        assert result.ui
        lines = next(b.cart.lines for b in result.ui.blocks if isinstance(b, CartBlock))
        assert {line.sku_id for line in lines} == {new_sku, "MAT-03"}
        replay = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "确认替换", shopping_action=apply_action)
        assert "变化" in replay.content
    finally:
        await engine.dispose()


async def test_replace_unadded_bundle_preserves_other_lines_and_budget_without_cart_write():
    from app.services.chat.persistence import ChatMessagePersister
    from app.services.commerce.bundles import build_bundle_options

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        purchase = await talk.purchases.start(OWNER)
        first = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        second = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        candidates = (next(b for b in first.blocks if isinstance(b, CatalogBlock)).items[:2] +
                      next(b for b in second.blocks if isinstance(b, CatalogBlock)).items[:1])
        old, new, key = candidates
        context = {"fields": {}}
        options = build_bundle_options(candidates, [{"label": "组合", "lines": [
            {"sku_id": old.sku_id, "quantity": 1}, {"sku_id": key.sku_id, "quantity": 1}
        ]}], budget_minor=120000, include_cart_preview=True, budget_scope="added")
        shown = purchase.model_copy(update={"blocks": [CatalogBlock(items=candidates)], "bundles": options, "bundles_context": context})
        async with talk.coordinator.sessions() as db:
            row = Message(session_id=SESSION_ID, role=MessageRole.ASSISTANT, content="组合",
                          message_metadata={"commerce_ui": shown.model_dump(mode="json")})
            db.add(row)
            await db.commit()
            message_id = row.id
        action = {"message_id": message_id, "purchase_id": purchase.purchase_id, "version": purchase.version,
                  "old_sku_id": old.sku_id, "new_sku_id": new.sku_id, "quantity": 1, "bundle_index": 0}
        result = await preview_bundle_replacement(talk, OWNER, SESSION_ID, purchase, action)
        option = result.bundles[0]
        assert {line.sku_id for line in option.lines} == {new.sku_id, key.sku_id}
        assert option.previous_total_minor == old.unit_price_minor + key.unit_price_minor
        assert option.replacement_delta_minor == new.unit_price_minor - old.unit_price_minor
        assert option.cart_preview and option.cart_preview.remaining_minor == 120000 - option.total_minor
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == purchase.version
        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "方案换一件",
                                   shopping_action={"action": "preview_bundle_replacement", **action})
        assert reply.ui and reply.ui.bundles[0].replacement_delta_minor == new.unit_price_minor - old.unit_price_minor
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == purchase.version
        with pytest.raises(ConflictError):
            await preview_bundle_replacement(talk, OWNER, SESSION_ID, purchase, action)
    finally:
        await engine.dispose()


async def test_cart_replacement_shows_remaining_only_with_verified_scope_and_budget():
    from app.models.database.session import ChatSession
    from app.services.commerce.bundles import build_bundle_options

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(OWNER, purchase.purchase_id, [
            CartLineSelection(sku_id="ANC-02", quantity=1),
        ], purchase.version)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        candidate = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0]
        context = {"fields": {"budget_scope": {"value": "cart", "source": "explicit", "evidence": "总预算"}}}
        bundles = build_bundle_options([candidate], [{"label": "x", "lines": [
            {"sku_id": candidate.sku_id, "quantity": 1}
        ]}], 120000)
        shown = shown.model_copy(update={"bundles": bundles, "bundles_context": context})
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {**(session.session_metadata or {}), "shopping_context": context}
            row = Message(session_id=SESSION_ID, role=MessageRole.ASSISTANT, content="候选",
                          message_metadata={"commerce_ui": shown.model_dump(mode="json")})
            db.add(row)
            await db.commit()
            message_id = row.id
        result = await preview_replacement(talk, OWNER, SESSION_ID, cart, {
            "message_id": message_id, "purchase_id": purchase.purchase_id, "version": cart.version,
            "old_sku_id": "ANC-02", "new_sku_id": candidate.sku_id, "quantity": 1,
        })
        preview = result.replacement_preview
        assert preview and preview.budget_minor == 120000
        assert preview.preview.scope == "cart"
        assert preview.preview.remaining_minor == 120000 - preview.preview.after_minor
    finally:
        await engine.dispose()

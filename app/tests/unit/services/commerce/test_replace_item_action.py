"""A replacement preview cannot alter or silently replace a saved cart."""

import pytest

from app.core.exceptions import ConflictError
from app.models.database.message import Message
from app.models.database.session import ChatSession
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import CartBlock, CartLineSelection, CatalogBlock, CommerceView
from app.services.commerce.bundles import BudgetError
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
        cart = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=1),
                CartLineSelection(sku_id="MAT-03", quantity=1),
            ],
            purchase.version,
        )
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        new_sku = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0].sku_id
        async with talk.coordinator.sessions() as db:
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        action = {
            "message_id": message_id,
            "purchase_id": purchase.purchase_id,
            "version": cart.version,
            "old_sku_id": "ANC-02",
            "new_sku_id": new_sku,
            "quantity": 1,
        }
        preview = await preview_replacement(talk, OWNER, SESSION_ID, cart, action)
        assert preview.replacement_preview is not None
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == cart.version
        async with talk.coordinator.sessions() as db:
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="预览",
                message_metadata={"commerce_ui": preview.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            preview_id = row.id
        application = {
            "message_id": preview_id,
            "purchase_id": purchase.purchase_id,
            "version": cart.version,
        }
        changed = await apply_replacement(talk, OWNER, SESSION_ID, cart, application)
        lines = next(b.cart.lines for b in changed.blocks if isinstance(b, CartBlock))
        assert {line.sku_id for line in lines} == {new_sku, "MAT-03"}
        with pytest.raises(ConflictError):
            await apply_replacement(talk, OWNER, SESSION_ID, changed, application)
    finally:
        await engine.dispose()


async def test_apply_replacement_rejects_changed_specs_even_when_price_is_unchanged(monkeypatch):
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=1),
                CartLineSelection(sku_id="MAT-03", quantity=1),
            ],
            purchase.version,
        )
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        new_item = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0]
        assert new_item.attributes
        async with talk.coordinator.sessions() as db:
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        action = {
            "message_id": message_id,
            "purchase_id": purchase.purchase_id,
            "version": cart.version,
            "old_sku_id": "ANC-02",
            "new_sku_id": new_item.sku_id,
            "quantity": 1,
        }
        preview = await preview_replacement(talk, OWNER, SESSION_ID, cart, action)
        async with talk.coordinator.sessions() as db:
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="预览",
                message_metadata={"commerce_ui": preview.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            preview_id = row.id

        get_product = talk.purchases.port.get_product

        async def changed_product(owner, sku_id):
            product = await get_product(owner, sku_id)
            if sku_id == new_item.sku_id:
                attributes = dict(product.attributes)
                attributes[next(iter(attributes))] = "changed specification"
                return product.model_copy(update={"attributes": attributes})
            return product

        monkeypatch.setattr(talk.purchases.port, "get_product", changed_product)
        with pytest.raises(ConflictError, match="规格已变化"):
            await apply_replacement(
                talk,
                OWNER,
                SESSION_ID,
                cart,
                {
                    "message_id": preview_id,
                    "purchase_id": purchase.purchase_id,
                    "version": cart.version,
                },
            )
        unchanged = await talk.purchases.status(OWNER, purchase.purchase_id)
        assert unchanged.version == cart.version
        lines = next(b.cart.lines for b in unchanged.blocks if isinstance(b, CartBlock))
        assert {line.sku_id for line in lines} == {"ANC-02", "MAT-03"}
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    "revision", [None, "budget", "budget_and_item", "expanded_lookup", "whole_cart"]
)
async def test_conversation_preview_then_apply_replacement_requires_two_actions(revision):
    from app.services.chat.persistence import ChatMessagePersister

    planner = RecordingPlanner(script=[])
    talk, _, _, engine = await make_conversation(planner)
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=1),
                CartLineSelection(sku_id="MAT-03", quantity=1),
            ],
            purchase.version,
        )
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        new_sku = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0].sku_id
        async with talk.coordinator.sessions() as db:
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        preview_action = {
            "action": "preview_replacement",
            "message_id": message_id,
            "purchase_id": purchase.purchase_id,
            "version": cart.version,
            "old_sku_id": "ANC-02",
            "new_sku_id": new_sku,
            "quantity": 1,
        }
        preview = await talk.respond(
            OWNER, SESSION_ID, SESSION_KEY, "预览替换", shopping_action=preview_action
        )
        assert preview.ui and preview.ui.replacement_preview and preview.receipt
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == cart.version
        if revision:
            different_item = revision == "budget_and_item"
            target = "KEY-02" if different_item else new_sku
            changes = [
                {"key": "budget", "value": "300元", "source": "explicit", "evidence": "300元"},
                {"key": "budget_scope", "value": "added", "source": "explicit", "evidence": "新增"},
            ]
            planner.script.append(
                ("update_shopping_context", {"budget_yuan": 300, "changes": changes})
            )
            if revision == "whole_cart":
                changes.append({"key": "goal", "value": "重新试算原商品", "source": "inferred"})
                planner.script.extend(
                    ("search_products", {"query": sku}) for sku in ["ANC-02", "MAT-03", target]
                )
                planner.script.append(
                    (
                        "build_bundles",
                        {
                            "options": [
                                {
                                    "label": "试算",
                                    "lines": [
                                        {"sku_id": sku, "quantity": 1} for sku in [other, target]
                                    ],
                                }
                                for other in ["ANC-02", "MAT-03"]
                            ]
                        },
                    )
                )
            elif revision == "expanded_lookup":
                changes.append({"key": "goal", "value": "重新试算原商品", "source": "inferred"})
                planner.script.append(
                    ("search_products", {"query": "键盘", "group_by_model": False})
                )
            else:
                planner.script.extend(
                    [
                        ("get_product", {"sku_id": target}),
                        (
                            "build_bundles",
                            {
                                "options": [
                                    {"label": "试算", "lines": [{"sku_id": target, "quantity": 1}]}
                                ]
                            },
                        ),
                    ]
                )
            planner.script.append(None)
            preview = await talk.respond(
                OWNER,
                SESSION_ID,
                SESSION_KEY,
                "新增预算改成300元，看看另一款"
                if different_item
                else "新增预算改成300元，重新试算",
            )
            assert preview.ui and preview.receipt
            assert (
                await talk.purchases.status(OWNER, purchase.purchase_id)
            ).version == cart.version
            if different_item:
                assert not preview.ui.replacement_preview
                assert preview.ui.bundles[0].lines[0].sku_id == target
                return
            assert not preview.ui.bundles and preview.ui.replacement_preview
            revised = preview.ui.replacement_preview
            assert revised.old_sku_id == "ANC-02" and revised.new_sku_id == target
            assert revised.preview.remaining_minor == 10100
            assert revised.preview.after_minor == 26200
            assert "¥262.00" in preview.content and "尚未" in preview.content
        assert preview.receipt is not None
        apply_action = {
            "action": "apply_replacement",
            "message_id": preview.receipt.message_id,
            "purchase_id": purchase.purchase_id,
            "version": cart.version,
        }
        result = await talk.respond(
            OWNER, SESSION_ID, SESSION_KEY, "确认替换", shopping_action=apply_action
        )
        assert result.ui
        lines = next(b.cart.lines for b in result.ui.blocks if isinstance(b, CartBlock))
        assert {line.sku_id for line in lines} == {new_sku, "MAT-03"}
        replay = await talk.respond(
            OWNER, SESSION_ID, SESSION_KEY, "确认替换", shopping_action=apply_action
        )
        assert "变化" in replay.content
    finally:
        await engine.dispose()


@pytest.mark.parametrize("english", [False, True])
async def test_replace_unadded_bundle_preserves_other_lines_and_budget_without_cart_write(english):
    from app.services.chat.persistence import ChatMessagePersister
    from app.services.commerce.bundles import build_bundle_options

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        purchase = await talk.purchases.start(OWNER)
        first = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        second = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        candidates = (
            next(b for b in first.blocks if isinstance(b, CatalogBlock)).items[:2]
            + next(b for b in second.blocks if isinstance(b, CatalogBlock)).items[:1]
        )
        old, new, key = candidates
        context: dict[str, dict[str, str]] = {"fields": {}}
        options = build_bundle_options(
            candidates,
            [
                {
                    "label": "组合",
                    "lines": [
                        {"sku_id": old.sku_id, "quantity": 1},
                        {"sku_id": key.sku_id, "quantity": 1},
                    ],
                    "missing": ["鼠标"],
                }
            ],
            budget_minor=120000,
            include_cart_preview=True,
            budget_scope="added",
        )
        shown = purchase.model_copy(
            update={
                "blocks": [CatalogBlock(items=candidates)],
                "bundles": options,
                "bundles_context": context,
            }
        )
        async with talk.coordinator.sessions() as db:
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="组合",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        action = {
            "message_id": message_id,
            "purchase_id": purchase.purchase_id,
            "version": purchase.version,
            "old_sku_id": old.sku_id,
            "new_sku_id": new.sku_id,
            "quantity": 1,
            "bundle_index": 0,
        }
        # Replacing the monitor/headphone with the already selected keyboard
        # is permitted, but must not keep the old title or stale missing list.
        different_category = await preview_bundle_replacement(
            talk,
            OWNER,
            SESSION_ID,
            purchase,
            {**action, "new_sku_id": key.sku_id},
            english=True,
        )
        changed_bundle = different_category.bundles[0]
        assert changed_bundle.label == "Adjusted combination"
        assert changed_bundle.missing == []
        assert [(line.sku_id, line.quantity) for line in changed_bundle.lines] == [(key.sku_id, 2)]
        assert changed_bundle.total_minor == key.unit_price_minor * 2
        assert (
            await talk.purchases.status(OWNER, purchase.purchase_id)
        ).version == purchase.version
        result = await preview_bundle_replacement(
            talk, OWNER, SESSION_ID, purchase, action, english=english
        )
        option = result.bundles[0]
        assert option.label == ("Adjusted combination" if english else "调整后的方案")
        assert option.missing == []
        assert {line.sku_id for line in option.lines} == {new.sku_id, key.sku_id}
        assert option.previous_total_minor == old.unit_price_minor + key.unit_price_minor
        assert option.replacement_delta_minor == new.unit_price_minor - old.unit_price_minor
        assert (
            option.cart_preview
            and option.cart_preview.remaining_minor == 120000 - option.total_minor
        )
        assert (
            await talk.purchases.status(OWNER, purchase.purchase_id)
        ).version == purchase.version
        reply = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "Replace an item" if english else "方案换一件",
            shopping_action={"action": "preview_bundle_replacement", **action},
        )
        assert (
            reply.ui
            and reply.ui.bundles[0].replacement_delta_minor
            == new.unit_price_minor - old.unit_price_minor
        )
        assert reply.ui.bundles[0].label == ("Adjusted combination" if english else "调整后的方案")
        assert (
            "missing items have not been reassessed" if english else "缺项尚未重新判断"
        ) in reply.content
        assert (
            await talk.purchases.status(OWNER, purchase.purchase_id)
        ).version == purchase.version
        with pytest.raises(ConflictError):
            await preview_bundle_replacement(talk, OWNER, SESSION_ID, purchase, action)
    finally:
        await engine.dispose()


async def test_cart_replacement_shows_remaining_only_with_verified_scope_and_budget():
    from app.services.commerce.bundles import build_bundle_options

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=1),
            ],
            purchase.version,
        )
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        candidate = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0]
        context = {
            "fields": {
                "budget_scope": {"value": "cart", "source": "explicit", "evidence": "总预算"}
            }
        }
        bundles = build_bundle_options(
            [candidate],
            [{"label": "x", "lines": [{"sku_id": candidate.sku_id, "quantity": 1}]}],
            120000,
        )
        shown = shown.model_copy(update={"bundles": bundles, "bundles_context": context})
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **(session.session_metadata or {}),
                "shopping_context": context,
            }
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        result = await preview_replacement(
            talk,
            OWNER,
            SESSION_ID,
            cart,
            {
                "message_id": message_id,
                "purchase_id": purchase.purchase_id,
                "version": cart.version,
                "old_sku_id": "ANC-02",
                "new_sku_id": candidate.sku_id,
                "quantity": 1,
            },
        )
        preview = result.replacement_preview
        assert preview and preview.budget_minor == 120000
        assert preview.preview.scope == "cart"
        assert preview.preview.remaining_minor == 120000 - preview.preview.after_minor
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    ("scope", "budget", "remaining", "failure"),
    [
        ("added", 35000, -4800, "超出预算"),
        ("added", 39800, 0, None),
        ("cart", 40000, -30200, "超出预算"),
        ("cart", 70200, 0, None),
        ("unknown", 35000, None, "超出预算"),
        ("unknown", 40000, None, "确认预算"),
        ("unknown", 70200, None, None),
        ("added", 39800, 0, "changed"),
        ("added", 39800, 0, "legacy"),
        ("added", 39800, 0, "missing"),
    ],
)
async def test_replacement_rechecks_both_budget_subjects_before_writing(
    scope, budget, remaining, failure
):
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    fields = {"budget": {"value": str(budget // 100), "source": "explicit", "evidence": "预算"}}
    if scope != "unknown":
        fields["budget_scope"] = {"value": scope, "source": "explicit", "evidence": scope}
    context = {"fields": fields, "budget_minor": budget}

    async def save(view: CommerceView) -> int:
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {"shopping_context": context}
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": view.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            return row.id

    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [
                CartLineSelection(sku_id="MAT-03", quantity=2),
                CartLineSelection(sku_id="ANC-02", quantity=1),
            ],
            purchase.version,
        )
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "键盘", page_size=3)
        action = {"purchase_id": purchase.purchase_id, "version": cart.version}
        preview = await preview_replacement(
            talk,
            OWNER,
            SESSION_ID,
            cart,
            {
                **action,
                "message_id": await save(shown),
                "old_sku_id": "MAT-03",
                "new_sku_id": "KEY-01",
                "quantity": 2,
            },
        )
        proposal = preview.replacement_preview
        assert proposal and proposal.budget_minor == budget
        assert proposal.preview.scope == scope and proposal.preview.remaining_minor == remaining
        assert proposal.preview.delta_minor == 27200 and proposal.preview.after_minor == 70200
        if failure == "changed":
            context = {**context, "budget_minor": budget - 1}
        elif failure == "legacy":
            proposal.budget_minor = None
            proposal.preview.scope = "unknown"
            proposal.preview.remaining_minor = None
        elif failure == "missing":
            preview.blocks = [
                block for block in preview.blocks if not isinstance(block, CatalogBlock)
            ]
        elif failure:
            # A stale positive balance must not bypass a live budget check.
            proposal.preview.remaining_minor = 1
        apply = {**action, "message_id": await save(preview)}
        if failure:
            if failure in {"changed", "legacy", "missing"}:
                with pytest.raises(ConflictError, match="重新核算"):
                    await apply_replacement(talk, OWNER, SESSION_ID, cart, apply)
            else:
                with pytest.raises(BudgetError, match=failure):
                    await apply_replacement(talk, OWNER, SESSION_ID, cart, apply)
            assert (
                await talk.purchases.status(OWNER, purchase.purchase_id)
            ).version == cart.version
        else:
            updated = await apply_replacement(talk, OWNER, SESSION_ID, cart, apply)
            lines = next(b.cart.lines for b in updated.blocks if isinstance(b, CartBlock))
            assert {line.sku_id: line.quantity for line in lines} == {"ANC-02": 1, "KEY-01": 2}
    finally:
        await engine.dispose()

"""Required policy conditions are checked before adding or replacing items."""

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.exceptions import ValidationError
from app.models.database.message import Message
from app.models.database.session import ChatSession
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import (
    CartLineSelection,
    CatalogBlock,
    ItemPolicyEvidence,
)
from app.services.chat.citations import faq_citations
from app.services.commerce.bundle_action import add_displayed_bundle
from app.services.commerce.bundles import build_bundle_options
from app.services.commerce.policy_applicability import policy_checks, require_supported_additions
from app.services.commerce.tools import create_commerce_tools
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS
from app.services.faq.store import DEFAULT_FAQ_FILE, load_faq_entries
from app.services.observability.trace_events import TraceEvent
from app.tests.unit.services.commerce.test_watch_preference_wiring import (
    OWNER,
    SESSION_ID,
    SESSION_KEY,
    RecordingPlanner,
    make_conversation,
)


def current_return_citation() -> dict[str, Any]:
    entry = next(
        entry for entry in load_faq_entries(DEFAULT_FAQ_FILE) if entry.faq_id == "returns_policy"
    )
    return faq_citations(
        "guest_returns_policy", entry.question, GUEST_FAQ_ANSWERS["returns_policy"]
    )[0]


async def test_button_add_blocks_unknown_but_general_policy_does_not():
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        item = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0]
        context = {"fields": {}, "policy_requirement": "拆封能退吗"}
        options = build_bundle_options(
            [item], [{"label": "x", "lines": [{"sku_id": item.sku_id, "quantity": 1}]}]
        )
        shown = shown.model_copy(update={"bundles": options, "bundles_context": context})
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **(session.session_metadata or {}),
                "shopping_context": context,
            }
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="方案",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        with pytest.raises(ValidationError, match="必要条件"):
            await add_displayed_bundle(
                talk, OWNER, SESSION_ID, purchase, (0, message_id, purchase.version)
            )
        assert (
            await talk.purchases.status(OWNER, purchase.purchase_id)
        ).version == purchase.version
        # Asking a general policy question does not set a purchase condition.
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **session.session_metadata,
                "shopping_context": {"fields": {}},
            }
            row = await db.get(Message, message_id)
            shown = shown.model_copy(update={"bundles_context": {"fields": {}}})
            row.message_metadata = {
                **row.message_metadata,
                "commerce_ui": shown.model_dump(mode="json"),
            }
            await db.commit()
        result = await add_displayed_bundle(
            talk, OWNER, SESSION_ID, purchase, (0, message_id, purchase.version)
        )
        assert result.stage == "cart"
    finally:
        await engine.dispose()


async def test_verified_item_can_be_added_only_with_matching_citation_and_live_fact(monkeypatch):
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        original = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0]
        citation = current_return_citation()
        fact = ItemPolicyEvidence(
            requirement="拆封能退吗",
            status="met",
            source_type="faq",
            source_id=citation["faq_id"],
            version_id=citation["version_id"],
        )
        product = original.model_copy(update={"policy_evidence": [fact]})
        checks = policy_checks([product], "拆封能退吗", [citation])
        shown = shown.model_copy(
            update={
                "policy_checks": checks,
                "shopping_context": {"fields": {}, "policy_requirement": "拆封能退吗"},
            }
        )
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **(session.session_metadata or {}),
                "shopping_context": {"fields": {}, "policy_requirement": "拆封能退吗"},
            }
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="依据",
                message_metadata={
                    "commerce_ui": shown.model_dump(mode="json"),
                    "citations": [citation],
                },
            )
            db.add(row)
            await db.commit()
        monkeypatch.setattr(talk.purchases.port, "get_product", AsyncMock(return_value=product))
        await require_supported_additions(
            talk, OWNER, SESSION_ID, purchase.purchase_id, purchase.version, [product.sku_id]
        )
        # A cited FAQ version ceases to authorize purchases after the policy
        # text changes, even if the provider still carries the old evidence.
        with monkeypatch.context() as changed:
            changed.setitem(
                GUEST_FAQ_ANSWERS, "returns_policy", GUEST_FAQ_ANSWERS["returns_policy"] + "更新"
            )
            with pytest.raises(ValidationError, match="必要条件"):
                await require_supported_additions(
                    talk,
                    OWNER,
                    SESSION_ID,
                    purchase.purchase_id,
                    purchase.version,
                    [product.sku_id],
                )
        # A changed or conflicting provider fact invalidates the old approval.
        product = product.model_copy(
            update={"policy_evidence": [fact.model_copy(update={"status": "excluded"})]}
        )
        monkeypatch.setattr(talk.purchases.port, "get_product", AsyncMock(return_value=product))
        with pytest.raises(ValidationError, match="必要条件"):
            await require_supported_additions(
                talk, OWNER, SESSION_ID, purchase.purchase_id, purchase.version, [product.sku_id]
            )
    finally:
        await engine.dispose()


async def test_checkout_verifies_cart_lines_beyond_the_display_limit(monkeypatch):
    from app.models.schemas.commerce import CartBlock, CartLine, CartSnapshot
    from app.services.commerce.policy_applicability import require_supported_cart

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        current = await talk.purchases.start(OWNER)
        base = await talk.purchases.port.get_product(OWNER, "ANC-02")
        citation = current_return_citation()
        requirement = "拆封能退吗"
        fact = ItemPolicyEvidence(
            requirement=requirement,
            status="met",
            source_type="faq",
            source_id=citation["faq_id"],
            version_id=citation["version_id"],
        )
        items = [
            base.model_copy(update={"sku_id": f"ITEM-{i}", "policy_evidence": [fact]})
            for i in range(6)
        ]
        cart = CartSnapshot(
            cart_id="mock-cart",
            cart_version=1,
            subtotal_minor=6 * base.unit_price_minor,
            lines=[
                CartLine(
                    sku_id=item.sku_id,
                    name=item.name,
                    attributes=item.attributes,
                    quantity=1,
                    unit_price_minor=item.unit_price_minor,
                    subtotal_minor=item.unit_price_minor,
                )
                for item in items
            ],
        )
        context = {"fields": {}, "policy_requirement": requirement}
        shown = current.model_copy(
            update={
                "stage": "cart",
                "blocks": [CartBlock(cart=cart)],
                "shopping_context": context,
                "policy_checks": policy_checks(items, requirement, [citation]),
            }
        )
        assert len(shown.policy_checks) == 5
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **(session.session_metadata or {}),
                "shopping_context": context,
            }
            db.add(
                Message(
                    session_id=SESSION_ID,
                    role=MessageRole.ASSISTANT,
                    content="已核对商品政策",
                    message_metadata={
                        "commerce_ui": shown.model_dump(mode="json"),
                        "citations": [citation],
                    },
                )
            )
            await db.commit()
        facts = {item.sku_id: item for item in items}
        getter = AsyncMock(side_effect=lambda _owner, sku: facts[sku])
        monkeypatch.setattr(talk.purchases.port, "get_product", getter)
        await require_supported_cart(talk, OWNER, SESSION_ID, shown)
        assert getter.await_count == 6
        facts[items[5].sku_id] = items[5].model_copy(update={"policy_evidence": []})
        with pytest.raises(ValidationError, match="必要条件"):
            await require_supported_cart(talk, OWNER, SESSION_ID, shown)
    finally:
        await engine.dispose()


async def test_document_citations_follow_active_version_and_fail_closed_when_inactive():
    from app.models.database.document import Document
    from app.services.commerce.policy_applicability import current_policy_citations

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    citation = {
        "source_type": "document",
        "document_id": "policy-doc",
        "version_id": "revision-1",
        "excerpt": "旧政策",
    }
    try:
        async with talk.coordinator.sessions() as db:
            db.add(
                Document(
                    external_doc_id="policy-doc",
                    title="政策",
                    source="local",
                    doc_type="txt",
                    chunk_count=1,
                    is_active=True,
                    active_version_id="revision-1",
                )
            )
            await db.commit()
        assert len(await current_policy_citations(talk, [citation])) == 1
        async with talk.coordinator.sessions() as db:
            from sqlalchemy import select

            doc = await db.scalar(select(Document).where(Document.external_doc_id == "policy-doc"))
            doc.active_version_id = "revision-2"
            await db.commit()
        assert await current_policy_citations(talk, [citation]) == []
        async with talk.coordinator.sessions() as db:
            doc = await db.scalar(select(Document).where(Document.external_doc_id == "policy-doc"))
            doc.active_version_id = "revision-1"
            doc.is_active = False
            await db.commit()
        assert await current_policy_citations(talk, [citation]) == []
    finally:
        await engine.dispose()


async def test_cart_tools_gate_additions_but_not_removals():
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
        service = Mock()
        service.status = AsyncMock(return_value=cart)
        service.update_cart_lines = AsyncMock(return_value=cart)
        gate = AsyncMock(side_effect=ValidationError("unknown policy"))
        registry = create_commerce_tools(
            service, OWNER, [], cart, user_message="再加一个耳机", authorize_policy_additions=gate
        )
        tool = registry.get_tool_by_name("commerce_update_cart_lines")
        assert tool
        with pytest.raises(ValidationError, match="必要条件"):
            await tool.handler(
                {
                    "purchase_id": purchase.purchase_id,
                    "expected_version": cart.version,
                    "lines": [
                        {"sku_id": "ANC-02", "quantity": 2},
                        {"sku_id": "MAT-03", "quantity": 1},
                    ],
                }
            )
        service.update_cart_lines.assert_not_awaited()
        gate.reset_mock()
        # Removal is separately authorized and is never blocked by addition gating.
        registry = create_commerce_tools(
            service,
            OWNER,
            [],
            cart,
            user_message="移除耳机",
            authorize_policy_additions=gate,
            authorize_cart_reduction=AsyncMock(return_value=True),
        )
        tool = registry.get_tool_by_name("commerce_update_cart_lines")
        assert tool is not None
        await tool.handler(
            {
                "purchase_id": purchase.purchase_id,
                "expected_version": cart.version,
                "lines": [{"sku_id": "MAT-03", "quantity": 1}],
                "removal_evidence": "移除耳机",
            }
        )
        gate.assert_not_awaited()
        service.update_cart_lines.assert_awaited_once()
    finally:
        await engine.dispose()


async def test_incremental_edit_checks_new_target_but_not_removal():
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
        item = await talk.purchases.port.get_product(OWNER, "ANC-02")
        service = Mock()
        service.status = AsyncMock(return_value=cart)
        service.port.get_product = AsyncMock(return_value=item)
        service.update_cart_lines = AsyncMock(return_value=cart)
        gate = AsyncMock(side_effect=ValidationError("unknown"))
        registry = create_commerce_tools(
            service, OWNER, [], cart, user_message="再加耳机", authorize_policy_additions=gate
        )
        tool = registry.get_tool_by_name("commerce_edit_cart")
        assert tool
        with pytest.raises(ValidationError, match="必要条件"):
            await tool.handler(
                {
                    "purchase_id": purchase.purchase_id,
                    "expected_version": cart.version,
                    "edits": [{"operation": "add", "sku_id": "ANC-02", "quantity": 1}],
                }
            )
        service.update_cart_lines.assert_not_awaited()
        gate.reset_mock()
        registry = create_commerce_tools(
            service,
            OWNER,
            [],
            cart,
            user_message="移除耳机",
            authorize_policy_additions=gate,
            authorize_cart_reduction=AsyncMock(return_value=True),
        )
        tool = registry.get_tool_by_name("commerce_edit_cart")
        assert tool
        await tool.handler(
            {
                "purchase_id": purchase.purchase_id,
                "expected_version": cart.version,
                "edits": [{"operation": "remove", "sku_id": "ANC-02", "quantity": 1}],
                "removal_evidence": "移除耳机",
            }
        )
        gate.assert_not_awaited()
        service.update_cart_lines.assert_awaited_once()
    finally:
        await engine.dispose()


async def test_explicit_replacement_cannot_apply_unknown_policy():
    from app.services.commerce.replace_item_action import apply_replacement, preview_replacement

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
        context = {"fields": {}, "policy_requirement": "拆封能退吗"}
        shown = shown.model_copy(update={"shopping_context": context})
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
        preview = await preview_replacement(
            talk,
            OWNER,
            SESSION_ID,
            cart,
            {
                "message_id": message_id,
                "purchase_id": purchase.purchase_id,
                "version": cart.version,
                "old_sku_id": "ANC-02",
                "new_sku_id": new_sku,
                "quantity": 1,
            },
        )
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
        with pytest.raises(ValidationError, match="必要条件"):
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
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == cart.version
    finally:
        await engine.dispose()


async def test_verified_policy_survives_single_item_preview_and_allows_add(monkeypatch):
    from app.services.chat.persistence import ChatMessagePersister

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        purchase = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        original = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0]
        citation = current_return_citation()
        fact = ItemPolicyEvidence(
            requirement="拆封能退吗",
            status="met",
            source_type="faq",
            source_id=citation["faq_id"],
            version_id=citation["version_id"],
        )
        product = original.model_copy(update={"policy_evidence": [fact]})
        context = {"fields": {}, "policy_requirement": "拆封能退吗"}
        shown = shown.model_copy(
            update={
                "blocks": [CatalogBlock(items=[product])],
                "shopping_context": context,
                "policy_checks": policy_checks([product], "拆封能退吗", [citation]),
            }
        )
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **(session.session_metadata or {}),
                "shopping_context": context,
            }
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="依据",
                message_metadata={
                    "commerce_ui": shown.model_dump(mode="json"),
                    "citations": [citation],
                },
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        monkeypatch.setattr(talk.purchases.port, "get_product", AsyncMock(return_value=product))
        reply = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "试算",
            shopping_action={
                "action": "preview_single",
                "message_id": message_id,
                "purchase_id": purchase.purchase_id,
                "version": purchase.version,
                "sku_id": product.sku_id,
                "quantity": 1,
            },
        )
        assert reply.ui and reply.receipt and reply.ui.policy_checks[0].status == "met"
        assert reply.citations and reply.citations[0]["version_id"] == citation["version_id"]
        updated = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            f"请将方案 1 加入购物车（方案凭据 {reply.receipt.message_id}，版本 {purchase.version}）",
        )
        assert updated.ui and updated.ui.stage == "cart"
        assert updated.ui.policy_checks[0].status == "met"
        quote = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "结算")
        assert quote.ui and quote.ui.stage == "quoted"
        order = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "确认下单")
        assert order.ui and order.ui.stage == "awaiting_payment"
    finally:
        await engine.dispose()


@pytest.mark.parametrize("stage", ["cart", "quoted"])
async def test_required_unknown_blocks_both_plain_checkout_and_order_confirmation(stage):
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        cart = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [CartLineSelection(sku_id="ANC-02", quantity=1)],
            purchase.version,
        )
        current = (
            await talk.purchases.prepare_checkout(OWNER, purchase.purchase_id, cart.version)
            if stage == "quoted"
            else cart
        )
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **(session.session_metadata or {}),
                "shopping_context": {"fields": {}, "policy_requirement": "拆封能退吗"},
            }
            await db.commit()
        traces: list[TraceEvent] = []
        plain = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "结算" if stage == "cart" else "确认下单",
            on_trace=traces.append,
        )
        assert "必要条件" in plain.content
        assert (await talk.purchases.status(OWNER, purchase.purchase_id)).version == current.version
        if stage == "quoted":
            card = current.approval
            assert card
            action = {
                key: getattr(card, key)
                for key in (
                    "action",
                    "purchase_id",
                    "purchase_version",
                    "generation",
                    "quote_hash",
                    "total_minor",
                    "currency",
                )
            }
            clicked = await talk.respond(
                OWNER, SESSION_ID, SESSION_KEY, "确认下单", approval_action=action
            )
            assert "必要条件" in clicked.content
            assert (await talk.purchases.status(OWNER, purchase.purchase_id)).stage == "quoted"
        assert any(event.stage == "cs.policy_gate" and event.status == "error" for event in traces)
    finally:
        await engine.dispose()

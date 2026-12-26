"""Cart edits preserve untouched lines and use refreshed facts for changes."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import (
    CartBlock,
    CartLine,
    CartLineSelection,
    CartSnapshot,
    CatalogBlock,
    CatalogItem,
    CommerceView,
)
from app.services.commerce.bundles import build_bundle_options
from app.services.commerce.cart_changes import CartEdit, calculate_cart_changes
from app.services.commerce.conversation import _same_shopping_needs
from app.services.commerce.tools import create_commerce_tools
from app.services.observability.trace_events import TraceEvent


def product(sku: str, price: int, stock: int = 5, limit: int = 5) -> CatalogItem:
    return CatalogItem(
        product_id=sku,
        sku_id=sku,
        name=sku,
        description="",
        attributes={},
        unit_price_minor=price,
        available_quantity=stock,
        max_order_quantity=limit,
    )


def cart() -> CartSnapshot:
    return CartSnapshot(
        cart_id="cart",
        cart_version=1,
        subtotal_minor=118600,
        lines=[
            CartLine(
                sku_id="SCREEN",
                name="screen",
                attributes={},
                quantity=1,
                unit_price_minor=92100,
                subtotal_minor=92100,
            ),
            CartLine(
                sku_id="KEY",
                name="key",
                attributes={},
                quantity=1,
                unit_price_minor=26500,
                subtotal_minor=26500,
            ),
        ],
    )


def test_replace_one_preserves_other_line_and_calculates_delta():
    current = cart()
    result = calculate_cart_changes(
        current,
        [CartEdit("replace", " screen ", 1, "hdmi")],
        {"SCREEN": product("SCREEN", 92100), "HDMI": product("HDMI", 99400)},
    )
    assert result.before == {"SCREEN": 1, "KEY": 1}
    assert result.after == {"KEY": 1, "HDMI": 1}
    assert (result.before_minor, result.after_minor, result.delta_minor) == (118600, 125900, 7300)
    assert len(current.lines) == 2


def test_replacement_accumulates_an_existing_target_and_checks_total_limit():
    current = cart()
    with pytest.raises(ValidationError):
        calculate_cart_changes(
            current,
            [CartEdit("replace", "SCREEN", 1, "KEY")],
            {"SCREEN": product("SCREEN", 92100), "KEY": product("KEY", 26500, limit=1)},
        )
    assert current.lines[1].quantity == 1


def test_add_and_set_support_canonical_ids():
    result = calculate_cart_changes(
        cart(),
        [CartEdit("add", " key ", 1), CartEdit("set", "SCREEN", 2)],
        {"KEY": product("KEY", 26500), "SCREEN": product("SCREEN", 92100)},
    )
    assert result.after == {"SCREEN": 2, "KEY": 2}


def test_remove_last_item_and_unknown_facts_are_rejected():
    current = CartSnapshot(
        cart_id="x",
        cart_version=1,
        subtotal_minor=100,
        lines=[
            CartLine(
                sku_id="A",
                name="a",
                attributes={},
                quantity=1,
                unit_price_minor=100,
                subtotal_minor=100,
            )
        ],
    )
    with pytest.raises(ValidationError):
        calculate_cart_changes(current, [CartEdit("remove", "A", 1)], {"A": product("A", 100)})
    with pytest.raises(ValidationError):
        calculate_cart_changes(current, [CartEdit("add", "B", 1)], {})


def test_rejects_bool_quantity_and_unavailable_merged_quantity():
    with pytest.raises(ValidationError):
        calculate_cart_changes(
            cart(), [CartEdit("add", "KEY", True)], {"KEY": product("KEY", 26500)}
        )
    with pytest.raises(ValidationError):
        calculate_cart_changes(
            cart(), [CartEdit("add", "KEY", 1)], {"KEY": product("KEY", 26500, stock=1)}
        )


async def test_incremental_tool_replaces_one_and_preserves_unmentioned_item():
    candidate = product("HDMI", 99400)
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart()), CatalogBlock(items=[candidate])],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.port.get_product = AsyncMock(side_effect=[product("SCREEN", 92100), candidate])
    service.update_cart_lines = AsyncMock(return_value=view)
    tool = create_commerce_tools(service, 1, [], view).get_tool_by_name("commerce_edit_cart")
    assert tool is not None
    # Resolve facts independently of set iteration order.
    service.port.get_product.side_effect = lambda _owner, sku: {
        "SCREEN": product("SCREEN", 92100),
        "HDMI": candidate,
    }[sku]
    await tool.handler(
        {
            "purchase_id": "purchase",
            "expected_version": 2,
            "edits": [
                {
                    "operation": "replace",
                    "sku_id": "SCREEN",
                    "quantity": 1,
                    "replacement_sku_id": "HDMI",
                }
            ],
        }
    )
    lines = service.update_cart_lines.await_args.args[2]
    assert {line.sku_id: line.quantity for line in lines} == {"KEY": 1, "HDMI": 1}
    service.update_cart_lines.assert_awaited_once()


async def test_incremental_tool_rejects_stale_and_unshown_items():
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.update_cart_lines = AsyncMock()
    tool = create_commerce_tools(service, 1, [], view).get_tool_by_name("commerce_edit_cart")
    assert tool is not None
    with pytest.raises(ValidationError):
        await tool.handler(
            {
                "purchase_id": "purchase",
                "expected_version": 1,
                "edits": [{"operation": "add", "sku_id": "KEY", "quantity": 1}],
            }
        )
    with pytest.raises(ValidationError):
        await tool.handler(
            {
                "purchase_id": "purchase",
                "expected_version": 2,
                "edits": [{"operation": "add", "sku_id": "HIDDEN", "quantity": 1}],
            }
        )
    service.update_cart_lines.assert_not_awaited()


@pytest.mark.parametrize("message", ["再加一副耳机", "Add another pair of headphones"])
async def test_full_cart_update_cannot_drop_existing_items_on_addition(message):
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.update_cart_lines = AsyncMock(return_value=view)
    tool = create_commerce_tools(service, 1, [], view, user_message=message).get_tool_by_name(
        "commerce_update_cart_lines"
    )
    assert tool
    with pytest.raises(ValidationError):
        await tool.handler(
            {
                "purchase_id": "purchase",
                "expected_version": 2,
                "lines": [{"sku_id": "HEADPHONES", "quantity": 1}],
            }
        )
    service.update_cart_lines.assert_not_awaited()


@pytest.mark.parametrize(
    ("message", "evidence"),
    [
        ("把显示器移除，键盘保留", "把显示器移除"),
        ("Remove the screen and keep the keyboard", "Remove the screen"),
    ],
)
async def test_full_cart_update_can_remove_when_model_cites_current_turn(message, evidence):
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.update_cart_lines = AsyncMock(return_value=view)
    verify = AsyncMock(return_value=True)
    tool = create_commerce_tools(
        service, 1, [], view, user_message=message, authorize_cart_reduction=verify
    ).get_tool_by_name("commerce_update_cart_lines")
    assert tool
    args = {
        "purchase_id": "purchase",
        "expected_version": 2,
        "lines": [{"sku_id": "KEY", "quantity": 1}],
        "removal_evidence": "another turn",
    }
    with pytest.raises(ValidationError):
        await tool.handler(args)
    args["removal_evidence"] = evidence
    await tool.handler(args)
    service.update_cart_lines.assert_awaited_once()
    verify.assert_awaited_once()


@pytest.mark.parametrize(
    ("message", "evidence"),
    [
        ("不要删除显示器，再加键盘", "不要删除显示器"),
        ("Don't remove the screen, add a keyboard", "Don't remove the screen"),
        ("两件都要，不要把原来的去掉", "不要把原来的去掉"),
        ("把键盘减少一件，显示器保留", "把键盘减少一件"),
    ],
)
async def test_quoted_words_do_not_override_semantic_rejection(message, evidence):
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.update_cart_lines = AsyncMock(return_value=view)
    verifier = AsyncMock(return_value=False)
    tool = create_commerce_tools(
        service, 1, [], view, user_message=message, authorize_cart_reduction=verifier
    ).get_tool_by_name("commerce_update_cart_lines")
    assert tool
    with pytest.raises(ValidationError):
        await tool.handler(
            {
                "purchase_id": "purchase",
                "expected_version": 2,
                "lines": [{"sku_id": "KEY", "quantity": 1}],
                "removal_evidence": evidence,
            }
        )
    verifier.assert_awaited_once()
    service.update_cart_lines.assert_not_awaited()


async def test_verifier_unavailable_keeps_existing_cart():
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.update_cart_lines = AsyncMock(return_value=view)
    tool = create_commerce_tools(service, 1, [], view, user_message="移除显示器").get_tool_by_name(
        "commerce_update_cart_lines"
    )
    assert tool
    with pytest.raises(ValidationError):
        await tool.handler(
            {
                "purchase_id": "purchase",
                "expected_version": 2,
                "lines": [{"sku_id": "KEY", "quantity": 1}],
                "removal_evidence": "移除显示器",
            }
        )
    service.update_cart_lines.assert_not_awaited()


async def test_cart_intent_is_kept_when_transaction_gate_stands_down():
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.update_cart_lines = AsyncMock(return_value=view)
    verifier = AsyncMock(return_value=False)
    tool = create_commerce_tools(
        service,
        1,
        [],
        view,
        user_message=None,
        cart_user_message="不要删除显示器",
        authorize_cart_reduction=verifier,
    ).get_tool_by_name("commerce_update_cart_lines")
    assert tool
    with pytest.raises(ValidationError):
        await tool.handler(
            {
                "purchase_id": "purchase",
                "expected_version": 2,
                "lines": [{"sku_id": "KEY", "quantity": 1}],
                "removal_evidence": "不要删除显示器",
            }
        )
    verifier.assert_awaited_once()
    service.update_cart_lines.assert_not_awaited()


async def test_incremental_reduction_fails_closed_if_semantic_verifier_fails():
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.port.get_product = AsyncMock(return_value=product("SCREEN", 92100))
    service.update_cart_lines = AsyncMock()
    verifier = AsyncMock(side_effect=RuntimeError("model unavailable"))
    tool = create_commerce_tools(
        service, 1, [], view, user_message="移除显示器", authorize_cart_reduction=verifier
    ).get_tool_by_name("commerce_edit_cart")
    assert tool
    with pytest.raises(ValidationError):
        await tool.handler(
            {
                "purchase_id": "purchase",
                "expected_version": 2,
                "edits": [{"operation": "remove", "sku_id": "SCREEN", "quantity": 1}],
                "removal_evidence": "移除显示器",
            }
        )
    service.update_cart_lines.assert_not_awaited()


async def test_checkout_refusal_does_not_bypass_cart_reduction_verification(monkeypatch):
    from app.services.llm.base import LLMResponse
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(script=[])
    generate = AsyncMock(
        return_value=LLMResponse(content='{"authorized":false,"reductions":{}}', model="test")
    )
    monkeypatch.setattr(planner, "generate", generate, raising=False)
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    try:
        purchase = await talk.purchases.start(OWNER)
        cart_view = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=1),
                CartLineSelection(sku_id="MAT-03", quantity=1),
            ],
            purchase.version,
        )

        async def refuse_checkout(*_args, **_kwargs):
            raise ValidationError("模拟报价暂不可用")

        monkeypatch.setattr(talk.purchases, "prepare_checkout", refuse_checkout)
        planner.script = [
            (
                "update_cart_lines",
                {
                    "purchase_id": purchase.purchase_id,
                    "expected_version": cart_view.version,
                    "lines": [{"sku_id": "MAT-03", "quantity": 1}],
                    "removal_evidence": "结算",
                },
            ),
            None,
        ]
        traces: list[TraceEvent] = []
        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "结算", on_trace=traces.append)
        saved = await talk.purchases.status(OWNER, purchase.purchase_id)
        lines = next(block.cart.lines for block in saved.blocks if isinstance(block, CartBlock))
        assert {line.sku_id for line in lines} == {"ANC-02", "MAT-03"}
        assert saved.version == cart_view.version
        assert "未能确认" in reply.content and "购物车未变化" in reply.content
        generate.assert_awaited_once()
        assert any(
            event.stage == "cs.cart_intent"
            and event.status == "end"
            and event.detail["authorized"] is False
            for event in traces
        )
    finally:
        await engine.dispose()


def test_bundle_preview_reports_cart_and_budget_scope_without_writes():
    earbud = CartSnapshot(
        cart_id="ear",
        cart_version=1,
        subtotal_minor=21200,
        lines=[
            CartLine(
                sku_id="EAR",
                name="ear",
                attributes={},
                quantity=1,
                unit_price_minor=21200,
                subtotal_minor=21200,
            )
        ],
    )
    products = [product("SCREEN", 92100), product("KEY", 26500)]
    proposals = [
        {
            "label": "office",
            "lines": [{"sku_id": "SCREEN", "quantity": 1}, {"sku_id": "KEY", "quantity": 1}],
        }
    ]
    added = build_bundle_options(
        products, proposals, 120000, cart=earbud, include_cart_preview=True, budget_scope="added"
    )[0]
    whole = build_bundle_options(
        products, proposals, 120000, cart=earbud, include_cart_preview=True, budget_scope="cart"
    )[0]
    assert added.cart_preview and whole.cart_preview
    assert added.cart_preview.after_minor == 139800
    assert added.cart_preview.remaining_minor == 1400
    assert whole.cart_preview.remaining_minor == -19800
    assert added.total_minor == 118600 and added.within_budget
    assert earbud.lines[0].quantity == 1


def test_bundle_preview_checks_merged_quantity_not_only_new_quantity():
    product_a = product("A", 100, stock=2, limit=2)
    current = CartSnapshot(
        cart_id="a",
        cart_version=1,
        subtotal_minor=200,
        lines=[
            CartLine(
                sku_id="A",
                name="a",
                attributes={},
                quantity=2,
                unit_price_minor=100,
                subtotal_minor=200,
            )
        ],
    )
    preview = build_bundle_options(
        [product_a],
        [{"label": "x", "lines": [{"sku_id": "A", "quantity": 1}]}],
        cart=current,
        include_cart_preview=True,
    )[0]
    assert preview.lines[0].orderable
    assert preview.cart_preview and not preview.cart_preview.orderable


def test_office_bundle_budget_and_replace_one_g1_amounts():
    from app.commerce_provider.catalog import VirtualCatalog

    catalog = VirtualCatalog()
    ear, dp, hdmi, keyboard = [catalog.materialize(i) for i in (7172, 4, 90000004, 1024)]
    existing = CartSnapshot(
        cart_id="g1",
        cart_version=1,
        subtotal_minor=ear.unit_price_minor,
        lines=[
            CartLine(
                sku_id=ear.sku_id,
                name=ear.name,
                attributes=ear.attributes,
                quantity=1,
                unit_price_minor=ear.unit_price_minor,
                subtotal_minor=ear.unit_price_minor,
            )
        ],
    )
    proposals = [
        {
            "label": "office",
            "lines": [
                {"sku_id": dp.sku_id, "quantity": 1},
                {"sku_id": keyboard.sku_id, "quantity": 1},
            ],
        }
    ]
    original = build_bundle_options(
        [dp, hdmi, keyboard],
        proposals,
        120000,
        cart=existing,
        include_cart_preview=True,
        budget_scope="added",
    )[0]
    assert original.total_minor == 118600 and original.cart_preview
    assert original.cart_preview.after_minor == 139800
    assert original.cart_preview.remaining_minor == 1400
    replacement = build_bundle_options(
        [dp, hdmi, keyboard],
        [
            {
                "label": "office",
                "lines": [
                    {"sku_id": hdmi.sku_id, "quantity": 1},
                    {"sku_id": keyboard.sku_id, "quantity": 1},
                ],
            }
        ],
        120000,
        cart=existing,
        include_cart_preview=True,
        budget_scope="added",
    )[0]
    assert replacement.total_minor == 125900 and replacement.cart_preview
    assert replacement.cart_preview.after_minor == 147100
    assert replacement.cart_preview.remaining_minor == -5900
    assert replacement.total_minor - original.total_minor == 7300


async def test_bundle_tool_uses_explicit_budget_scope_and_preserves_old_total():
    candidate = product("HDMI", 99400)
    view = CommerceView(
        purchase_id="purchase",
        version=2,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart()), CatalogBlock(items=[candidate])],
    )
    context = {
        "fields": {"budget_scope": {"value": "cart", "source": "explicit", "evidence": "总预算"}}
    }
    views: list[CommerceView] = []
    registry = create_commerce_tools(
        Mock(), 1, views, view, shopping_context_reader=AsyncMock(return_value=context)
    )
    tool = registry.get_tool_by_name("commerce_build_bundles")
    assert tool is not None
    await tool.handler(
        {
            "budget_yuan": 3000,
            "options": [{"label": "屏幕", "lines": [{"sku_id": "HDMI", "quantity": 1}]}],
        }
    )
    result = views[-1]
    preview = result.bundles[0].cart_preview
    assert preview and preview.scope == "cart"
    assert (preview.before_minor, preview.after_minor, preview.remaining_minor) == (
        118600,
        218000,
        82000,
    )
    assert result.bundles[0].total_minor == 99400
    assert not _same_shopping_needs(context, {"fields": {"budget_scope": {"value": "added"}}})


async def test_language_rebuild_reports_delta_only_for_unambiguous_single_line_swap():
    previous_candidates = [product("DP", 92100), product("KEY", 26500)]
    new_candidates = [product("HDMI", 99400), product("KEY", 26500), product("WIRELESS", 28300)]
    previous = build_bundle_options(
        previous_candidates,
        [
            {
                "label": "original",
                "lines": [{"sku_id": "DP", "quantity": 1}, {"sku_id": "KEY", "quantity": 1}],
            }
        ],
        120000,
    )
    current = CommerceView(
        purchase_id="p",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        bundles=previous,
        blocks=[CatalogBlock(items=previous_candidates)],
    )
    base = current.model_copy(
        update={"bundles": [], "blocks": [CatalogBlock(items=new_candidates)]}
    )
    views = [base]
    registry = create_commerce_tools(Mock(), 1, views, current)
    tool = registry.get_tool_by_name("commerce_build_bundles")
    assert tool is not None
    await tool.handler(
        {
            "budget_yuan": 1200,
            "options": [
                {
                    "label": "same keyboard",
                    "lines": [{"sku_id": "HDMI", "quantity": 1}, {"sku_id": "KEY", "quantity": 1}],
                },
                {
                    "label": "both changed",
                    "lines": [
                        {"sku_id": "HDMI", "quantity": 1},
                        {"sku_id": "WIRELESS", "quantity": 1},
                    ],
                },
            ],
        }
    )
    swap, both = views[-1].bundles
    assert (swap.previous_total_minor, swap.replacement_delta_minor) == (118600, 7300)
    assert both.previous_total_minor is None and both.replacement_delta_minor is None


@pytest.mark.parametrize(
    "tool_name,args",
    [
        (
            "commerce_update_cart_lines",
            {"lines": [{"sku_id": "SCREEN", "quantity": 1}, {"sku_id": "KEY", "quantity": 2}]},
        ),
        ("commerce_edit_cart", {"edits": [{"operation": "add", "sku_id": "KEY", "quantity": 1}]}),
    ],
)
async def test_natural_language_cart_writes_respect_same_explicit_budget(tool_name, args):
    view = CommerceView(
        purchase_id="purchase",
        version=1,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CartBlock(cart=cart())],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.port.get_product = AsyncMock(return_value=product("KEY", 26500))
    service.update_cart_lines = AsyncMock(return_value=view)
    fields = {
        "budget": {"value": "1200元", "source": "explicit", "evidence": "1200元"},
        "budget_scope": {"value": "cart", "source": "explicit", "evidence": "整车"},
    }
    context = {"fields": fields, "budget_minor": 120000}
    registry = create_commerce_tools(
        service, 1, [], view, shopping_context_reader=AsyncMock(return_value=context)
    )
    tool = registry.get_tool_by_name(tool_name)
    assert tool is not None
    with pytest.raises(ValidationError, match="超出预算"):
        await tool.handler({"purchase_id": "purchase", "expected_version": 1, **args})
    service.update_cart_lines.assert_not_awaited()

    fields["budget_scope"]["value"] = "added"
    await tool.handler({"purchase_id": "purchase", "expected_version": 1, **args})
    service.update_cart_lines.assert_awaited_once()

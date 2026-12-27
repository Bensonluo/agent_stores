"""A user must choose a product or explicitly delegate a cart addition."""

from datetime import UTC, datetime

import pytest

from app.models.schemas.commerce import CatalogBlock, CatalogItem, CommerceView
from app.services.commerce.cart_intent import CartAdmissionDenied, require_cart_additions


def item(sku: str, name: str, color: str) -> CatalogItem:
    return CatalogItem(
        product_id="model",
        sku_id=sku,
        name=name,
        description="",
        attributes={"color": color},
        unit_price_minor=1000,
        available_quantity=10,
        max_order_quantity=10,
    )


def view(*items: CatalogItem) -> CommerceView:
    return CommerceView(
        purchase_id="purchase",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=list(items))] if items else [],
    )


@pytest.mark.parametrize(
    "latest,prior,after,allowed",
    [
        ("给朋友买橡胶玩具，M号就行，一个40块以内。", False, {"SKU-A": 1}, False),
        ("给他买耳机再加个音箱", False, {"SKU-A": 1, "SKU-B": 1}, False),
        ("我想买两件白色商品，预算100元", True, {"SKU-A": 2}, False),
        ("把尺码改成L号", True, {"SKU-B": 1}, False),
        ("第一款和第二款哪个好？", True, {"SKU-A": 1}, False),
        ("我要第一款两件", True, {"SKU-A": 2}, True),
        ("我要第一款两件", True, {"SKU-B": 2}, False),
        ("白色那款两件", True, {"SKU-A": 2}, True),
        ("白色那款两件", True, {"SKU-B": 2}, False),
        ("我选白色2件", True, {"SKU-A": 2}, True),
        ("黑色两个", True, {"SKU-B": 2}, True),
        ("黑色两个", True, {"SKU-B": 3}, False),
        ("黑色两个", True, {"SKU-A": 2}, False),
        ("只想看看黑色两个", True, {"SKU-B": 2}, False),
        ("黑色两个", False, {"SKU-B": 2}, False),
        ("这款两件", True, {"SKU-A": 2}, False),
        ("把这款加购", True, {"SKU-A": 1, "SKU-B": 1}, False),
        ("帮我挑一款直接加购", False, {"SKU-A": 1}, True),
        ("Please pick one and add it to my cart", False, {"SKU-A": 1}, True),
        ("我要 SKU-A 两个", False, {"SKU-A": 2}, True),
        ("我要 SKU-A 两个", False, {"SKU-B": 2}, False),
        ("白色那款两件，再加一张鼠标垫", True, {"SKU-A": 2, "SKU-C": 1}, True),
        ("帮我看看把这款加入购物车会怎样", True, {"SKU-A": 1}, False),
        ("如果加购还需要确认吗", True, {"SKU-A": 1}, False),
        ("先试算加入购物车后的价格", True, {"SKU-A": 1}, False),
        ("先试算，然后把第一款加购一件", True, {"SKU-A": 1}, True),
        ("先别加购", True, {"SKU-A": 1}, False),
    ],
)
def test_model_cart_addition_admission(latest, prior, after, allowed):
    previous = (
        view(item("SKU-A", "白色商品", "白色"), item("SKU-B", "黑色商品", "黑色"))
        if prior
        else None
    )
    if allowed:
        require_cart_additions(latest, {}, after, prior=previous, target=view())
    else:
        with pytest.raises(CartAdmissionDenied):
            require_cart_additions(latest, {}, after, prior=previous, target=view())


def test_explicit_existing_quantity_edit_is_not_new_shopping_intent():
    require_cart_additions(
        "购物车里的数量改成两件", {"SKU-A": 1}, {"SKU-A": 2}, prior=None, target=view()
    )
    with pytest.raises(CartAdmissionDenied):
        require_cart_additions(
            "我想看看大号的", {"SKU-A": 1}, {"SKU-A": 1, "SKU-B": 1}, prior=None, target=view()
        )
    require_cart_additions("移除旧款", {"SKU-A": 1}, {}, prior=None, target=view())
    require_cart_additions(None, {}, {"SKU-A": 1}, prior=None, target=view())

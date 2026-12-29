"""Check the local basket solver against complete enumeration of small catalogs."""

from collections import Counter
from itertools import product
from random import Random

import pytest

from app.models.schemas.commerce import CatalogItem
from app.services.commerce.basket_planning import Line, Request, select
from app.services.commerce.catalog_constraints import BundleCeiling, CatalogNeed


def _offer(sku, price, shop="a", *, category="keyboard", stock=3, cap=3):
    attrs = {"店铺": "同名店"}
    if shop:
        attrs["商户"] = shop
    return CatalogItem(
        sku_id=sku,
        product_id=sku,
        name=sku,
        category_id=category,
        description="",
        attributes=attrs,
        unit_price_minor=price,
        available_quantity=stock,
        max_order_quantity=cap,
    )


def _line(category="keyboard", count=1, **kwargs):
    return Line(CatalogNeed(category, count, {}), **kwargs)


def _request(*lines, budget=10000, **kwargs):
    return Request(list(lines), BundleCeiling(budget, "added", "新增预算"), **kwargs)


def _keys(plan):
    return [
        tuple(sorted((line["sku_id"], line["quantity"]) for line in option["lines"]))
        for option in plan.options
    ]


def _exhaustive(req, pools):
    """Enumerate per-unit assignments on fixture data without calling solver predicates."""
    units = []
    for index, line in enumerate(req.lines):
        units.extend([index] * line.need.quantity)
    totals = {}
    for rows in product(*(pools[index] for index in units)):
        assignments = list(zip(units, rows, strict=True))
        if not req.split and len({(i, x.sku_id) for i, x in assignments}) > len(pools):
            continue
        if any(
            req.lines[i].limit is not None and x.unit_price_minor > req.lines[i].limit
            for i, x in assignments
        ):
            continue
        shops = {x.attributes["商户"] for x in rows}
        if req.sellers == "same" and len(shops) > 1:
            continue
        if req.sellers == "different" and len(shops) != len(rows):
            continue
        counts = Counter(x.sku_id for x in rows)
        if any(counts[x.sku_id] > min(x.available_quantity, x.max_order_quantity) for x in rows):
            continue
        totals[tuple(sorted(counts.items()))] = sum(x.unit_price_minor for x in rows)
    return totals


@pytest.mark.parametrize("sellers", ["any", "same", "different"])
@pytest.mark.parametrize("split", [False, True])
def test_matches_exhaustive_assignments(sellers, split):
    # At most 5 distinct SKUs, so every top-three combination fits on a single page.
    rng = Random(73)
    for case in range(60):
        items = [
            _offer(
                str(i),
                rng.randint(1, 8) * 50,
                rng.choice("abc"),
                stock=rng.randint(0, 3),
                cap=rng.randint(1, 3),
            )
            for i in range(5)
        ]
        lines = [
            _line(count=rng.choice([1, 1, 2]), limit=rng.choice([None, 250, 400]))
            for _ in range(rng.randint(2, 3))
        ]
        req = _request(*lines, budget=rng.randint(200, 1000), sellers=sellers, split=split)
        pools = [rng.sample(items, rng.randint(2, 4)) for _ in lines]
        totals = _exhaustive(req, pools)
        expected = sorted(x for x in totals.values() if x <= req.ceiling.minor)[:3]
        plan = select(req, pools)
        keys = _keys(plan)
        assert not plan.truncated and plan.minimum == min(totals.values(), default=None), case
        assert len(set(keys)) == len(keys), case
        assert [totals[key] for key in keys] == expected, case
        assert {x.sku_id for x in plan.items} == {sku for key in keys for sku, _ in key}, case


def test_late_cheap_option_and_unit_caps_are_applied_before_projection():
    keyboards = [_offer(f"k{i}", 8000 + i) for i in range(5)] + [_offer("k5", 7000)]
    mice = [_offer("m", 1500, category="mouse"), _offer("over", 1501, category="mouse")]
    lines = [_line(), _line("mouse", count=2, limit=1500)]
    plan = select(_request(*lines), [keyboards, mice])
    assert _keys(plan) == [(("k5", 1), ("m", 2))]
    assert plan.minimum == 10000
    gap = select(_request(*lines, budget=9999), [keyboards, mice])
    assert gap.minimum == 10000 and not gap.options and not gap.items
    capped = select(_request(*lines, budget=20000), [keyboards, mice[1:]])
    assert capped.minimum is None and not capped.options


def test_store_ids_distinguish_equal_labels_and_require_evidence():
    cheap = _offer("cheap", 1, "b")
    same = _offer("same", 20, "a")
    mouse = _offer("m", 10, "a", category="mouse")
    unknown = _offer("missing", 1, None)
    lines = [_line(shop="同名店"), _line("mouse")]
    pools = [[cheap, same, unknown], [mouse]]
    assert select(_request(*lines, sellers="same"), pools).minimum == 30
    assert select(_request(*lines, sellers="different"), pools).minimum == 11
    assert not select(_request(*lines), [[unknown], [mouse]]).options
    for policy in ("same", "different"):
        req = _request(_line(), _line("mouse"), sellers=policy)
        assert not select(req, [[unknown], [mouse]]).options


def test_generated_goods_share_the_demo_store_but_can_pair_with_another_store():
    keyboard = _offer("SKU-00000001", 80, None)
    mouse = _offer("SKU-00000002", 20, None, category="mouse")
    merchant = _offer("SKU-MA", 30, "a", category="mouse")
    pools = [[keyboard], [merchant, mouse]]
    lines = [_line(), _line("mouse")]
    assert select(_request(*lines, sellers="same"), pools).minimum == 100
    assert select(_request(*lines, sellers="different"), pools).minimum == 110


def test_missing_specification_or_category_does_not_satisfy_a_hard_requirement():
    req = _request(Line(CatalogNeed("keyboard", 1, {"颜色": "白色"})), _line("mouse"))
    valid = _offer("k", 40, category="keyboard")
    valid.attributes["颜色"] = "白色"
    wrong = valid.model_copy(update={"sku_id": "bad", "category_id": "mouse"})
    mouse = _offer("m", 20, category="mouse")
    for unavailable in (
        _offer("unknown", 10),
        wrong,
        valid.model_copy(update={"available_quantity": 0}),
    ):
        assert not select(req, [[unavailable], [mouse]]).options
    assert select(req, [[valid], [mouse]]).minimum == 60


@pytest.mark.parametrize(("stock", "cap"), [(1, 3), (3, 1)])
def test_repeated_sku_shares_stock_and_limit_across_rows(stock, cap):
    shared = _offer("k", 100, stock=stock, cap=cap)
    other = _offer("j", 200)
    plan = select(_request(_line(), _line()), [[shared, shared], [shared, other]])
    assert _keys(plan) == [(("j", 1), ("k", 1))]
    assert plan.minimum == 300


@pytest.mark.parametrize("change", [{"unit_price_minor": 120}, {"available_quantity": 0}])
def test_conflicting_snapshots_cannot_supply_an_old_offer(change):
    sku = _offer("k", 100)
    changed = sku.model_copy(update=change)
    mouse = _offer("m", 100, category="mouse")
    plan = select(_request(_line(), _line("mouse")), [[sku, changed], [mouse]])
    assert plan.truncated and plan.minimum is None and not plan.items and not plan.options
    reread = select(_request(_line(), _line()), [[sku], [changed, _offer("j", 150)]])
    assert reread.truncated and not reread.options


def test_existing_cart_reduces_stock_and_spending_allowance():
    pools = [[_offer("k", 100, cap=2), _offer("j", 150)], [_offer("m", 35, category="mouse")]]
    req = _request(_line(count=2), _line("mouse"), budget=350)
    assert select(req, pools).minimum == 235
    gap = select(req, pools, existing={"k": 1}, allowance=334)
    assert gap.minimum == 335 and not gap.options
    plan = select(req, pools, existing={"k": 1}, allowance=335)
    assert _keys(plan) == [(("j", 2), ("m", 1))]
    expensive = _request(_line(count=2), _line("mouse"), budget=234)
    assert not select(expensive, pools, allowance=500).options


def test_split_only_when_authorized_and_five_cards_show_every_selected_sku():
    keyboards = [_offer(f"k{i}", 100 + i, f"s{i}", cap=1) for i in range(6)]
    mice = [_offer(f"m{i}", 20 + i, category="mouse") for i in range(3)]
    lines = [_line(count=4), _line("mouse")]
    pools = [keyboards, mice]
    assert not select(_request(*lines), pools).options
    plan = select(_request(*lines, split=True), pools)
    assert plan.minimum == 426
    assert _keys(plan) == [(("k0", 1), ("k1", 1), ("k2", 1), ("k3", 1), ("m0", 1))]
    assert len(plan.items) == 5
    assert {x.sku_id for x in plan.items} == {"k0", "k1", "k2", "k3", "m0"}

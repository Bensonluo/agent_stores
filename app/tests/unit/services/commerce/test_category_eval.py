"""Validate the catalog cases against the current virtual inventory and vocabulary."""

import json

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.models.schemas.commerce import CatalogFilters
from app.services.commerce.catalog_constraints import (
    constrain_search,
    explicit_price_cap,
    requested_category,
)
from app.tests.e2e.category_eval import CASES, OFFERS, REQUESTS


@pytest.fixture(scope="module")
def catalog():
    return VirtualCatalog()


@pytest.mark.parametrize("request_index", range(len(REQUESTS)), ids=[c[0] for c in CASES])
def test_single_valid_offer_survives_natural_language_filters(request_index, catalog):
    request = REQUESTS[request_index]
    label, message, query, cap, indexes = CASES[request_index]
    categories = catalog.taxonomy().categories
    category = next(c for c in categories if c.category_id == request.category)
    vocabulary = {axis.name: axis.allowed_values for axis in category.attributes}
    assert category.name == query and label == "cat_" + category.category_id
    valid = []
    for i, offer in enumerate(OFFERS):
        if offer[3] != request.category:
            continue
        attrs = json.loads(offer[4])
        assert all(value in vocabulary[key] for key, value in attrs.items())
        if offer[5] <= cap and offer[6] > 0 and attrs == request.expected:
            valid.append(i)
    assert valid == indexes and len(valid) == 1
    cheapest = catalog.search(
        query=query,
        filters=CatalogFilters(),
        sort="price_asc",
        page_size=1,
        page_token=None,
        stock_deltas={},
    )
    assert cheapest.items[0].unit_price_minor > cap
    filters, constraints = constrain_search(category, message, None)
    assert filters.max_price_minor == cap
    assert constraints == request.expected


@pytest.mark.parametrize(
    "message, expected",
    [
        ("价格不能超过230元", 23000),
        ("能不能超过230元？", None),
        ("不能超过230克", None),
        ("香水预算120元。", 12000),
        ("香水预算120元，单瓶不超过100元。", None),
        ("香水预算120元或150元。", None),
        ("香水预算120毫升。", None),
        ("耳机预算120元。", None),
        ("总预算120元。", None),
        ("原来的香水预算120元。", None),
        ("香水预算120元，不对，改成别的。", None),
    ],
)
def test_category_bound_price_cap(message, expected):
    assert explicit_price_cap(message, category_name="香水") == expected


def test_catalog_head_binds_only_complete_attribute_sequence(catalog):
    categories = catalog.taxonomy().categories
    category = next(c for c in categories if c.category_id == "tea_coffee")
    for question in ("有哪些", "有什么", "有没有"):
        message = f"茶叶咖啡里{question}云南的250g咖啡豆？"
        assert requested_category(message, categories) == category
        assert constrain_search(category, message, None)[1] == {
            "产地": "云南",
            "类型": "咖啡豆",
            "规格": "250g",
        }
    for message in (
        "茶叶咖啡里没有云南的250g咖啡豆？",
        "茶叶咖啡里有没有不含云南的250g咖啡豆？",
        "茶叶咖啡里有哪些云南或者进口的咖啡豆？",
        "茶叶咖啡里有哪些云南的咖啡豆研磨机？",
        "茶叶咖啡里有哪些云南的咖啡豆搭配别的礼物？",
        "茶叶咖啡里有哪些非云南的咖啡豆？",
    ):
        assert not constrain_search(category, message, None)[1]

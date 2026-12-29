"""The entire conversation must pass, including earlier turns and scope boundaries."""

from copy import deepcopy

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.config.settings import settings
from app.services.commerce.catalog_constraints import retained_search_scope
from app.tests.e2e import category_eval, dialogue_eval, shopping_eval, transaction_eval
from app.tests.e2e.score_shopping import SUITES, validate_recordings


def test_case_manifest_matches_available_suites():
    for name, cases in (
        ("basic", shopping_eval.CASES),
        ("additional", shopping_eval.HOLDOUT),
        ("categories", category_eval.CASES),
    ):
        assert SUITES[name] == {case[0] for case in cases}
    assert SUITES["dialogues"] == set(dialogue_eval.CASES)
    assert SUITES["transactions"] == set(transaction_eval.CASES)


async def test_dialogue_replay_is_complete_and_isolated(tmp_path):
    rows = []
    old = (settings.SECRET_KEY, settings.GUEST_COOKIE_SECURE, settings.COMMERCE_PROVIDER_URL)
    for label in dialogue_eval.CASES:
        root = tmp_path / label
        root.mkdir()
        row = await dialogue_eval.journey(label, False, root)
        assert row["response"]["metadata"]["final_state"] == row["case"]["expected_state"]
        assert all(t["tools"] == [shopping_eval.SEARCH] for t in row["turns"])
        assert old == (
            settings.SECRET_KEY,
            settings.GUEST_COOKIE_SECURE,
            settings.COMMERCE_PROVIDER_URL,
        )
        rows.append(row)
    name, samples = validate_recordings(rows)
    assert name == "dialogues" and len(samples) == 9
    with pytest.raises(ValueError):
        validate_recordings(rows[:-1])
    with pytest.raises(ValueError):
        validate_recordings([dict(r, live=True) for r in rows])
    short = deepcopy(rows)
    del short[1]["turns"][1]
    with pytest.raises(ValueError):
        validate_recordings(short)
    inconsistent = deepcopy(rows)
    inconsistent[1]["turns"][1]["checks"]["target"] = False
    with pytest.raises(ValueError):
        validate_recordings(inconsistent)


@pytest.fixture(scope="module")
def categories():
    return VirtualCatalog().taxonomy().categories


def test_keep_and_restore_with_branded_noun(categories):
    first, second, last = [x[0] for x in dialogue_eval.CASES["dialog_revision"]]
    cat, attrs, cap = retained_search_scope(second, categories, [first])
    assert cat.category_id == "keyboard"
    assert attrs == {"配列": "87键"} and cap == 13000
    cat, attrs, cap = retained_search_scope(last, categories, [first, second])
    assert attrs == {"颜色": "白色", "配列": "87键"} and cap == 13000


@pytest.mark.parametrize(
    "other",
    [
        "看看鼠标和键盘，预算180元。",
        "给我找一个别的牌子的鼠标，预算180元。",
        "你们店明天开门吗？",
        "我喜欢机械键盘这个词。",
    ],
)
def test_unrelated_turn_stops_carry_forward(other, categories):
    first, second, _ = [x[0] for x in dialogue_eval.CASES["dialog_revision"]]
    scope = retained_search_scope(second, categories, [first, other])
    assert not scope or scope[0].category_id != "keyboard"


def test_switch_does_not_inherit_previous_mouse_budget(categories):
    first, second, last = [x[0] for x in dialogue_eval.CASES["dialog_switch"]]
    cat, attrs, cap = retained_search_scope(last, categories, [first, second])
    assert cat.category_id == "keyboard"
    assert cap == 12000
    assert attrs.get("连接") == "蓝牙"


async def test_brief_switch_skips_only_an_explicitly_dismissed_category(categories):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.services.commerce.guidance import TurnCatalog

    service = SimpleNamespace(
        discover_catalog=AsyncMock(return_value=SimpleNamespace(categories=categories))
    )
    turn = TurnCatalog(service, 42)
    query = dialogue_eval.CASES["dialog_switch"][1][0]
    assert (await turn.brief(query))["category_id"] == "keyboard"
    assert await turn.brief("看看鼠标和机械键盘，预算120元。") is None
    assert service.discover_catalog.await_count == 1

"""describe() renders every stage the purchase state machine can reach.

Live (2026-11-30): the first refund that ever succeeded on the deployed site
answered with a 500 — ``describe()`` indexes a per-stage guidance table, and
that table had no "refunded" entry. ``CommerceStage`` had listed it all
along; the gap stayed invisible because no refund could reach the stage
until the provider's CHECK constraint was fixed. The table is now pinned to
the type: a stage added to one and not the other fails here, not live.
"""

import inspect
from datetime import UTC, datetime
from typing import get_args

import pytest

from app.models.schemas.commerce import (
    CartLineSelection,
    CommerceBlock,
    CommerceStage,
    CommerceView,
    PaymentBlock,
)
from app.services.commerce.conversation import describe
from app.tests.unit.services.commerce.test_purchase_workflow import shop as shop

PURCHASE = "11111111-1111-4111-8111-111111111111"


def _view(stage: CommerceStage, *blocks: CommerceBlock) -> CommerceView:
    return CommerceView(
        purchase_id=PURCHASE,
        version=7,
        stage=stage,
        snapshot_at=datetime(2026, 11, 30, tzinfo=UTC),
        blocks=list(blocks),
    )


@pytest.mark.parametrize("stage", sorted(get_args(CommerceStage)))
@pytest.mark.parametrize("english", [False, True])
def test_describe_renders_every_stage(stage: CommerceStage, english: bool) -> None:
    """Every CommerceStage, in both scripts, renders without raising and
    carries the provider-facts notice. This is the pin: a stage in the type
    but not in the guidance table fails here."""
    text = describe(_view(stage), english=english)
    assert text
    assert "虚拟商城API" in text or "virtual storefront API" in text


async def test_refunded_stage_states_the_refund(shop) -> None:
    """The regression itself, on a view the service really produced: a
    refunded purchase names the refund in its guidance and shows the payment
    as refunded, not 'unconfirmed' — in both scripts."""
    view = await _refunded_view(shop)
    zh = describe(view)
    assert "已全额退款" in zh
    assert "已退款" in zh and "结果待核实" not in zh
    en = describe(view, english=True)
    assert "refunded in full" in en
    assert "refunded" in en and "unconfirmed" not in en


def test_unknown_payment_status_still_reads_unconfirmed() -> None:
    """The fallback is untouched: a status outside the known set still reads
    as unconfirmed rather than guessing."""
    payment = PaymentBlock(
        order_id="o_1", payment_id="pay_1", status="something_new", total_minor=4200
    )
    assert "结果待核实" in describe(_view("paid", payment))


def test_the_guidance_table_covers_the_type_statically() -> None:
    """Belt to the parametrized test's braces: read the table out of the
    source so a stage missing from BOTH the type and the table — or present
    in the type and absent from the table — is caught by name."""
    source = inspect.getsource(describe)
    for stage in get_args(CommerceStage):
        assert f'"{stage}"' in source, f"describe() has no guidance for {stage!r}"


async def _refunded_view(shop) -> CommerceView:
    """Drive a purchase to paid and refund it: the view is the service's own."""
    service, _port, _maker, _clock = shop
    view = await service.start(1)
    view = await service.update_cart_lines(
        1, view.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=1)], view.version
    )
    view = await service.prepare_checkout(1, view.purchase_id, view.version)
    view = await service.commit_checkout(1, view.purchase_id, view.version)
    view = await service.mock_pay(1, view.purchase_id, view.version)
    assert view.stage == "paid"
    refunded = await service.refund(1, view.purchase_id, view.version)
    assert isinstance(refunded, CommerceView)
    assert refunded.stage == "refunded"
    return refunded


async def test_the_live_500_path_renders_after_a_real_refund(shop) -> None:
    """The exact path the live 500 took: paid → refund → describe(). Before
    the fix this raised KeyError('refunded') AFTER the refund had committed,
    so the visitor saw an error for a refund that had in fact succeeded."""
    refunded = await _refunded_view(shop)
    payment = next(b for b in refunded.blocks if isinstance(b, PaymentBlock))
    assert payment.status == "refunded"
    text = describe(refunded)
    assert "已全额退款" in text and "已退款" in text

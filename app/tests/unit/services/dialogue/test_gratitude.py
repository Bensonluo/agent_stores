"""Finite social closings do not acquire transaction intent."""

import pytest

from app.services.dialogue.multi_intent import gratitude_only


@pytest.mark.parametrize(
    "text",
    ["谢谢你", "好的，谢谢啦", "好嘞，谢谢啦，thanks～", "Thank you very much", "Okay, thanks!"],
)
def test_complete_gratitude(text: str) -> None:
    assert gratitude_only(text)


@pytest.mark.parametrize(
    "text",
    [
        "谢谢，可以退款吗？",
        "谢谢，确认",
        "好的",
        "thanks, please place the order",
        "thanks?",
        "no thanks",
    ],
)
def test_other_requests_are_not_gratitude_only(text: str) -> None:
    assert not gratitude_only(text)

"""A semantic verifier must approve every exact decrease, or nothing changes."""

import json
from unittest.mock import AsyncMock

import pytest

from app.services.commerce.cart_intent import verify_cart_reduction
from app.services.llm.base import LLMResponse


@pytest.mark.parametrize(
    ("message", "content", "expected"),
    [
        ("别删显示器，把键盘减一件", '{"authorized":false,"reductions":{}}', False),
        ("Don\u0027t remove the screen", '{"authorized":false,"reductions":{}}', False),
        ("移除显示器", '{"authorized":true,"reductions":{"SCREEN":0}}', True),
        ("Remove the screen", '{"authorized":true,"reductions":{"SCREEN":0}}', True),
        ("移除显示器", '{"authorized":true,"reductions":{"KEY":0}}', False),
        ("移除显示器", '{"authorized":true,"reductions":{"SCREEN":true}}', False),
        ("移除显示器", "not valid JSON", False),
    ],
)
async def test_verifier_requires_exact_reductions_and_strict_response(message, content, expected):
    provider = AsyncMock()
    provider.generate.return_value = LLMResponse(content=content, model="test")
    result = await verify_cart_reduction(
        provider,
        message,
        [],
        {"SCREEN": "显示器", "KEY": "键盘"},
        {"SCREEN": 1, "KEY": 1},
        {"KEY": 1},
    )
    assert result is expected
    payload = json.loads(provider.generate.await_args.args[0][1].content)
    assert payload["latest_user_message"] == message
    assert payload["proposed_after"] == {"KEY": 1}


async def test_model_failure_does_not_authorize_reduction():
    provider = AsyncMock()
    provider.generate.side_effect = RuntimeError("unavailable")
    assert not await verify_cart_reduction(provider, "remove A", [], {}, {"A": 2}, {"A": 1})

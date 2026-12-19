"""A single guest journey crosses shopping, payment and post-sale services.

Model tool choices are scripted, while HTTP, persistence and business writes
run through the real local application and simulated provider.
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from app.models.database.commerce import MockCommerceObject
from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _chat,
    _counts,
    _operations,
    _scope,
    _status,
    _stream_parse,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_conversations import visitors as visitors
from app.tests.evaluation.test_human_conversation import case as case


@pytest.mark.parametrize("stream", [False, True])
async def test_guest_office_bundle_checkout_and_refund_continuity(shop: Any, monkeypatch: Any, stream: bool) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    scope = _scope(browser)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(select(ChatSession.user_id).where(ChatSession.id == scope['session_id']))

    # Fixed test-only provider facts matching the product-review scenario.
    await shop.port._seed()
    async with shop.port.sessions() as db, db.begin():
        for sku, price in [('ANC-02', 21200), ('MON-01', 92100), ('MON-02', 99400), ('KEY-01', 26500), ('KEY-02', 28300)]:
            row = await db.get(MockCommerceObject, 'stock:' + sku)
            assert row is not None
            row.payload = {**row.payload, 'unit_price_minor': price, 'available_quantity': 10}

    current = await shop.service.start(owner)
    current = await shop.service.update_cart_lines(owner, current.purchase_id, [CartLineSelection(sku_id='ANC-02', quantity=1)], current.version)
    assert current.stage == 'cart'

    # Script only semantic decisions. Run every budget, scope and replacement
    # through real provider calculations and the same guest HTTP session.
    async def propose(text: str, budget: int, scenario: str, monitor: str, keyboard: str,
                      changes: list[dict[str, str]]) -> dict[str, Any]:
        shop.provider.plans.extend([
            {'tool': 'update_shopping_context', 'arguments': {'changes': changes}},
            {'tool': 'search_products', 'arguments': {'query': '显示器'}},
            {'tool': 'search_products', 'arguments': {'query': '键盘'}},
            {'tool': 'build_bundles', 'arguments': {'budget_yuan': budget, 'options': [
                {'label': scenario, 'lines': [{'sku_id': monitor, 'quantity': 1}, {'sku_id': keyboard, 'quantity': 1}]},
            ]}}, None,
        ])
        reply = await _chat(client, browser, text, stream=stream)
        payload, _ = _turn_payload(reply, stream=stream)
        view = _ui(payload)
        assert view['bundles'], payload
        # All of these turns are read-only previews with only the original
        # headphones in the cart, irrespective of the budget calculation.
        cart = next(block['cart'] for block in view['blocks'] if block['type'] == 'cart')
        assert [(line['sku_id'], line['quantity']) for line in cart['lines']] == [('ANC-02', 1)]
        assert view['version'] == current.version
        return payload

    def field(key: str, value: str, evidence: str) -> dict[str, str]:
        return {'key': key, 'value': value, 'source': 'explicit', 'evidence': evidence}

    initial = await propose('新增显示器和键盘预算1200元', 1200, '办公组合', 'MON-01', 'KEY-01',
                            [field('budget', '1200', '1200'), field('budget_scope', 'added', '新增')])
    first = _ui(initial)['bundles'][0]
    assert first['total_minor'] == 118600
    assert first['cart_preview']['scope'] == 'added'
    assert first['cart_preview']['before_minor'] == 21200
    assert first['cart_preview']['after_minor'] == 139800
    assert first['cart_preview']['remaining_minor'] == 1400
    whole = await propose('预算包含整车', 1200, '办公组合', 'MON-01', 'KEY-01',
                          [field('budget_scope', 'cart', '整车')])
    assert _ui(whole)['bundles'][0]['cart_preview']['remaining_minor'] == -19800
    old = f"请将方案 1 加入购物车（方案凭据 {initial['message_id']}，版本 {current.version}）"
    blocked = await _chat(client, browser, old, stream=stream)
    assert _ui(_turn_payload(blocked, stream=stream)[0])['version'] == current.version
    wireless = await propose('只算新增商品，换无线键盘', 1200, '无线方案', 'MON-01', 'KEY-02',
                             [field('budget_scope', 'added', '新增')])
    assert _ui(wireless)['bundles'][0]['total_minor'] == 120400
    assert _ui(wireless)['bundles'][0]['cart_preview']['remaining_minor'] == -400
    restored = await propose('换回原有线键盘', 1200, '办公组合', 'MON-01', 'KEY-01', [])
    assert _ui(restored)['bundles'][0]['total_minor'] == 118600
    hdmi = await propose('电脑只有 HDMI，键盘别换', 1200, 'HDMI 组合', 'MON-02', 'KEY-01',
                         [field('must_have', 'HDMI', 'HDMI')])
    assert _ui(hdmi)['bundles'][0]['total_minor'] == 125900
    assert _ui(hdmi)['bundles'][0]['cart_preview']['remaining_minor'] == -5900
    assert _ui(hdmi)['bundles'][0]['previous_total_minor'] == 118600
    assert _ui(hdmi)['bundles'][0]['replacement_delta_minor'] == 7300
    preview_payload = await propose('把新增预算提高到1300元', 1300, 'HDMI 组合', 'MON-02', 'KEY-01',
                                    [field('budget', '1300', '1300')])
    bundle = _ui(preview_payload)['bundles'][0]
    assert bundle['total_minor'] == 125900
    assert bundle['cart_preview']['after_minor'] == 147100
    assert bundle['cart_preview']['remaining_minor'] == 4100

    async def answer_policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return '无理由退货运费由顾客承担。', []

    monkeypatch.setattr(shop.browsers.case.chat, 'answer_policy_question', answer_policy)
    # Route a mixed inquiry through the actual guest endpoint, using a scripted
    # semantic decision. The policy callback is a bounded, read-only fixture.
    original_router = shop.provider.generate
    async def mixed_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=json.dumps({'route': 'mixed', 'confidence': 0.99, 'reason': 'test',
            'policy_question': '退货运费谁承担', 'policy_relation': 'general'}, ensure_ascii=False), model='test')
    monkeypatch.setattr(shop.provider, 'generate', mixed_router)
    policy_response = await _chat(client, browser, '继续考虑刚才的组合，退货运费谁承担', stream=stream)
    policy_payload, policy_content = _turn_payload(policy_response, stream=stream)
    assert '运费' in policy_content
    monkeypatch.setattr(shop.provider, 'generate', original_router)
    resumed = _ui(policy_payload)
    assert resumed['bundles'][0]['total_minor'] == 125900
    assert not resumed['bundles_stale']

    msg = f"请将方案 1 加入购物车（方案凭据 {policy_payload['message_id']}，版本 {resumed['version']}）"
    added = await _chat(client, browser, msg, stream=stream)
    assert added.status_code == 200, added.text
    added_payload, _ = _turn_payload(added, stream=stream)
    cart = _ui(added_payload)
    lines = next(block['cart']['lines'] for block in cart['blocks'] if block['type'] == 'cart')
    assert {line['sku_id']: line['quantity'] for line in lines} == {'ANC-02': 1, 'MON-02': 1, 'KEY-01': 1}
    old = await _chat(client, browser, msg, stream=stream)
    old_payload, old_content = _turn_payload(old, stream=stream)
    assert '变化' in old_content
    assert _ui(old_payload)['version'] == cart['version']
    quote_response = await _chat(client, browser, '结算', stream=stream)
    quote = _ui(_turn_payload(quote_response, stream=stream)[0])
    assert quote['approval']['total_minor'] == 147100

    fields = ('action', 'purchase_id', 'purchase_version', 'generation', 'quote_hash', 'total_minor', 'currency')
    async def confirm(view: dict[str, Any]) -> dict[str, Any]:
        response = await client.post('/api/v1/guest/chat' + ('/stream' if stream else ''), headers=_BROWSER, json={**scope, 'message': '确认', 'include_completion': True, 'approval_action': {key: view['approval'][key] for key in fields}})
        assert response.status_code == 200, response.text
        return _ui(_turn_payload(response, stream=stream)[0])

    ordered = await confirm(quote)
    assert ordered['stage'] == 'awaiting_payment'
    paid = await confirm(ordered)
    assert paid['stage'] == 'paid'
    assert _ui((await _status(client, browser, paid['purchase_id'])).json())['stage'] == 'paid'
    assert await _counts(shop) == {'order': 1, 'payment': 1}

    async def assistance(action: str) -> str:
        response = await client.post('/api/v1/guest/chat' + ('/stream' if stream else ''), headers=_BROWSER, json={**scope, 'message': '查询售后', 'include_completion': True, 'order_action': {'action': action, 'purchase_id': paid['purchase_id']}})
        assert response.status_code == 200, response.text
        return _turn_payload(response, stream=stream)[1]

    async def partial_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=json.dumps({'route': 'shopping', 'confidence': 0.99, 'reason': 'test', 'refund_scope': 'partial'}), model='test')
    monkeypatch.setattr(shop.provider, 'generate', partial_router)
    shop.provider.plans.extend([{'tool': 'refund_order', 'arguments': {'purchase_id': paid['purchase_id'], 'refund_scope': 'partial'}}, None])
    partial = await _chat(client, browser, '只退键盘', stream=stream)
    assert '仅支持整单' in _turn_payload(partial, stream=stream)[1]
    assert await shop.conversation.refund_confirmations.load(owner, scope['session_id']) is None
    assert await _operations(shop, 'refund') == 0
    monkeypatch.setattr(shop.provider, 'generate', original_router)

    staged = await assistance('request_full_refund')
    assert '确认退款' in staged
    assert await _operations(shop, 'refund') == 0
    assert '运费' in await assistance('view_return_policy')
    cancelled = await _chat(client, browser, '取消', stream=stream)
    assert _ui(_turn_payload(cancelled, stream=stream)[0])['stage'] == 'paid'
    assert await _operations(shop, 'refund') == 0
    await assistance('request_full_refund')
    refunded = await _chat(client, browser, '确认退款', stream=stream)
    assert _ui(_turn_payload(refunded, stream=stream)[0])['stage'] == 'refunded'
    await _chat(client, browser, '确认退款', stream=stream)
    assert await _operations(shop, 'refund') == 1


@pytest.mark.skipif(os.getenv('RUN_COMMERCE_BRIDGE') != '1', reason='opt-in React to ASGI journey')
@pytest.mark.parametrize('language', ['zh', 'en'])
async def test_react_guest_product_journey(shop: Any, monkeypatch: Any, tmp_path: Path, language: str) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    scope = _scope(browser)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(select(ChatSession.user_id).where(ChatSession.id == scope['session_id']))
    await shop.port._seed()
    async with shop.port.sessions() as db, db.begin():
        for sku, price in [('ANC-02', 21200), ('MON-01', 92100), ('MON-02', 99400), ('KEY-01', 26500)]:
            row = await db.get(MockCommerceObject, 'stock:' + sku)
            assert row is not None
            row.payload = {**row.payload, 'unit_price_minor': price, 'available_quantity': 10}
    current = await shop.service.start(owner)
    await shop.service.update_cart_lines(owner, current.purchase_id, [CartLineSelection(sku_id='ANC-02', quantity=1)], current.version)
    shop.provider.plans.extend([
        {'tool': 'update_shopping_context', 'arguments': {'changes': [
            {'key': 'budget', 'value': '1300', 'source': 'explicit', 'evidence': '1300'},
            {'key': 'budget_scope', 'value': 'added', 'source': 'explicit', 'evidence': 'adding' if language == 'en' else '新增'},
        ]}},
        {'tool': 'search_products', 'arguments': {'query': '显示器'}},
        {'tool': 'search_products', 'arguments': {'query': '键盘'}},
        {'tool': 'build_bundles', 'arguments': {'budget_yuan': 1300, 'options': [
            {'label': '办公组合', 'lines': [{'sku_id': 'MON-01', 'quantity': 1}, {'sku_id': 'KEY-01', 'quantity': 1}]},
        ]}}, None,
    ])
    (tmp_path / 'fixture.json').write_text(json.dumps({'visitor': browser, 'scope': scope}, ensure_ascii=False))
    async def answer_policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return ('The customer pays return shipping.' if language == 'en' else '无理由退货运费由顾客承担。'), []
    monkeypatch.setattr(shop.browsers.case.chat, 'answer_policy_question', answer_policy)
    original_router = shop.provider.generate
    async def mixed_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=json.dumps({'route': 'mixed', 'confidence': 0.99, 'reason': 'test', 'policy_question': '退货运费谁承担', 'policy_relation': 'general'}, ensure_ascii=False), model='test')
    async def partial_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=json.dumps({'route': 'shopping', 'confidence': 0.99, 'reason': 'test', 'refund_scope': 'partial'}), model='test')
    root = Path(__file__).resolve().parents[3]
    frontend = root.parent / 'portfolio-fe' if os.getenv('COMMERCE_BRIDGE_PORTFOLIO') == '1' else root / 'frontend'
    env = {**os.environ, 'COMMERCE_BRIDGE_DIR': str(tmp_path), 'COMMERCE_BRIDGE_LANG': language}
    process = await asyncio.create_subprocess_exec(str(frontend / 'node_modules/.bin/jest'), '--watchman=false', '--runInBand', '--runTestsByPath', 'components/__tests__/product-journey-bridge.test.tsx', cwd=frontend, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    requests: list[dict[str, Any]] = []
    try:
        for index in range(18):
            request_path = tmp_path / f'journey-request-{index}.json'
            async with asyncio.timeout(20):
                while not request_path.exists():
                    if process.returncode is not None:
                        output, _ = await process.communicate()
                        pytest.fail(f'React journey stopped at {index}: {output.decode()}')
                    await asyncio.sleep(0.02)
            request = json.loads(request_path.read_text())
            requests.append(request)
            if index == 2:
                monkeypatch.setattr(shop.provider, 'generate', mixed_router)
            elif index == 3:
                monkeypatch.setattr(shop.provider, 'generate', original_router)
            elif index == 8:
                monkeypatch.setattr(shop.provider, 'generate', partial_router)
                shop.provider.plans.extend([{'tool': 'refund_order', 'arguments': {'purchase_id': current.purchase_id, 'refund_scope': 'partial'}}, None])
            elif index == 9:
                monkeypatch.setattr(shop.provider, 'generate', original_router)
            if request['body'] is None:
                response = await client.get(request['url'], headers=_BROWSER)
                result = {'stream': False, 'body': response.json()}
                assert _ui(result['body'])['purchase_id'] == current.purchase_id
                assert _ui(result['body'])['stage'] == 'paid'
            else:
                response = await client.post(request['url'], headers=_BROWSER, json=request['body'])
                result = {'stream': True, 'body': response.text}
            assert response.status_code == 200, response.text
            if result['stream']:
                content, receipts, traces = _stream_parse(response.text)
                assert len(receipts) == 1
                view = _ui(receipts[0])
                if index == 0:
                    assert view['shopping_context']['fields']['budget_scope']['value'] == 'added'
                    assert view['bundles'][0]['total_minor'] == 118600
                    assert view['bundles'][0]['cart_preview']['before_minor'] == 21200
                    assert view['bundles'][0]['cart_preview']['after_minor'] == 139800
                    assert view['bundles'][0]['cart_preview']['remaining_minor'] == 11400
                if index == 1:
                    assert view['bundles'][0]['previous_total_minor'] == 118600
                    assert view['bundles'][0]['replacement_delta_minor'] == 7300
                    assert view['bundles'][0]['cart_preview']['after_minor'] == 147100
                    assert view['bundles'][0]['cart_preview']['scope'] == 'added'
                    assert view['bundles'][0]['cart_preview']['remaining_minor'] == 4100
                if index == 2:
                    assert ('return shipping' if language == 'en' else '运费') in content
                    assert view['bundles'][0]['total_minor'] == 125900
                if index == 3:
                    lines = next(b['cart']['lines'] for b in view['blocks'] if b['type'] == 'cart')
                    assert {line['sku_id']: line['quantity'] for line in lines} == {'ANC-02': 1, 'MON-02': 1, 'KEY-01': 1}
                if index == 4:
                    assert view['approval']['total_minor'] == 147100
                if index in (5, 6):
                    assert view['stage'] == ('awaiting_payment' if index == 5 else 'paid')
                    assert any(t['stage'] == 'cs.confirm' and t['status'] == 'end' for t in traces)
                if index == 6:
                    assert await _counts(shop) == {'order': 1, 'payment': 1}
                    result = {'stream': True, 'body': 'data: processing\n\n'}
                if index in (8, 10, 12, 13, 15):
                    assert view['purchase_id'] == current.purchase_id and view['stage'] == 'paid'
                    assert await _operations(shop, 'refund') == 0
                if index == 8:
                    assert await shop.conversation.refund_confirmations.load(owner, scope['session_id']) is None
                if index == 12:
                    assert ('return shipping' if language == 'en' else '运费') in content
                if index == 16:
                    assert view['stage'] == 'refunded'
                if index == 17:
                    assert await _operations(shop, 'refund') == 1
            (tmp_path / f'journey-response-{index}.json').write_text(json.dumps(result, ensure_ascii=False))
        output, _ = await asyncio.wait_for(process.communicate(), 20)
        assert process.returncode == 0, output.decode()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert requests[1]['body']['shopping_action']['action'] == 'preview_bundle_replacement'
    assert requests[3]['body']['shopping_action']['action'] == 'add_bundle'
    assert requests[5]['body']['approval_action']['action'] == 'confirm_order'
    assert requests[6]['body']['approval_action']['action'] == 'confirm_payment'
    assert requests[7]['body'] is None and current.purchase_id in requests[7]['url']
    assert requests[10]['body']['order_action']['purchase_id'] == current.purchase_id
    assert requests[12]['body']['order_action']['action'] == 'view_return_policy'
    assert await _counts(shop) == {'order': 1, 'payment': 1}
    assert await _operations(shop, 'refund') == 1

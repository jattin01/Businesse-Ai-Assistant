"""A product chosen for "'X' — kaunsa product?" is merged in code and stays chosen."""
from __future__ import annotations

import pytest

from app.services import chat_service
from app.services.chat_service import _keep_resolved_products, _resolve_product_pick

_CATALOG = {"1060 basmati rice": 120}


async def _fake_matches(db, user_id, name, top_k=5):
    if name in _CATALOG:
        return {"top_match_confidence": 0.95,
                "matches": [{"product_name": name, "last_sale_price": _CATALOG[name]}]}
    return {"top_match_confidence": 0.5, "matches": [{"product_name": "zeeba basmati"}]}


def _pending():
    return {
        "assistant_question": "'basmati rice' — kaunsa product? Neeche se chuniye ya naam likhiye.",
        "full_ai_response": {"transactions": [{
            "type": "sale", "customer_name": "Ram", "amount_paid": 300,
            "items": [{"name": "basmati rice", "quantity": 2, "unit": "kg", "price_source": "ambiguous"}],
        }]},
    }


@pytest.mark.asyncio
async def test_tapped_option_replaces_the_item(monkeypatch):
    monkeypatch.setattr(chat_service.inventory_service, "find_product_catalog_matches", _fake_matches)
    parsed = await _resolve_product_pick(None, 1, "1060 basmati rice", _pending())
    item = parsed["transactions"][0]["items"][0]
    assert (item["name"], item["rate_per_unit"], item["subtotal"]) == ("1060 basmati rice", 120.0, 240.0)
    assert parsed["transactions"][0]["amount_paid"] == 300
    assert parsed["__resolved"] == {"basmati rice": "1060 basmati rice"}


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["Shyam ne 2 kg rice liya", "pta nhi", "zeeba"])
async def test_other_answers_go_to_the_ai(monkeypatch, message):
    monkeypatch.setattr(chat_service.inventory_service, "find_product_catalog_matches", _fake_matches)
    assert await _resolve_product_pick(None, 1, message, _pending()) is None


def test_picked_product_survives_a_rebuilt_sale():
    pending = {"full_ai_response": {
        "transactions": [{"type": "sale", "customer_name": "Ram"}],
        "__resolved": {"basmati rice": "1060 basmati rice"},
    }}
    parsed = {"transactions": [{"type": "sale", "customer_name": "Ram",
                                "items": [{"name": "basmati rice", "quantity": 2}]}]}
    _keep_resolved_products(parsed, pending)
    assert parsed["transactions"][0]["items"][0]["name"] == "1060 basmati rice"

    other = {"transactions": [{"type": "sale", "customer_name": "Shyam",
                               "items": [{"name": "basmati rice", "quantity": 2}]}]}
    _keep_resolved_products(other, pending)
    assert other["transactions"][0]["items"][0]["name"] == "basmati rice"


@pytest.mark.parametrize("spoken, cleaned", [
    ("[साँस लेने की आवाज़] अ, आकाश ने, अ, 1 kg बासमती rice", "आकाश ने, 1 kg बासमती rice"),
    ("[अधिसूचना की आवाज़] अनुज ने अभी दो किलो brown rice लिया", "अनुज ने अभी दो किलो brown rice लिया"),
    ("[Musik]", ""),
    ("umm Pappu ne na 500 rupay", "Pappu ne na 500 rupay"),
    ("अमित ने आटा लिया", "अमित ने आटा लिया"),
])
def test_voice_noise_is_removed(spoken, cleaned):
    assert chat_service._strip_voice_noise(spoken) == cleaned

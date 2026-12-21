"""A shop's own picks: when they are used without asking, and how they fade."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import alias_service, chat_service


def _rows(*pairs):
    return [(SimpleNamespace(hits=h), SimpleNamespace(product_name=n)) for n, h in pairs]


@pytest.mark.parametrize("pairs, expected", [
    ([], None),
    ([("1060 basmati rice", 1)], None),                                   # picked once: ask, but list it first
    ([("1060 basmati rice", 2)], "1060 basmati rice"),                     # picked twice: use it
    ([("1060 basmati rice", 3), ("zeeba super basmati", 2)], None),        # habit not clear yet
    ([("1060 basmati rice", 4), ("zeeba super basmati", 2)], "1060 basmati rice"),
])
async def test_learned_product_threshold(monkeypatch, pairs, expected):
    async def ranked(db, user_id, said):
        return _rows(*pairs)
    monkeypatch.setattr(alias_service, "_ranked", ranked)
    assert await alias_service.learned_product(None, 1, "basmati rice") == expected


async def test_confirm_feedback_rewards_kept_and_penalises_replaced(monkeypatch):
    calls = []

    async def bump(db, user_id, said, product, delta):
        calls.append((said, product, delta))
    monkeypatch.setattr(alias_service, "_bump", bump)
    tx = {
        "items": [{"name": "1060 Basmati Rice"}, {"name": "brown rice"}],
        "__learned": [
            {"said": "basmati rice", "product": "1060 basmati rice"},
            {"said": "chawal", "product": "miniket rice"},   # shopkeeper changed it in the draft
        ],
    }
    await alias_service.confirm_feedback(None, 1, tx)
    assert calls == [("basmati rice", "1060 basmati rice", 1), ("chawal", "miniket rice", -2)]


async def test_learned_pick_makes_the_item_found(monkeypatch):
    async def learned(db, user_id, said):
        return "1060 basmati rice" if said == "basmati rice" else None

    async def matches(db, user_id, name, top_k=5):
        if name == "1060 basmati rice":
            return {"top_match_confidence": 1.0,
                    "matches": [{"product_name": "1060 basmati rice", "last_sale_price": 120}]}
        return {"top_match_confidence": 0.6,
                "matches": [{"product_name": "zeeba super basmati"}, {"product_name": "1060 basmati rice"}]}

    monkeypatch.setattr(alias_service, "learned_product", learned)
    monkeypatch.setattr(chat_service.inventory_service, "find_product_catalog_matches", matches)
    statuses = await chat_service._validate_sale_items(
        None, 1, [{"name": "basmati rice", "quantity": 2, "unit": "kg"}],
    )
    item, status, catalog = statuses[0]
    assert status == "found" and item["learned_from"] == "basmati rice"
    priced = chat_service._apply_db_prices({"type": "sale", "amount_paid": 0, "items": [item]}, statuses)
    assert priced["items"][0]["name"] == "1060 basmati rice" and priced["items"][0]["subtotal"] == 240
    assert priced["__learned"] == [{"said": "basmati rice", "product": "1060 basmati rice"}]
    assert "(pichhli baar wala)" in chat_service._build_order_summary(priced)

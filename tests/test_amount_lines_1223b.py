"""Replays of the evening of 2026-12-23 (#1945–#1952): line ends, a comma after
"का", a quantity said with an amount, rice shown in kg, and no needless
rate/quantity question."""
from __future__ import annotations

import pytest

from app.services import chat_service
from app.services.ai_service import _apply_message_rules, _preprocess, _said_amount_segments
from app.services.chat_service import (
    _apply_db_prices,
    _build_order_summary,
    _item_unit,
    _product_question_already_answered,
    _quantity_question,
)


def _found(item, rate, unit="piece"):
    return (item, "found", {"matches": [{"product_name": item["name"], "last_sale_price": rate, "unit": unit}]})


def test_amount_stops_at_end_of_line():
    # #1949: the Rs450 of kali mirch rice went onto "2 kg brown rice" (4.5 kg, total Rs1150).
    message = ("250 रुपये का Basmati rice लिया। 450 रुपये का Bas-- उम्म, काली मिर्च rice लिया। "
               "दो kg brown rice लिया।")
    items = [{"name": "Basmati rice", "quantity": None, "price_source": "ambiguous"},
             {"name": "kali mirch rice", "quantity": None, "price_source": "ambiguous"},
             {"name": "brown rice", "quantity": 2, "unit": "kg", "rate_per_unit": 100, "subtotal": 200}]
    parsed = {"transactions": [{"type": "sale", "customer_name": "Akash", "items": items}]}
    _apply_message_rules(parsed, _preprocess(message))
    brown = items[2]
    assert not brown.get("amount_said")
    assert brown["quantity"] == 2 and brown["subtotal"] == 200


def test_comma_after_ka_still_counts():
    # #1947: "150 रुपये का, brown rice" was missed — total Rs3425 instead of Rs3575.
    message = ("राम ने 1350 रुपये का brown rice लिया। 250 रुपये का काली मूछ rice लिया। "
               "150 रुपये का, brown rice लिया। 250 रुपये का Basmati rice लिया। 1575 रुपये का India Gate rice लिया।")
    amounts = [a for a, _ in _said_amount_segments(_preprocess(message))]
    assert amounts == [1350, 250, 150, 250, 1575]
    assert sum(amounts) == 3575


def test_decimal_point_is_not_a_line_end():
    segs = _said_amount_segments("300 rupees ke red rice 1.5 kg wala")
    assert segs == [(300.0, "red rice 1.5 kg wala")]


def test_quantity_said_with_amount_is_kept():
    # #1952: "3kg" for the Rs250 basmati became 2.083 kg at the shop rate.
    item = {"name": "Basmati rice", "quantity": 3.0, "unit": "kg", "rate_per_unit": 83.33,
            "price_source": "ambiguous", "subtotal": 250.0, "amount_said": 250}
    parsed = {"transactions": [{"type": "sale", "customer_name": "Akash", "items": [item]}]}
    _apply_message_rules(parsed, _preprocess("3kg"))
    assert item["qty_said"] is True
    tx = _apply_db_prices({"type": "sale", "items": [item], "amount_paid": 0},
                          [_found(item, 120)])
    line = tx["items"][0]
    assert line["quantity"] == 3.0 and line["subtotal"] == 250 and line["rate_per_unit"] == 83.33


def test_made_up_quantity_still_follows_the_amount():
    # #1911 stays fixed: a quantity the model invented is not "said".
    item = {"name": "bullet rice", "quantity": 10, "unit": "kg", "rate_per_unit": 77, "subtotal": 770}
    parsed = {"transactions": [{"type": "sale", "customer_name": "Rakesh", "items": [item]}]}
    _apply_message_rules(parsed, _preprocess("750 रुपये के bullet rice"))
    assert not item.get("qty_said")
    assert item["subtotal"] == 750 and item["quantity"] == round(750 / 77, 3)


@pytest.mark.parametrize("inv,said,name,expected", [
    ("piece", None, "brown rice", "kg"),
    ("piece", "kg", "maggi", "kg"),
    ("piece", None, "maggi", "piece"),
    ("packet", None, "basmati rice", "packet"),
    (None, None, "heritage basmati rice super xl", "kg"),
    ("litre", None, "oil", "litre"),
    # restaurant dishes (user 12) stay per plate
    ("piece", None, "jeera rice (full)", "piece"),
    ("piece", None, "rajma chawal (half)", "piece"),
    ("piece", None, "mushroom fried rice (full)", "piece"),
    ("piece", None, "steamed rice (half)", "piece"),
    ("piece", None, "double chabi golden sella basmati", "kg"),
])
def test_item_unit(inv, said, name, expected):
    assert _item_unit(inv, said, name) == expected


def test_rice_summary_in_kg_and_clean_rate():
    item = {"name": "brown rice", "quantity": 6.5, "unit": "piece", "amount_said": 650}
    tx = _apply_db_prices({"type": "sale", "customer_name": "Ram", "items": [item], "amount_paid": 0},
                          [_found(item, 100.0)])
    assert tx["items"][0]["unit"] == "kg"
    summary = _build_order_summary(tx)
    assert "brown rice: Rs100/kg x 6.5 = Rs650" in summary


def test_quantity_question_never_asks_payment():
    assert _quantity_question(["basmati rice"], {"transactions": [{"type": "sale"}]}) == \
        "basmati rice ki quantity batao"


async def _statuses_found(db, user_id, items):
    return [_found(i, 120) for i in items]


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["Basmati rice ka rate kya hai?", "Basmati rice ka quantity batao."])
async def test_line_question_dropped_when_amount_said(monkeypatch, question):
    # #1945 / #1951: the Rs amount was said; the pick is known — no question.
    monkeypatch.setattr(chat_service, "_validate_sale_items", _statuses_found)
    parsed = {"transactions": [{"type": "sale", "customer_name": "Ram", "amount_paid": 0, "items": [
        {"name": "Basmati rice", "quantity": None, "amount_said": 500},
        {"name": "brown rice", "quantity": 6.5, "amount_said": 650}]}]}
    assert await _product_question_already_answered(None, 1, parsed, question)


@pytest.mark.asyncio
async def test_line_question_kept_when_quantity_missing(monkeypatch):
    monkeypatch.setattr(chat_service, "_validate_sale_items", _statuses_found)
    parsed = {"transactions": [{"type": "sale", "customer_name": "Ram", "amount_paid": 0, "items": [
        {"name": "Basmati rice", "quantity": None}]}]}
    assert not await _product_question_already_answered(None, 1, parsed, "Basmati rice ka quantity batao.")


@pytest.mark.asyncio
async def test_rate_question_kept_when_shop_has_no_price(monkeypatch):
    async def no_price(db, user_id, items):
        return [(i, "found", {"matches": [{"product_name": i["name"], "unit": "kg"}]}) for i in items]
    monkeypatch.setattr(chat_service, "_validate_sale_items", no_price)
    parsed = {"transactions": [{"type": "sale", "customer_name": "Ram", "amount_paid": 0, "items": [
        {"name": "saffron", "quantity": 2}]}]}
    assert not await _product_question_already_answered(None, 1, parsed, "Saffron ka rate kya hai?")

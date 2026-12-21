"""The paid amount the shopkeeper says must be the paid amount shown."""
from __future__ import annotations

import pytest

from app.services.chat_service import _annotate_paid_statement


def _sale(paid, total):
    return {"transactions": [{"type": "sale", "amount_paid": paid, "total_amount": total}]}


@pytest.mark.parametrize("message, expected", [
    ("राम ने दो kg बासमती rice, एक kg घी और उसने 350 रुपये ही दिया। बाकी बाद में देगा।", 350),
    ("Akash ne 2kg basmati rice 1kg aata liya or usne 1250 diya", 1250),
    ("Ram ko 2 kg cheeni di, 350 rupaye hi diye", 350),
    ("sirf ३०० दिए", 300),
])
def test_stated_amount_wins_over_model_split(message, expected):
    parsed = _sale(paid=2324, total=350)   # model read the paid amount as the total
    _annotate_paid_statement(parsed, message, None)
    tx = parsed["transactions"][0]
    assert (tx["amount_paid"], tx["paid_stated"]) == (expected, "amount")


def test_full_payment_words_keep_full():
    parsed = _sale(paid=90, total=90)
    _annotate_paid_statement(parsed, "Ram ko 2 kg cheeni di, pura paisa mila", None)
    assert parsed["transactions"][0]["paid_stated"] == "full"


def test_two_different_amounts_keep_model_split():
    parsed = _sale(paid=100, total=200)
    _annotate_paid_statement(parsed, "Raju ne 500 diye aur Sunita ko 2 kg cheeni di 100 diye", None)
    assert parsed["transactions"][0]["amount_paid"] == 100


@pytest.mark.parametrize("message, expected", [
    ("आकाश ने अभी 10 किलो आटा लिया और मुझे 5,000 रुपये दिए हैं", 5000),   # was read as 000
    ("Ram ko 1 bori chawal, 1,20,000 diye", 120000),
])
def test_grouped_numbers_are_read_whole(message, expected):
    parsed = _sale(paid=0, total=1000)
    _annotate_paid_statement(parsed, message, None)
    assert parsed["transactions"][0]["amount_paid"] == expected


def test_amount_in_words_keeps_model_paid():
    # "दो हज़ार रुपये दिया": no digits, but money was said → model's 2000 is kept
    parsed = _sale(paid=2000, total=2000)
    _annotate_paid_statement(parsed, "गौरव ने एक kg आटा लिया और उसने दो हज़ार रुपये दिया।", None)
    assert parsed["transactions"][0]["paid_stated"] == "amount"


def test_goods_diya_is_not_a_payment():
    parsed = _sale(paid=90, total=90)
    _annotate_paid_statement(parsed, "Ram ko 2 kg aata diya", None)
    assert "paid_stated" not in parsed["transactions"][0]


def test_unstated_payment_is_zero_and_said_so():
    from app.services.chat_service import _build_order_summary, _default_unstated_payment
    parsed = {"transactions": [{"type": "sale", "customer_name": "Ram", "amount_paid": None,
                                "total_amount": 240, "items": [{"name": "1060 basmati rice", "quantity": 2,
                                                                "unit": "kg", "rate_per_unit": 120, "subtotal": 240}]}]}
    _default_unstated_payment(parsed)
    tx = parsed["transactions"][0]
    assert (tx["amount_paid"], tx["paid_unstated"]) == (0, True)
    summary = _build_order_summary(tx)
    assert "paisa nahi bataya" in summary and "Baaki: Rs240" in summary

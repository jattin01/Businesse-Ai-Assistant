"""Replays of real messages (logs of 2026-12-23): rupee-amount lines, fractions,
unstated payment, the shop's own purchase, and context kept across turns."""
from __future__ import annotations

import pytest

from app.services.ai_service import _apply_message_rules, _preprocess, price_line
from app.services.chat_service import (
    _annotate_paid_statement,
    _apply_db_prices,
    _build_order_summary,
    _default_unstated_payment,
    _keep_order_context,
)


def _item(name, qty, rate, source="inventory"):
    sub = round(qty * rate, 2) if qty and rate else 0
    return {"name": name, "quantity": qty, "unit": "kg", "rate_per_unit": rate,
            "price_source": source, "subtotal": sub}


def _found(item, rate):
    return (item, "found", {"matches": [{"product_name": item["name"], "last_sale_price": rate, "unit": "kg"}]})


def test_rupee_lines_keep_their_amount_and_total():
    # #1911: total was Rs4905 (350 basmati read as 3 kg, 750 bullet as 10 kg); said total is Rs4950.
    message = ("राकेश ने अभी 400-- 300 रुपये के red rice लिए। 2,500 रुपये के उसने अभी brown rice लिए "
               "और तीन-- 350 रुपये के बासमती rice और 750 रुपये के bullet rice और 1,050 रुपये के काली मूछ rice.")
    items = [_item("red rice", 2, 150), _item("brown rice", 25, 100),
             _item("basmati rice", 3, None, "ambiguous"), _item("bullet rice", 10, 77),
             _item("kali mooch", 10.5, 100)]
    parsed = {"transactions": [{"type": "sale", "customer_name": "Rakesh", "items": items}]}
    _apply_message_rules(parsed, _preprocess(message))
    assert [i.get("amount_said") for i in items] == [300, 2500, 350, 750, 1050]

    rates = {"red rice": 150, "brown rice": 100, "basmati rice": 95, "bullet rice": 77, "kali mooch": 100}
    tx = _apply_db_prices(parsed["transactions"][0], [_found(i, rates[i["name"]]) for i in items])
    assert tx["total_amount"] == 4950
    bullet = next(i for i in tx["items"] if i["name"] == "bullet rice")
    assert (bullet["quantity"], bullet["subtotal"]) == (9.74, 750)


def test_rupees_are_never_read_as_kilos():
    # #1919: 30,000 रुपए के bullet rice became 30000 kg and a Rs63 lakh bill.
    message = ("अक्षत ने अभी 30,000 रुपए के bullet rice लिए, 10,000 रुपए के red rice लिए और "
               "15,000 रुपए के brown rice लिए और 10,000 रुपए के काली मूछ rice लिए।")
    items = [_item("bullet rice", 30000, 77), _item("red rice", 10000, 150),
             _item("brown rice", 15000, 100), _item("kali mooch", 10000, 100)]
    parsed = {"transactions": [{"type": "sale", "customer_name": "Akshat", "items": items}]}
    _apply_message_rules(parsed, _preprocess(message))
    assert sum(i["subtotal"] for i in items) == 65000
    assert items[0]["quantity"] == pytest.approx(389.61, abs=0.01)


def test_quantity_lines_are_untouched():
    items = [_item("brown rice", 15, 100), _item("red rice", 18, 150)]
    parsed = {"transactions": [{"type": "sale", "customer_name": "Vishat", "items": items}]}
    _apply_message_rules(parsed, _preprocess("विशत ने 15 किलो brown rice और 18 kg red rice लिया"))
    assert [(i["quantity"], i["subtotal"], i.get("amount_said")) for i in items] == [
        (15, 1500, None), (18, 2700, None)]


def test_said_amount_with_rate_gives_fractional_quantity():
    item = {"name": "basmati rice", "quantity": 3, "amount_said": 350}
    price_line(item, 95)
    assert (item["quantity"], item["subtotal"]) == (3.684, 350)


@pytest.mark.parametrize("message", [
    "अक्षत ने अभी 3,000 रुपए का Bullet Rice को दिया। 10,000 रुपए का Red Rice दिया",   # #1921
    "kali mooch",                                                                  # #1922
    "10,000 की red rice.",                                                         # #1926
])
def test_unstated_payment_is_zero_not_made_up(message):
    parsed = {"transactions": [{"type": "sale", "amount_paid": 30000, "total_amount": 60000}]}
    _annotate_paid_statement(parsed, message, None)
    _default_unstated_payment(parsed)
    tx = parsed["transactions"][0]
    assert (tx["amount_paid"], tx.get("paid_unstated")) == (0, True)


@pytest.mark.parametrize("message, stated", [
    ("राकेश ने 3,000 रुपए के red rice लिए। Or puree paise diye", "full"),   # #1930
    ("Amount full paid.", "full"),
    ("और उसने मुझे अभी 3500 rupees दिए।", "amount"),
    ("पूरे पैसे दे दिए", "full"),
    ("Ram ko 2 kg cheeni, UPI se 500", "amount"),
    ("Ram ko 2 kg cheeni, 500 gpay kiye", "amount"),
])
def test_stated_payment_is_kept(message, stated):
    parsed = {"transactions": [{"type": "sale", "amount_paid": 3500, "total_amount": 3500}]}
    _annotate_paid_statement(parsed, message, None)
    assert parsed["transactions"][0]["paid_stated"] == stated


def test_bare_number_answering_a_money_question_is_paid():
    parsed = {"transactions": [{"type": "sale", "amount_paid": None, "total_amount": 900}]}
    pending = {"assistant_question": "Kitna paisa mila?", "full_ai_response": {}}
    _annotate_paid_statement(parsed, "500", pending)
    assert parsed["transactions"][0]["amount_paid"] == 500


def test_shop_buying_stock_is_a_purchase():
    # #1917: "हमने ... लिए" asked "Kis customer ko diya?"
    message = "हमने अभी 3,000 रुपए के brown rice लिए और 50,000 रुपए के bullet rice लिए और 3,000 रुपए के red rice लिए।"
    items = [_item("brown rice", 30, 100), _item("bullet rice", 650, 77), _item("red rice", 20, 150)]
    parsed = {"transactions": [{"type": "sale", "customer_name": None, "items": items, "total_amount": 50000}],
              "clarification_needed": "Kis customer ko diya? Naam batao 🙏"}
    _apply_message_rules(parsed, _preprocess(message))
    tx = parsed["transactions"][0]
    assert (tx["type"], tx["total_amount"], parsed["clarification_needed"]) == ("purchase", 56000, None)


def test_giving_to_someone_stays_a_sale():
    items = [_item("brown rice", 2, 100)]
    parsed = {"transactions": [{"type": "sale", "customer_name": None, "items": items}]}
    _apply_message_rules(parsed, _preprocess("maine Raju ko 2 kg brown rice diya"))
    assert parsed["transactions"][0]["type"] == "sale"


def test_follow_up_keeps_customer_and_said_amounts():
    # #1927/#1928: the correction lost Akshat and read the rupees as kilos again.
    prev = {"type": "sale", "customer_name": "Akshat",
            "items": [{"name": "bullet rice", "amount_said": 3000}, {"name": "red rice", "amount_said": 10000}]}
    pending = {"assistant_question": "x", "full_ai_response": {"transactions": [prev]}}
    parsed = {"transactions": [{"type": "sale", "customer_name": None,
                                "items": [{"name": "bullet rice", "quantity": 3000},
                                          {"name": "red rice", "quantity": 10000}]}],
              "clarification_needed": "Kaun customer ko diya? Naam batao 🙏"}
    _keep_order_context(parsed, pending)
    tx = parsed["transactions"][0]
    assert tx["customer_name"] == "Akshat" and parsed["clarification_needed"] is None
    assert [i["amount_said"] for i in tx["items"]] == [3000, 10000]


@pytest.mark.parametrize("spoken, expected", [
    ("Raju ko 1.25 kg chawal", "Raju ko 1.25 kg chawal"),
    ("pava kg ghee", "0.25 kg ghee"),
    ("ek pav daal", "0.25 kg daal"),
    ("teen pav ghee", "0.75 kg ghee"),
    ("राजू को सवा किलो चावल", "राजू को 1.25 kilo चावल"),
    ("डेढ़ किलो", "1.5 kilo"),
    ("पाव किलो घी", "0.25 kg घी"),
    ("साढ़े तीन किलो", "3.5 kilo"),
    ("पौने दो किलो", "1.75 kilo"),
    ("4 pav bhaji", "4 pav bhaji"),
    ("दे दो दो किलो", "दे दो 2 kilo"),
])
def test_fractions_and_pav(spoken, expected):
    assert _preprocess(spoken) == expected


def test_summary_shows_fractional_quantity():
    tx = {"customer_name": "Ram", "total_amount": 125, "amount_paid": 0, "paid_unstated": True,
          "items": [{"name": "daal", "quantity": 1.25, "unit": "kg", "rate_per_unit": 100, "subtotal": 125}]}
    assert "x 1.25 = Rs125" in _build_order_summary(tx)

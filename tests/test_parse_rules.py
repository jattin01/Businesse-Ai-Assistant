"""Deterministic parse rules: Hindi fractions/numbers, regex fast path, customer question guard."""
from __future__ import annotations

import pytest

from app.services.ai_service import (
    _apply_message_rules,
    _drop_known_customer_question,
    _preprocess,
    _try_regex,
)


@pytest.mark.parametrize("spoken, expected", [
    ("Anjali ko sava kilo daal udhaar", "Anjali ko 1.25 kilo daal udhaar"),
    ("Vikram ko dhai kilo chawal diya", "Vikram ko 2.5 kilo chawal diya"),
    ("paune do kilo daal", "1.75 kilo daal"),
    ("paune kilo ghee", "0.75 kilo ghee"),
    ("sade 4 kg chawal", "4.5 kg chawal"),
    ("dedh kilo cheeni", "1.5 kilo cheeni"),
    ("Ram ne aadhe ghante baad diya", "Ram ne aadhe ghante baad diya"),
    ("Lakshmi se paanch sau mile", "Lakshmi se 500 mile"),
    ("sade paanch sau diye", "550 diye"),
    ("teen hazaar paanch sau", "3500"),
    ("dhai hazaar", "2500"),
])
def test_preprocess_resolves_hindi_fractions_and_numbers(spoken, expected):
    assert _preprocess(spoken) == expected


@pytest.mark.parametrize("message, kind, name, amount", [
    ("Sunita se 1200 mile", "payment", "Sunita", 1200),
    ("Pappu ka 300 jama karo", "payment", "Pappu", 300),
    ("Farhan ne 2000 GPay kiye", "payment", "Farhan", 2000),
    ("Gurpreet 1500 de gaya", "payment", "Gurpreet", 1500),
    ("Received 1000 from Prakash", "payment", "Prakash", 1000),
    ("Pappu pe kitna udhaar hai?", "query", "Pappu", None),
    ("How much does Seema owe me?", "query", "Seema", None),
    ("chai nashta 80", "expense", None, 80),
    ("internet recharge 499 kiya", "expense", None, 499),
    ("received 250 from ravi via upi", "payment", "Ravi", 250),
])
def test_regex_fast_path(message, kind, name, amount):
    tx = _try_regex(_preprocess(message))["transactions"][0]
    assert (tx["type"], tx["customer_name"], tx["amount_paid"]) == (kind, name, amount)


@pytest.mark.parametrize("message", [
    "Raju ne 500 diye aur Sunita ko 2 kg cheeni udhaar di",  # one part needs the AI
    "Raju ko polythene 200 ki di",                     # sale, not expense
    "Sunita se 1200 ka maal liya",
])
def test_regex_fast_path_leaves_complex_messages_to_ai(message):
    assert _try_regex(_preprocess(message)) is None


@pytest.mark.parametrize("message, name, amount", [
    ("Rakesh ka credit ha 5308", "Rakesh", 5308),
    ("Arjun ka 700 baki h pahele ka", "Arjun", 700),
    ("Raju ka 500 udhaar hai", "Raju", 500),
    ("Raju ka baaki 1200 hai", "Raju", 1200),
])
def test_old_dues_statement_is_udhaar_not_query(message, name, amount):
    tx = _try_regex(_preprocess(message))["transactions"][0]
    assert (tx["type"], tx["customer_name"], tx["total_amount"]) == ("udhaar", name, amount)


@pytest.mark.parametrize("message", [
    "Rakesh ne 500 diya pahele ka baaki tha",  # payment, never "Diya Pahele" query
    "Mohan ka 300 baaki hai kitna",
])
def test_message_with_amount_is_never_a_balance_query(message):
    parsed = _try_regex(_preprocess(message))
    assert parsed is None or all(t["type"] != "query" for t in parsed["transactions"])


def test_customer_question_dropped_when_name_known():
    parsed = {
        "transactions": [{"type": "payment", "customer_name": "Pappu", "amount_paid": 300}],
        "clarification_needed": "Kaunse Pappu? Mobile number bhi batao",
    }
    assert _drop_known_customer_question(parsed)["clarification_needed"] is None


@pytest.mark.parametrize("tx, question", [
    ({"type": "payment", "customer_name": None, "amount_paid": 300}, "Kisne diya? Naam batao"),
    ({"type": "sale", "customer_name": "Ram", "amount_paid": 0, "items": [{"name": "x"}]},
     "Kitna paisa diya?"),
])
def test_needed_questions_are_kept(tx, question):
    parsed = {"transactions": [tx], "clarification_needed": question}
    assert _drop_known_customer_question(parsed)["clarification_needed"] == question


def test_fast_path_splits_two_simple_intents():
    txs = _try_regex(_preprocess("Pappu ka baaki batao aur Farhan ne 1000 diye"))["transactions"]
    assert [(t["type"], t["customer_name"]) for t in txs] == [("query", "Pappu"), ("payment", "Farhan")]


def _sale(**fields):
    tx = {"type": "sale", "customer_name": "Neha", "amount_paid": None, "is_credit": False, "items": []}
    tx.update(fields)
    return {"transactions": [tx], "clarification_needed": "Kitna paisa diya? Amount batao"}


def test_khata_words_mean_credit():
    out = _apply_message_rules(
        _sale(items=[{"name": "aata", "quantity": 5, "unit": "kg"}]),
        _preprocess("Neha ko 5 kg aata, hisaab mein jod do"),
    )
    tx = out["transactions"][0]
    assert (tx["amount_paid"], tx["is_credit"], out["clarification_needed"]) == (0, True, None)


def test_khata_keeps_stated_part_payment():
    out = _apply_message_rules(
        _sale(amount_paid=500, items=[{"name": "miniket", "quantity": 10, "unit": "kg"}]),
        _preprocess("Babloo 10 kg miniket, 500 jama kiya, bacha hua khate me"),
    )
    assert (out["transactions"][0]["amount_paid"], out["transactions"][0]["is_credit"]) == (500, True)


@pytest.mark.parametrize("message, name, quantity, unit", [
    ("Harish - 2 packet maggi, 1 dozen ande, 1 sabun - cash", "sabun", 1, "piece"),
    ("Asha ne liya 1 kg namak, 250 gram chai patti, paisa de diya", "chai patti", 250, "gram"),
])
def test_missing_quantity_taken_from_message(message, name, quantity, unit):
    out = _apply_message_rules(_sale(items=[{"name": name, "quantity": None, "unit": None}]),
                               _preprocess(message))
    item = out["transactions"][0]["items"][0]
    assert (item["quantity"], item["unit"]) == (quantity, unit)


@pytest.mark.parametrize("message, kind", [
    ("Farhan bhai ne 10 kg sona masoori kharida aur poora payment kiya", "sale"),
    ("Maine supplier se 50 kg chawal kharida", "purchase"),
    ("Ramesh ne mandi se 20 kg aloo kharida", "purchase"),
])
def test_customer_ne_kharida_is_a_sale(message, kind):
    parsed = {"transactions": [{"type": "purchase", "customer_name": None, "items": []}],
              "clarification_needed": None}
    assert _apply_message_rules(parsed, _preprocess(message))["transactions"][0]["type"] == kind


@pytest.mark.parametrize("question, expected", [
    ("Kitna paisa diya? Amount batao 💰", None),
    ("Mukesh ko kaunsa maal diya? Paisa kitna mila? 💰", "Mukesh ko kaunsa maal diya?"),
    ("Cheeni kitni di aur paisa kitna mila? (jaise: 2 kg, 100 diye / udhaar)", "Cheeni kitni di?"),
    ("Sabki quantity aur paisa batao", "Sabki quantity batao"),
    ("'rice' inventory mein pakka nahi mila. Sahi product ka naam likhiye.",
     "'rice' inventory mein pakka nahi mila. Sahi product ka naam likhiye."),
    ("Suresh ko Rs300 ka kaunsa maal udhaar diya? Product aur quantity batao",
     "Suresh ko Rs300 ka kaunsa maal udhaar diya? Product aur quantity batao"),
])
def test_sale_never_asks_for_payment(question, expected):
    from app.services.ai_service import _drop_sale_payment_question
    parsed = {"transactions": [{"type": "sale"}], "clarification_needed": question}
    _drop_sale_payment_question(parsed)
    assert parsed["clarification_needed"] == expected


def test_payment_entry_still_asks_amount():
    from app.services.ai_service import _drop_sale_payment_question
    parsed = {"transactions": [{"type": "payment"}], "clarification_needed": "Kitna paisa mila?"}
    _drop_sale_payment_question(parsed)
    assert parsed["clarification_needed"] == "Kitna paisa mila?"


def test_auto_bhada_is_an_expense():
    tx = _try_regex(_preprocess("auto bhada 150 diya maal lane ka"))["transactions"][0]
    assert (tx["type"], tx["customer_name"], tx["amount_paid"]) == ("expense", None, 150)


def test_not_found_product_gets_buttons_not_a_question():
    from app.services.ai_service import _drop_not_found_product_question
    parsed = {"transactions": [{"type": "sale", "items": [
        {"name": "aata", "quantity": 3, "unit": "kg", "price_source": "not_found"}]}],
        "clarification_needed": "Kaunsa product add karna hai? 🙏"}
    _drop_not_found_product_question(parsed)
    assert parsed["clarification_needed"] is None

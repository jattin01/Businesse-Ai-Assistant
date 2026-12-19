"""Deterministic parse rules: Hindi fractions/numbers, regex fast path, customer question guard."""
from __future__ import annotations

import pytest

from app.services.ai_service import (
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
])
def test_regex_fast_path(message, kind, name, amount):
    tx = _try_regex(_preprocess(message))["transactions"][0]
    assert (tx["type"], tx["customer_name"], tx["amount_paid"]) == (kind, name, amount)


@pytest.mark.parametrize("message", [
    "Pappu ka baaki batao aur Farhan ne 1000 diye",   # two intents
    "Raju ko polythene 200 ki di",                     # sale, not expense
    "Sunita se 1200 ka maal liya",
])
def test_regex_fast_path_leaves_complex_messages_to_ai(message):
    assert _try_regex(_preprocess(message)) is None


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

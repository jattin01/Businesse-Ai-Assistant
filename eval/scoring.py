"""Compare one parser output with a case's expected values.

Only the keys present in `expected` are checked, so a case can test just the
customer name, or just whether the AI asked a question.

expected keys (all optional):
  ask            true if the AI should ask a question (clarification_needed set)
  tx_count       number of transactions
  type           sale | payment | purchase | expense | query   (first transaction)
  customer_name  string, list of accepted strings, or null
  amount_paid, total_amount   number or null
  is_credit      true / false
  items          [{"name": str | [alternatives], "quantity": n, "unit": "kg"}]
                 every expected item must be found, and no extra items may appear
"""
from __future__ import annotations

import re
from typing import Any

_UNIT_ALIASES = {
    "kg": "kg", "kgs": "kg", "kilo": "kg", "kilos": "kg", "kilogram": "kg",
    "g": "gram", "gm": "gram", "gms": "gram", "gram": "gram", "grams": "gram",
    "ml": "ml", "millilitre": "ml",
    "l": "litre", "ltr": "litre", "litre": "litre", "liter": "litre", "litres": "litre",
    "pc": "piece", "pcs": "piece", "piece": "piece", "pieces": "piece",
    "pkt": "packet", "packet": "packet", "packets": "packet",
    "dozen": "dozen", "dz": "dozen", "box": "box", "bori": "bori", "meter": "meter",
}

TX_FIELDS = ("type", "customer_name", "amount_paid", "total_amount", "is_credit", "items")


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def _unit(u: Any) -> str | None:
    if u is None:
        return None
    return _UNIT_ALIASES.get(_norm(u), _norm(u))


def _accepts(expected: Any, actual: Any) -> bool:
    """expected may be a value or a list of accepted values."""
    options = expected if isinstance(expected, list) else [expected]
    return any(_norm(o) == _norm(actual) for o in options)


def _num_eq(expected: Any, actual: Any) -> bool:
    if expected is None:
        return actual in (None, 0, 0.0)
    try:
        return abs(float(actual) - float(expected)) < 0.01
    except (TypeError, ValueError):
        return False


# 250 gram == 0.25 kg: the same amount in a smaller unit.
_TO_BASE = {"gram": ("kg", 0.001), "ml": ("litre", 0.001)}


def _same_amount(exp_qty: Any, exp_unit: Any, qty: Any, unit: Any) -> bool:
    def base(q: Any, u: Any) -> tuple[float, str | None]:
        name, factor = _TO_BASE.get(_unit(u), (_unit(u), 1.0))
        return float(q) * factor, name
    try:
        (a, ua), (b, ub) = base(exp_qty, exp_unit), base(qty, unit)
    except (TypeError, ValueError):
        return False
    return ua == ub and abs(a - b) < 1e-6


def _items_ok(expected: list[dict], actual: list[dict]) -> list[str]:
    problems = []
    remaining = list(actual)
    for exp in expected:
        found = None
        for item in remaining:
            if not _accepts(exp["name"], item.get("name")):
                continue
            if "quantity" in exp and "unit" in exp:
                if not _same_amount(exp["quantity"], exp["unit"], item.get("quantity"), item.get("unit")):
                    continue
            elif "quantity" in exp and not _num_eq(exp["quantity"], item.get("quantity")):
                continue
            elif "unit" in exp and _unit(exp["unit"]) != _unit(item.get("unit")):
                continue
            found = item
            break
        if found is None:
            names = [f"{i.get('name')} {i.get('quantity')} {i.get('unit')}" for i in actual]
            problems.append(f"item missing: {exp} (got {names})")
        else:
            remaining.remove(found)
    for extra in remaining:
        problems.append(f"extra item: {extra.get('name')} {extra.get('quantity')} {extra.get('unit')}")
    return problems


def score_case(expected: dict, parsed: dict | None) -> tuple[list[str], dict[str, bool]]:
    """Returns (failure messages, {field: passed}) for the fields that were checked."""
    failures: list[str] = []
    fields: dict[str, bool] = {}

    if parsed is None:
        for key in expected:
            fields[key] = False
        return ["no output (parse failed — user sees 'Samajh nahi aaya')"], fields

    def record(name: str, ok: bool, msg: str) -> None:
        fields[name] = ok
        if not ok:
            failures.append(msg)

    if "ask" in expected:
        asked = bool(parsed.get("clarification_needed"))
        record("ask", asked == expected["ask"],
               f"ask: expected {expected['ask']}, got {asked} ({parsed.get('clarification_needed')!r})")

    txs = parsed.get("transactions") or []
    if "tx_count" in expected:
        record("tx_count", len(txs) == expected["tx_count"],
               f"tx_count: expected {expected['tx_count']}, got {len(txs)}")

    wanted = [f for f in TX_FIELDS if f in expected]
    if not wanted:
        return failures, fields
    if not txs:
        # A null customer is satisfied by "no transaction yet".
        for f in wanted:
            ok = f == "customer_name" and expected[f] is None
            record(f, ok, f"{f}: expected {expected[f]!r}, but no transaction was returned")
        return failures, fields

    tx = txs[0]
    for f in wanted:
        exp, got = expected[f], tx.get(f)
        if f == "items":
            problems = _items_ok(exp, tx.get("items") or [])
            fields["items"] = not problems
            failures.extend(problems)
        elif f in ("amount_paid", "total_amount"):
            record(f, _num_eq(exp, got), f"{f}: expected {exp}, got {got}")
        elif f == "customer_name" and exp is None:
            record(f, not got, f"customer_name: expected none, got {got!r}")
        elif f == "is_credit":
            record(f, bool(got) == exp, f"is_credit: expected {exp}, got {got}")
        else:
            record(f, got is not None and _accepts(exp, got), f"{f}: expected {exp!r}, got {got!r}")
    return failures, fields

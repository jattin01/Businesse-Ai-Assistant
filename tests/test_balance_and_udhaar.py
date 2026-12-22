"""Balance questions never create customers; extra payment is an advance; old dues are recorded."""
from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.models.customer import Customer
from app.services import chat_service, customer_service, transaction_service


def _customer(name: str, pending: str) -> Customer:
    return Customer(id=1, user_id=1, name=name, pending=Decimal(pending),
                    total_sale=Decimal("0"), total_received=Decimal("0"))


@pytest.mark.asyncio
async def test_balance_query_for_unknown_name_does_not_create_customer(monkeypatch):
    monkeypatch.setattr(customer_service, "search_by_name_with_muril", AsyncMock(return_value=[]))
    create = AsyncMock()
    monkeypatch.setattr(customer_service, "get_or_create", create)

    msg, detail, _, _ = await chat_service._process_tx(
        AsyncMock(), 1, {"type": "query", "customer_name": "Diya Pahele"},
    )

    create.assert_not_called()
    assert "nahi mila" in msg
    assert detail.status == "error"


@pytest.mark.asyncio
async def test_balance_query_shows_advance_for_negative_balance(monkeypatch):
    rakesh = _customer("Rakesh", "-500")
    monkeypatch.setattr(customer_service, "search_by_name_with_muril",
                        AsyncMock(return_value=[(rakesh, 1.0)]))

    msg, _, _, _ = await chat_service._process_tx(
        AsyncMock(), 1, {"type": "query", "customer_name": "Rakesh"},
    )

    assert msg == "👤 Rakesh ka advance: ₹500"


@pytest.mark.asyncio
async def test_payment_above_dues_leaves_advance():
    rakesh = _customer("Rakesh", "0")
    await transaction_service.record_payment(MagicMock(), 1, rakesh, Decimal("10846"))
    assert rakesh.pending == Decimal("-10846")
    assert chat_service._balance_line(rakesh.pending) == "💚 Advance: ₹10,846"


@pytest.mark.asyncio
async def test_udhaar_adds_to_pending_but_not_to_total_sale():
    arjun = _customer("Arjun", "0")
    tx = await transaction_service.record_udhaar(MagicMock(), 1, arjun, Decimal("700"))
    assert arjun.pending == Decimal("700")
    assert arjun.total_sale == Decimal("0")
    assert (tx.type, tx.is_credit, tx.note) == ("sale", True, transaction_service.UDHAAR_NOTE)


@pytest.mark.asyncio
async def test_udhaar_without_amount_asks_for_amount():
    _, _, clarification, _ = await chat_service._process_tx(
        AsyncMock(), 1, {"type": "udhaar", "customer_name": "Arjun", "total_amount": 0},
    )
    assert "Amount batao" in clarification.reply

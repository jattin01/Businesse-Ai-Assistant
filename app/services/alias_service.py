"""Learn which catalog product a shop means by its own words.

A pick ("basmati rice" → tapped "1060 basmati rice") is counted. Once a word
was picked for the same product at least AUTO_HITS times, and at least twice
as often as for any other product, it is used without asking. A shopkeeper who
changes such an auto-picked product lowers its count, so a wrong habit fades.
"""
from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.inventory import Inventory
from app.models.product_alias import ProductAlias
from app.services.ai_tools import _normalize_product_name

_logger = logging.getLogger(__name__)

AUTO_HITS = 2
_PENALTY = 2


def said_key(name: str) -> str:
    return " ".join(_normalize_product_name(str(name or "")).split())[:200]


async def _ranked(db: AsyncSession, user_id: int, said: str) -> list[tuple[ProductAlias, Inventory]]:
    rows = (await db.execute(
        select(ProductAlias, Inventory)
        .join(Inventory, Inventory.id == ProductAlias.inventory_id)
        .where(ProductAlias.user_id == user_id, ProductAlias.said == said_key(said),
               ProductAlias.hits > 0, Inventory.user_id == user_id)
        .order_by(ProductAlias.hits.desc(), ProductAlias.updated_at.desc())
    )).all()
    return [(alias, inv) for alias, inv in rows]


async def learned_product(db: AsyncSession, user_id: int, said: str) -> str | None:
    """The catalog product name to use without asking, or None."""
    ranked = await _ranked(db, user_id, said)
    if not ranked:
        return None
    top = ranked[0][0].hits
    second = ranked[1][0].hits if len(ranked) > 1 else 0
    if top >= AUTO_HITS and top >= 2 * second:
        return ranked[0][1].product_name
    return None


async def preferred_order(db: AsyncSession, user_id: int, said: str) -> list[str]:
    """Products this shop picked for the word before, most picked first."""
    return [inv.product_name for _, inv in await _ranked(db, user_id, said)]


async def _bump(db: AsyncSession, user_id: int, said: str, product_name: str, delta: int) -> None:
    key = said_key(said)
    if not key or key == said_key(product_name):
        return
    inv = await db.scalar(
        select(Inventory).where(Inventory.user_id == user_id, Inventory.product_name == product_name).limit(1)
    )
    if inv is None:
        return
    alias = await db.scalar(select(ProductAlias).where(
        ProductAlias.user_id == user_id, ProductAlias.said == key, ProductAlias.inventory_id == inv.id,
    ))
    if alias is None:
        if delta <= 0:
            return
        alias = ProductAlias(user_id=user_id, said=key, inventory_id=inv.id, hits=0)
        db.add(alias)
    alias.hits = max((alias.hits or 0) + delta, 0)
    await db.flush()


async def record_pick(db: AsyncSession, user_id: int, said: str, product_name: str) -> None:
    """The shopkeeper chose product_name for the word said. Never breaks a chat."""
    try:
        await _bump(db, user_id, said, product_name, +1)
    except Exception as exc:
        _logger.warning("alias pick not saved (%s → %s): %s", said, product_name, exc)


async def confirm_feedback(db: AsyncSession, user_id: int, tx: dict) -> None:
    """On confirm: an auto-picked product that was kept counts once more; one the
    shopkeeper replaced in the draft loses trust."""
    try:
        final = {" ".join(str(i.get("name") or "").lower().split()) for i in tx.get("items") or []}
        for pair in tx.get("__learned") or []:
            said, product = pair.get("said"), pair.get("product")
            if not said or not product:
                continue
            kept = " ".join(product.lower().split()) in final
            await _bump(db, user_id, said, product, +1 if kept else -_PENALTY)
    except Exception as exc:
        _logger.warning("alias feedback not saved: %s", exc)

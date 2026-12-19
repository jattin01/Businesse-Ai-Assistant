"""Show how product names match one shop's inventory (read-only).

    .venv/bin/python -m eval.probe_catalog --user-id 10 "masmati rice" "brwon rice"

Prints the shop's product names, then for each name: the Step 2 result and the
identity score against every product that scores above zero.
"""
from __future__ import annotations

import argparse
import asyncio
import logging


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    from sqlalchemy import select  # noqa: PLC0415 — needs .env

    from app.core.database import AsyncSessionLocal  # noqa: PLC0415
    from app.models.inventory import Inventory  # noqa: PLC0415
    from app.services import inventory_service as inv  # noqa: PLC0415
    from app.services.ai_tools import _normalize_product_name  # noqa: PLC0415

    async with AsyncSessionLocal() as db:
        items = (await db.execute(
            select(Inventory).where(Inventory.user_id == args.user_id)
        )).scalars().all()
        print(f"{len(items)} products: {sorted(i.product_name for i in items)}\n")
        for name in args.names:
            normalized = _normalize_product_name(name)
            result = await inv.find_product_catalog_matches(db, args.user_id, normalized)
            print(f"'{name}' → normalized '{normalized}'")
            print(f"  core words: {inv._core_words(normalized)}")
            print(f"  step2: top={result['top_match_confidence']} "
                  f"matches={[(m['product_name'], m['confidence']) for m in result['matches']]}")
            for item in items:
                score = inv._identity_match_score(normalized, item.product_name)
                if score > 0:
                    print(f"  identity {score:.2f}  {item.product_name}  {inv._core_words(item.product_name)}")
            print()


if __name__ == "__main__":
    asyncio.run(main())

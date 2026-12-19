"""Print one user's latest chat logs with the reply's exact characters (read-only).

    .venv/bin/python -m eval.show_logs --user-id 10 --limit 6
"""
from __future__ import annotations

import argparse
import asyncio
import json


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()

    from sqlalchemy import select  # noqa: PLC0415 — needs .env

    from app.core.database import AsyncSessionLocal  # noqa: PLC0415
    from app.models.message_log import MessageLog  # noqa: PLC0415

    async with AsyncSessionLocal() as db:
        logs = (await db.execute(
            select(MessageLog)
            .where(MessageLog.user_id == args.user_id)
            .order_by(MessageLog.id.desc())
            .limit(args.limit)
        )).scalars().all()
    for log in reversed(logs):
        print(f"#{log.id} {log.created_at:%H:%M:%S}  user: {log.user_message}")
        print(f"  reply (escaped): {log.reply!r}")
        print(f"  reply codepoints at end: {[hex(ord(c)) for c in log.reply[-6:]]}")
        ai = log.ai_response or {}
        print(f"  ai clarification: {json.dumps(ai.get('clarification_needed'))}")
        print()


if __name__ == "__main__":
    asyncio.run(main())

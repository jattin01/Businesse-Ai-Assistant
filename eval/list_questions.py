"""List every chat message users sent in a date range, with what the assistant did (read-only).

    # yesterday 00:00 IST till now, all users
    .venv/bin/python -m eval.list_questions
    # last 3 days, one user, also save a CSV for analysis
    .venv/bin/python -m eval.list_questions --days 3 --user-id 10 --csv eval/data/questions.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))


def _outcome(ai: dict | None) -> str:
    """Short label: what the parser understood, or the question it asked back."""
    ai = ai or {}
    txs = ai.get("transactions") or []
    kinds = ",".join(str(t.get("type")) for t in txs) or "-"
    question = ai.get("clarification_needed")
    return f"{kinds} | asked: {question}" if question else kinds


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=1,
                        help="0 = today only, 1 = since yesterday 00:00 IST (default)")
    parser.add_argument("--user-id", type=int, default=None, help="omit for all users")
    parser.add_argument("--csv", default=None, help="also write rows to this CSV file")
    args = parser.parse_args()

    from sqlalchemy import select  # noqa: PLC0415 — needs .env

    from app.core.database import AsyncSessionLocal  # noqa: PLC0415
    from app.models.message_log import MessageLog  # noqa: PLC0415
    from app.models.user import User  # noqa: PLC0415

    start = datetime.now(IST).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=args.days)
    query = (
        select(MessageLog, User.full_name)
        .join(User, User.id == MessageLog.user_id)
        .where(MessageLog.created_at >= start)
        .order_by(MessageLog.id)
    )
    if args.user_id is not None:
        query = query.where(MessageLog.user_id == args.user_id)

    async with AsyncSessionLocal() as db:
        rows = (await db.execute(query)).all()

    out = []
    for log, name in rows:
        when = log.created_at.astimezone(IST).strftime("%d %b %H:%M")
        reply = " ".join((log.reply or "").split())
        out.append({
            "id": log.id, "time_ist": when, "user_id": log.user_id, "user": name or "",
            "message": log.user_message, "understood": _outcome(log.ai_response),
            "reply": reply,
        })

    day = None
    for r in out:
        if r["time_ist"][:6] != day:
            day = r["time_ist"][:6]
            print(f"\n══ {day} ══")
        print(f"#{r['id']} {r['time_ist'][7:]}  [{r['user_id']} {r['user']}]  {r['message']}")
        print(f"      → {r['understood']}")
        print(f"      reply: {r['reply'][:140]}")
    users = len({r["user_id"] for r in out})
    print(f"\n{len(out)} messages from {users} user(s) since {start:%d %b %H:%M} IST")

    if args.csv and out:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
        print(f"CSV: {args.csv}")


if __name__ == "__main__":
    asyncio.run(main())

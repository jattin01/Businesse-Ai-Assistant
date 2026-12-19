"""Export real chat messages from message_logs as draft test cases.

Run on the server (it reads DATABASE_URL from .env):

    python -m eval.export_cases --days 60 --limit 300
    python -m eval.export_cases --user-id 12

Writes eval/data/candidates.jsonl (git-ignored: it holds real customer names).
Each line is a draft case: `expected` is copied from what the model answered
at the time, so it is NOT the truth yet. Review every case, fix `expected`,
set "reviewed": true, and save the good ones into eval/data/cases.jsonl.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT_DEFAULT = Path(__file__).resolve().parent / "data" / "candidates.jsonl"
# Same window chat_service uses for history.
HISTORY_WINDOW = timedelta(minutes=30)
MAX_HISTORY_LOGS = 6


def _draft_expected(ai_response: dict | None) -> dict:
    if not isinstance(ai_response, dict):
        return {}
    expected: dict = {"ask": bool(ai_response.get("clarification_needed"))}
    txs = ai_response.get("transactions") or []
    if txs and isinstance(txs[0], dict):
        tx = txs[0]
        for key in ("type", "customer_name", "is_credit"):
            if key in tx:
                expected[key] = tx[key]
        if tx.get("type") in ("payment", "expense") and tx.get("amount_paid") is not None:
            expected["amount_paid"] = tx["amount_paid"]
        items = [
            {k: v for k, v in (("name", i.get("name")), ("quantity", i.get("quantity")), ("unit", i.get("unit")))
             if v is not None}
            for i in tx.get("items") or [] if isinstance(i, dict) and i.get("name")
        ]
        if items:
            expected["items"] = items
    return expected


def _turns(log) -> list[dict]:
    turns = [{"role": "user", "content": log.user_message}]
    turns.append({"role": "assistant", "content": log.ai_response if log.ai_response else log.reply})
    return turns


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=60, help="how far back to read")
    parser.add_argument("--user-id", type=int, help="only this shop owner's messages")
    parser.add_argument("--limit", type=int, default=300, help="max cases to write")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

    from sqlalchemy import select  # noqa: PLC0415

    from app.core.database import AsyncSessionLocal  # noqa: PLC0415
    from app.models.message_log import MessageLog  # noqa: PLC0415
    from app.services.chat_service import _GREETING_RE  # noqa: PLC0415

    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    query = select(MessageLog).where(MessageLog.created_at >= since)
    if args.user_id is not None:
        query = query.where(MessageLog.user_id == args.user_id)
    query = query.order_by(MessageLog.user_id, MessageLog.created_at, MessageLog.id)

    async with AsyncSessionLocal() as db:
        logs = (await db.execute(query)).scalars().all()

    seen: set[tuple[str, bool]] = set()
    cases: list[dict] = []
    previous: list = []  # earlier logs of the same user, oldest first
    for log in logs:
        if previous and previous[-1].user_id != log.user_id:
            previous = []
        recent = [p for p in previous if log.created_at - p.created_at <= HISTORY_WINDOW][-MAX_HISTORY_LOGS:]
        previous.append(log)

        message = (log.user_message or "").strip()
        ai = log.ai_response if isinstance(log.ai_response, dict) else None
        if not message or _GREETING_RE.match(message):
            continue
        if ai and any(k.startswith("__") for k in ai):  # internal button flows, not typed text
            continue
        key = (message.lower(), bool(recent))
        if key in seen:
            continue
        seen.add(key)

        history = [t for p in recent for t in _turns(p)]
        cases.append({
            "id": f"log-{log.id}",
            "message": message,
            **({"history": history} if history else {}),
            "expected": _draft_expected(ai),
            "reply_then": log.reply,
            "tags": ["from-logs"] + (["follow-up"] if history else []),
            "reviewed": False,
        })
        if len(cases) >= args.limit:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False, default=str) + "\n")
    print(f"Wrote {len(cases)} draft cases from {len(logs)} logs to {args.out}")
    print("Next: review each case, fix 'expected', set \"reviewed\": true.")


if __name__ == "__main__":
    asyncio.run(main())

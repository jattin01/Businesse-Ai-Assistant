"""How much of the shopkeeper's time the assistant takes, from real chat logs (read-only).

An "entry" is one transaction being entered: messages of one user until it is
recorded (confirm / direct record) or 10 minutes of silence. Per entry it counts
the questions asked back, repeated questions (loops), useless replies and the
time until it was recorded.

    .venv/bin/python -m eval.flow_metrics                 # since yesterday 00:00 IST
    .venv/bin/python -m eval.flow_metrics --days 7 --user-id 9 --worst 10
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
_GAP = timedelta(minutes=10)
_USELESS = ("Samajh nahi aaya", "Amount sahi likhiye", "Sorry, something went wrong")
_RECORDED = ("recorded", "Expense added", "Payment received", "ka baaki:")


@dataclass
class Entry:
    user_id: int
    logs: list = field(default_factory=list)
    questions: int = 0
    loops: int = 0
    useless: int = 0
    recorded: bool = False
    duplicate_confirms: int = 0
    seconds: float | None = None


def _is_question(log) -> bool:
    ai = log.ai_response or {}
    reply = log.reply or ""
    return bool(ai.get("clarification_needed")) and not reply.startswith("Order Summary")


def _split(logs) -> list[Entry]:
    entries: list[Entry] = []
    current: Entry | None = None
    last_at = None
    last_confirm = None
    for log in logs:
        confirm = log.user_message.startswith("[Confirmed")
        if confirm and last_confirm is not None and current is None:
            # another confirm right after a recorded one: a repeat tap
            same = (log.user_message, log.reply) == (last_confirm.user_message, last_confirm.reply)
            if same and log.created_at - last_confirm.created_at < timedelta(minutes=3):
                entries[-1].duplicate_confirms += 1
                last_at = log.created_at
                continue
        if current is None or (last_at and log.created_at - last_at > _GAP):
            current = Entry(user_id=log.user_id)
            entries.append(current)
        current.logs.append(log)
        last_at = log.created_at
        reply = log.reply or ""
        if _is_question(log):
            current.questions += 1
            # the same question asked again in this entry, even with others between
            if any(_is_question(p) and p.reply == log.reply for p in current.logs[:-1]):
                current.loops += 1
        if any(word in reply for word in _USELESS):
            current.useless += 1
        if confirm or any(word in reply for word in _RECORDED):
            current.recorded = True
            current.seconds = (log.created_at - current.logs[0].created_at).total_seconds()
            last_confirm = log if confirm else None
            current = None
    return entries


def _report(title: str, entries: list[Entry]) -> None:
    if not entries:
        return
    done = [e for e in entries if e.recorded]
    times = [e.seconds for e in done if e.seconds is not None and e.seconds > 0]
    q_done = [e.questions for e in done]
    print(f"\n── {title} ──")
    print(f"entries {len(entries)}  recorded {len(done)}  left unfinished {len(entries) - len(done)}")
    if q_done:
        print(f"questions per recorded entry: avg {statistics.mean(q_done):.2f}  "
              f"no question {sum(1 for q in q_done if q == 0)}/{len(q_done)}")
    if times:
        print(f"time to record: median {statistics.median(times):.0f}s  max {max(times):.0f}s")
    print(f"repeated questions (loops) {sum(e.loops for e in entries)}  "
          f"useless replies {sum(e.useless for e in entries)}  "
          f"duplicate confirms {sum(e.duplicate_confirms for e in entries)}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--user-id", type=int, default=None)
    parser.add_argument("--worst", type=int, default=5, help="show the N entries with most questions")
    args = parser.parse_args()

    from sqlalchemy import select  # noqa: PLC0415 — needs .env

    from app.core.database import AsyncSessionLocal  # noqa: PLC0415
    from app.models.message_log import MessageLog  # noqa: PLC0415

    start = datetime.now(IST).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=args.days)
    query = select(MessageLog).where(MessageLog.created_at >= start).order_by(MessageLog.user_id, MessageLog.id)
    if args.user_id is not None:
        query = query.where(MessageLog.user_id == args.user_id)
    async with AsyncSessionLocal() as db:
        logs = (await db.execute(query)).scalars().all()

    by_user: dict[int, list] = {}
    for log in logs:
        by_user.setdefault(log.user_id, []).append(log)
    entries = [e for user_logs in by_user.values() for e in _split(user_logs)]

    print(f"since {start:%d %b %H:%M} IST, {len(logs)} messages")
    _report("all shops", entries)
    for user_id in sorted(by_user):
        _report(f"user {user_id}", [e for e in entries if e.user_id == user_id])

    worst = sorted(entries, key=lambda e: (e.questions + e.useless, e.loops), reverse=True)[: args.worst]
    print("\n── entries that cost most time ──")
    for e in worst:
        if e.questions + e.useless == 0:
            break
        when = e.logs[0].created_at.astimezone(IST).strftime("%d %b %H:%M")
        state = "recorded" if e.recorded else "UNFINISHED"
        print(f"[user {e.user_id} {when}] {e.questions} questions, {e.loops} loops, {state}")
        for log in e.logs:
            print(f"   > {log.user_message[:90]}")
            print(f"     {(log.reply or '').splitlines()[0][:90] if log.reply else ''}")


if __name__ == "__main__":
    asyncio.run(main())

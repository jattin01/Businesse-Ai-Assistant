"""Score the AI message parser against a set of test cases.

Usage (from the repo root, with the server's .env available):

    python -m eval.run_eval                                   # seed cases, no DB
    python -m eval.run_eval --user-id 12                      # with that shop's catalog + tools
    python -m eval.run_eval --cases eval/data/cases.jsonl --user-id 12 --only-reviewed

Nothing is written to the database: the parser's tools only read, and every
session is rolled back. A JSON report is saved under eval/data/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.scoring import score_case

ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "seed_cases.jsonl"
DATA_DIR = ROOT / "data"


def load_cases(path: Path, only_reviewed: bool, tag: str | None) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.exit(f"{path}:{n}: invalid JSON: {exc}")
        if only_reviewed and not case.get("reviewed", True):
            continue
        if tag and tag not in case.get("tags", []):
            continue
        cases.append(case)
    return cases


def _history(case: dict) -> list[dict[str, str]]:
    out = []
    for turn in case.get("history", []):
        content = turn["content"]
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        out.append({"role": turn["role"], "content": content})
    return out


def _pending_from_history(history: list[dict[str, str]]) -> dict | None:
    """Same rule as chat_service._get_pending_clarification, from plain turns."""
    if len(history) < 2 or history[-1]["role"] != "assistant":
        return None
    try:
        last = json.loads(history[-1]["content"])
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(last, dict) or not last.get("clarification_needed"):
        return None
    return {
        "previous_user_message": history[-2]["content"],
        "assistant_question": last["clarification_needed"],
        "full_ai_response": last,
    }


async def run_case(case: dict, args, deps: dict) -> dict:
    ai_service = deps["ai_service"]
    message = case["message"]
    history = _history(case)
    pending = _pending_from_history(history)
    # Mirror chat_service: quick-action chips start a fresh transaction.
    if deps["starter_re"].match(message.strip()):
        history, pending = [], None

    # Timed like a real request: Step 1 starts first and overlaps MuRIL,
    # as in chat_service.handle_message.
    started = time.perf_counter()
    products_task = ai_service.prefetch_products(message) if args.user_id is not None else None
    muril = None
    if deps.get("muril"):
        muril = await deps["muril"].analyze(message)

    error = None
    parsed = None
    try:
        if args.user_id is None:
            parsed = await ai_service.parse_message(
                message, history=history or None, pending_clarification=pending,
                muril_context=muril, shop_type=args.shop_type,
            )
        else:
            async with deps["session_factory"]() as db:
                try:
                    parsed = await ai_service.parse_message(
                        message, history=history or None, pending_clarification=pending,
                        muril_context=muril, shop_type=deps["shop_type"],
                        db=db, user_id=args.user_id,
                        prefetched_products=products_task,
                    )
                finally:
                    await db.rollback()
    except Exception as exc:  # report, keep going
        error = f"{type(exc).__name__}: {exc}"
    seconds = time.perf_counter() - started

    failures, fields = score_case(case.get("expected", {}), parsed)
    if error:
        failures.insert(0, f"exception: {error}")
    return {
        "id": case["id"],
        "message": message,
        "tags": case.get("tags", []),
        "passed": not failures,
        "failures": failures,
        "fields": fields,
        "seconds": round(seconds, 2),
        "output": parsed,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--user-id", type=int, help="shop owner whose catalog/tools to use (read-only)")
    parser.add_argument("--shop-type", default="general", help="used when --user-id is not given")
    parser.add_argument("--only-reviewed", action="store_true", help="skip cases with reviewed=false")
    parser.add_argument("--tag", help="run only cases with this tag")
    parser.add_argument("--muril", action="store_true", help="also run MuRIL analysis, as production does")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--verbose", action="store_true", help="print model output for failed cases")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

    from app.services import ai_service  # noqa: PLC0415 — needs .env
    from app.services.chat_service import _STARTER_RE  # noqa: PLC0415

    deps: dict[str, Any] = {"ai_service": ai_service, "starter_re": _STARTER_RE}
    if args.user_id is not None:
        from sqlalchemy import select  # noqa: PLC0415

        from app.core.database import AsyncSessionLocal  # noqa: PLC0415
        from app.models.business import Business  # noqa: PLC0415

        deps["session_factory"] = AsyncSessionLocal
        async with AsyncSessionLocal() as db:
            business = await db.scalar(select(Business).where(Business.owner_id == args.user_id))
        deps["shop_type"] = business.shop_type if business else "general"
    if args.muril:
        from app.services.muril_service import muril_service  # noqa: PLC0415

        deps["muril"] = muril_service

    cases = load_cases(args.cases, args.only_reviewed, args.tag)
    if not cases:
        sys.exit("No cases to run.")
    print(f"Model {ai_service._MODEL} · {len(cases)} cases · "
          f"{'catalog of user ' + str(args.user_id) if args.user_id else 'no DB (tools off)'}\n")

    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def guarded(case: dict) -> dict:
        async with sem:
            return await run_case(case, args, deps)

    results = await asyncio.gather(*(guarded(c) for c in cases))

    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['id']:<28} {r['seconds']:>5.1f}s  {r['message'][:60]}")
        for f in r["failures"]:
            print(f"         - {f}")
        if args.verbose and not r["passed"]:
            print("         output:", json.dumps(r["output"], ensure_ascii=False)[:600])

    passed = sum(r["passed"] for r in results)
    times = sorted(r["seconds"] for r in results)
    field_totals: dict[str, list[int]] = {}
    for r in results:
        for name, ok in r["fields"].items():
            t = field_totals.setdefault(name, [0, 0])
            t[0] += ok
            t[1] += 1
    tag_totals: dict[str, list[int]] = {}
    for r in results:
        for tag in r["tags"]:
            t = tag_totals.setdefault(tag, [0, 0])
            t[0] += r["passed"]
            t[1] += 1

    print(f"\nScore: {passed}/{len(results)} cases passed ({passed / len(results):.0%})")
    print("By field:  " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(field_totals.items())))
    if tag_totals:
        print("By tag:    " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(tag_totals.items())))
    p90 = times[min(len(times) - 1, int(len(times) * 0.9))]
    print(f"Time:      median {statistics.median(times):.1f}s  p90 {p90:.1f}s  max {times[-1]:.1f}s")

    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / f"report-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({
        "model": ai_service._MODEL,
        "cases_file": str(args.cases),
        "user_id": args.user_id,
        "passed": passed,
        "total": len(results),
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report:    {out}")


if __name__ == "__main__":
    asyncio.run(main())

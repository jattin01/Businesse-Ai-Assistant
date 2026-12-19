# AI parser eval

Measures how often the chat AI understands a shopkeeper's message correctly:
right type (sale / payment / expense / purchase / query), right customer,
right items, and whether it asks a question only when it must.

Run it before and after every prompt or model change, and compare the score.

## Run

From the repo root, on a machine with the server's `.env` (OpenAI key, DATABASE_URL):

```bash
python -m eval.run_eval                       # 29 seed cases, tools off
python -m eval.run_eval --user-id 12          # use shop 12's catalog + price tools (read-only)
python -m eval.run_eval --tag stale-name      # one group only
python -m eval.run_eval --verbose             # also print the model output of failures
```

It prints PASS/FAIL per case with the reason, the score by field and by tag,
and timing; the full report goes to `eval/data/report-*.json`.
Nothing is written to the database.

## Add real cases from the logs

```bash
python -m eval.export_cases --days 60 --limit 300
```

This writes `eval/data/candidates.jsonl` from `message_logs`. Its `expected`
values are copied from what the model answered at the time, so they are drafts:
open the file, fix each `expected` to what the right answer is, set
`"reviewed": true`, and keep the good ones in `eval/data/cases.jsonl`. Then:

```bash
python -m eval.run_eval --cases eval/data/cases.jsonl --user-id 12 --only-reviewed
```

`eval/data/` is git-ignored because it holds real customer names.

## Case format

One JSON object per line:

```json
{"id": "payment-simple", "message": "Keshav ne 500 rupay diye",
 "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": {...}}],
 "expected": {"type": "payment", "customer_name": "Keshav", "amount_paid": 500, "ask": false},
 "tags": ["payment"]}
```

Only the keys in `expected` are checked (see `scoring.py`): `ask`, `tx_count`,
`type`, `customer_name` (a string, a list of accepted spellings, or `null`),
`amount_paid`, `total_amount`, `is_credit`, `items`
(`[{"name": ..., "quantity": ..., "unit": ...}]`, names may be a list of accepted spellings).

Tag `known-gap` marks cases that fail today on purpose, to track a fix.

## Shopkeeper set (106 cases)

`eval/shopkeeper_cases.jsonl`: messages in many different styles, so failures show
which style breaks. Every case is tagged; the report groups results by tag.

| Tag | What varies |
|---|---|
| name-first, product-first, telegraphic, filler | word order and length ("ravi 2kg cheeni udhar", "haan bhai woh Ramesh aaya tha…") |
| cash, credit, partial | how payment is said ("khate mein likh do", "100 diye baaki udhaar") |
| spoken-numbers, fraction, gram, packet, dozen, litre | quantities ("dhai kilo", "sava kilo", "250 gram") |
| devanagari, english, typo, honorific | script, language, spelling, "ji / bhai / didi" |
| payment, upi, expense, purchase, query | the other transaction types |
| ask, missing-* | incomplete messages that must get a question |
| noise, follow-up, multi-intent | non-transactions, answers to a question, two things in one message |

    .venv/bin/python -m eval.run_eval --cases eval/shopkeeper_cases.jsonl --user-id 10 --verbose 2>&1 | grep -v sqlalchemy | tail -150

User 10's catalog is rice; products like cheeni / atta are not in it, which is
fine here: the parse is scored, not the inventory check.

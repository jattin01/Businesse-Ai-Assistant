from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Business
from app.models.message_log import MessageLog
from app.models.transaction import Transaction as TransactionModel
from app.schemas.chat import (
    AddToInventoryRequest,
    ChatResponse,
    ConfirmTransactionRequest,
    CustomerCandidate,
    CustomerConfirmRequest,
    InventoryActionButton,
    InventoryActionProduct,
    MurilAnalysisResponse,
    MurilEntityResponse,
    ProductOptionGroup,
    ResponseItem,
    SkipProductRequest,
    TransactionDetail,
    TransactionDraft,
    TransactionDraftItem,
)
from app.services import (
    ai_service,
    alias_service,
    customer_service,
    inventory_service,
    transaction_service,
)
from app.services.ai_tools import _normalize_product_name
from app.services.muril_service import muril_service
from app.services.push_notification_service import push_notification_service

_logger = logging.getLogger(__name__)

_VALID_TYPES = {"sale", "payment", "purchase", "expense", "query", "udhaar"}
_HISTORY_LIMIT = 12
# Older turns are a different conversation: feeding them to the AI makes it
# reuse stale customer names in new transactions.
_HISTORY_WINDOW = timedelta(minutes=30)
# How the shopkeeper described the payment: a number ("1250 diya") must be kept
# as said; only "pura paisa diya" means "whatever the DB total comes to".
_PAID_AMOUNT_RE = re.compile(
    r"(?:rs\.?|₹)?\s*\d+(?:\.\d+)?\s*(?:rs\.?|₹|rupa?y[ae]?|rupees?)?\s*"
    r"(?:diy[ae]|di\b|de\s+(?:diy[ae]|di|gaya|gayi)|mil[ae]|jama|paid|cash|online|bhej)",
    re.IGNORECASE,
)
# The paid number itself, Roman or Devanagari: "350 rupaye hi diya",
# "350 रुपये ही दिया", "sirf 500 diye", "1250 mile".
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_STATED_PAID_RE = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*"
    r"(?:rs\.?|₹|rupa?y[ae]?|rupees?|रुपये|रुपए|रूपये|रुपया|रुपय|रु\.?)?\s*"
    r"(?:(?:hi|he|bas|sirf|only|ही|हि)\s+)?"
    r"(?:diy[ae]|diye|di\b|de\s+(?:diy[ae]|di|gaya|gayi|gya)|mil[ae]|jama|bhej[ae]|"
    r"दिया|दिये|दिए|दी|दे\s+(?:दिया|दिए|गया|गई|गयी)|मिले|मिला|जमा|भेजे|भेजा)",
    re.IGNORECASE,
)
_PAID_PREFIX_RE = re.compile(
    r"\b(?:paid|received|mila|mile|upi|gpay|g\s*pay|paytm|phonepe|phone\s*pe|online|cash)"
    r"\s+(?:se\s+|me\s+|mein\s+|kiye\s+|kiya\s+)?(?:rs\.?|₹)?\s*\d+"
    r"|\d+\s*(?:rs\.?|₹|rupa?y[ae]?|rupees?)?\s*(?:upi|gpay|g\s*pay|paytm|phonepe|phone\s*pe|online)\b",
    re.IGNORECASE,
)
_PAID_FULL_RE = re.compile(
    r"\b(?:pura|poora|pure|poore|puree|puri|poori|full|saara|sara|saare|sab|paid\s+in\s+full)\b"
    r"|\bpais[ae]\s+(?:de\s+(?:diy[ae]|gaya|gayi)|mil\s+gay[ae]|diy[ae]|diye|mil[ae])"
    r"|\bpaid\b|\bcash\b"
    r"|पूरे|पूरा|पूरी|सारे|पैसे\s+(?:दे\s+)?(?:दिए|दिये|दिया|मिल\s+गए|मिले)",
    re.IGNORECASE,
)
# The bot asked about money and the reply is just a number: that is the paid amount.
_MONEY_QUESTION_RE = re.compile(r"\b(?:paisa|paise|payment|amount|kitna\s+mila|kitne\s+mile)\b",
                                re.IGNORECASE)
_BARE_NUMBER_RE = re.compile(r"^\s*(?:rs\.?|₹)?\s*(\d+(?:\.\d+)?)\s*(?:rs|rupa?y[ae]?|rupees?|रुपये|रुपए)?\s*[.!।]?\s*$",
                             re.IGNORECASE)


_DIGIT_GROUP_RE = re.compile(r"(?<=\d),(?=\d{2,3}\b)")
# "दो हज़ार रुपये दिया" / "paanch sau rupaye diye": a money amount said in words.
_MONEY_SAID_RE = re.compile(
    r"(?:rupa?y[ae]?|rupees?|rs\.?|₹|रुपये|रुपए|रूपये|रुपया|हज़ार|हजार|सौ|hazaa?r|sau)\s*"
    r"(?:(?:hi|he|bas|sirf|ही)\s+)?"
    r"(?:diy[ae]|diye|de\s+diy[ae]|mil[ae]|jama|दिया|दिये|दिए|दी|दे\s+(?:दिया|दिए)|मिले|मिला|जमा)",
    re.IGNORECASE,
)


def _plain_numbers(text: str) -> str:
    """Devanagari digits → ASCII and "5,000" / "1,20,000" → 5000 / 120000."""
    return _DIGIT_GROUP_RE.sub("", text.translate(_DEV_DIGITS))


def _stated_paid_amount(text: str) -> float | None:
    """The one paid amount the message states as a number, else None (none,
    or several different ones: then the AI's split is kept)."""
    values = {float(m.group(1)) for m in _STATED_PAID_RE.finditer(_plain_numbers(text))}
    return values.pop() if len(values) == 1 else None


def _paid_statement(text: str) -> str | None:
    """'amount' when a paid amount is given as a number, 'full' for "pura paisa
    diya" style, None when the message says nothing about payment."""
    plain = _plain_numbers(text)
    if (_PAID_AMOUNT_RE.search(plain) or _PAID_PREFIX_RE.search(plain)
            or _stated_paid_amount(text) is not None or _MONEY_SAID_RE.search(plain)):
        return "amount"
    if _PAID_FULL_RE.search(text):
        return "full"
    return None


def _annotate_paid_statement(
    parsed: dict, raw_message: str, pending_clarification: dict | None,
) -> None:
    """Mark sale transactions with paid_stated, carried over from the pending
    transaction when this message says nothing about payment."""
    stated = _paid_statement(raw_message)
    amount = _stated_paid_amount(raw_message) if stated == "amount" else None
    if stated is None and pending_clarification:
        bare = _BARE_NUMBER_RE.match(_plain_numbers(raw_message))
        if bare and _MONEY_QUESTION_RE.search(pending_clarification.get("assistant_question") or ""):
            stated, amount = "amount", float(bare.group(1))
    if stated is None and pending_clarification:
        prev = (pending_clarification.get("full_ai_response") or {}).get("transactions") or []
        source = next((t for t in prev if t.get("paid_stated")), None)
        if source:
            stated, amount = source.get("paid_stated"), source.get("paid_stated_amount")
    sales = [tx for tx in parsed.get("transactions") or [] if tx.get("type") == "sale"]
    if stated is None:
        # Nothing was said about money (here or earlier in this order): paid is 0.
        # The model sometimes made one up from an item's amount ("10,000 की red
        # rice" became Mila 10000) or from half the total.
        for tx in sales:
            if tx.get("amount_paid"):
                _logger.info("dropped unstated paid amount %s", tx.get("amount_paid"))
            tx["amount_paid"] = None
        return
    for tx in sales:
        if len(sales) == 1 and stated == "amount" and amount is not None:
            # The shopkeeper's own number wins over the model's split, which
            # sometimes reads "350 ही दिया" as the bill total.
            tx["amount_paid"] = amount
            tx["paid_stated_amount"] = amount
        if tx.get("amount_paid") is not None:
            tx.setdefault("paid_stated", stated)


def _default_unstated_payment(parsed: dict) -> None:
    """A sale where nothing was said about payment: paid 0, shown as such in the
    summary so the shopkeeper fills it in the card instead of being asked."""
    for tx in parsed.get("transactions") or []:
        if tx.get("type") == "sale" and tx.get("amount_paid") is None:
            tx["amount_paid"] = 0
            tx["paid_unstated"] = True


def _quantity_question(names: list[str], parsed: dict) -> str:
    """Ask for missing quantities — and, when the payment is unknown too, for the
    amount in the same message, so the shopkeeper answers once instead of twice."""
    label = ", ".join(n for n in names if n)
    amount_missing = any(
        tx.get("type") == "sale" and tx.get("amount_paid") is None
        for tx in (parsed.get("transactions") or [])
    )
    del amount_missing  # payment is never asked on a sale (shop's decision)
    return f"{label or 'Product'} ki quantity batao"


_STARTER_RE = re.compile(
    r"^(sale\s*entry|payment\s*received|expense\s*add)(\s*karo)?[.!]?$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class TransactionPushEvent:
    transaction: TransactionModel
    tx_type: str
    customer_name: str
    amount: Decimal

# ── Inventory action builder ──────────────────────────────────────────────────

def _make_inventory_action_product(item: dict) -> InventoryActionProduct:
    raw_name = item.get("name") or ""
    normalized = _normalize_product_name(raw_name)
    unit = item.get("unit") or "kg"
    message = f"{raw_name.capitalize()} inventory mein nahi hai."
    return InventoryActionProduct(
        action="PRODUCT_NOT_FOUND",
        product_name=normalized,
        product_name_raw=raw_name,
        message=message,
        buttons=[
            InventoryActionButton(
                id="add_to_inventory",
                label="Add to Inventory",
                style="primary",
                prefill={"product_name": normalized, "unit": unit},
            ),
            InventoryActionButton(
                id="skip_product",
                label="Skip & Continue",
                style="secondary",
            ),
        ],
    )


# ── Greeting detection ────────────────────────────────────────────────────────

_GREETING_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|helo|namaste|namaskar|sat\s*sri\s*akal|"
    r"kya\s+haal\s*(hai)?|kaise\s+ho|kya\s+chal\s*(raha)?|sab\s+theek|"
    r"good\s+(morning|evening|night|afternoon)|"
    r"thanks?|thank\s+you|dhanyavaad|shukriya|aap\s+kaise)\W*$",
    re.IGNORECASE,
)


def _greeting_reply(msg: str) -> str:
    lower = msg.lower().strip()
    if any(w in lower for w in ["namaste", "namaskar"]):
        return "Namaste! Aaj main aapki kya madad kar sakta hoon?\nSale entry, payment, ya kuch aur?"
    if any(w in lower for w in ["shukriya", "dhanyavaad"]):
        return "Aapka swagat hai! Koi aur kaam ho toh batao."
    if any(w in lower for w in ["thanks", "thank you"]):
        return "You're welcome! Let me know if you need anything else."
    if "good morning" in lower:
        return "Good morning! Aaj ka din accha rahe. Kaise madad kar sakta hoon?"
    if any(w in lower for w in ["good evening", "good night"]):
        return "Good evening! Kaise madad kar sakta hoon aapki?"
    if any(w in lower for w in ["kaise ho", "sab theek", "kya haal", "kya chal"]):
        return "Sab theek hai, shukriya! Batao, aaj kya kaam karna hai?"
    return "Hello! Kaise madad kar sakta hoon? Sale entry, payment, ya kuch aur?"


# ── Helper builders ───────────────────────────────────────────────────────────

def _sale_reply(customer_name: str, amount: Decimal, pending: Decimal, is_credit: bool) -> str:
    base = f"✅ Sale recorded\n💰 ₹{amount:,.0f}\n👤 {customer_name}"
    if is_credit and pending > 0:
        return f"{base}\n⏳ Baaki: ₹{pending:,.0f}"
    return base


def _balance_text(pending: Decimal) -> str:
    if pending < 0:
        return f"advance: ₹{-pending:,.0f}"
    return f"baaki: ₹{pending:,.0f}"


def _balance_line(pending: Decimal) -> str:
    """Remaining dues, or the advance when the customer has paid extra."""
    if pending < 0:
        return f"💚 Advance: ₹{-pending:,.0f}"
    return f"⏳ Remaining: ₹{pending:,.0f}"


def _build_items(raw_items: list) -> list[ResponseItem]:
    return [
        ResponseItem(
            name=item.get("name", ""),
            quantity=float(item.get("quantity") or 0),
            unit=item.get("unit"),
            rate_per_unit=item.get("rate_per_unit"),
            subtotal=float(item.get("subtotal", 0)),
        )
        for item in raw_items
    ]


def _build_push_payload(
    tx_type: str,
    customer_name: str,
    amount: Decimal,
) -> tuple[str, str]:
    if tx_type == "sale":
        return "Sale completed", f"{customer_name}: Rs{amount:,.0f} transaction recorded."
    if tx_type == "payment":
        return "Payment received", f"{customer_name}: Rs{amount:,.0f} payment recorded."
    if tx_type == "udhaar":
        return "Purana baaki added", f"{customer_name}: Rs{amount:,.0f} purana baaki recorded."
    return "Transaction completed", f"{customer_name}: Rs{amount:,.0f} transaction recorded."


async def _send_transaction_push(
    db: AsyncSession,
    user_id: int,
    *,
    transaction_id: int,
    tx_type: str,
    customer_name: str,
    amount: Decimal,
) -> None:
    title, body = _build_push_payload(tx_type, customer_name, amount)
    try:
        await push_notification_service.send_to_user(
            db,
            user_id,
            title=title,
            body=body,
            data={
                "transaction_id": str(transaction_id),
                "transaction_type": tx_type,
                "customer_name": customer_name,
                "amount": str(amount),
            },
        )
    except Exception as exc:  # pragma: no cover - do not break transaction flow
        _logger.warning("Failed to send transaction push notification: %s", exc)


async def _send_push_events(
    db: AsyncSession,
    user_id: int,
    events: list[TransactionPushEvent],
) -> None:
    for event in events:
        await _send_transaction_push(
            db,
            user_id,
            transaction_id=event.transaction.id,
            tx_type=event.tx_type,
            customer_name=event.customer_name,
            amount=event.amount,
        )


def _format_muril_analysis(analysis: dict) -> MurilAnalysisResponse | None:
    """Convert the raw muril_service.analyze() dict to the Pydantic response model."""
    if not analysis:
        return None
    return MurilAnalysisResponse(
        detected_language=analysis.get("detected_language", "hi-Latn"),
        intent=analysis.get("intent", "UNCLEAR"),
        intent_confidence=analysis.get("intent_confidence", 0.0),
        entities=[
            MurilEntityResponse(
                type=e["type"], value=e["value"], score=e["score"]
            )
            for e in analysis.get("entities", [])
            if e.get("score", 0) >= 0.70
        ],
        normalized_text=analysis.get("normalized_text", ""),
    )


# ── History helpers ───────────────────────────────────────────────────────────

async def _get_recent_logs(db: AsyncSession, user_id: int) -> list[MessageLog]:
    result = await db.execute(
        select(MessageLog)
        .where(
            MessageLog.user_id == user_id,
            MessageLog.created_at >= datetime.now(timezone.utc) - _HISTORY_WINDOW,
        )
        .order_by(MessageLog.created_at.desc(), MessageLog.id.desc())
        .limit(_HISTORY_LIMIT)
    )
    logs = result.scalars().all()
    return list(reversed(logs))


def _build_history(logs: list[MessageLog]) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for log in logs:
        history.append({"role": "user", "content": log.user_message})
        if log.ai_response:
            history.append({"role": "assistant", "content": json.dumps(log.ai_response)})
        else:
            history.append({"role": "assistant", "content": log.reply})
    return history


def _get_pending_inventory_action(logs: list[MessageLog]) -> dict | None:
    """Return pending inventory action data if the last response had PRODUCT_NOT_FOUND."""
    if not logs:
        return None
    last_log = logs[-1]
    if not last_log.ai_response:
        return None
    pending_tx = last_log.ai_response.get("__pending_inv_tx")
    if pending_tx is None:
        return None
    return {"pending_tx": pending_tx}


_PRICE_INPUT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:rupye?|rs\.?|/-|per\s+(?:kg|litre|piece|unit))\b",
    re.IGNORECASE,
)


def _looks_like_price_input(msg: str) -> bool:
    """True when message appears to be a user-spoken price (should be blocked after PRODUCT_NOT_FOUND)."""
    return bool(_PRICE_INPUT_RE.search(msg))


def _get_pending_clarification(logs: list[MessageLog]) -> dict | None:
    if not logs:
        return None
    last_log = logs[-1]
    if not last_log.ai_response:
        return None
    clarification = last_log.ai_response.get("clarification_needed")
    if not clarification:
        return None
    return {
        "previous_user_message": last_log.user_message,
        "assistant_question": clarification,
        # Pass the full AI response so _build_messages can replay it accurately
        # instead of injecting a fake {"transactions": []} that loses partial state.
        "full_ai_response": last_log.ai_response,
    }


# ── Customer candidate helpers ────────────────────────────────────────────────

def _candidate_list(
    customers_with_scores: list[tuple],
) -> list[CustomerCandidate]:
    """
    Accepts either:
      • list[Customer]              — plain list (no MuRIL scores)
      • list[tuple[Customer, float]] — MuRIL-ranked pairs
    """
    result: list[CustomerCandidate] = []
    for item in customers_with_scores:
        if isinstance(item, tuple):
            customer, score = item
            sim = round(score, 4) if score > 0.0 else None
        else:
            customer, sim = item, None
        result.append(
            CustomerCandidate(
                id=customer.id,
                name=customer.name,
                phone=customer.phone,
                pending=float(customer.pending),
                similarity_score=sim,
            )
        )
    return result


# ── Draft helpers ─────────────────────────────────────────────────────────────

def _is_complete_sale(tx: dict) -> bool:
    """
    True when enough data has been collected to trigger the inventory check + confirmation.
    rate_per_unit is not checked here — _validate_sale_items enforces the inventory rule
    immediately after, blocking if any product is not found in the catalog.
    """
    if tx.get("type") != "sale":
        return False
    if not tx.get("customer_name"):
        return False
    items = tx.get("items") or []
    if not items:
        return False
    if tx.get("amount_paid") is None:
        return False
    for item in items:
        if not item.get("name"):
            return False
        if item.get("quantity") is None and ai_service.item_said_amount(item) <= 0:
            return False
    return True


# ── Bug 1: Devanagari scrub (defense-in-depth for hardcoded reply strings) ────

_DEVANAGARI_SCRUB_RE = re.compile(r"[ऀ-ॿ]+")


def _scrub(text: str) -> str:
    """Remove any Devanagari characters that slipped into a reply string."""
    return _DEVANAGARI_SCRUB_RE.sub("", text).strip()


# ── Bug 2 Step 3: Inventory validation ───────────────────────────────────────

async def _validate_sale_items(
    db: AsyncSession,
    user_id: int,
    items: list[dict],
) -> list[tuple[dict, str, dict]]:
    """
    For each sale item, determine inventory status.
    Returns list of (item, status, catalog_data) where:
      status       — 'found' | 'ambiguous' | 'not_found'
      catalog_data — dict from find_product_catalog_matches (empty {} for fast-path cases)

    An item the AI marked 'not_found' or 'ambiguous' keeps that status unless
    the catalog has a safe match. Others are checked via find_product_catalog_matches
    (≥ 0.80 threshold).
    """
    results: list[tuple[dict, str, dict]] = []
    for item in items:
        name = (item.get("name") or "").strip()
        if not name:
            continue

        price_source = item.get("price_source", "")

        # The AI's not_found / ambiguous is kept unless the catalog has a safe
        # identity match (≥ 0.80, e.g. typo "brwon rice" → "brown rice"): then
        # the item is found, and _apply_db_prices gives it the DB name and rate.
        if price_source in ("not_found", "ambiguous"):
            catalog = await inventory_service.find_product_catalog_matches(db, user_id, name)
            if catalog.get("top_match_confidence", 0.0) >= 0.80:
                results.append((item, "found", catalog))
            else:
                learned = await _learned_catalog(db, user_id, item)
                results.append(learned or (item, price_source, {}))
            continue

        # Authoritative catalog check for all other cases (including price_source "inventory"
        # or "user" where we still need to confirm the product actually exists in DB)
        catalog = await inventory_service.find_product_catalog_matches(db, user_id, name)
        top_conf = catalog.get("top_match_confidence", 0.0)
        if top_conf >= 0.80:
            results.append((item, "found", catalog))
            continue
        learned = await _learned_catalog(db, user_id, item)
        if learned:
            results.append(learned)
        elif top_conf >= 0.50:
            results.append((item, "ambiguous", catalog))
        else:
            results.append((item, "not_found", catalog))
    return results


async def _learned_catalog(db: AsyncSession, user_id: int, item: dict) -> tuple[dict, str, dict] | None:
    """This shop picked the same product for this word before (see alias_service):
    use it without asking. The item remembers the word, so the summary can say
    so and a change in the draft lowers the trust."""
    name = (item.get("name") or "").strip()
    try:
        product = await alias_service.learned_product(db, user_id, name)
        if not product:
            return None
        catalog = await inventory_service.find_product_catalog_matches(db, user_id, product)
    except Exception as exc:
        _logger.warning("learned product lookup failed for '%s': %s", name, exc)
        return None
    matches = [m for m in catalog.get("matches") or [] if m.get("product_name") == product]
    if not matches:
        return None
    _logger.info("learned product: '%s' → '%s'", name, product)
    return ({**item, "learned_from": name}, "found", {**catalog, "matches": matches})


async def _ambiguous_items_question(
    db: AsyncSession,
    user_id: int,
    item_statuses: list[tuple[dict, str, dict]],
) -> tuple[str, list[ProductOptionGroup]] | None:
    """
    Question to ask when a sale item matched the catalog only loosely, and the
    catalog products to offer as buttons.

    Such items have no confirmed rate, so letting the sale through would record
    them at Rs0. Ask which catalog product was meant instead.
    """
    groups: list[ProductOptionGroup] = []
    unmatched: list[str] = []
    for item, status, catalog in item_statuses:
        if status != "ambiguous":
            continue
        name = (item.get("name") or "").strip()
        if not catalog.get("matches"):
            catalog = await inventory_service.find_product_catalog_matches(db, user_id, name)
        options = [m["product_name"] for m in catalog.get("matches", [])[:5]]
        try:
            earlier = await alias_service.preferred_order(db, user_id, name)
        except Exception:
            earlier = []
        if earlier:
            options = (earlier + [o for o in options if o not in earlier])[:5]
        if options:
            groups.append(ProductOptionGroup(item_name=name, options=options))
        else:
            unmatched.append(name)
    if not groups and not unmatched:
        return None
    lines = [f"'{g.item_name}' — kaunsa product? Neeche se chuniye ya naam likhiye." for g in groups]
    lines += [f"'{n}' inventory mein pakka nahi mila. Sahi product ka naam likhiye." for n in unmatched]
    return "\n".join(lines), groups


# ── Bug 2 Step 4: Order summary for confirmation ──────────────────────────────

def _fmt_qty(qty) -> str:
    """1.25 → "1.25", 9.74 → "9.74", 2.0 → "2" (up to 3 decimals, never rounded to a whole number)."""
    try:
        value = float(qty or 0)
    except (TypeError, ValueError):
        return str(qty)
    return f"{round(value, 3):g}"


_LOOSE_KG_RE = re.compile(
    r"\b(?:rice|chawal|chaawal|chawl|basmati|mansoori|masoori|masuri|kolam|miniket)\b|चावल|राइस|बासमती",
    re.IGNORECASE,
)


# A restaurant's "jeera rice (full)" / "rajma chawal (half)" is a plate, not kg.
_PLATE_RE = re.compile(r"\b(?:full|half|plate|thali|fried|steamed)\b", re.IGNORECASE)


def _item_unit(inventory_unit: str | None, said_unit: str | None, name: str | None) -> str:
    """Unit to show and save for a line. "piece" is only the import default, so a
    unit the shopkeeper said wins over it, and rice sold loose is in kg."""
    inv = (inventory_unit or "").strip().lower()
    said = (said_unit or "").strip().lower()
    if inv and inv != "piece":
        return inv
    if said and said != "piece":
        return said
    if _LOOSE_KG_RE.search(name or "") and not _PLATE_RE.search(name or ""):
        return "kg"
    return inv or said or "piece"


def _build_order_summary(tx: dict) -> str:
    """
    Step 4 confirmation message.
    Format: 'Order Summary: [Product] — Rs[price]/[unit] x [qty] = Rs[total]. Confirm karo?'
    """
    customer = tx.get("customer_name") or "Customer"
    items = tx.get("items") or []
    total = float(tx.get("total_amount") or 0)
    paid = float(tx.get("amount_paid") or 0)
    pending = max(round(total - paid, 2), 0.0)

    lines: list[str] = [f"Order Summary — {customer}:"]
    for item in items:
        name = item.get("name") or ""
        qty = item.get("quantity") or 0
        unit = _item_unit(item.get("unit"), None, item.get("name"))
        rate = item.get("rate_per_unit")
        subtotal = float(item.get("subtotal") or 0)
        if item.get("learned_from"):
            name = f"{name} (pichhli baar wala)"
        said = ai_service.item_said_amount(item)
        if rate is not None:
            lines.append(f"  {name}: Rs{_fmt_qty(rate)}/{unit} x {_fmt_qty(qty)} = Rs{subtotal:.0f}")
        elif said > 0:
            lines.append(f"  {name}: Rs{said:.0f} ka (rate pending)")
        else:
            lines.append(f"  {name}: {_fmt_qty(qty)} {unit} (rate pending)")

    lines.append(f"Total: Rs{total:.0f}")
    if tx.get("paid_unstated") and paid == 0:
        lines.append("Mila: Rs0 (paisa nahi bataya — udhaar maana. Mila ho to Edit karke bhariye)")
    else:
        lines.append(f"Mila: Rs{paid:.0f}")
    if pending > 0:
        lines.append(f"Baaki: Rs{pending:.0f}")
    extra = float(tx.get("extra_paid") or 0)
    if extra > 0:
        lines.append(f"Rs{extra:.0f} zyada mile — confirm par purane udhaar mein jama honge")
    lines.append("Confirm karo?")
    return "\n".join(lines)


def _build_transaction_draft(tx: dict) -> TransactionDraft:
    items = [
        TransactionDraftItem(
            name=item.get("name", ""),
            quantity=float(item.get("quantity") or 0),
            unit=_item_unit(item.get("unit"), None, item.get("name")),
            rate_per_unit=float(item.get("rate_per_unit") or 0),
            subtotal=float(item.get("subtotal") or 0),
            price_source=item.get("price_source", "user"),
        )
        for item in (tx.get("items") or [])
        if item.get("name")
    ]
    total = float(tx.get("total_amount") or 0)
    paid = float(tx.get("amount_paid") or 0)
    pending = max(round(total - paid, 2), 0.0)
    return TransactionDraft(
        type=tx.get("type", "sale"),
        customer_name=tx.get("customer_name"),
        items=items,
        total_amount=total,
        amount_paid=paid,
        pending_amount=pending,
        is_credit=pending > 0,
        note=tx.get("note"),
    )


_OPTION_QUESTION_RE = re.compile(r"^'(.+?)'\s+—\s+kaunsa product", re.IGNORECASE)
_NEW_TX_WORDS_RE = re.compile(
    r"\b(?:ne|ko|liya|liye|li|diya|diye|di|udhaa?r|baaki|baki)\b|ने|को|लिया|लिए|दिया|दिए",
    re.IGNORECASE,
)


def _norm_name(name: str) -> str:
    return " ".join(str(name or "").lower().split())


async def _resolve_product_pick(
    db: AsyncSession,
    user_id: int,
    raw_message: str,
    pending_clarification: dict | None,
) -> dict | None:
    """
    The last reply asked "'rice' — kaunsa product?" and this message names a
    catalog product (a tapped option or a typed name). Put that product into
    the pending sale in code: the model sometimes kept the old name, so the
    same question came back again and again.
    """
    if not pending_clarification:
        return None
    full = pending_clarification.get("full_ai_response") or {}
    sales = [t for t in full.get("transactions") or [] if t.get("type") == "sale"]
    if len(sales) != 1:
        return None
    text = raw_message.strip()
    if not text or len(text.split()) > 6 or _NEW_TX_WORDS_RE.search(text):
        return None
    items = sales[0].get("items") or []
    asked = _OPTION_QUESTION_RE.match(pending_clarification.get("assistant_question") or "")
    target = None
    if asked:
        target = next((i for i in items if _norm_name(i.get("name")) == _norm_name(asked.group(1))), None)
    if target is None:
        target = next((i for i in items if i.get("price_source") == "ambiguous"), None)
    if target is None:
        return None
    try:
        catalog = await inventory_service.find_product_catalog_matches(
            db, user_id, _normalize_product_name(text)
        )
    except Exception as exc:
        _logger.warning("product pick lookup failed: %s", exc)
        return None
    matches = catalog.get("matches") or []
    if catalog.get("top_match_confidence", 0.0) < 0.80 or not matches:
        return None
    best = matches[0]
    tx = json.loads(json.dumps(sales[0]))
    index = items.index(target)
    item = tx["items"][index]
    resolved = dict(full.get("__resolved") or {})
    resolved[_norm_name(target.get("name"))] = best["product_name"]
    price = best.get("last_sale_price") or best.get("last_purchase_price")
    item["name"] = best["product_name"]
    item["price_source"] = "inventory"
    item["rate_per_unit"] = float(price) if price else None
    item["unit"] = _item_unit(best.get("unit"), item.get("unit"), best["product_name"])
    ai_service.price_line(item, price)
    _logger.info("product pick: '%s' → '%s'", target.get("name"), best["product_name"])
    await alias_service.record_pick(db, user_id, target.get("name") or "", best["product_name"])
    return {"transactions": [tx], "confidence": "high", "clarification_needed": None,
            "__resolved": resolved}


def _keep_resolved_products(parsed: dict, pending_clarification: dict | None) -> None:
    """A product the shopkeeper already picked stays picked on later turns,
    even when the model rebuilds the sale from the first message."""
    full = (pending_clarification or {}).get("full_ai_response") or {}
    resolved = dict(full.get("__resolved") or {})
    resolved.update(parsed.get("__resolved") or {})
    if not resolved:
        return
    parsed["__resolved"] = resolved
    pending_customers = {
        _norm_name(t.get("customer_name")) for t in full.get("transactions") or [] if t.get("customer_name")
    }
    for tx in parsed.get("transactions") or []:
        customer = _norm_name(tx.get("customer_name"))
        if customer and pending_customers and customer not in pending_customers:
            continue  # a new customer's sale: their "rice" may be another product
        for item in tx.get("items") or []:
            picked = resolved.get(_norm_name(item.get("name")))
            if picked and _norm_name(picked) != _norm_name(item.get("name")):
                item["name"] = picked
                item["price_source"] = "ambiguous"  # re-checked against the catalog below


def _keep_order_context(parsed: dict, pending_clarification: dict | None) -> None:
    """On a follow-up turn of the same order keep what was already known: the
    rupee amount said for each line ("300 ke red rice") and the customer. The
    model sometimes rebuilt the sale without them, then asked for the customer
    or for quantities again."""
    full = (pending_clarification or {}).get("full_ai_response") or {}
    prev_sales = [t for t in full.get("transactions") or [] if t.get("type") == "sale"]
    sales = [t for t in parsed.get("transactions") or [] if t.get("type") == "sale"]
    if len(prev_sales) != 1 or len(sales) != 1:
        return
    prev, tx = prev_sales[0], sales[0]
    resolved = {**(full.get("__resolved") or {}), **(parsed.get("__resolved") or {})}
    said: dict[str, float] = {}
    for item in prev.get("items") or []:
        amount = ai_service.item_said_amount(item)
        if amount > 0:
            said[_norm_name(item.get("name"))] = amount
            picked = resolved.get(_norm_name(item.get("name")))
            if picked:
                said[_norm_name(picked)] = amount
    for item in tx.get("items") or []:
        if ai_service.item_said_amount(item) <= 0:
            amount = said.get(_norm_name(item.get("name")))
            if amount:
                item["amount_said"] = amount
    if not tx.get("customer_name") and prev.get("customer_name"):
        tx["customer_name"] = prev["customer_name"]
        question = parsed.get("clarification_needed") or ""
        if question and re.search(r"\b(?:customer|naam)\b", question, re.IGNORECASE):
            parsed["clarification_needed"] = None


_PRODUCT_ONLY_Q_RE = re.compile(r"\b(?:kaunsa|konsa|kaun\s+sa|which)\b", re.IGNORECASE)
_OTHER_Q_RE = re.compile(
    r"\b(?:paisa|paise|amount|kitna|kitni|kitne|quantity|naam|customer|mobile)\b", re.IGNORECASE,
)
# "Basmati rice ka rate kya hai?" / "Basmati rice ka quantity batao" — asked
# about a line whose rupee amount was already said.
_LINE_Q_RE = re.compile(r"\b(?:rate|quantity|qty|bhav|bhaav)\b", re.IGNORECASE)
_NOT_LINE_Q_RE = re.compile(r"\b(?:paisa|paise|amount|naam|customer|mobile|diya|mila)\b", re.IGNORECASE)


_SOUND_TAG_RE = re.compile(r"\[[^\]\n]{1,40}\]")
_HESITATION_RE = re.compile(r"(?<!\S)(?:अ+|उ+म+|ummm*|uhh*|aaa+)[,.।]?(?=\s|$)", re.IGNORECASE)


def _strip_voice_noise(message: str) -> str:
    """Drop speech-to-text sound tags ("[Musik]", "[अधिसूचना की आवाज़]") and bare
    hesitation sounds ("अ,", "अअअ", "umm"), which made the parser give up."""
    text = _SOUND_TAG_RE.sub(" ", message or "")
    text = _HESITATION_RE.sub(" ", text)
    text = re.sub(r"\s+([,.।])", r"\1", text)
    text = re.sub(r"^[\s,.।]+", "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


async def _product_question_already_answered(
    db: AsyncSession, user_id: int, parsed: dict, question: str,
) -> bool:
    """True when the model's question only asks which product, and every sale
    item is settled by the catalog or this shop's learned picks."""
    product_only = _PRODUCT_ONLY_Q_RE.search(question or "") and not _OTHER_Q_RE.search(question or "")
    line_only = _LINE_Q_RE.search(question or "") and not _NOT_LINE_Q_RE.search(question or "")
    if not (product_only or line_only):
        return False
    sales = [t for t in parsed.get("transactions") or [] if t.get("type") == "sale"]
    if not sales:
        return False
    for tx in sales:
        if tx.get("amount_paid") is None:
            return False
        items = [i for i in tx.get("items") or [] if (i.get("name") or "").strip()]
        if not items or any(
            i.get("quantity") in (None, 0) and ai_service.item_said_amount(i) <= 0 for i in items
        ):
            return False
        statuses = await _validate_sale_items(db, user_id, items)
        if any(status != "found" for _, status, _ in statuses):
            return False
        if line_only and not product_only:
            for item, _, catalog_data in statuses:
                best = (catalog_data.get("matches") or [{}])[0]
                has_rate = best.get("last_sale_price") or best.get("last_purchase_price")
                if ai_service.item_said_amount(item) <= 0 and not has_rate:
                    return False  # a real rate question: the shop has no price for it
    return True


async def _ambiguous_question_for_parsed(
    db: AsyncSession,
    user_id: int,
    parsed: dict,
) -> tuple[str, list[ProductOptionGroup]] | None:
    """Product question (and options) for the first sale that has an ambiguous item and no
    not_found item (those get Add/Skip buttons instead)."""
    for tx in parsed.get("transactions") or []:
        if tx.get("type") != "sale":
            continue
        items = [i for i in tx.get("items") or [] if (i.get("name") or "").strip()]
        if not any(i.get("price_source") == "ambiguous" for i in items):
            continue
        statuses = await _validate_sale_items(db, user_id, items)
        if any(status == "not_found" for _, status, _ in statuses):
            continue
        asked = await _ambiguous_items_question(db, user_id, statuses)
        if asked:
            return asked
    return None


# ── Bug 4: Server-side DB price verification ─────────────────────────────────

def _apply_db_prices(
    tx: dict,
    item_statuses: list[tuple[dict, str, dict]],
) -> dict:
    """
    Rebuild sale items with DB-confirmed names and prices (Bug 4).

    - found items: replace name with DB product_name and rate with DB last_sale_price
      (fallback: last_purchase_price). Recalculate subtotal.
    - ambiguous items: kept as-is (null rate, excluded from total).
    - not_found items: should not appear here (caller handles Bug 3 first).

    Fresh total = SUM of found-item subtotals only (per spec: exclude unconfirmed lines).
    If amount_paid == original total (full-payment indicator), update to fresh total.
    """
    new_items: list[dict] = []
    for item, status, catalog_data in item_statuses:
        if status == "found" and catalog_data.get("matches"):
            best = catalog_data["matches"][0]
            db_name = best["product_name"]
            db_price = best.get("last_sale_price") or best.get("last_purchase_price")
            new_item = {
                **item,
                "name": db_name,
                "rate_per_unit": float(db_price) if db_price else None,
                "price_source": "inventory",
                "unit": _item_unit(best.get("unit"), item.get("unit"), db_name),
            }
            # "300 ke red rice" keeps Rs300; quantity follows from the rate.
            ai_service.price_line(new_item, db_price)
            new_items.append(new_item)
        else:
            # ambiguous — keep as-is, rate stays null, excluded from total
            new_items.append(item)

    # Total: only items with a confirmed DB rate (not null)
    fresh_total = round(sum(
        float(i.get("subtotal") or 0)
        for i in new_items
        if i.get("rate_per_unit") is not None
    ), 2)

    original_total = float(tx.get("total_amount") or 0)
    original_paid = float(tx.get("amount_paid") or 0)

    stated = tx.get("paid_stated")
    if stated == "full":
        # "pura paisa diya": paid whatever the DB-priced total is
        amount_paid = fresh_total
    elif stated == "amount":
        # "1250 diya": keep what the shopkeeper said, even above the total
        said = tx.get("paid_stated_amount")
        amount_paid = float(said) if said is not None else original_paid
    else:
        # Unknown wording: if paid ≥ AI-calculated total, lock to fresh total
        amount_paid = fresh_total if original_paid >= original_total and original_total > 0 else min(original_paid, fresh_total)
    pending = max(round(fresh_total - amount_paid, 2), 0.0)
    extra = max(round(amount_paid - fresh_total, 2), 0.0)

    learned = [
        {"said": i["learned_from"], "product": i.get("name")}
        for i in new_items if i.get("learned_from")
    ]
    return {
        **tx,
        **({"__learned": learned} if learned else {}),
        "items": new_items,
        "total_amount": fresh_total,
        "calculated_total": fresh_total,
        "amount_paid": amount_paid,
        "pending_amount": pending if pending > 0 else None,
        "extra_paid": extra if extra > 0 else None,
        "is_credit": pending > 0,
        "total_matches": True,
    }


# ── Transaction processor ─────────────────────────────────────────────────────

async def _process_tx(
    db: AsyncSession,
    user_id: int,
    tx: dict,
) -> tuple[str | None, TransactionDetail | None, ChatResponse | None, TransactionPushEvent | None]:
    """
    Process a single parsed transaction dict.

    Returns (reply, detail, clarification_response, push_event):
    - Customer clarification needed : (None, None, ChatResponse, None)
    - Processed ok                  : (reply_str, TransactionDetail, None, push_event?)
    - Error                         : (error_msg, TransactionDetail(error), None, None)
    """
    tx_type = tx.get("type", "").lower()

    if tx_type not in _VALID_TYPES:
        msg = "Thoda clear likhiye"
        return msg, TransactionDetail(type=tx_type or "unknown", status="error", message=msg), None, None

    # ── Query ─────────────────────────────────────────────────────────────────
    if tx_type == "query":
        customer_name = tx.get("customer_name")
        if not customer_name:
            msg = "Kis customer ka hisaab chahiye? Naam likhiye"
            return msg, TransactionDetail(type="query", status="error", message=msg), None, None

        # Only look up: a balance question must never create a customer
        # (a misread name like "Diya Pahele" used to become a new customer).
        matches = await customer_service.search_by_name_with_muril(db, user_id, customer_name)
        exact = [c for c, _ in matches if c.name.strip().lower() == customer_name.strip().lower()]
        if not matches:
            msg = f"'{customer_name}' naam ka koi customer nahi mila"
            return msg, TransactionDetail(type="query", status="error", message=msg), None, None
        if not exact and len(matches) > 1:
            lines = [f"'{customer_name}' naam ke {len(matches)} customer hain:"]
            lines += [f"👤 {c.name}: {_balance_text(c.pending)}" for c, _ in matches[:5]]
            msg = "\n".join(lines)
            return msg, TransactionDetail(type="query", status="recorded", message=msg), None, None
        customer = exact[0] if exact else matches[0][0]
        msg = f"👤 {customer.name} ka {_balance_text(customer.pending)}"
        return msg, TransactionDetail(
            type="query",
            status="recorded",
            customer_name=customer.name,
            customer_total_pending=float(customer.pending),
            message=msg,
        ), None, None

    # ── Amount ────────────────────────────────────────────────────────────────
    try:
        # A sale still being built has total_amount null: that is 0 here, not
        # an error ("Amount sahi likhiye" blocked the Add/Skip buttons).
        amount = Decimal(str(tx.get("total_amount") or 0))
        if amount < 0:
            raise ValueError
    except (ValueError, Exception):
        msg = "Amount sahi likhiye"
        return msg, TransactionDetail(type=tx_type, status="error", message=msg), None, None

    if tx_type == "udhaar" and amount <= 0:
        q = "Kitna purana baaki hai? Amount batao 💰"
        return None, None, ChatResponse(reply=q, clarification_needed=q), None

    raw_items: list = tx.get("items", [])
    note: str | None = tx.get("note")
    is_credit: bool = bool(tx.get("is_credit", False))
    pending_raw = tx.get("pending_amount")
    pending_amount = Decimal(str(pending_raw)) if pending_raw is not None else Decimal("0")
    response_items = _build_items(raw_items)

    # ── Purchase ──────────────────────────────────────────────────────────────
    if tx_type == "purchase":
        recorded_tx = await transaction_service.record_purchase(db, user_id, amount, raw_items, note)
        msg = f"🛒 Purchase recorded: ₹{amount:,.0f}"
        return msg, TransactionDetail(
            type="purchase", status="recorded",
            total_amount=float(amount), amount_paid=float(amount),
            is_credit=False, items=response_items, note=note, message=msg,
        ), None, TransactionPushEvent(
            transaction=recorded_tx,
            tx_type="purchase",
            customer_name="Purchase",
            amount=amount,
        )

    # ── Expense ───────────────────────────────────────────────────────────────
    if tx_type == "expense":
        recorded_tx = await transaction_service.record_expense(db, user_id, amount, note)
        msg = f"💸 Expense added: ₹{amount:,.0f}"
        return msg, TransactionDetail(
            type="expense", status="recorded",
            total_amount=float(amount), amount_paid=float(amount),
            is_credit=False, items=[], note=note, message=msg,
        ), None, TransactionPushEvent(
            transaction=recorded_tx,
            tx_type="expense",
            customer_name="Expense",
            amount=amount,
        )

    # ── Sale — product name mandatory ─────────────────────────────────────────
    if tx_type == "sale":
        has_product = any(item.get("name", "").strip() for item in raw_items)
        if not has_product:
            q = "Kaunsa product add karna hai?"
            return None, None, ChatResponse(reply=q, clarification_needed=q), None

        # Early not-found check: the AI already marked items as price_source: "not_found".
        # Show Add/Skip buttons immediately — before the complete-sale gate — so the user
        # can resolve inventory issues even when customer_name or amount_paid is still null.
        early_not_found = [
            item for item in raw_items
            if item.get("name", "").strip() and item.get("price_source") == "not_found"
        ]
        if early_not_found:
            action_products = [_make_inventory_action_product(item) for item in early_not_found]
            not_found_names = ", ".join(item["name"] for item in early_not_found)
            msg = (
                f"{not_found_names} inventory mein nahi hai. "
                "Add to inventory or skip to continue."
            )
            pending_tx_with_status = {**tx, "status": "BLOCKED_PRODUCT_NOT_IN_INVENTORY"}
            return None, None, ChatResponse(
                reply=msg,
                inventory_action_needed=action_products,
                pending_transaction=pending_tx_with_status,
            ), None

        # Step 3: Verify every item exists in inventory (confidence ≥ 0.80)
        item_statuses = await _validate_sale_items(db, user_id, raw_items)

        # Loosely matched products: ask which one was meant, before anything else
        # (otherwise the line has no rate and the sale goes through at Rs0).
        # Not-found products are left to the Add/Skip flow below.
        if not any(status == "not_found" for _, status, _ in item_statuses):
            asked = await _ambiguous_items_question(db, user_id, item_statuses)
            if asked:
                question, groups = asked
                return None, None, ChatResponse(
                    reply=question, clarification_needed=question, product_options=groups,
                ), None

        # ── Complete sale → Step 3 inventory check + Step 4 confirmation ──────
        if _is_complete_sale(tx):

            # Bug 3: not-found products → return inline Add/Skip action buttons
            not_found_items = [(item, cat) for item, status, cat in item_statuses if status == "not_found"]
            if not_found_items:
                action_products = [_make_inventory_action_product(item) for item, _ in not_found_items]
                not_found_names = ", ".join(item["name"] for item, _ in not_found_items)
                msg = (
                    f"{not_found_names} inventory mein nahi hai. "
                    "Add to inventory or skip to continue."
                )
                pending_tx_with_status = {**tx, "status": "BLOCKED_PRODUCT_NOT_IN_INVENTORY"}
                return None, None, ChatResponse(
                    reply=msg,
                    inventory_action_needed=action_products,
                    pending_transaction=pending_tx_with_status,
                ), None

            # Bug 4: found items with NULL/zero price in DB → block, ask user to update
            no_price_names: list[str] = []
            for item, status, catalog in item_statuses:
                if status == "found" and catalog.get("matches"):
                    best = catalog["matches"][0]
                    price = best.get("last_sale_price") or best.get("last_purchase_price")
                    if not price or float(price) == 0:
                        no_price_names.append(best["product_name"])
            if no_price_names:
                lines = [
                    f"{name} has no price set in inventory. Please update the price first."
                    for name in no_price_names
                ]
                msg = "\n".join(lines)
                return None, None, ChatResponse(reply=msg, clarification_needed=msg), None

            # Bug 4: rebuild all items with DB-confirmed names and prices
            rebuilt_tx = _apply_db_prices(tx, item_statuses)

            # Step 4: Show explicit order summary before any transaction is recorded
            draft = _build_transaction_draft(rebuilt_tx)
            summary = _build_order_summary(rebuilt_tx)
            return None, None, ChatResponse(
                reply=summary,
                transaction_draft=draft,
                pending_transaction=rebuilt_tx,
            ), None

        # Guard: items collected but amount_paid still unknown → ask before
        # proceeding to customer lookup, which would trigger a premature flow.
        if tx.get("amount_paid") is None:
            # Never ask on a sale: paid 0 until the shopkeeper fills it in the card.
            tx["amount_paid"] = 0
            tx["paid_unstated"] = True

    # ── Sale / Payment — need customer ────────────────────────────────────────
    customer_name: str | None = tx.get("customer_name")
    if not customer_name:
        msg = "Customer ka naam likhiye"
        return msg, TransactionDetail(type=tx_type, status="error", message=msg), None, None

    # MuRIL-enhanced search returns (Customer, score) tuples
    candidates_with_scores = await customer_service.search_by_name_with_muril(
        db, user_id, customer_name
    )
    candidate_objs = [c for c, _ in candidates_with_scores]

    # No match → new customer, ask phone
    if not candidate_objs:
        return None, None, ChatResponse(
            reply=(
                f"'{customer_name}' system mein nahi hain.\n"
                "Unka phone number kya hai? (ya 'skip' likho)"
            ),
            customer_candidates=[],
            pending_transaction=tx,
        ), None

    # Multiple matches (or single) — always show selection; never auto-confirm
    reply_text = (
        f"'{customer_name}' naam ke {len(candidate_objs)} customer hain — sahi wala select karo "
        if len(candidate_objs) >= 2
        else f"'{customer_name}' naam ka customer mila — confirm karo ya naya customer add karo "
    )
    return None, None, ChatResponse(
        reply=reply_text,
        customer_candidates=_candidate_list(candidates_with_scores),
        pending_transaction=tx,
    ), None


# ── Bug 3: Inline inventory actions ──────────────────────────────────────────

async def _resume_after_inventory_change(
    db: AsyncSession,
    user_id: int,
    tx: dict,
    prefix_msg: str,
) -> ChatResponse:
    """
    Re-run the full sale validation pipeline on a (possibly mutated) pending_transaction
    and return the next appropriate ChatResponse.  Used by both add and skip paths.
    """
    raw_items = tx.get("items", [])
    if not raw_items:
        return ChatResponse(
            reply=f"{prefix_msg}\nNo remaining products in order.",
            clarification_needed="No remaining products in order.",
        )

    item_statuses = await _validate_sale_items(db, user_id, raw_items)

    # Still some not-found products → show Add/Skip buttons for the remaining ones
    not_found_items = [(item, cat) for item, status, cat in item_statuses if status == "not_found"]
    if not_found_items:
        action_products = [_make_inventory_action_product(item) for item, _ in not_found_items]
        not_found_names = ", ".join(item["name"] for item, _ in not_found_items)
        msg = f"{prefix_msg}\n{not_found_names} inventory mein nahi hai. Add to inventory or skip to continue."
        pending_tx_with_status = {**tx, "status": "BLOCKED_PRODUCT_NOT_IN_INVENTORY"}
        return ChatResponse(
            reply=msg,
            inventory_action_needed=action_products,
            pending_transaction=pending_tx_with_status,
        )

    # Loosely matched products → ask which one was meant (no Rs0 lines)
    asked = await _ambiguous_items_question(db, user_id, item_statuses)
    if asked:
        question, groups = asked
        msg = f"{prefix_msg}\n{question}"
        # Log it as a pending clarification so the user's typed answer is merged
        # into this transaction on the next turn.
        await _log(db, user_id, prefix_msg, {
            "transactions": [tx], "confidence": "medium", "clarification_needed": question,
        }, msg)
        return ChatResponse(
            reply=msg, clarification_needed=msg, pending_transaction=tx, product_options=groups,
        )

    # Found items with no price → block
    no_price_names: list[str] = []
    for item, status, catalog in item_statuses:
        if status == "found" and catalog.get("matches"):
            best = catalog["matches"][0]
            price = best.get("last_sale_price") or best.get("last_purchase_price")
            if not price or float(price) == 0:
                no_price_names.append(best["product_name"])
    if no_price_names:
        lines = [
            f"{name} has no price set in inventory. Please update the price first."
            for name in no_price_names
        ]
        msg = f"{prefix_msg}\n" + "\n".join(lines)
        return ChatResponse(reply=msg, clarification_needed=msg)

    # All items resolved — rebuild with DB prices and show confirmation
    rebuilt_tx = _apply_db_prices(tx, item_statuses)
    draft = _build_transaction_draft(rebuilt_tx)
    summary = _build_order_summary(rebuilt_tx)
    return ChatResponse(
        reply=f"{prefix_msg}\n\n{summary}",
        transaction_draft=draft,
        pending_transaction=rebuilt_tx,
    )


async def add_to_inventory_and_resume(
    db: AsyncSession,
    user_id: int,
    req: AddToInventoryRequest,
) -> ChatResponse:
    """
    Bug 3 — "Add to Inventory" inline action.
    Saves the product with the user-supplied price, then re-runs the full sale pipeline
    on the pending transaction and returns the next step (more not-found, or confirmation).
    """
    from app.schemas.inventory import InventoryUpsertRequest  # noqa: PLC0415

    upsert = InventoryUpsertRequest(
        product_name=req.product_name,
        quantity=req.quantity,
        unit=req.unit,
        last_sale_price=req.price_per_unit,
    )
    await inventory_service.upsert_inventory(db, user_id, upsert)
    await db.commit()

    prefix = f"{req.product_name} added to inventory at Rs.{req.price_per_unit:.0f}/{req.unit}. Continuing your order..."
    return await _resume_after_inventory_change(db, user_id, req.pending_transaction, prefix)


async def skip_product_and_resume(
    db: AsyncSession,
    user_id: int,
    req: SkipProductRequest,
) -> ChatResponse:
    """
    Bug 3 — "Skip & Continue" inline action.
    Removes the specified products from the pending order with zero trace, then re-runs
    the sale pipeline on the remaining items.
    """
    tx = req.pending_transaction
    raw_items = tx.get("items", [])

    skipped_lower = {n.lower() for n in req.product_names}
    remaining = [
        item for item in raw_items
        if (item.get("name") or "").lower() not in skipped_lower
    ]

    if not remaining:
        skipped_str = ", ".join(req.product_names)
        return ChatResponse(
            reply=f"{skipped_str} skipped. No remaining products in order.",
            clarification_needed="No remaining products in order.",
        )

    updated_tx = {**tx, "items": remaining}
    skipped_str = ", ".join(req.product_names)
    prefix = f"{skipped_str} skipped. Moving to next item..."
    return await _resume_after_inventory_change(db, user_id, updated_tx, prefix)


# ── Main message handler ──────────────────────────────────────────────────────

async def handle_message(
    db: AsyncSession,
    user_id: int,
    raw_message: str,
    # Flutter pre-processor hints (all optional)
    raw_text: str | None = None,
    script: str | None = None,
    lang_hint: str | None = None,
) -> ChatResponse:
    """
    Full pipeline:
      1. Fetch recent history  ┐ (concurrent)
      2. MuRIL analysis        ┘
      3. AI parse (with MuRIL context injected into LLM prompt)
      4. Validate + record transactions
      5. Log → respond (with muril_analysis attached)
    """
    # Voice typing adds sound tags and hesitations: "[साँस लेने की आवाज़] अ, आकाश ने…"
    raw_message = _strip_voice_noise(raw_message)
    if not raw_message:
        reply = "Awaaz saaf nahi aayi. Dobara boliye ya likhiye."
        await _log(db, user_id, "[sirf awaaz]", None, reply)
        return ChatResponse(reply=reply)

    # ── Greeting fast-path ────────────────────────────────────────────────────
    if _GREETING_RE.match(raw_message.strip()):
        reply = _greeting_reply(raw_message)
        await _log(db, user_id, raw_message, None, reply)
        return ChatResponse(reply=reply)

    # ── Step 1 + 2 (concurrent) ───────────────────────────────────────────────
    # Product extraction needs only the message, so it starts now and runs
    # alongside history + MuRIL instead of after them.
    products_task = ai_service.prefetch_products(raw_message)
    history_task = asyncio.create_task(_get_recent_logs(db, user_id))
    muril_task = asyncio.create_task(
        muril_service.analyze(raw_message, raw_text=raw_text, lang_hint=lang_hint)
    )
    recent_logs, muril_analysis = await asyncio.gather(history_task, muril_task)

    muril_response = _format_muril_analysis(muril_analysis)

    # ── Block price input after PRODUCT_NOT_FOUND ─────────────────────────────
    pending_inventory_action = _get_pending_inventory_action(recent_logs)
    if pending_inventory_action and _looks_like_price_input(raw_message):
        pending_tx = pending_inventory_action["pending_tx"]
        not_found_items = [
            item for item in pending_tx.get("items", [])
            if item.get("price_source") == "not_found" and (item.get("name") or "").strip()
        ]
        if not_found_items:
            if products_task is not None:
                products_task.cancel()
            action_products = [_make_inventory_action_product(item) for item in not_found_items]
            msg = "Price chat mein nahi deta. Inventory mein add karo ya skip karo."
            await _log(db, user_id, raw_message, {"__pending_inv_tx": pending_tx}, msg)
            return ChatResponse(
                reply=msg,
                inventory_action_needed=action_products,
                pending_transaction=pending_tx,
                muril_analysis=muril_response,
            )

    pending_clarification = _get_pending_clarification(recent_logs)
    history = _build_history(recent_logs)
    # Quick-action chips ("Payment received", "Sale entry", "Expense add") start a
    # new transaction: never treat them as the answer to an earlier question.
    if _STARTER_RE.match(raw_message.strip()):
        pending_clarification = None
        history = []

    client_hints: dict | None = None
    if raw_text or script or lang_hint:
        client_hints = {"raw_text": raw_text, "script": script, "lang_hint": lang_hint}

    # ── Fetch shop_type from user's business ──────────────────────────────────
    business = await db.scalar(select(Business).where(Business.owner_id == user_id))
    shop_type = business.shop_type if business else "general"

    # ── Step 3: AI parse ──────────────────────────────────────────────────────
    # A tapped / typed product for "'X' — kaunsa product?" is merged in code.
    picked = await _resolve_product_pick(db, user_id, raw_message, pending_clarification)
    if picked is not None:
        if products_task is not None:
            products_task.cancel()
    parsed = picked if picked is not None else await ai_service.parse_message(
        raw_message,
        history=history,
        pending_clarification=pending_clarification,
        muril_context=muril_analysis,
        client_hints=client_hints,
        shop_type=shop_type,
        db=db,
        user_id=user_id,
        prefetched_products=products_task,
    )

    if parsed is not None:
        _keep_resolved_products(parsed, pending_clarification)
        _keep_order_context(parsed, pending_clarification)
        _annotate_paid_statement(parsed, raw_message, pending_clarification)
        _default_unstated_payment(parsed)

    if parsed is None:
        reply = "Samajh nahi aaya, thoda clear likhiye"
        await _log(db, user_id, raw_message, None, reply)
        return ChatResponse(reply=reply, muril_analysis=muril_response)

    clarification = parsed.get("clarification_needed")
    if clarification:
        # Safety net: AI returned "not found in inventory" as clarification with empty transactions.
        # The AI should have included the partial transaction with price_source: "not_found" items.
        # Detect this pattern and generate inventory_action_needed so the UI shows Add/Skip buttons.
        _inv_not_found_re = re.compile(
            r"^(.+?)\s+is not found in inventory", re.IGNORECASE
        )
        if not parsed.get("transactions"):
            not_found_names: list[str] = []
            for line in clarification.strip().split("\n"):
                m = _inv_not_found_re.match(line.strip())
                if m:
                    not_found_names.append(m.group(1).strip())
            if not_found_names:
                action_products = [
                    InventoryActionProduct(
                        action="PRODUCT_NOT_FOUND",
                        product_name=_normalize_product_name(name),
                        product_name_raw=name,
                        message=f"{name.capitalize()} inventory mein nahi hai.",
                        buttons=[
                            InventoryActionButton(
                                id="add_to_inventory",
                                label="Add to Inventory",
                                style="primary",
                                prefill={"product_name": _normalize_product_name(name), "unit": "kg"},
                            ),
                            InventoryActionButton(
                                id="skip_product",
                                label="Skip & Continue",
                                style="secondary",
                            ),
                        ],
                    )
                    for name in not_found_names
                ]
                msg = (
                    f"{', '.join(not_found_names)} inventory mein nahi hai. "
                    "Add to inventory or skip to continue."
                )
                minimal_tx: dict = {
                    "type": "sale",
                    "status": "BLOCKED_PRODUCT_NOT_IN_INVENTORY",
                    "customer_name": None,
                    "items": [
                        {
                            "name": name,
                            "price_source": "not_found",
                            "quantity": None,
                            "unit": None,
                            "rate_per_unit": None,
                            "subtotal": 0,
                        }
                        for name in not_found_names
                    ],
                    "total_amount": 0,
                    "amount_paid": None,
                    "pending_amount": None,
                    "is_credit": False,
                    "calculated_total": 0,
                    "total_matches": True,
                }
                await _log(db, user_id, raw_message, {**parsed, "__pending_inv_tx": minimal_tx}, msg)
                return ChatResponse(
                    reply=msg,
                    inventory_action_needed=action_products,
                    pending_transaction=minimal_tx,
                    muril_analysis=muril_response,
                )

            # Extended safety net: AI returned transactions: [] but asked for amount.
            # Two-signal: sale verb in message AND amount question in clarification.
            _sale_verb_re = re.compile(
                r"\b(liya|diya|le\s+gaya|kharida|purchased|bought|le\s+li|de\s+diya|lia)\b",
                re.IGNORECASE,
            )
            _amount_q_re = re.compile(
                r"kitna\s+paisa|paisa.*mila|amount.*batao|paisa.*batao|kitna.*mila",
                re.IGNORECASE,
            )
            if _sale_verb_re.search(raw_message) and _amount_q_re.search(clarification):
                _product_entities = [
                    e.get("value", "")
                    for e in (muril_analysis or {}).get("entities", [])
                    if e.get("type") == "PRODUCT" and e.get("score", 0) >= 0.5
                ]
                _qty_q = _quantity_question(_product_entities, {"transactions": [{"type": "sale"}]})
                await _log(db, user_id, raw_message, {**parsed, "clarification_needed": _qty_q}, _qty_q)
                return ChatResponse(
                    reply=_qty_q,
                    confidence="low",
                    clarification_needed=_qty_q,
                    muril_analysis=muril_response,
                )

        # Task 1: If any transaction item is already marked not_found by the AI,
        # bypass this clarification entirely and route to _process_tx so the
        # Add/Skip buttons appear in the VERY FIRST response — before any question.
        _has_not_found = any(
            item.get("price_source") == "not_found" and (item.get("name") or "").strip()
            for tx in (parsed.get("transactions") or [])
            for item in tx.get("items", [])
        )
        if not _has_not_found:
            # Quantity override: AI returned quantity: null → ask before asking for amount.
            _missing_qty = [
                item.get("name", "")
                for tx in (parsed.get("transactions") or [])
                for item in tx.get("items", [])
                if (item.get("name") or "").strip()
                and item.get("quantity") is None
                # "40000 ke basmati": the amount is said, the quantity follows
                # from the rate once the product is chosen — never ask it.
                and ai_service.item_said_amount(item) <= 0
                and item.get("price_source") != "not_found"
            ]
            if _missing_qty:
                q = _quantity_question(_missing_qty, parsed)
                await _log(db, user_id, raw_message, {**parsed, "clarification_needed": q}, q)
                return ChatResponse(
                    reply=q,
                    confidence=parsed.get("confidence", "low"),
                    clarification_needed=q,
                    muril_analysis=muril_response,
                )

            # Inferred-quantity guard: AI set quantity=1 (inferred from "liya/diya")
            # instead of asking. Detected when: message has NO explicit number, has a
            # sale verb, and clarification asks for amount. Quantity MUST be asked first.
            _amount_q_re2 = re.compile(
                r"kitna\s+paisa|paisa.*mila|amount.*batao|paisa.*batao|kitna.*mila",
                re.IGNORECASE,
            )
            _sale_verb_re2 = re.compile(
                r"\b(liya|diya|le\s+gaya|kharida|purchased|bought|le\s+li|de\s+diya|lia)\b",
                re.IGNORECASE,
            )
            _has_explicit_number = bool(re.search(r"\b\d+(?:\.\d+)?\b", raw_message))
            if (
                not _has_explicit_number
                and _sale_verb_re2.search(raw_message)
                and _amount_q_re2.search(clarification or "")
            ):
                # Prefer item names from the transaction, fall back to MuRIL entities.
                _inferred_items = [
                    item.get("name", "")
                    for tx in (parsed.get("transactions") or [])
                    for item in tx.get("items", [])
                    if (item.get("name") or "").strip()
                    and item.get("price_source") != "not_found"
                ]
                if not _inferred_items:
                    _inferred_items = [
                        e.get("value", "")
                        for e in (muril_analysis or {}).get("entities", [])
                        if e.get("type") == "PRODUCT" and e.get("score", 0) >= 0.5
                    ]
                _q2 = _quantity_question(_inferred_items, parsed)
                await _log(db, user_id, raw_message, {**parsed, "clarification_needed": _q2}, _q2)
                return ChatResponse(
                    reply=_q2,
                    confidence="low",
                    clarification_needed=_q2,
                    muril_analysis=muril_response,
                )

            # A sale item matched the catalog only loosely ("masmati rice" → several
            # basmati products): ask which product, with the options, instead of
            # the AI's own question (it asked for a rate and showed no options).
            asked = await _ambiguous_question_for_parsed(db, user_id, parsed)
            if asked:
                product_q, groups = asked
                await _log(db, user_id, raw_message, {**parsed, "clarification_needed": product_q}, product_q)
                return ChatResponse(
                    reply=product_q,
                    confidence="low",
                    clarification_needed=product_q,
                    product_options=groups,
                    muril_analysis=muril_response,
                )

            if await _product_question_already_answered(db, user_id, parsed, clarification):
                # The model asked which product, but this shop's earlier picks
                # settle it: go on without asking.
                parsed["clarification_needed"] = None
            else:
                # Bug 1: scrub any Devanagari that slipped past ai_service post-processing
                clarification = _scrub(clarification)
                await _log(db, user_id, raw_message, parsed, clarification)
                return ChatResponse(
                    reply=clarification,
                    confidence=parsed.get("confidence", "low"),
                    clarification_needed=clarification,
                    muril_analysis=muril_response,
                )
        # else: fall through to _process_tx — it will detect the not_found items
        # and return inventory_action_needed with the pending_transaction.

    transactions = parsed.get("transactions", [])
    if not transactions:
        reply = "Samajh nahi aaya, thoda clear likhiye"
        await _log(db, user_id, raw_message, parsed, reply)
        return ChatResponse(reply=reply, muril_analysis=muril_response)

    # When resolving a pending clarification, only process the first transaction.
    if pending_clarification and len(transactions) > 1:
        transactions = transactions[:1]

    # ── Step 4: process each transaction ─────────────────────────────────────
    replies: list[str] = []
    tx_details: list[TransactionDetail] = []
    push_events: list[TransactionPushEvent] = []

    for tx in transactions:
        reply_str, detail, clarification_resp, push_event = await _process_tx(db, user_id, tx)

        if clarification_resp is not None:
            log_response = parsed
            if clarification_resp.clarification_needed:
                log_response = {**parsed, "clarification_needed": clarification_resp.clarification_needed}
            if clarification_resp.inventory_action_needed and clarification_resp.pending_transaction:
                log_response = {**log_response, "__pending_inv_tx": clarification_resp.pending_transaction}
            await _log(db, user_id, raw_message, log_response, clarification_resp.reply)
            clarification_resp.muril_analysis = muril_response
            return clarification_resp

        if reply_str:
            replies.append(reply_str)
        if detail:
            tx_details.append(detail)
        if push_event:
            push_events.append(push_event)

    if push_events:
        await db.flush()
        await db.commit()
        await _send_push_events(db, user_id, push_events)

    reply = "\n\n".join(replies) if replies else "Samajh nahi aaya, thoda clear likhiye"
    # Bug 1: final scrub on any reply assembled from AI-generated fields
    reply = _scrub(reply)
    await _log(db, user_id, raw_message, parsed, reply)

    return ChatResponse(
        reply=reply,
        transactions=tx_details,
        confidence=parsed.get("confidence", "high"),
        clarification_needed=parsed.get("clarification_needed"),
        muril_analysis=muril_response,
    )


# ── Confirm-customer ──────────────────────────────────────────────────────────

async def confirm_customer(
    db: AsyncSession,
    user_id: int,
    req: CustomerConfirmRequest,
) -> ChatResponse:
    """Called after user picks a customer from the MuRIL-ranked candidate list."""
    tx = req.pending_transaction

    if req.customer_id is not None:
        customer = await customer_service.get_by_id(db, req.customer_id)
        if customer is None or customer.user_id != user_id:
            return ChatResponse(reply="Customer nahi mila. Phir se try karo")
    else:
        name = (req.customer_name or tx.get("customer_name") or "Unknown").strip()
        if req.customer_phone and req.customer_phone.lower() != "skip":
            existing = await customer_service.get_by_phone(db, user_id, req.customer_phone)
            if existing:
                customer = existing
            else:
                customer = await customer_service.create_customer(
                    db, user_id, name, req.customer_phone
                )
        else:
            customer = await customer_service.get_or_create(db, user_id, name)

    try:
        amount = Decimal(str(tx.get("total_amount") or 0))
    except Exception:
        return ChatResponse(reply="Amount sahi nahi hai. Phir se try karo")

    # The same confirm sent again (double tap, retry): never record twice.
    fingerprint = _confirm_fingerprint(tx, customer.id)
    lock = _CONFIRM_LOCKS.setdefault(user_id, asyncio.Lock())
    async with lock:
        earlier = await _recent_confirm(db, user_id, fingerprint)
        if earlier is not None:
            _logger.warning("duplicate confirm ignored for user %s: %s", user_id, fingerprint)
            return ChatResponse(reply=f"Yeh entry pehle hi record ho chuki hai ✅\n\n{earlier}")
        return await _record_confirmed(db, user_id, customer, tx, amount, fingerprint)


_CONFIRM_LOCKS: dict[int, asyncio.Lock] = {}
_DUPLICATE_WINDOW = timedelta(minutes=3)


def _confirm_fingerprint(tx: dict, customer_id: int) -> str:
    items = sorted(
        (str(i.get("name") or "").strip().lower(), str(i.get("quantity")), str(i.get("unit")))
        for i in tx.get("items") or []
    )
    return json.dumps([
        str(tx.get("type") or "").lower(), customer_id,
        str(tx.get("total_amount")), str(tx.get("amount_paid")), items,
    ], sort_keys=True)


async def _recent_confirm(db: AsyncSession, user_id: int, fingerprint: str) -> str | None:
    """Reply of an identical confirm recorded in the last few minutes, if any."""
    since = datetime.now(timezone.utc) - _DUPLICATE_WINDOW
    logs = (await db.execute(
        select(MessageLog)
        .where(MessageLog.user_id == user_id, MessageLog.created_at >= since)
        .order_by(MessageLog.id.desc())
        .limit(20)
    )).scalars().all()
    for log in logs:
        if (log.ai_response or {}).get("__confirm_fp") == fingerprint:
            return log.reply
    return None


async def _record_confirmed(
    db: AsyncSession,
    user_id: int,
    customer,
    tx: dict,
    amount: Decimal,
    fingerprint: str,
) -> ChatResponse:
    tx_type = tx.get("type", "").lower()

    raw_items: list = tx.get("items", [])
    note: str | None = tx.get("note")
    is_credit: bool = bool(tx.get("is_credit", False))
    pending_raw = tx.get("pending_amount")
    pending_amount = Decimal(str(pending_raw)) if pending_raw is not None else Decimal("0")
    response_items = _build_items(raw_items)

    if tx_type == "sale":
        await alias_service.confirm_feedback(db, user_id, tx)
        recorded_tx = await transaction_service.record_sale(
            db, user_id, customer, amount, pending_amount, is_credit, raw_items, note
        )
        msg = _sale_reply(customer.name, amount, pending_amount, is_credit)
        # Paid more than this sale's total: the rest goes against old udhaar.
        try:
            extra = Decimal(str(tx.get("extra_paid") or 0))
        except Exception:
            extra = Decimal("0")
        if extra > 0:
            old_pending = customer.pending
            await transaction_service.record_payment(
                db, user_id, customer, extra, "Sale ke saath zyada mila",
            )
            if old_pending > 0:
                msg += f"\n➕ ₹{extra:,.0f} zyada mile — purane udhaar mein jama"
            else:
                msg += f"\n➕ ₹{extra:,.0f} zyada mile (koi purana udhaar nahi tha)"
        confirmed_log = {"transactions": [], "confidence": "high", "clarification_needed": None,
                         "__confirm_fp": fingerprint}
        phone_part = f" ({customer.phone})" if customer.phone else ""
        await _log(db, user_id, f"[Confirmed: {customer.name}{phone_part}]", confirmed_log, msg)
        await db.flush()
        await db.commit()
        await _send_transaction_push(
            db,
            user_id,
            transaction_id=recorded_tx.id,
            tx_type="sale",
            customer_name=customer.name,
            amount=amount,
        )
        return ChatResponse(
            reply=msg,
            transactions=[TransactionDetail(
                type="sale", status="recorded",
                customer_name=customer.name,
                total_amount=float(amount),
                amount_paid=float(amount - pending_amount),
                pending_amount=float(pending_amount) if pending_amount > 0 else None,
                customer_total_pending=float(customer.pending),
                is_credit=is_credit,
                items=response_items,
                note=note,
                message=msg,
            )],
        )

    if tx_type == "payment":
        recorded_tx = await transaction_service.record_payment(db, user_id, customer, amount, note)
        msg = (
            f"✅ Payment received\n💰 ₹{amount:,.0f}\n👤 {customer.name}"
            f"\n{_balance_line(customer.pending)}"
        )
        confirmed_log = {"transactions": [], "confidence": "high", "clarification_needed": None,
                         "__confirm_fp": fingerprint}
        phone_part = f" ({customer.phone})" if customer.phone else ""
        await _log(db, user_id, f"[Confirmed: {customer.name}{phone_part}]", confirmed_log, msg)
        await db.flush()
        await db.commit()
        await _send_transaction_push(
            db,
            user_id,
            transaction_id=recorded_tx.id,
            tx_type="payment",
            customer_name=customer.name,
            amount=amount,
        )
        return ChatResponse(
            reply=msg,
            transactions=[TransactionDetail(
                type="payment", status="recorded",
                customer_name=customer.name,
                total_amount=float(amount), amount_paid=float(amount),
                customer_total_pending=float(customer.pending),
                is_credit=False, items=[], note=note, message=msg,
            )],
        )

    if tx_type == "udhaar":
        recorded_tx = await transaction_service.record_udhaar(db, user_id, customer, amount)
        msg = (
            f"✅ Purana baaki add hua\n💰 ₹{amount:,.0f}\n👤 {customer.name}"
            f"\n{_balance_line(customer.pending).replace('Remaining', 'Total baaki')}"
        )
        confirmed_log = {"transactions": [], "confidence": "high", "clarification_needed": None,
                         "__confirm_fp": fingerprint}
        phone_part = f" ({customer.phone})" if customer.phone else ""
        await _log(db, user_id, f"[Confirmed: {customer.name}{phone_part}]", confirmed_log, msg)
        await db.flush()
        await db.commit()
        await _send_transaction_push(
            db,
            user_id,
            transaction_id=recorded_tx.id,
            tx_type="udhaar",
            customer_name=customer.name,
            amount=amount,
        )
        return ChatResponse(
            reply=msg,
            transactions=[TransactionDetail(
                type="udhaar", status="recorded",
                customer_name=customer.name,
                total_amount=float(amount), amount_paid=0.0,
                pending_amount=float(amount),
                customer_total_pending=float(customer.pending),
                is_credit=True, items=[], note=transaction_service.UDHAAR_NOTE, message=msg,
            )],
        )

    return ChatResponse(reply="Transaction type sahi nahi hai")


# ── Confirm-transaction (draft summary card confirmation) ──────────────────────

async def confirm_transaction(
    db: AsyncSession,
    user_id: int,
    req: ConfirmTransactionRequest,
) -> ChatResponse:
    """
    Called when the user taps Confirm on the transaction draft card.
    Applies any edits, searches for the customer, and either:
      - auto-records (single unambiguous match)
      - returns customer_candidates (ambiguous → user selects via /confirm-customer/)
      - asks for phone number (new customer not found)
    """
    tx = req.pending_transaction

    # If customer already selected (e.g. after ambiguity resolution)
    if req.customer_id is not None:
        return await confirm_customer(
            db, user_id,
            CustomerConfirmRequest(customer_id=req.customer_id, pending_transaction=tx),
        )

    customer_name = req.customer_name or tx.get("customer_name")
    if not customer_name:
        return ChatResponse(reply="Customer ka naam batao")

    # MuRIL-enhanced customer search
    candidates_with_scores = await customer_service.search_by_name_with_muril(
        db, user_id, customer_name
    )
    candidate_objs = [c for c, _ in candidates_with_scores]

    # No match → new customer, ask for phone
    if not candidate_objs:
        return ChatResponse(
            reply=(
                f"'{customer_name}' system mein nahi hain.\n"
                "Unka phone number kya hai? (ya 'skip' likho)"
            ),
            customer_candidates=[],
            pending_transaction=tx,
        )

    # Single unambiguous match → auto-confirm and record
    if len(candidate_objs) == 1:
        return await confirm_customer(
            db, user_id,
            CustomerConfirmRequest(customer_id=candidate_objs[0].id, pending_transaction=tx),
        )

    # Multiple matches → let user pick
    reply_text = (
        f"'{customer_name}' naam ke {len(candidate_objs)} customers hain — sahi wala select karo "
    )
    return ChatResponse(
        reply=reply_text,
        customer_candidates=_candidate_list(candidates_with_scores),
        pending_transaction=tx,
    )


# ── Logging ───────────────────────────────────────────────────────────────────

async def _log(
    db: AsyncSession,
    user_id: int,
    user_message: str,
    ai_response: dict | None,
    reply: str,
) -> None:
    db.add(MessageLog(
        user_id=user_id,
        user_message=user_message,
        ai_response=ai_response,
        reply=reply,
    ))

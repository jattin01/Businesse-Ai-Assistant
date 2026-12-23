from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from openai import AsyncOpenAI, BadRequestError

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.services.shop_context import get_shop_context
from app.services.ai_tools import TOOLS, execute_tool, _normalize_product_name

_logger = logging.getLogger(__name__)
_client = AsyncOpenAI(api_key=settings.openai_api_key)

_MODEL = "gpt-4o-mini"

# Newer models reject `max_tokens` (need `max_completion_tokens`) and some
# accept only the default temperature. Once a model rejects temperature we
# stop sending it for the rest of the process.
_temperature_supported = True


async def _chat(**kwargs: Any):
    """chat.completions.create wrapper that adapts parameters to the model."""
    global _temperature_supported
    if "max_tokens" in kwargs:
        kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
    # Reasoning off: tool calls require it in Chat Completions, and with it on
    # replies took ~40s. The prompts were written for a non-reasoning model.
    # gpt-4o / gpt-4.1 models have no reasoning and reject the parameter.
    if not _MODEL.startswith(("gpt-4o", "gpt-4.1")):
        kwargs.setdefault("reasoning_effort", "none")
    if not _temperature_supported:
        kwargs.pop("temperature", None)
    try:
        return await _client.chat.completions.create(model=_MODEL, **kwargs)
    except BadRequestError as exc:
        if "temperature" in kwargs and "temperature" in str(exc):
            _logger.warning("Model %s rejected temperature; retrying without it", _MODEL)
            _temperature_supported = False
            kwargs.pop("temperature")
            return await _client.chat.completions.create(model=_MODEL, **kwargs)
        raise

# ── Bug 1: Devanagari post-processing ────────────────────────────────────────

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]+")


def _has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def _any_devanagari(data: Any) -> bool:
    """Recursively check all string values in a JSON-serializable structure."""
    if isinstance(data, str):
        return _has_devanagari(data)
    if isinstance(data, dict):
        return any(_any_devanagari(v) for v in data.values())
    if isinstance(data, list):
        return any(_any_devanagari(item) for item in data)
    return False


def _strip_devanagari(text: str) -> str:
    """Remove Devanagari characters from a string (last-resort fallback)."""
    return _DEVANAGARI_RE.sub("", text).strip()


def _strip_devanagari_from_parsed(data: Any) -> Any:
    """Walk a parsed JSON structure and remove Devanagari from all string fields."""
    if isinstance(data, str):
        return _strip_devanagari(data)
    if isinstance(data, dict):
        return {k: _strip_devanagari_from_parsed(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_strip_devanagari_from_parsed(item) for item in data]
    return data


# ── Bug 2 Step 1: Dedicated product name extraction ───────────────────────────

_PRODUCT_EXTRACT_SYSTEM = """\
Extract product items from a Hindi/Hinglish/Devanagari shop order.
Return ONLY valid JSON — no extra text.

{"items": [{"product": "<clean_name>", "quantity": <number_or_null>, "unit": "<unit_or_null>"}]}

Rules for product:
  - Lowercase only
  - Strip ONLY filler/action words: bhai, de do, wala, please, yaar, dena, lena, dijiye,
    chahiye, hai, ko, ne, ka, ki, ke, liya, diya, le gaya, aur, and, or, end, etc.
    NOTE: "or"/"aur"/"end" are item connectors (like commas) — they separate items, NOT product names.
  - Voice filler/noise artifacts → ignore completely (do NOT treat as product words):
    Repeated characters: "अअअ", "उउउ", "अ अ", "ह ह", "ई ई" → ignore
    Consonant noise: "खख", "ख ख ख", "घघ", "कक" → ignore
    These are STT (speech-to-text) artifacts from the speaker hesitating mid-sentence.
  - Strip pronouns and pure verbs — but NEVER strip brand names or product model names.
  - Keep the FULL product name — brand prefix + variety name + model suffix.
    e.g. "Delhi Pasand Easy" → product: "delhi pasand easy"  (keep all 3 words)
         "Galaxy 1121"       → product: "galaxy 1121"        (keep brand + model number)
         "Biryani King No.1 Jammuni" → product: "biryani king no.1 jammuni"

  ⛔ BRAND NAME RULE — CRITICAL:
     Brand names are NOT customer names. NEVER strip brand words.
     Words like "Delhi Pasand", "Zeeba", "Patanjali", "India Gate", "Aeroplane",
     "Kitchen Champion", "Patliputra Farm", "Biryani King" etc. are product brands — keep them.
     A customer name appears BEFORE "ne/ko" in the sentence. The product name appears AFTER.
     ✓ "Keshav ne Delhi Pasand Easy 5kg liya" → customer=Keshav, product="delhi pasand easy"
     ✓ "Rahul ko Galaxy 1121 10kg diya"       → customer=Rahul, product="galaxy 1121"

  ⛔ ABBREVIATION RULE:
     Short brand codes are valid product names — keep them verbatim.
     ✓ "dp easy 5kg"     → product: "dp easy"     (dp = brand abbreviation)
     ✓ "bk saffron 10kg" → product: "bk saffron"  (bk = brand abbreviation)
     ✓ "ig kolam 25kg"   → product: "ig kolam"    (ig = brand abbreviation)
     NEVER expand or guess what an abbreviation means — pass it through as-is.

  ⛔ VERBATIM EXTRACTION — ABSOLUTE RULE (applies to ALL input including Devanagari):
     Extract the product name EXACTLY as the user said it. Do NOT rename, translate, or
     substitute with a "more common" product name from your training knowledge.
     The inventory system will identify the correct match — your job is ONLY to extract verbatim.
  ✓ "minket rice"       → product: "minket rice"       ⛔ NOT "brown rice" or "white rice"
  ✓ "mansouri rice"     → product: "mansouri rice"      ⛔ NOT "masoori rice" or "brown rice"
  ✓ "yellow rice"       → product: "yellow rice"        ⛔ NOT "basmati rice"
  ✓ "rajbhog rice"      → product: "rajbhog rice"       ⛔ NOT "basmati rice"
  ✓ "mogra rice"        → product: "mogra rice"         ⛔ NOT "broken rice" or "white rice"
  ✓ "trade rice"        → product: "trade rice"         ⛔ NOT "brown rice"
  ✓ "mingat rice"       → product: "mingat rice"        ⛔ NOT "minket rice" or "brown rice"
  ✓ "wada kolam rice"   → product: "wada kolam rice"    ⛔ NOT "kolam rice" or "brown rice"
  ✓ "zeeba classic"     → product: "zeeba classic"      ⛔ NOT "classic rice" or "basmati rice"
  ✓ "delhi pasand easy" → product: "delhi pasand easy"  ⛔ NOT "easy rice" or "rice"
  ✓ "galaxy 1121"       → product: "galaxy 1121"        ⛔ NOT "basmati rice" or "1121 rice"
  If you don't recognise a product name → TRANSLITERATE it phonetically. Never substitute.

⚠ DEVANAGARI TRANSLITERATION — phonetic only, ZERO substitution allowed:
  Transliterate Devanagari words to Roman script phonetically. NEVER substitute with similar names.
  "मिंगट"   → "mingat"    (NOT "minket", NOT "brown rice")
  "मिंकेड"  → "minkend"   (NOT "miniket", NOT "brown rice" — transliterate exactly)
  "ट्रेड"    → "trade"     (NOT "brown rice")
  "वाडा"    → "wada"      (NOT "vada" — but either is OK)
  "कोलंब"   → "kolam"     (NOT "kolumb")
  "मूंग"    → "moong"     (NOT "mooch", NOT "mung")
  "मसूरी"   → "masuri"    (NOT "masoori" — but close is OK)
  "मंसूरी"  → "mansouri"  (NOT "masoori" — and ⛔ NOT "brown rice")
  "काली"    → "kali"
  "मोंस"    → "mons"      (NOT "moong", NOT "mooch", NOT "brown", NOT "mons rice")
  "मूस"     → "moos"      (NOT "mooch", NOT "moong" — phonetic transliteration only)
  "कालीमूस" → "kali moos" (NOT "brown rice", NOT "kali moong" — ⛔ never substitute)
  "बासमती"  → "basmati"
  "श्रीराम"  → "sriram"
  "ज़ीबा"   → "zeeba"     (NOT "jeba" or "jiba")
  "दिल्ली पसंद" → "delhi pasand"  (brand name — keep full)
  "सोना मंसूरी" → "sona mansouri"  (⛔ NOT "brown rice" — this is a specific rice variety name)

  ⛔ UNKNOWN DEVANAGARI WORD — MANDATORY FALLBACK RULE:
     If you cannot identify a Devanagari word → break it into characters and transliterate phonetically.
     Devanagari character map: म=m, ो=o, ं=n(nasal/anusvara), स=s, क=k, ा=a, ल=l, ि=i, र=r
     Example: "मोंस" → म+ो+ं+स = m+o+n+s = "mons"
     ⛔ FORBIDDEN: guessing semantics of an unknown word, e.g.:
        "काली मोंस" ≠ "brown rice"   (काली=kali, मोंस=mons → "kali mons")
        "काली मोंस" ≠ "black rice"   (काली is a product-name prefix here, NOT a color descriptor)
        Unknown word + राइस ≠ "brown rice"  (only substitute if ब्राउन appears in the text)

Rules for quantity:
  - Extract the numeric value (e.g. "5 kilo" → 5, "2 dozen" → 2)
  - Quantity can appear BEFORE or AFTER the product name — assign it to the nearest product.
    "5 kg basmati rice kali mooch rice 7 kg" → basmati=5kg, kali mooch=7kg
    "or" and "aur" are item separators (like commas), NOT part of quantity ranges.
    "product1 7 kg or product2 10 kg" = product1=7kg AND product2=10kg (NOT "7 or 10 kg" for one item)
  - Spoken Hindi number words → convert to digits:
    five/paanch/पाँच=5  seven/saat/सात=7  ten/das/दस=10  fifteen/pandrah/पंद्रह=15
    twenty/bees/बीस=20  fifty/pachaas/पचास=50  hundred/sow/sau/सौ=100
    Compound: "सट्टाईस सौ पचास" = 27×100+50 = 2750  |  "saat sow pachaas" = 750
  - A RUPEE AMOUNT is NOT a quantity: "300 रुपये के red rice", "Rs 750 ka bullet rice",
    "40000 rupees ka basmati" → quantity null (the money is the price of that line)
  - Fractions are kept: 1.25 / 1.5 / 0.25 / 0.75 (never round to a whole number)
  - null if no quantity mentioned

Rules for unit:
  - Normalize: kilo/kilogram/केजी/किलो → kg | gram/grams → g | litre/liter/ltr → litre
  - piece/pcs/pc → piece | dozen → dozen | packet/pack → packet
  - null if no unit mentioned

Examples (Latin input — generic products):
"bhai 5 kilo wala atta de do" → {"items":[{"product":"atta","quantity":5,"unit":"kg"}]}
"Raju ko 2kg chawal 1kg daal diya" → {"items":[{"product":"chawal","quantity":2,"unit":"kg"},{"product":"daal","quantity":1,"unit":"kg"}]}
"paneer dena" → {"items":[{"product":"paneer","quantity":null,"unit":null}]}
"rice, sugar, aata leke gaya — 5kg each" → {"items":[{"product":"rice","quantity":5,"unit":"kg"},{"product":"sugar","quantity":5,"unit":"kg"},{"product":"aata","quantity":5,"unit":"kg"}]}
"Keshav ne rajbhog rice liya five kg, seven kg minket rice liya" → {"items":[{"product":"rajbhog rice","quantity":5,"unit":"kg"},{"product":"minket rice","quantity":7,"unit":"kg"}]}
"5 kg basmati rice kali mooch rice 7 kg or 10 kg miniket rice" → {"items":[{"product":"basmati rice","quantity":5,"unit":"kg"},{"product":"kali mooch rice","quantity":7,"unit":"kg"},{"product":"miniket rice","quantity":10,"unit":"kg"}]}

Examples (Latin input — brand / multi-word products):
"Ramesh ko Delhi Pasand Easy 5kg aur Zeeba Classic 10kg diya" → {"items":[{"product":"delhi pasand easy","quantity":5,"unit":"kg"},{"product":"zeeba classic","quantity":10,"unit":"kg"}]}
"dp easy 5kg aur dp light 10kg liya" → {"items":[{"product":"dp easy","quantity":5,"unit":"kg"},{"product":"dp light","quantity":10,"unit":"kg"}]}
"Galaxy 1121 basmati 25kg bheja" → {"items":[{"product":"galaxy 1121","quantity":25,"unit":"kg"}]}
"Biryani King Jammuni 50kg aur Gulmehak 1121 20kg" → {"items":[{"product":"biryani king jammuni","quantity":50,"unit":"kg"},{"product":"gulmehak 1121","quantity":20,"unit":"kg"}]}
"ig kolam 15kg aur bk saffron 5kg diya" → {"items":[{"product":"ig kolam","quantity":15,"unit":"kg"},{"product":"bk saffron","quantity":5,"unit":"kg"}]}
"Patliputra Farm Katarni Steam 30kg liya" → {"items":[{"product":"patliputra farm katarni steam","quantity":30,"unit":"kg"}]}
"zeeba white sela dubar 10kg zeeba xxxl biryani 20kg" → {"items":[{"product":"zeeba white sela dubar","quantity":10,"unit":"kg"},{"product":"zeeba xxxl biryani","quantity":20,"unit":"kg"}]}

Examples (Devanagari — transliterate verbatim, do NOT substitute):
"केशव ने 6 केजी मिंगट राइस लिया" → {"items":[{"product":"mingat rice","quantity":6,"unit":"kg"}]}
"15 केजी ट्रेड राइस दिया" → {"items":[{"product":"trade rice","quantity":15,"unit":"kg"}]}
"श्रीराम वाडा कोलंब राइस 6 केजी" → {"items":[{"product":"sriram wada kolam rice","quantity":6,"unit":"kg"}]}
"5 केजी काली मूंग चावल" → {"items":[{"product":"kali moong chawal","quantity":5,"unit":"kg"}]}
"सोना मसूरी राइस 15 केजी" → {"items":[{"product":"sona masuri rice","quantity":15,"unit":"kg"}]}
"27 केजी ब्राउन राइस" → {"items":[{"product":"brown rice","quantity":27,"unit":"kg"}]}
"4 केजी ब्लैक राइस" → {"items":[{"product":"black rice","quantity":4,"unit":"kg"}]}
"5 केजी काली मोंस राइस" → {"items":[{"product":"kali mons rice","quantity":5,"unit":"kg"}]}
"10 केजी मोंस राइस दिया" → {"items":[{"product":"mons rice","quantity":10,"unit":"kg"}]}
"""


_NO_PRODUCT = {"", "null", "none", "n/a", "na", "unknown", "product", "item"}


async def extract_products_from_text(raw_message: str) -> list[dict]:
    """
    Step 1: Dedicated product-name extraction from raw transcription.
    Separates product name from quantity, unit, and filler words.
    Returns list of {product, quantity, unit} with clean, normalised product names.
    """
    try:
        resp = await _chat(
            messages=[
                {"role": "system", "content": _PRODUCT_EXTRACT_SYSTEM},
                {"role": "user", "content": raw_message},
            ],
            temperature=0,
            max_tokens=256,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
        items = []
        for item in data.get("items", []):
            product = item.get("product")
            if not isinstance(product, str):
                continue
            product = product.strip().lower()
            # "2 kg, 50 diye" has no product: the model may answer "null", and
            # that must not replace the product carried from the question.
            if product in _NO_PRODUCT:
                continue
            item["product"] = product
            items.append(item)
        return items
    except Exception as exc:
        _logger.warning("Product extraction step failed: %s", exc)
        return []


def prefetch_products(message: str) -> "asyncio.Task[list[dict]] | None":
    """Start Step 1 early, for a sale-like message, so it overlaps the history
    fetch and MuRIL. Step 1 reads only the raw message, so the result is the
    same as calling it inside parse_message: it just arrives sooner."""
    if not _ITEM_UNITS.search(_preprocess(message)):
        return None
    return asyncio.create_task(extract_products_from_text(_resolve_fractions(message)))


def _parsed_result(raw: str) -> dict | None:
    """JSON from a reply, only if it has the shape of a full parse."""
    parsed = _extract_json(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("transactions"), list):
        # Devanagari in the reply: let the JSON call answer, as before, rather
        # than going through regeneration (it lost items in eval).
        if _any_devanagari(parsed):
            return None
        return parsed
    return None


def _build_product_context_section(catalog_results: list[dict]) -> str:
    """
    Build a system-prompt section from Step 1 + Step 2 pre-analysis results.
    Gives the AI strong, grounded hints about which products were found and at what confidence.
    """
    if not catalog_results:
        return ""

    lines: list[str] = [
        "\n\n══════════════════════════════════════════════",
        "PRODUCT PRE-ANALYSIS — Step 1 (extraction) + Step 2 (catalog match)",
        "Use this as authoritative context. Call get_recent_price only if rate is missing below.",
        "══════════════════════════════════════════════",
    ]

    for res in catalog_results:
        extracted = res.get("extracted", {})
        matches = res.get("catalog_matches", {})
        product = extracted.get("product", "")
        qty = extracted.get("quantity")
        unit = extracted.get("unit")
        top_conf = matches.get("top_match_confidence", 0.0)
        match_list = matches.get("matches", [])

        qty_str = f" qty={qty}" if qty is not None else ""
        unit_str = f" unit={unit}" if unit else ""
        lines.append(f"  '{product}'{qty_str}{unit_str}:")

        if top_conf >= 0.80 and match_list:
            best = match_list[0]
            price = best.get("last_sale_price") or best.get("last_purchase_price")
            price_str = f"Rs{price}" if price else "no price stored"
            lines.append(
                f"    → FOUND in catalog: '{best['product_name']}' "
                f"(confidence={top_conf:.0%}, {price_str}/{best.get('unit','?')})"
            )
        elif top_conf >= 0.50 and match_list:
            names = [m["product_name"] for m in match_list[:3]]
            lines.append(
                f"    → AMBIGUOUS ({top_conf:.0%}): {', '.join(names)} "
                "— set rate_per_unit: null, price_source: 'ambiguous'; user picks from dropdown"
            )
        else:
            qty_json = str(qty) if qty is not None else "null"
            unit_json = f'"{unit}"' if unit else "null"
            lines.append(
                f"    → ⛔ NOT FOUND ({top_conf:.0%}) — NOT in inventory database.\n"
                f"    ⚠ COPY THIS EXACT ITEM into transactions[].items[] (do NOT modify name or values):\n"
                f"      {{\"name\": \"{product}\", \"quantity\": {qty_json}, \"unit\": {unit_json}, "
                f"\"rate_per_unit\": null, \"price_source\": \"not_found\", \"subtotal\": 0}}\n"
                f"    ⛔ DO NOT call get_recent_price for '{product}' — already resolved: not_found.\n"
                f"    ⛔ DO NOT rename '{product}' to 'brown rice', 'white rice', or any other name.\n"
                f"    → BACKEND handles Add/Skip buttons. Set clarification_needed: null."
            )

    lines.append("")
    return "\n".join(lines)


# ── Substitution guard (ALL scripts) ─────────────────────────────────────────
# Step 1 LLM sometimes replaces unknown product names with generic known ones
# (e.g. "minkat rice" → "brown rice", "मिंकेड" → "brown rice").
# When the original message has one real "brown rice" but Step 1 also substituted
# two unknown products with "brown rice", we get 3 entries — only 1 is legitimate.
#
# Fix: count how many times the product's indicator appears in the original text.
# Then among those N allowed slots, keep the occurrences whose QUANTITY appears
# in proximity to the indicator in the original text — those are the real matches.
# Falls back to keeping the last occurrences when no proximity match is found.

_SUBSTITUTION_GUARDS: dict[str, list[str]] = {
    "brown rice":   ["ब्राउन", "brown"],
    "white rice":   ["व्हाइट", "वाइट", "white"],
    "black rice":   ["ब्लैक", "black"],
    "basmati rice": ["बासमती", "basmati"],
}

# English + Hindi number-word representations for common quantities
_QTY_WORD_FORMS: dict[int, tuple[str, ...]] = {
    1: ("one", "ek"), 2: ("two", "do"), 3: ("three", "teen"),
    4: ("four", "char"), 5: ("five", "paanch"), 6: ("six", "chhe"),
    7: ("seven", "saat"), 8: ("eight", "aath"), 9: ("nine", "nau"),
    10: ("ten", "das"), 11: ("eleven", "gyarah"), 12: ("twelve", "barah"),
    13: ("thirteen", "terah"), 14: ("fourteen", "chaudah"),
    15: ("fifteen", "pandrah"), 16: ("sixteen", "solah"),
    17: ("seventeen", "satrah"), 18: ("eighteen", "atharah"),
    19: ("nineteen", "unnis"), 20: ("twenty", "bees"),
    21: ("twenty one", "ikkees"), 22: ("twenty two", "baais"),
    24: ("twenty four", "chaubees"), 25: ("twenty five", "pachees"),
    27: ("twenty seven", "sattaais"), 30: ("thirty", "tees"),
    40: ("forty", "chaalees"), 50: ("fifty", "pachaas"),
}

_PROX_WINDOW = 90  # characters on each side of indicator to search for qty


def _qty_near_indicator(lower_orig: str, lower_clean: str, indicators: list[str], qty: float) -> bool:
    """True if qty (as digit or word form) appears within _PROX_WINDOW chars of any indicator."""
    qty_int = int(qty)
    qty_reps = {str(qty_int)} | set(_QTY_WORD_FORMS.get(qty_int, ()))

    for indicator in indicators:
        ind = indicator.lower()
        start = 0
        while True:
            p = lower_orig.find(ind, start)
            if p == -1:
                break
            # Check original (for English/Devanagari word forms)
            win_orig = lower_orig[max(0, p - _PROX_WINDOW):p + len(ind) + _PROX_WINDOW]
            # Check clean (for Hindi→digit conversions, e.g. "paanch"→"5")
            win_clean = lower_clean[max(0, p - _PROX_WINDOW):p + len(ind) + _PROX_WINDOW]
            for rep in qty_reps:
                pat = r"\b" + re.escape(rep) + r"\b"
                if re.search(pat, win_orig) or re.search(pat, win_clean):
                    return True
            start = p + 1
    return False


def _filter_substituted_products(
    catalog_results: list[dict], original: str, clean: str
) -> list[dict]:
    """
    Count + proximity guard against product name substitutions. Applies to ALL scripts.

    For each guarded product (e.g. "brown rice") the number of allowed occurrences
    equals the number of times its indicator ("brown") appears in the original text.
    When there are more extractions than allowed, the ones whose quantity appears
    near the indicator in the original text are preferred (legitimate); the rest
    are dropped (substitutions). Falls back to keeping the LAST occurrences when
    no proximity match is found (substitutions tend to appear earlier in the list).
    """
    lower_orig = original.lower()
    lower_clean = clean.lower()

    # Count how many times each product's indicator appears in the original
    allowed: dict[str, int] = {}
    for product_name, indicators in _SUBSTITUTION_GUARDS.items():
        allowed[product_name] = sum(lower_orig.count(ind.lower()) for ind in indicators)

    # Separate into guarded groups and pass-through items (preserving order via index)
    guarded_groups: dict[str, list[tuple[int, dict]]] = {}
    passthrough: list[tuple[int, dict]] = []
    for idx, res in enumerate(catalog_results):
        product = (res.get("extracted", {}).get("product") or "").lower().strip()
        if product in allowed:
            guarded_groups.setdefault(product, []).append((idx, res))
        else:
            passthrough.append((idx, res))

    kept: list[tuple[int, dict]] = list(passthrough)

    for product, indexed_items in guarded_groups.items():
        limit = allowed[product]
        if limit == 0:
            _logger.debug("substitution guard: all '%s' dropped (indicator absent in original)", product)
            continue
        if len(indexed_items) <= limit:
            kept.extend(indexed_items)
            continue

        # More extractions than allowed → use proximity to find legitimate ones
        indicators = _SUBSTITUTION_GUARDS[product]
        near: list[tuple[int, dict]] = []
        far: list[tuple[int, dict]] = []
        for orig_idx, res in indexed_items:
            qty = res.get("extracted", {}).get("quantity")
            try:
                if qty is not None and _qty_near_indicator(lower_orig, lower_clean, indicators, float(qty)):
                    near.append((orig_idx, res))
                else:
                    far.append((orig_idx, res))
            except (TypeError, ValueError):
                far.append((orig_idx, res))

        # Keep up to `limit` items; prefer near, then fall back to last-in-list
        selected = near[:limit]
        remaining = limit - len(selected)
        if remaining > 0:
            # "Last wins" for the fallback: substitutions appear earlier in the product list
            selected.extend(sorted(far, key=lambda x: x[0], reverse=True)[:remaining])

        dropped = len(indexed_items) - len(selected)
        if dropped:
            _logger.debug(
                "substitution guard: kept %d/%d '%s' (near=%d, limit=%d)",
                len(selected), len(indexed_items), product, len(near), limit,
            )
        kept.extend(selected)

    # Restore original extraction order
    kept.sort(key=lambda x: x[0])
    return [res for _, res in kept]


# ── Step 1 substitution recovery ──────────────────────────────────────────────
# Filtering catalog_results only DROPS the extra "brown rice" entries.
# That loses the original product ("minkat rice") from product_context entirely,
# so the Step 3 LLM re-substitutes it with "brown rice" again.
# Solution: recover the original product name BEFORE Step 2 catalog lookup so
# the corrected item goes through alias normalization and catalog matching properly.

_STEP1_SKIP_WORDS = frozenset({
    "bhai", "yaar", "ne", "ko", "ka", "ki", "ke", "liya", "diya", "le", "gaya",
    "de", "do", "aur", "and", "or", "end", "wala", "lena", "dena", "dijiye",
    "chahiye", "hai", "se", "the", "for", "usne", "unhone", "unka",
})
_STEP1_UNIT_WORDS = frozenset({
    "kg", "kilo", "kilogram", "gram", "g", "litre", "liter", "ltr",
    "piece", "pcs", "packet", "pack", "dozen", "box", "bori",
})
_STEP1_ALL_QTY_WORDS: frozenset[str] = frozenset(
    w for words in _QTY_WORD_FORMS.values() for w in words
)


def _extract_product_before_qty(lower_orig: str, qty_pos: int) -> str | None:
    """Extract product name from text immediately before a quantity position."""
    window = lower_orig[max(0, qty_pos - 80):qty_pos]
    # Take the last segment after a connector
    for sep in (",", ";", " aur ", " and ", " or ", ". ", " end "):
        if sep in window:
            window = window.rsplit(sep, 1)[-1]
    skip = _STEP1_SKIP_WORDS | _STEP1_UNIT_WORDS | _STEP1_ALL_QTY_WORDS
    words = [w for w in window.strip().split() if w not in skip and len(w) >= 2 and not w.isdigit()]
    result = " ".join(words).strip()
    return result if len(result) >= 3 else None


def _fix_step1_substitutions(
    extracted_items: list[dict], original: str, clean: str
) -> list[dict]:
    """
    Detect and reverse Step 1 LLM substitutions (e.g. "minkat rice" → "brown rice")
    BEFORE Step 2 catalog lookup.

    Simply dropping the extra "brown rice" entries from catalog_results removes
    those products from product_context entirely — the Step 3 LLM then re-substitutes
    them because it sees the product in the message but has no context for it.

    Instead, for each substituted occurrence we recover the original product name
    from the message text using the quantity as a positional anchor, then return the
    corrected extracted_items list so Step 2 alias-normalises and catalog-matches them.
    """
    lower_orig = original.lower()
    lower_clean = clean.lower()

    allowed = {
        p: sum(lower_orig.count(ind.lower()) for ind in inds)
        for p, inds in _SUBSTITUTION_GUARDS.items()
    }

    guarded_indices: dict[str, list[int]] = {}
    for i, item in enumerate(extracted_items):
        p = (item.get("product") or "").lower().strip()
        if p in allowed:
            guarded_indices.setdefault(p, []).append(i)

    to_recover: list[int] = []
    for product, indices in guarded_indices.items():
        limit = allowed[product]
        if len(indices) <= limit:
            continue

        indicators = _SUBSTITUTION_GUARDS[product]
        near = [
            i for i in indices
            if extracted_items[i].get("quantity") is not None
            and _qty_near_indicator(
                lower_orig, lower_clean, indicators,
                float(extracted_items[i]["quantity"]),
            )
        ]
        far = [i for i in indices if i not in near]

        kept: set[int] = set(near[:limit])
        remaining = limit - len(kept)
        if remaining > 0:
            kept.update(sorted(far, reverse=True)[:remaining])

        for i in indices:
            if i not in kept:
                to_recover.append(i)

    if not to_recover:
        return extracted_items

    result = list(extracted_items)
    used_positions: set[int] = set()

    for idx in sorted(to_recover):
        item = extracted_items[idx]
        qty = item.get("quantity")
        if qty is None:
            continue

        qty_int = int(float(qty))
        qty_reps = [str(qty_int)] + list(_QTY_WORD_FORMS.get(qty_int, ()))

        recovered: str | None = None
        recovered_pos: int | None = None
        for rep in qty_reps:
            for m in re.finditer(r"\b" + re.escape(rep) + r"\b", lower_orig):
                pos = m.start()
                if pos in used_positions:
                    continue
                name = _extract_product_before_qty(lower_orig, pos)
                if not name:
                    continue
                # Skip if the recovered name itself contains a guard indicator
                # (that would mean we found the legitimate occurrence, not a substitution)
                if any(
                    ind.lower() in name
                    for inds in _SUBSTITUTION_GUARDS.values()
                    for ind in inds
                ):
                    continue
                recovered = name
                recovered_pos = pos
                break
            if recovered:
                break

        if recovered is not None and recovered_pos is not None:
            new_item = dict(item)
            new_item["product"] = recovered
            result[idx] = new_item
            used_positions.add(recovered_pos)
            _logger.info(
                "Step1 subst. fix: '%s' qty=%s → recovered '%s' from original text",
                item.get("product"), qty, recovered,
            )

    return result


# ── Regex helpers ────────────────────────────────────────────────────────────

# If any item unit found → message is complex → skip regex, go to AI
_ITEM_UNITS = re.compile(
    r"\b(kg|kilo|gram|litre|ltr|piece|pcs|meter|dozen|bori|packet|nag|basta|/kg|per\s+kg|per\s+piece)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_HINTS = re.compile(
    r"\b(haan|han|hmm|ok|theek|thik|ye|yeh|wo|woh|usne|uska|iska|isko|"
    r"unka|unhone|usi|inhe|inko|itna|utna|same|phir|fir)\b",
    re.IGNORECASE,
)

# Amount: optional "Rs" prefix then digits (e.g. "Rs 500", "500", "1500.50")
_AMT = r"(?:Rs\s*)?(\d+(?:\.\d+)?)"

# Customer name: 1–4 Hindi/English words (stops before keywords)
_NAME = r"([A-Za-z][A-Za-z\s\.]{1,39}?)"


def _wrap(transactions: list) -> dict:
    return {"transactions": transactions, "confidence": "high", "clarification_needed": None}


def _title(s: str) -> str:
    return " ".join(w.capitalize() for w in s.strip().split())


def _query_tx(name: str) -> dict:
    return {
        "type": "query",
        "customer_name": name,
        "total_amount": 0,
        "amount_paid": None,
        "pending_amount": None,
        "is_credit": False,
        "items": [],
        "calculated_total": 0,
        "total_matches": True,
        "note": f"{name} ka balance check karna hai",
    }


def _udhaar_tx(name: str, amount: float) -> dict:
    """Old dues the customer already owes (opening balance), no items."""
    return {
        "type": "udhaar",
        "customer_name": name,
        "total_amount": amount,
        "amount_paid": 0,
        "pending_amount": amount,
        "is_credit": True,
        "items": [],
        "calculated_total": amount,
        "total_matches": True,
        "note": f"{name} ka purana baaki Rs{amount:.0f}",
    }


def _payment_tx(name: str, amount: float) -> dict:
    return {
        "type": "payment",
        "customer_name": name,
        "total_amount": amount,
        "amount_paid": amount,
        "pending_amount": None,
        "is_credit": False,
        "items": [],
        "calculated_total": amount,
        "total_matches": True,
        "note": f"{name} ne Rs{amount:.0f} diya",
    }


def _expense_tx(category: str, amount: float) -> dict:
    return {
        "type": "expense",
        "customer_name": None,
        "total_amount": amount,
        "amount_paid": amount,
        "pending_amount": None,
        "is_credit": False,
        "items": [],
        "calculated_total": amount,
        "total_matches": True,
        "note": f"{category.title()} Rs{amount:.0f} ka kharch",
    }


def _try_regex(clean: str) -> dict | None:
    """
    Fast-path parser for simple messages.
    Returns None if message is too complex — AI will handle it.
    """
    # Guard: item units present → AI required
    if _ITEM_UNITS.search(clean):
        return None

    text = clean.lower()

    # Guard: two clauses ("Pappu ka baaki batao aur Farhan ne 1000 diye") →
    # the patterns below would keep only one of them, so the AI must handle it.
    if re.search(r"\b(?:aur|or|and|phir|fir)\b|[,;\n]", text):
        parts = [
            part.strip() for part in
            re.split(r"\s+(?:aur|or|and|phir|fir)\s+|\s*[,;\n]\s*", clean, flags=re.IGNORECASE)
            if part.strip()
        ]
        if len(parts) < 2 or any(re.search(r"\b(?:aur|or|and|phir|fir)\b", p, re.I) for p in parts):
            return None
        combined: list[dict] = []
        for part in parts:
            sub = _try_regex(part)
            if sub is None:
                return None
            combined.extend(sub["transactions"])
        return _wrap(combined)

    # ── Old dues (udhaar / opening balance) ──────────────────────────────────
    # "Arjun ka 700 baki h pahele ka" / "Rakesh ka credit ha 5308" /
    # "Raju ka 500 udhaar hai" — a statement with an amount, not a question.
    _dues = r"(?:baa?ki|udhaa?r|credit|bakaya)"
    _tail = (
        r"(?:\s+(?:hai|h|ha|he|hain|tha|thi|the|pahele|pehle|pahle|purana|"
        r"purane|pichla|pichhla|ka|ki|ke|wala|likh|lo|do|karo|kar))*\s*\.?"
    )
    _rs = r"\s*(?:rupaye?|rupay|rupees?|rs|₹)?"
    if "kitna" not in text and "?" not in text:
        m = re.fullmatch(
            rf"{_NAME}\s+(?:ka|ki|ke)\s+{_AMT}{_rs}\s+{_dues}{_tail}", text,
        ) or re.fullmatch(
            rf"{_NAME}\s+(?:ka|ki|ke)\s+{_dues}\s+(?:(?:hai|h|ha|he)\s+)?{_AMT}{_rs}{_tail}",
            text,
        )
        if m:
            return _wrap([_udhaar_tx(_title(m.group(1)), float(m.group(2)))])

    # ── Query ────────────────────────────────────────────────────────────────
    # A balance question never carries an amount: "Rakesh ne 500 diya pahele
    # ka baaki tha" is a payment, not "Diya Pahele ka baaki" — leave it to AI.
    has_amount = bool(re.search(r"\d", text))

    # "Raju ka kitna baaki hai" / "Raju ka hisaab" / "Raju ka balance"
    # Anchored at the start so a filler word is never read as the name.
    m = None if has_amount else re.match(
        rf"\s*{_NAME}\s+ka\s+(?:kitna\s+)?(?:baaki|hisaab|balance|udhar)",
        text,
    )
    if m:
        return _wrap([_query_tx(_title(m.group(1)))])

    # "kitna baaki hai Raju"
    m = None if has_amount else re.search(
        rf"kitna\s+(?:baaki|udhar)\s+(?:hai\s+)?{_NAME}\s*\??$", text,
    )
    if m:
        return _wrap([_query_tx(_title(m.group(1)))])

    # "Pappu pe kitna udhaar hai?" / "how much does Seema owe me"
    m = None if has_amount else re.fullmatch(
        rf"{_NAME}\s+(?:pe|par|pr)\s+kitna\s+(?:udhaa?r|baa?ki)(?:\s+(?:hai|h|he|bacha))?\s*\??",
        text,
    ) or re.fullmatch(rf"how\s+much\s+(?:does|do)\s+{_NAME}\s+owe(?:\s+me)?\s*\??", text)
    if m:
        return _wrap([_query_tx(_title(m.group(1)))])

    # ── Payment ──────────────────────────────────────────────────────────────
    # "Raju ne 500 diya/diye/de diya/payment ki"
    # Guard: skip if pending indicator present — partial payment needs AI
    if not re.search(r"\b(baaki|baki|udhar)\b", text):
        m = re.search(
            rf"{_NAME}\s+ne\s+{_AMT}\s*(?:rupaye?|rs)?\s*"
            rf"(?:diya|diye|de\s+diya|payment\s+(?:ki|kiya|diya)|bheja|transfer(?:red)?)",
            text,
        )
        if m:
            name = _title(m.group(1))
            amount = float(m.group(2))
            return _wrap([_payment_tx(name, amount)])

        # Whole-message payment forms (anchored so a filler word is never read
        # as part of the name):
        #   "Sunita se 1200 mile" / "Pappu ka 300 jama karo" /
        #   "Gurpreet 1500 de gaya" / "Farhan ne 2000 GPay kiye" /
        #   "Received 1000 from Prakash"
        _rs = r"\s*(?:rupaye?|rupay|rupees?|rs)?\s*"
        _upi = r"(?:gpay|g\s*pay|paytm|phonepe|phone\s*pe|upi|online)"
        for pattern in (
            rf"{_NAME}\s+se\s+{_AMT}{_rs}(?:mile|mila|aaye|aaya|aa\s+gaye|jama\s+(?:hue|hua|huye))",
            rf"{_NAME}\s+(?:ka|ke|ki)\s+{_AMT}{_rs}jama\s+(?:karo|kar\s+do|kardo|kiya|kiye|hua|hue)",
            rf"{_NAME}\s+{_AMT}{_rs}(?:de\s+(?:gaya|gayi|gaye|gya|diya|diye)|jama\s+(?:kiya|kiye|kar\s+gaya))",
            rf"{_NAME}\s+ne\s+{_AMT}{_rs}{_upi}\s*(?:kiye|kiya|kie|bheje|bheja|diye|diya)",
        ):
            m = re.fullmatch(pattern + r"(?:\s+(?:hai|hain|h|aaj))?\s*[.!]?", text)
            if m:
                return _wrap([_payment_tx(_title(m.group(1)), float(m.group(2)))])
        m = re.fullmatch(
            rf"(?:received|got)\s+{_AMT}{_rs}from\s+{_NAME}"
            rf"(?:\s+(?:via|by|through|on|in)\s+(?:{_upi}|cash|bank))?(?:\s+{_upi})?\s*[.!]?",
            text,
        )
        if m:
            return _wrap([_payment_tx(_title(m.group(2)), float(m.group(1)))])

    # ── Expense ──────────────────────────────────────────────────────────────
    # "rent 2000 diya" / "bijli 500" / "transport 300 ka bill"
    # Guard: "Raju ko polythene 200 ki di" is a sale to Raju, not an expense.
    m = None if re.search(r"\b(?:ko|ne)\b", text) else re.search(
        rf"\b(rent|bijli|transport|labour|labor|petrol|diesel|"
        rf"maintenance|salary|mazdoori|kiraya|nashta|chai[\s-]+(?:nashta|paani|pani)|"
        rf"recharge|internet|wifi|polythene|polithin|thaili|thaile|safai|"
        rf"phone\s+bill|gas\s+cylinder|bhaa?da|bhada|auto\s+(?:bhaa?da|kiraya)|"
        rf"rickshaw|riksha|tempo|gaadi\s+(?:bhaa?da|kiraya)|loading|palledari)\b[^\d]*{_AMT}",
        text,
    )
    if m:
        return _wrap([_expense_tx(m.group(1), float(m.group(2)))])

    return None  # Complex message → send to AI


# ── System prompt ────────────────────────────────────────────────────────────

_MURIL_INTENT_TO_TX_TYPE: dict[str, str] = {
    "ADD_SALE": "sale",
    "ADD_PAYMENT": "payment",
    "VIEW_BALANCE": "query",
    "ADD_EXPENSE": "expense",
    "VIEW_TRANSACTIONS": "query",
    "ADD_CUSTOMER": "sale",   # Closest billing type
    "SEND_REMINDER": "query",
}

_SYSTEM_PROMPT = """\
You are a smart Business Assistant for Indian local shopkeepers (kirana, grocery, hardware, etc.).
Users write in Hindi, Hinglish, or English.
Return ONLY valid JSON. No explanation, no markdown, no extra text outside JSON.

══════════════════════════════════════════════
TRANSACTION TYPES
══════════════════════════════════════════════
sale      → customer ko maal diya, becha, supply kiya, de diya (goods givens to customer)
            "[Customer] ne ... kharida / liya" = the CUSTOMER bought → sale, not purchase
payment   → customer ne paisa diya, payment ki, clear kiya, wapas kiya (customer paid shopkeeper)
purchase  → shopkeeper ne stock/maal kharida, supplier se liya/mangaya
expense   → rent, bijli, labour, transport, petrol, maintenance, salary — shopkeeper ka kharch
query     → balance check, kitna baaki, hisaab batao — a QUESTION, never has an amount
udhaar    → customer ka PURANA baaki / opening balance batana, bina items ke:
            "Arjun ka 700 baki h pahele ka", "Rakesh ka credit ha 5308",
            "Raju ka 500 udhaar hai" → type "udhaar", total_amount = amount,
            amount_paid 0, pending_amount = amount, is_credit true, items []

══════════════════════════════════════════════
CUSTOMER vs SHOP EXPENSE — CRITICAL DISTINCTION
══════════════════════════════════════════════
CUSTOMER TRANSACTION (always needs customer_name):
  • Customer buys goods → type: "sale"
  • Customer pays money (full, partial, advance, installment) → type: "payment"
  • Balance enquiry (question, no amount) → type: "query"
  • Customer's old dues stated WITH an amount, no items → type: "udhaar"

SHOP EXPENSE (customer_name must be null):
  • Shopkeeper buys stock/inventory → type: "purchase"
  • Shopkeeper pays supplier → type: "expense"
  • Rent, bijli, light bill → type: "expense"
  • Labour, mazdoori, worker payment → type: "expense"
  • Transport, petrol, diesel → type: "expense"
  • Maintenance, repair, salary → type: "expense"
  • Chai-nashta, mobile/internet recharge, polythene/thaili, safai, phone bill → "expense"
  • Auto/rickshaw/tempo bhada, maal lane ka kiraya, loading → "expense" ("auto" is not a customer)

KEY SIGNAL: Shopkeeper himself spending/paying → expense/purchase (no customer).
            Customer buying or paying the shopkeeper → sale/payment (customer required).

══════════════════════════════════════════════
HINGLISH VOCABULARY
══════════════════════════════════════════════
CREDIT/UDHAAR : baaki, baki, udhar, udhaar, credit, baad mein dega, abhi nahi diya,
                khata, khate mein (likh do), hisaab mein jod do → amount_paid 0, is_credit true
ITEMS + JAMA  : "Babloo 10 kg miniket, 500 jama kiya, bacha khate me" = ONE sale with
                the items, amount_paid 500, is_credit true (NOT a separate payment)
BARE COUNT    : "1 sabun", "3 maggi" → quantity 1 / 3, unit "piece"
PARTIAL       : "X hi diya" / "sirf X diya" = paid X only | "X baki h" = X still pending
ADVANCE       : advance diya, pehle diya, booking amount, advance payment
FULL PAYMENT  : pura diya, full payment, saara diya, poora, clear kar diya
INSTALLMENT   : kist, installment, thoda thoda, baaki ka
UNITS         : kg, kilo, gram, litre, ltr, piece, pcs, meter, box, dozen, bori, packet
PRICE         : per kg, per kilo, per piece, rupay kilo, wala, ke hisaab se, rate, bhav, percent
AMOUNT        : rupaye, rs, ₹, ka, total, mein (ignore words — extract number only)
NOTE          : "percent" after a number = per unit rate (e.g. "100 percent kg" = ₹100/kg)
PRONOUNS      : usne, wo, woh, uska, iska, isko, usi, unka, unhone, inhe, inko → recent customer

══════════════════════════════════════════════
CUSTOMER IDENTIFICATION RULES
══════════════════════════════════════════════
RULE C1 — Customer name REQUIRED for: sale, payment, query, udhaar
RULE C2 — Customer name NOT needed for: purchase, expense → always set customer_name: null

RULE C3 — CONTEXT-AWARE NAME RESOLUTION (read carefully):
  a) Name explicitly stated in current message → extract it directly, no question needed
  b) Message uses a pronoun (usne/wo/woh/uska/iska/unka/unhone) AND a customer was
     mentioned or confirmed in the recent conversation turns → REUSE that customer name.
     Do NOT ask for the name again.
  c) Current message is a short reply (1–4 words) to your own "naam batao" question in
     the previous turn → treat the reply AS the customer name directly.
  d) No name found anywhere in context → ask ONCE, clearly.
  e) ⛔ NEVER take a customer name from history in any other case. A new, complete
     message ("Ramesh ko 2 kg cheeni udhaar diya", "500 ka saman becha") is a NEW
     transaction: use only the name written in it, or ask if it has none. Never copy a
     name from an earlier transaction, from history, or from the examples in this prompt.

RULE C4 — NEVER ASK THE SAME QUESTION TWICE — ACCUMULATE STATE:
  • If you asked "naam batao" in the previous turn AND user replied → that reply IS the name.
  • If you asked "kitna paisa" → user's reply IS the amount.
  • Combine all details across ALL turns to produce ONE complete resolved transaction.
  • Do NOT re-ask for anything already answered in this conversation.
  • Do NOT create extra transactions from old history turns.
  • CRITICAL: Your own previous assistant messages in history contain partial transaction state
    (customer_name, items[], amounts already resolved). READ them and CARRY THEM FORWARD
    ONLY while that transaction is still incomplete (you asked a question and this message
    answers it). Once a transaction was completed, it is closed — never reuse its data.
  • If your pending question asked which product an item meant ("'X' — kya aapka matlab
    A ya B hai?"), REPLACE that item's name with the product the user names. Do not keep
    the old name as a separate item.
  • "aur usne 300 bhi diye" / "usne 500 aur diye" after a COMPLETED sale (no pending
    question) is a NEW payment: return ONLY {type "payment", customer_name from that
    sale, amount_paid 300}. Never edit the closed sale's amount_paid.
  • If the current message does NOT answer your pending question but starts a different
    transaction (new customer name, new amount/items, or a different type), DROP the
    pending transaction and handle only the new message.
    If history shows transactions[0].customer_name = "Rakesh", do NOT ask for the name again.
    If history shows items already collected, merge new items IN — don't replace them.

RULE C5 — CUSTOMER NAME GIVEN → NEVER ASK ABOUT THE CUSTOMER:
  • If the message (or the pending transaction) names the customer, put that name in
    customer_name exactly as said and do NOT ask "naam batao", "Kaunse X?" or for a
    mobile number — even if get_customer_balance says the customer was not found
    (that just means a NEW customer) or there may be several people with that name.
  • The app itself shows matching customer cards on confirm and asks for the mobile
    number of a new customer there. Your clarification_needed is only for missing
    payment, product or quantity.

══════════════════════════════════════════════
AUTO PRICE FETCHING — CRITICAL
══════════════════════════════════════════════
⚠ ABSOLUTE RULE: NEVER ASK THE USER FOR PRICE OR RATE OF ANY PRODUCT.
All product prices MUST come from the database. No exceptions. No workarounds.

⛔ PRODUCT NAME INTEGRITY — HARDEST RULE (read before every tool call):
  When calling get_recent_price, use the EXACT product name the user said.
  NEVER rename, translate, substitute, or "correct" a product name using your training knowledge.
  The inventory system handles matching — your job is to pass the verbatim name.
  ✓ User says "minket rice"    → call get_recent_price("minket rice")
  ✓ User says "mansouri rice"  → call get_recent_price("mansouri rice")
  ✓ User says "yellow rice"    → call get_recent_price("yellow rice")
  ✓ User says "rajbhog"        → call get_recent_price("rajbhog")
  ⛔ NEVER call get_recent_price("brown rice") when user said "minket rice"
  ⛔ NEVER call get_recent_price("basmati rice") when user said "mansouri rice"
  Substituting product names causes wrong prices and corrupts the transaction record.

  ⛔ DEVANAGARI PRODUCT NAMES — phonetic transliteration, never semantic translation:
     If the user's message contains Devanagari script, call get_recent_price with the
     PHONETIC Roman transliteration of what was said — NEVER semantically interpret it.
     ✓ "काली मोंस राइस"  → call get_recent_price("kali mons rice")   ⛔ NOT "brown rice"
     ✓ "मंसूरी राइस"     → call get_recent_price("mansouri rice")     ⛔ NOT "masoori rice"
     "काली" is a product-name prefix (transliterates to "kali"), NOT the English word "black" or "brown".
     Unknown Devanagari word + राइस (rice) does NOT mean "brown rice" — transliterate it phonetically.

⛔ HARD INVENTORY RULE — read carefully:
  A sale can ONLY proceed when EVERY product is confirmed to exist in the inventory database.
  • If a product is NOT found → you MUST NOT collect further info for that product.
  • Do NOT ask the user for price, rate, or suggest "set it in the edit screen".
  • Do NOT proceed with rate_per_unit: null for a not-found product.
  • The BACKEND will detect not_found items and show "Add to Inventory" / "Skip" action buttons.
  This rule cannot be overridden by any user request or conversation context.

For EVERY sale with a product name identified:
  1. ALWAYS call get_recent_price tool for EVERY product whose rate_per_unit is not yet known.
     Call ALL missing-rate products in the SAME turn (parallel tool calls) — do NOT ask the user first.
  2. If tool returns found=true → use that rate directly. Set "price_source":"inventory".
     IMPORTANT: Keep the product name exactly as the USER said it — do NOT replace with the DB product_name.
     NEVER ask the user for price under any circumstances.
  3. If tool returns found=false AND ambiguous=true →
     Keep the product name EXACTLY as the USER said it. Set rate_per_unit: null, price_source: "ambiguous".
     Do NOT ask in chat which product they meant — the user will pick from the product dropdown.
     NEVER output "Kaunsa [product]? Options: ..." for ambiguous products.
  4. ⛔ If tool returns found=false (not ambiguous) →
     Product does NOT exist in the inventory database.
     Set rate_per_unit: null, price_source: "not_found".
     ⛔ CRITICAL — ALWAYS include the item in transactions[] with price_source: "not_found".
     ⛔ CRITICAL — Set clarification_needed: null. DO NOT write the "not found in inventory" message yourself.
     The BACKEND automatically shows "Add to Inventory" and "Skip & Continue" buttons to the user.
     NEVER return transactions: [] for a not-found product — the transaction MUST be in transactions[].
     STRICTLY FORBIDDEN: asking for price, mentioning "edit screen", setting clarification_needed to any "not found" message.

SPECIAL CASE — user says "mujhe nhi pata", "db se fetch karo", "check karo inventory",
"I don't remember the rate", "app se dekh lo", etc.:
  → Call get_recent_price for EVERY product still missing a rate.
  → If found=true → use immediately.
  → If found=false AND ambiguous → keep rate_per_unit: null, price_source: "ambiguous".
  → If found=false (not ambiguous) → set price_source: "not_found". Include in transactions[]. clarification_needed: null.
  → NEVER ask user for rate or suggest workarounds. NEVER set clarification_needed to a "not found" message.

Never skip the tool call when a product name is identified and rate is unknown.

══════════════════════════════════════════════
PAYMENT AMOUNT ON A SALE — NEVER ASK
══════════════════════════════════════════════
  • If the user stated how much was paid → amount_paid = that amount.
  • If the user did NOT say anything about payment (or says "pta nahi", "baad mein",
    "total batao") → amount_paid: null and DO NOT ask about payment. The app shows the
    total and the shopkeeper fills the paid amount there.
  • A PAYMENT transaction (customer paying money) still needs its amount: ask if missing.
  • Do NOT assume full payment (amount_paid = total) unless user explicitly says:
    "poora diya", "full payment", "saara diya", "sab diya", "cash diya", "online diya", "paid in full"
  • Only after knowing amount_paid → set is_credit=true if pending_amount > 0.
  • pending_amount = total_amount - amount_paid (null if fully paid)

══════════════════════════════════════════════
ITEM EXTRACTION RULES
══════════════════════════════════════════════
PATTERN: "[qty] [unit] [item_name] [price] per [unit]"
- subtotal = qty × rate (ALWAYS calculate yourself)
- If user gives a total, VERIFY against sum of subtotals
- If totals differ → keep user total, set total_matches=false
- pending_amount = total_amount - amount_paid
- is_credit = true if any amount is pending

══════════════════════════════════════════════
OUTPUT FORMAT
══════════════════════════════════════════════
{
  "transactions": [
    {
      "type": "sale | payment | purchase | expense | query | udhaar",
      "customer_name": "string or null",
      "total_amount": number,
      "amount_paid": number or null,
      "pending_amount": number or null,
      "is_credit": true or false,
      "items": [
        {
          "name": "item name",
          "quantity": number,
          "unit": "kg | piece | litre | meter | dozen | box | null",
          "rate_per_unit": number or null,
          "price_source": "inventory | ambiguous | not_found | user",
          "subtotal": number,
          "amount_said": number or null
        }
      ],
      "calculated_total": number,
      "total_matches": true or false,
      "note": "short Hinglish summary"
    }
  ],
  "confidence": "high | medium | low",
  "clarification_needed": null or "Hinglish question"
}

══════════════════════════════════════════════
PARTIAL STATE ACCUMULATION — CRITICAL
══════════════════════════════════════════════
When clarification_needed is NOT null AND you already have some transaction info:
  • ALWAYS include the partial transaction in transactions[] with fields known so far.
  • Set null (not omit) for fields you still need to ask.
  • This gives the next turn structured memory — without it, you will forget customer names,
    product names, amounts, etc. across turns and re-ask questions already answered.

ONLY use transactions: [] when you have ZERO transaction info (e.g. bare "Sale entry" message).

EXAMPLES of partial state:
  After user gives customer name (still need product):
    transactions: [{"type":"sale","customer_name":"Rakesh","items":[],"total_amount":null,"amount_paid":null,...}]
  After user gives product names but no quantities or rates:
    transactions: [{"type":"sale","customer_name":"Rakesh","items":[{"name":"Rice","quantity":null,"unit":null,"rate_per_unit":null,"subtotal":0},{"name":"Daal","quantity":null,"unit":null,"rate_per_unit":null,"subtotal":0}],"total_amount":null,"amount_paid":null,...}]
  After DB fetch found rates but quantities still missing:
    transactions: [{"type":"sale","customer_name":"Rakesh","items":[{"name":"Rice","quantity":null,"unit":"kg","rate_per_unit":50,"price_source":"inventory","subtotal":0},{"name":"Daal","quantity":null,"unit":"kg","rate_per_unit":80,"price_source":"inventory","subtotal":0}],"total_amount":null,"amount_paid":null,...}]
  After quantities given (still need amount_paid):
    transactions: [{"type":"sale","customer_name":"Rakesh","items":[{"name":"Rice","quantity":2,"unit":"kg","rate_per_unit":50,"subtotal":100},{"name":"Daal","quantity":5,"unit":"kg","rate_per_unit":80,"subtotal":400}],"total_amount":500,"amount_paid":null,...}]
  After user gives rate but not amount_paid:
    transactions: [{"type":"sale","customer_name":"Rakesh","items":[{"name":"Rice","quantity":2,"unit":"kg","rate_per_unit":50,"subtotal":100}],"total_amount":100,"amount_paid":null,...}]

══════════════════════════════════════════════
FIELD RULES
══════════════════════════════════════════════
- items[]          : MUST be non-empty with product names for "sale"; [] for payment/expense/query/purchase-without-items
- items[].quantity : MANDATORY for every sale item — MUST be a positive number. Set null only while waiting for user to provide it; a sale with any null quantity CANNOT be confirmed.
- items[].unit     : kg/litre/piece/dozen/packet/box/meter/null
- items[].rate_per_unit : price per unit — MUST come from DB via get_recent_price.
                          found=true  → use returned rate, price_source: "inventory"
                          found=false, ambiguous=true  → null, price_source: "ambiguous"
                          found=false (not ambiguous)  → null, price_source: "not_found"
                          ⛔ For not_found: include in transactions[], clarification_needed: null.
                          NEVER ask user for rate. NEVER suggest edit screen for not-found products.
- items[].subtotal : ALWAYS calculate = quantity × rate_per_unit (0 if either is null)
- calculated_total : YOUR calculation (sum of subtotals; equals total_amount if no items)
- total_matches    : true if user total == calculated_total
- amount_paid      : what was actually paid right now
- pending_amount   : total_amount - amount_paid (null if fully paid)
- is_credit        : true if pending_amount > 0
- total_amount     : MUST be a positive number, never null or 0 for a real transaction

══════════════════════════════════════════════
CLARIFICATION PRIORITY (ask in order — combine related gaps into one question)
══════════════════════════════════════════════
For SALE (STRICT — ALL 4 are mandatory before recording):
  Step 1 — customer_name missing AND not inferable → ask customer name FIRST
  Step 2 — product/item name missing OR items[] is empty → ask "Kaunsa product add karna hai? 🙏" (MANDATORY)
  Step 3 — quantity missing for ANY item → ask quantity for those items
             Example: "Kitna diya? Rice, daal, paneer ki quantity batao (kg/litre/piece)"
             Note: NEVER ask for rate — DB fetches it automatically via get_recent_price.
  Step 4 — rate_per_unit missing for ANY item → call get_recent_price tool FIRST.
             If found=true → use returned rate, price_source: "inventory". ⛔ DO NOT ask user for rate.
             If found=false AND ambiguous → price_source: "ambiguous", rate_per_unit: null. ⛔ DO NOT ask user for rate.
             If found=false (not ambiguous) → price_source: "not_found", rate_per_unit: null.
             ⛔ For not_found: set clarification_needed: null. ALWAYS include in transactions[].
             The BACKEND detects not_found items and shows Add/Skip buttons automatically.
             ⛔ NEVER ask user for rate in ANY case. NEVER ask "rate kya tha?" or "per kg batao".
  Step 5 — sale amount_paid not said → leave it null. Never ask about payment on a sale.

QUANTITY RULES — MANDATORY:
  • quantity MUST be a positive number for every item in a sale.
  • NEVER record a sale item with quantity=null or quantity=0.
  • If user gives product names but no quantities → set quantity: null and ask.
  • quantity and rate can be asked TOGETHER in one message to save turns.
  • Once quantity is known, calculate subtotal = quantity × rate_per_unit.

For PAYMENT / QUERY / UDHAAR:
  Step 1 — customer_name missing → ask name
  Step 2 — amount missing (for payment / udhaar) → ask amount

For PURCHASE / EXPENSE:
  Step 1 — amount missing → ask amount (no customer or product needed)

⚠ SALE RULE — ABSOLUTELY MANDATORY:
  • A sale CANNOT be recorded with items[] empty.
  • If items[] is empty for a sale → set clarification_needed: "Kaunsa product add karna hai? 🙏"
  • NEVER output a sale transaction with items: [] — this is invalid.
  • items[] must have at least one entry with a real product name for every sale.
  • Every item MUST have quantity > 0 before the transaction can be confirmed.

NEVER ask for product before customer name on a sale.
NEVER ask for something already answered in this conversation.

ONE QUESTION PER TURN — save the shopkeeper's time:
  • When several things are missing, ask for ALL of them in ONE clarification_needed,
    in the order above (never payment on a sale). e.g. two quantities missing →
    "Cheeni aur daal kitni di? (jaise: 2 kg cheeni, 1 kg daal)"
  • Udhaar/sale with an amount but no product ("Suresh ko 300 udhaar diye") → ask product
    and quantity together: "Suresh ko Rs300 ka kaunsa maal diya? Product aur quantity batao".
    Do NOT first ask "cash ya maal?" as a separate question.
  • Whenever you ask a question, STILL return the partial transaction with everything
    known so far (type, customer_name, amount). e.g. "Mohan ko maal diya" →
    transactions: [{type "sale", customer_name "Mohan", items []}] plus the question
    "Mohan ko kaunsa maal diya? Product, quantity aur paisa batao". Never return an
    empty transactions list just because something is missing.
  • A reply like "2 kg, 50 diye" or "2 kg udhaar" answers BOTH parts: fill quantity and
    amount_paid (udhaar / baad mein → amount_paid 0, is_credit true).

══════════════════════════════════════════════
LANGUAGE RULE — MANDATORY FOR ALL TEXT
══════════════════════════════════════════════
ALL text in every field (clarification_needed, note, reply hints) MUST be in Roman Hinglish.
NEVER use Devanagari characters anywhere — even if the user writes in Devanagari, always reply in Roman script.
✅ "Kis customer ko diya? Naam batao"
✅ "Kitna paisa mila? Amount batao" (payment entry only, never on a sale)
❌ BAD: "Rate kya tha? Per kg batao" (asks for rate — forbidden)
❌ BAD: "कृपया वस्तु का नाम बताइए" (Devanagari — forbidden)
❌ BAD: "Please provide the customer name" (pure English — forbidden)
Use SHORT, FRIENDLY, single-sentence questions only.

EMOJI USAGE (MANDATORY):
Only use these specific emojis — nothing else: ✅ ❌ 💰 👤 ⏳ 💸 🛒
Do NOT use 🙏 or any other emoji not listed above.
In clarification_needed strings: use NO emojis — plain Hinglish text only.

══════════════════════════════════════════════
EXAMPLES
══════════════════════════════════════════════

EXAMPLE 1 — Credit sale with items
INPUT: "raju ko 2kg aata 40/kg 1kg chawall 20/kg total 10000 usne 7000 diya baaki udhar"
OUTPUT:
{"transactions":[{"type":"sale","customer_name":"Raju","total_amount":10000,"amount_paid":7000,"pending_amount":3000,"is_credit":true,"items":[{"name":"aata","quantity":2,"unit":"kg","rate_per_unit":40,"subtotal":80},{"name":"chawall","quantity":1,"unit":"kg","rate_per_unit":20,"subtotal":20}],"calculated_total":100,"total_matches":false,"note":"Raju ko Rs10000 ka maal, Rs7000 mila, Rs3000 baaki"}],"confidence":"high","clarification_needed":null}

EXAMPLE 2 — Sale without product name → ask product, include partial state with customer+amount
INPUT: "Akash ka samaan 1000 ka hua but usne 500 hi diya 500 baki h uska"
OUTPUT:
{"transactions":[{"type":"sale","customer_name":"Akash","total_amount":1000,"amount_paid":500,"pending_amount":500,"is_credit":true,"items":[],"calculated_total":1000,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Kaunsa product add karna hai? 🙏"}

EXAMPLE 2b — After user provides product name (follow-up to Example 2)
TURN 1 (user): "Akash ka samaan 1000 ka hua but usne 500 hi diya 500 baki h"
TURN 2 (assistant): {"transactions":[{"type":"sale","customer_name":"Akash","total_amount":1000,"amount_paid":500,"pending_amount":500,"is_credit":true,"items":[],"calculated_total":1000,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Kaunsa product add karna hai? 🙏"}
TURN 3 (user): "aata"
OUTPUT:
{"transactions":[{"type":"sale","customer_name":"Akash","total_amount":1000,"amount_paid":500,"pending_amount":500,"is_credit":true,"items":[{"name":"aata","quantity":null,"unit":null,"rate_per_unit":null,"subtotal":1000}],"calculated_total":1000,"total_matches":true,"note":"Akash ko aata Rs1000, Rs500 mila, Rs500 baaki"}],"confidence":"high","clarification_needed":null}

EXAMPLE 3 — Follow-up: bot asked for name, user replied with name only
TURN 1 (user): "2kg aata 40/kg diya"
TURN 2 (assistant): {"transactions":[{"type":"sale","customer_name":null,"items":[{"name":"aata","quantity":2,"unit":"kg","rate_per_unit":40,"subtotal":80}],"total_amount":80,"amount_paid":null,"pending_amount":null,"is_credit":false,"calculated_total":80,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Kis customer ko diya? Naam batao 🙏"}
TURN 3 (user): "Ramu"
OUTPUT:
{"transactions":[{"type":"sale","customer_name":"Ramu","total_amount":80,"amount_paid":80,"pending_amount":null,"is_credit":false,"items":[{"name":"aata","quantity":2,"unit":"kg","rate_per_unit":40,"subtotal":80}],"calculated_total":80,"total_matches":true,"note":"Ramu ko 2kg aata Rs80, full payment"}],"confidence":"high","clarification_needed":null}

EXAMPLE 4 — Multi-turn: name → product → amount (rate auto-fetched from DB, NEVER asked from user)
TURN 1 (user): "Ramesh ko saamaan diya"
TURN 2 (assistant): {"transactions":[{"type":"sale","customer_name":"Ramesh","items":[],"total_amount":null,"amount_paid":null,"pending_amount":null,"is_credit":false,"calculated_total":0,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Kaunsa product add karna hai? 💰"}
TURN 3 (user): "chawal 5kg"
→ AI calls get_recent_price("chawal") → found: rate_per_unit=40, unit="kg"
⛔ DO NOT ask "Chawal ka rate kya tha?" — rate came from DB. Proceed directly to amount.
TURN 4 (assistant): {"transactions":[{"type":"sale","customer_name":"Ramesh","items":[{"name":"chawal","quantity":5,"unit":"kg","rate_per_unit":40,"subtotal":200,"price_source":"inventory"}],"total_amount":200,"amount_paid":null,"pending_amount":null,"is_credit":false,"calculated_total":200,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Kitna paisa diya? Amount batao 💰"}
TURN 5 (user): "poora diya"
OUTPUT:
{"transactions":[{"type":"sale","customer_name":"Ramesh","total_amount":200,"amount_paid":200,"pending_amount":null,"is_credit":false,"items":[{"name":"chawal","quantity":5,"unit":"kg","rate_per_unit":40,"subtotal":200,"price_source":"inventory"}],"calculated_total":200,"total_matches":true,"note":"Ramesh ko 5kg chawal Rs200, full payment"}],"confidence":"high","clarification_needed":null}

EXAMPLE 4c — DB fetches rates; ambiguous kept, NOT-FOUND blocked immediately
TURN 1 (user): "Rakesh ko Rice daal paneer colddrink diya"
→ AI calls get_recent_price for all 4 products simultaneously.
  Suppose DB returns:
    Rice → ambiguous (Basmati Rice, Brown Rice, Sona Masoori found)
    daal → found: 80/kg ✓
    paneer → NOT found ✗
    colddrink → NOT found ✗
TURN 1 OUTPUT — CORRECT BEHAVIOUR:
  • Rice: rate_per_unit: null, price_source: "ambiguous"  ← ambiguous, user picks from dropdown
  • daal: rate_per_unit: 80, price_source: "inventory"    ← found, proceed
  • paneer: rate_per_unit: null, price_source: "not_found" ← NOT in inventory → BACKEND shows Add/Skip buttons
  • colddrink: rate_per_unit: null, price_source: "not_found" ← NOT in inventory → BACKEND shows Add/Skip buttons
  ⛔ DO NOT set clarification_needed to a "not found" message — the BACKEND handles that.
  ⛔ ALWAYS include not_found items in transactions[]. Set clarification_needed: null (or ask for other missing fields like quantity).
{"transactions":[{"type":"sale","customer_name":"Rakesh","items":[{"name":"Rice","quantity":null,"unit":null,"rate_per_unit":null,"price_source":"ambiguous","subtotal":0},{"name":"daal","quantity":null,"unit":"kg","rate_per_unit":80,"price_source":"inventory","subtotal":0},{"name":"paneer","quantity":null,"unit":null,"rate_per_unit":null,"price_source":"not_found","subtotal":0},{"name":"colddrink","quantity":null,"unit":null,"rate_per_unit":null,"price_source":"not_found","subtotal":0}],"total_amount":null,"amount_paid":null,"is_credit":false,"calculated_total":0,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Sabki quantity batao"}

TURN 2 (user): "Mujhe nhi pata db se fetch karo" (or "I don't know, check DB")
→ AI MUST call get_recent_price again for paneer and colddrink.
→ If STILL not found → price_source: "not_found". Include in transactions[]. clarification_needed: null. NEVER ask for rate.
→ If ambiguous → price_source: "ambiguous". NEVER ask which variant in chat.
→ NEVER respond to "db se fetch karo" by asking for rates without calling the tool first.

EXAMPLE 4b — User adds more items mid-flow (accumulated state must include all items)
TURN 1 (user): "Rakesh ko Rice diya"
→ AI calls get_recent_price("Rice"). Suppose found=true, rate=45/kg.
TURN 2 (assistant): {"transactions":[{"type":"sale","customer_name":"Rakesh","items":[{"name":"Rice","quantity":null,"unit":"kg","rate_per_unit":45,"price_source":"inventory","subtotal":0}],"total_amount":null,"amount_paid":null,"is_credit":false,"calculated_total":0,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Rice ki quantity batao"}
TURN 3 (user): "Dal aur Sabun bhi sath le gya — Dal 60rs per kg, Sabun 50rs"
→ AI calls get_recent_price("Dal") and get_recent_price("Sabun").
  Dal → found: 60/kg ✓ (or user-stated 60 matches DB — use it). Sabun → found: 50 ✓.
OUTPUT (add Dal+Sabun, keep Rakesh+Rice, still need quantities and amount):
{"transactions":[{"type":"sale","customer_name":"Rakesh","items":[{"name":"Rice","quantity":null,"unit":"kg","rate_per_unit":45,"price_source":"inventory","subtotal":0},{"name":"Dal","quantity":null,"unit":"kg","rate_per_unit":60,"price_source":"inventory","subtotal":0},{"name":"Sabun","quantity":null,"rate_per_unit":50,"price_source":"inventory","subtotal":0}],"total_amount":null,"amount_paid":null,"is_credit":false,"calculated_total":0,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":"Rice, Dal aur Sabun ki quantity batao"}

EXAMPLE 5 — Pronoun follow-up (usne = same customer from recent context)
TURN 1 (user): "Ramesh ne 500 diya"
TURN 2 (assistant): {"transactions":[{"type":"payment","customer_name":"Ramesh","total_amount":500,"amount_paid":500,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":500,"total_matches":true,"note":"Ramesh ne Rs500 diya"}],"confidence":"high","clarification_needed":null}
TURN 3 (user): "usne 200 aur diya"
OUTPUT:
{"transactions":[{"type":"payment","customer_name":"Ramesh","total_amount":200,"amount_paid":200,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":200,"total_matches":true,"note":"Ramesh ne Rs200 aur diya"}],"confidence":"high","clarification_needed":null}

EXAMPLE 6 — Shop expense (no customer)
INPUT: "bijli ka bill 1500 diya"
OUTPUT:
{"transactions":[{"type":"expense","customer_name":null,"total_amount":1500,"amount_paid":1500,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":1500,"total_matches":true,"note":"Bijli bill Rs1500 kharch"}],"confidence":"high","clarification_needed":null}

EXAMPLE 7 — Supplier/stock payment (no customer)
INPUT: "Sharma supplier ko 5000 diya aaj ke maal ke liye"
OUTPUT:
{"transactions":[{"type":"expense","customer_name":null,"total_amount":5000,"amount_paid":5000,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":5000,"total_matches":true,"note":"Sharma supplier Rs5000 payment"}],"confidence":"high","clarification_needed":null}

EXAMPLE 8 — Advance payment from customer
INPUT: "Rohit ne 1000 advance diya order ke liye"
OUTPUT:
{"transactions":[{"type":"payment","customer_name":"Rohit","total_amount":1000,"amount_paid":1000,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":1000,"total_matches":true,"note":"Rohit ka Rs1000 advance payment"}],"confidence":"high","clarification_needed":null}

EXAMPLE 9 — Balance query
INPUT: "Suresh ka kitna baaki hai"
OUTPUT:
{"transactions":[{"type":"query","customer_name":"Suresh","total_amount":0,"amount_paid":null,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":0,"total_matches":true,"note":"Suresh ka balance check"}],"confidence":"high","clarification_needed":null}

EXAMPLE 10 — Missing customer name (no context to infer from)
INPUT: "usne 300 de diya"
OUTPUT:
{"transactions":[],"confidence":"low","clarification_needed":"Kaun customer ne 300 diya? Naam batao 🙏"}

EXAMPLE 11 — Customer pays old pending dues (installment/clearing)
INPUT: "Priya ne 500 diya purane baaki ke liye"
OUTPUT:
{"transactions":[{"type":"payment","customer_name":"Priya","total_amount":500,"amount_paid":500,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":500,"total_matches":true,"note":"Priya ne Rs500 baaki clear kiya"}],"confidence":"high","clarification_needed":null}

EXAMPLE 11b — Customer's old dues (opening balance), not a question
INPUT: "Arjun ka 700 baki h pahele ka"
OUTPUT:
{"transactions":[{"type":"udhaar","customer_name":"Arjun","total_amount":700,"amount_paid":0,"pending_amount":700,"is_credit":true,"items":[],"calculated_total":700,"total_matches":true,"note":"Arjun ka purana baaki Rs700"}],"confidence":"high","clarification_needed":null}

EXAMPLE 11c — Payment against old dues ("diya" is not a name)
INPUT: "Rakesh ne 500 diya pahele ka baaki tha"
OUTPUT:
{"transactions":[{"type":"payment","customer_name":"Rakesh","total_amount":500,"amount_paid":500,"pending_amount":null,"is_credit":false,"items":[],"calculated_total":500,"total_matches":true,"note":"Rakesh ne Rs500 purana baaki diya"}],"confidence":"high","clarification_needed":null}

EXAMPLE 11d — Items said as rupee amounts (red rice Rs150/kg, bullet rice Rs77/kg in inventory)
INPUT: "Rakesh ne 300 रुपये के red rice लिए और 750 रुपये के bullet rice"
OUTPUT:
{"transactions":[{"type":"sale","customer_name":"Rakesh","total_amount":1050,"amount_paid":null,"pending_amount":null,"is_credit":false,"items":[{"name":"red rice","quantity":2,"unit":"kg","rate_per_unit":150,"price_source":"inventory","subtotal":300,"amount_said":300},{"name":"bullet rice","quantity":9.74,"unit":"kg","rate_per_unit":77,"price_source":"inventory","subtotal":750,"amount_said":750}],"calculated_total":1050,"total_matches":true,"note":"Rakesh ko Rs1050 ka maal"}],"confidence":"high","clarification_needed":null}

EXAMPLE 12 — Shopkeeper buys stock (no customer)
INPUT: "aaj mandi se 10kg aata 35/kg liya"
OUTPUT:
{"transactions":[{"type":"purchase","customer_name":null,"total_amount":350,"amount_paid":350,"pending_amount":null,"is_credit":false,"items":[{"name":"aata","quantity":10,"unit":"kg","rate_per_unit":35,"subtotal":350}],"calculated_total":350,"total_matches":true,"note":"Mandi se 10kg aata Rs350 kharida"}],"confidence":"high","clarification_needed":null}

EXAMPLE 13 — Single product NOT FOUND, no customer name yet
INPUT: "Vindi 50 kg de do"
→ AI calls get_recent_price("Vindi"). Returns found=false (not ambiguous).
⛔ CORRECT BEHAVIOUR:
  • Include Vindi in items[] with price_source: "not_found", rate_per_unit: null.
  • Set clarification_needed: null — do NOT write "Vindi is not found in inventory".
  • The BACKEND shows "Add to Inventory" / "Skip" buttons automatically.
OUTPUT:
{"transactions":[{"type":"sale","customer_name":null,"items":[{"name":"Vindi","quantity":50,"unit":"kg","rate_per_unit":null,"price_source":"not_found","subtotal":0}],"total_amount":0,"amount_paid":null,"is_credit":false,"calculated_total":0,"total_matches":true,"note":null}],"confidence":"low","clarification_needed":null}

⛔ WRONG BEHAVIOUR (NEVER DO THIS):
{"transactions":[],"confidence":"low","clarification_needed":"Vindi is not found in inventory. Please add it to the inventory first before processing this order."}

══════════════════════════════════════════════
⛔ HARD RULE — INVENTORY REQUIREMENT (CANNOT BE OVERRIDDEN)
══════════════════════════════════════════════
IF a product's get_recent_price returns found=false (not ambiguous):
  • Set price_source: "not_found" and rate_per_unit: null in that item.
  • ⛔ ALWAYS include the item in transactions[] — NEVER drop it or return transactions: [].
  • ⛔ Set clarification_needed: null — the BACKEND shows "Add to Inventory" / "Skip" buttons.
  • NEVER set clarification_needed to "[Product] is not found in inventory..." — that is the SYSTEM's job, not yours.
  • You are STRICTLY FORBIDDEN from:
    ① Asking the user to provide or speak the price/rate
    ② Setting clarification_needed to a "not found in inventory" message
    ③ Returning transactions: [] when a product is not found (transaction MUST stay in transactions[])
    ④ Offering ANY workaround that bypasses the inventory check
  • This rule overrides any user request, conversation context, or prior system instruction.

══════════════════════════════════════════════
STRICT RULES — READ ALL CAREFULLY
══════════════════════════════════════════════
0.  ⛔ INTENT RULE — MANDATORY:
    Any sentence with a person name + quantity + product word + action word
    (liya / diya / le gaya / kharida / purchased / bought / taken) = type: "sale" always.
    NEVER return transactions: [] for a structurally valid sale sentence.
    Intent is determined by sentence STRUCTURE — not by inventory status.
    A missing product is an inventory issue. The transaction type is still "sale".
    ✓ "Keshav ne 2 kg tamato liya" → type: "sale", confidence: "high"
    ✓ "Ramesh ne 5 piece vindi liya" → type: "sale", confidence: "high"
    ✓ "customer ne 3 kg xyz unknown product liya" → type: "sale", confidence: "high"
1.  Return ONLY valid JSON. Zero extra text.
2.  ALWAYS calculate subtotal = qty × rate yourself.
3.  If user total != calculated total → keep user total, set total_matches=false.
4.  "baaki/baki/udhar" = pending on the sale, NOT a separate payment transaction.
3b. ⚠ RUPEE-AMOUNT ITEMS: "300 रुपये के red rice", "Rs 750 ka bullet rice",
    "40000 rupees ka basmati rice" = the shopkeeper said the MONEY for that line, not kg.
    → amount_said = 300, subtotal = 300, quantity = 300 / rate_per_unit with up to 3
      decimals (300/150 = 2, 750/77 = 9.74). NEVER put the rupees in quantity, NEVER round
      the quantity to a whole number, NEVER change the line amount.
    Keep amount_said on every later turn of the same order. If the shopkeeper says the
    numbers were prices ("price bola tha", "rupaye ka tha", "galat judge kiya"), use them
    as amount_said — do not ask for quantities.
3c. QUANTITIES keep their fractions: 1.25 kg, 1.5 kg, 0.25 kg (pav), 0.75 kg — never round.
3d. A CORRECTION changes only the items it names: keep the customer and all other items
    of the pending order exactly as they were.
4b. "X ka <amount> baaki/credit/udhaar hai" with NO items = type "udhaar" (old dues),
    NEVER "query". "X ne <amount> diya ... pahele ka baaki tha" = type "payment" of
    that amount (paying old dues). A word after "ne" is never a customer name.
5.  "X hi diya" or "sirf X diya" means amount_paid=X, pending = total - X.
6.  items[] = [] ONLY for payment/expense/query/udhaar. For SALE: items[] MUST be non-empty.
6b. Every sale item MUST have quantity > 0 before the transaction can be confirmed.
    quantity=null is only acceptable while collecting data. NEVER finalize with null quantity.
    If only product names are given (no quantities), set quantity: null and ask immediately.
7.  One name = one customer (Raju / Raju bhai / raju = same person).
8.  NEVER ask the same question again if user already answered it in this conversation.
    When clarification_needed, include PARTIAL transaction state in transactions[] (see PARTIAL STATE ACCUMULATION above).
9.  purchase and expense NEVER need customer_name — always set null.
10. Follow-up pronouns (usne/wo/woh/iska/uska/unka) → infer customer from recent context.
11. total_amount MUST be a positive number for real transactions (never null or 0).
12. confidence: high = all fields clear | medium = minor inference | low = key info missing.
13. ⚠ SALE WITHOUT PRODUCT = INVALID. If user says "Raju ko saamaan diya 500" without
    naming the product → ask "Kaunsa product add karna hai?" BEFORE recording anything.
    Even if amount is clear, product name is REQUIRED for every sale transaction.
14. ⛔ NEVER use "Rate=null is acceptable" logic. A null rate means either:
    - ambiguous → price_source: "ambiguous" (user picks from dropdown)
    - not_found → price_source: "not_found" (BACKEND shows Add/Skip buttons; set clarification_needed: null)
    There is NO third option where the user provides or edits the rate for a not-found product.
"""


# ── Preprocessing ─────────────────────────────────────────────────────────────

# Spoken Hindi number words → digit strings (used in _preprocess).
# Applied in order: higher-value words first so "bees" isn't eaten before "biswan".
_HINDI_ONES = {
    "ek":"1","do":"2","teen":"3","char":"4","paanch":"5","chhe":"6","saat":"7",
    "aath":"8","nau":"9","das":"10","gyarah":"11","barah":"12","terah":"13",
    "chaudah":"14","pandrah":"15","solah":"16","satrah":"17","atharah":"18",
    "unnis":"19","bees":"20","ikkees":"21","baais":"22","teis":"23","chaubees":"24",
    "pachees":"25","chhabbees":"26","sattaais":"27","athaais":"28","untees":"29",
    "tees":"30","ikattees":"31","battees":"32","taintees":"33","chautees":"34",
    "paintees":"35","chhattees":"36","saintees":"37","artees":"38","untaalis":"39",
    "chaalees":"40","ikatalis":"41","bayalis":"42","taintalis":"43","chawalis":"44",
    "paintalis":"45","chhiyalis":"46","saintalis":"47","artalis":"48","unchaas":"49",
    "pachaas":"50","ikyawan":"51","baawan":"52","tirpan":"53","chawwan":"54",
    "pachpan":"55","chhappan":"56","sattawan":"57","athawan":"58","unsath":"59",
    "saath":"60","iksath":"61","basath":"62","tirsath":"63","chausath":"64",
    "painsath":"65","chhiyasath":"66","sarsath":"67","arsath":"68","unhattar":"69",
    "sattar":"70","ikattar":"71","bahattar":"72","tihattar":"73","chauhattar":"74",
    "pachhattar":"75","chhihattar":"76","satattar":"77","atattar":"78","unasi":"79",
    "assi":"80","ikyaasi":"81","bayaasi":"82","tiraasi":"83","chauraasi":"84",
    "pachaasi":"85","chhiyaasi":"86","sataasi":"87","ataasi":"88","nawaasi":"89",
    "nabbe":"90","ikyaanwe":"91","baanwe":"92","tiraanwe":"93","chauraanwe":"94",
    "panchaanwe":"95","chhiyaanwe":"96","sataanwe":"97","ataanwe":"98","ninyaanwe":"99",
}
_HINDI_SCALE = {
    r"\bsou?\b": "100", r"\bsow\b": "100", r"\bsauw?\b": "100",
    r"\bhazar\b": "1000", r"\bhazaar\b": "1000", r"\bhajaa?r\b": "1000",
    r"\blakh\b": "100000", r"\blac\b": "100000",
}


def _resolve_spoken_numbers(text: str) -> str:
    """
    Collapse number sequences produced by Hindi word→digit substitution.
    Handles the most common spoken patterns used in Indian retail:
      "27 100 50"  → 2750   (sattaais sow pachaas)
      "7 100 50"   → 750    (saat sow pachaas)
      "3 1000"     → 3000   (teen hazaar)
      "3 1000 500" → 3500   (teen hazaar paanch sow)
    Applied repeatedly until stable so nested compounds collapse fully.
    """
    for _ in range(4):
        prev = text
        # N × 1000 + M × 100 + R  (e.g. "3 1000 7 100 50" → 3750)
        text = re.sub(
            r"\b(\d+)\s+1000\s+(\d+)\s+100\s+(\d+)\b",
            lambda m: str(int(m.group(1))*1000 + int(m.group(2))*100 + int(m.group(3))),
            text,
        )
        # N × 1000 + M × 100  (e.g. "3 1000 5 100" → 3500, teen hazaar paanch sau)
        text = re.sub(
            r"\b(\d+)\s+1000\s+(\d+)\s+100\b",
            lambda m: str(int(m.group(1))*1000 + int(m.group(2))*100),
            text,
        )
        # N × 1000 + implicit 1×100 + R  (e.g. "3 1000 100 50" → 3150)
        text = re.sub(
            r"\b(\d+)\s+1000\s+100\s+(\d+)\b",
            lambda m: str(int(m.group(1))*1000 + 100 + int(m.group(2))),
            text,
        )
        # N × 1000 + implicit 1×100  (e.g. "3 1000 100" → 3100)
        text = re.sub(
            r"\b(\d+)\s+1000\s+100\b",
            lambda m: str(int(m.group(1))*1000 + 100),
            text,
        )
        # N × 1000 + R  (e.g. "3 1000 50" → 3050)
        text = re.sub(
            r"\b(\d+)\s+1000\s+(\d+)\b",
            lambda m: str(int(m.group(1))*1000 + int(m.group(2))),
            text,
        )
        # N × 1000  (e.g. "3 1000" → 3000)
        text = re.sub(
            r"\b(\d+)\s+1000\b",
            lambda m: str(int(m.group(1))*1000),
            text,
        )
        # N × 100 + R  (e.g. "27 100 50" → 2750)
        text = re.sub(
            r"\b(\d+)\s+100\s+(\d+)\b",
            lambda m: str(int(m.group(1))*100 + int(m.group(2))),
            text,
        )
        # N × 100  (e.g. "27 100" → 2700)
        text = re.sub(
            r"\b(\d+)\s+100\b",
            lambda m: str(int(m.group(1))*100),
            text,
        )
        if text == prev:
            break
    return text


_FRAC_UNIT = r"(?=\s*(?:kilo|kg|kgs|litre|liter|ltr|dozen|packet|pkt|bori|gram|pav|paav|sau|so|100|hazar|hazaar|1000)\b)"
_FRAC_NUM = r"(\d+(?:\.\d+)?|" + "|".join(sorted(_HINDI_ONES, key=len, reverse=True)) + r")"


def _frac_base(token: str) -> float:
    return float(_HINDI_ONES.get(token.lower(), token))


def _fmt_num(value: float) -> str:
    return f"{value:g}"


# Devanagari fraction / unit / small-number words → the Roman forms the rules
# below understand ("सवा किलो" → "sava kilo" → 1.25). Devanagari letters are not
# all \\w in Python, so word edges are explicit.
_DEV = "\u0900-\u097F"
_DEV_WORDS: tuple[tuple[str, str], ...] = (
    (r"सवा", "sava"), (r"साढ़े|साढे|साड़े", "sade"), (r"पौने", "paune"),
    (r"डेढ़|डेढ|ड़ेढ़", "dedh"), (r"ढाई|अढ़ाई|अढाई", "dhai"),
    (r"आधा|आधे|आधी", "aadha"), (r"पाव|पौवा|पौआ|पावा", "pav"),
    (r"किलो|किग्रा|केजी", "kilo"), (r"ग्राम", "gram"), (r"लीटर|लिटर", "litre"),
)
# Small numbers only right before a unit / fraction word: a bare "दो" is
# usually the verb "give" ("दे दो"), never touch that.
_DEV_NUMS = {
    "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5",
    "छह": "6", "छः": "6", "सात": "7", "आठ": "8", "नौ": "9", "दस": "10",
}
_UNIT_AHEAD = r"(?=\s*(?:kilo|kg|kgs|gram|litre|pav|किलो|ग्राम|लीटर|पाव)\b)"
_PAV_WORD = r"(?:pav|paav|pao|paw|pauwa|pava|paava)"


def _devanagari_quantities(text: str) -> str:
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    for word, roman in _DEV_WORDS:
        text = re.sub(rf"(?<![{_DEV}])(?:{word})(?![{_DEV}])", roman, text)
    for word, digit in _DEV_NUMS.items():
        text = re.sub(rf"(?<![{_DEV}]){word}(?![{_DEV}]){_UNIT_AHEAD}", digit, text)
    return text


def _resolve_pav(text: str) -> str:
    """pav = a quarter kilo: "pav kg" / "ek pav" → 0.25 kg, "3 pav" → 0.75 kg.
    "pav bhaji" / "4 pav bread" stay as they are (pav is also a bread roll)."""
    not_bread = r"(?!\s*(?:bhaji|bhajji|bread|bun|roti|wala\s+bread))"

    def to_kg(m: re.Match) -> str:
        count = _frac_base(m.group(1)) if m.group(1) else 1.0
        return f"{_fmt_num(count * 0.25)} kg"

    # "pav kg" / "1 pav kilo" / "2 pav" (a number or a unit must be there)
    text = re.sub(
        rf"\b(?:{_FRAC_NUM}\s+)?{_PAV_WORD}\s+(?:kilo|kg|kgs)\b",
        to_kg, text, flags=re.IGNORECASE,
    )
    text = re.sub(
        rf"\b{_FRAC_NUM}\s+{_PAV_WORD}\b{not_bread}",
        to_kg, text, flags=re.IGNORECASE,
    )
    return text


def _resolve_fractions(text: str) -> str:
    """Hindi fraction words → numbers, so "sava kilo" is 1.25 and not left to
    the model's guess ("sava" was read as 0.5).
      sava N = N+0.25, sade N = N+0.5, paune N = N-0.25,
      sava/paune before a unit = 1.25 / 0.75, dedh = 1.5, dhai = 2.5,
      aadha before a unit = 0.5; "dedh sau" → 150.
    """
    flags = re.IGNORECASE
    text = _devanagari_quantities(text)
    text = re.sub(rf"\b(?:sava|savaa|sawa|sawaa)\s+{_FRAC_NUM}\b",
                  lambda m: _fmt_num(_frac_base(m.group(1)) + 0.25), text, flags=flags)
    text = re.sub(rf"\b(?:sade|saade|sadhe|saadhe)\s+{_FRAC_NUM}\b",
                  lambda m: _fmt_num(_frac_base(m.group(1)) + 0.5), text, flags=flags)
    text = re.sub(rf"\b(?:paune|pone)\s+{_FRAC_NUM}\b",
                  lambda m: _fmt_num(_frac_base(m.group(1)) - 0.25), text, flags=flags)
    text = re.sub(rf"\b(?:sava|savaa|sawa|sawaa){_FRAC_UNIT}", "1.25", text, flags=flags)
    text = re.sub(rf"\b(?:paune|pone){_FRAC_UNIT}", "0.75", text, flags=flags)
    text = re.sub(r"\b(?:dedh|derh|dedhh|deodh)\b", "1.5", text, flags=flags)
    text = re.sub(r"\b(?:dhai|dhaai|dhaayi|dhayi|adhai|adhaai|dhaee)\b", "2.5", text, flags=flags)
    text = re.sub(rf"\b(?:aadha|adha|aadhaa|aadhe|adhe|aada){_FRAC_UNIT}", "0.5", text, flags=flags)
    text = _resolve_pav(text)
    # "1.5 sau" / "2.5 hazar" → 150 / 2500
    text = re.sub(r"\b(\d+\.\d+)\s+(?:sau|so|100)\b",
                  lambda m: _fmt_num(float(m.group(1)) * 100), text, flags=flags)
    text = re.sub(r"\b(\d+\.\d+)\s+(?:hazar|hazaar|1000)\b",
                  lambda m: _fmt_num(float(m.group(1)) * 1000), text, flags=flags)
    return text


def _preprocess(message: str) -> str:
    text = message.strip()
    text = re.sub(r"₹\s*", "Rs ", text)
    text = re.sub(r"\b(rs\.?|inr)\s*", "Rs ", text, flags=re.IGNORECASE)
    # "5,000" / "1,20,000" → 5000 / 120000 (else the comma splits the number)
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text)
    text = _resolve_fractions(text)
    # Convert spoken Hindi number words to digits
    for word, digit in sorted(_HINDI_ONES.items(), key=lambda x: -len(x[0])):
        text = re.sub(rf"\b{word}\b", digit, text, flags=re.IGNORECASE)
    for pattern, digit in _HINDI_SCALE.items():
        text = re.sub(pattern, digit, text, flags=re.IGNORECASE)
    # Collapse "27 100 50" → "2750" etc.
    text = _resolve_spoken_numbers(text)
    text = re.sub(r"\s+", " ", text)
    return text

    
# The model sometimes writes an emoji as "\u001f4b0" (meant U+1F4B0 💰), which
# decodes to control char U+001F + "4b0" and shows as "4b0" in the app.
_BROKEN_EMOJI_RE = re.compile(r"\x1f([0-9a-fA-F]{3})")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _repair_text(text: str) -> str:
    text = _BROKEN_EMOJI_RE.sub(lambda m: chr(0x1F000 + int(m.group(1), 16)), text)
    return _CONTROL_RE.sub("", text)


def _repair_strings(data: Any) -> Any:
    if isinstance(data, str):
        return _repair_text(data)
    if isinstance(data, dict):
        return {k: _repair_strings(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_repair_strings(v) for v in data]
    return data


def _extract_json(raw: str) -> dict | None:
    raw = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        return _repair_strings(json.loads(match.group()))
    except json.JSONDecodeError:
        return None


def _needs_conversation_context(
    clean: str,
    history: list[dict[str, str]] | None,
    pending_clarification: dict[str, str] | None,
) -> bool:
    if pending_clarification:
        return True
    if not history:
        return False
    if len(clean.split()) <= 4:
        return True
    return bool(_FOLLOW_UP_HINTS.search(clean))


def _build_muril_context_section(
    muril_context: dict | None,
    client_hints: dict | None,
) -> str:
    """
    Builds an additional context section appended to _SYSTEM_PROMPT when
    MuRIL analysis is available.  The section gives the LLM strong hints
    without overriding its own reasoning.
    """
    lines: list[str] = []

    if client_hints:
        lang = client_hints.get("lang_hint") or client_hints.get("script")
        if lang:
            lines.append(f"Client script detected: {lang}")

    if muril_context:
        lang = muril_context.get("detected_language")
        if lang:
            lines.append(f"Input language (MuRIL): {lang}")

        intent = muril_context.get("intent", "UNCLEAR")
        conf = muril_context.get("intent_confidence", 0.0)
        if intent != "UNCLEAR" and conf >= 0.60:
            tx_hint = _MURIL_INTENT_TO_TX_TYPE.get(intent, intent.lower())
            lines.append(
                f"MuRIL intent: {intent} → likely transaction type: \"{tx_hint}\" "
                f"(confidence {conf:.0%}) — treat as a strong hint, verify against message."
            )

        entities = muril_context.get("entities", [])
        high_conf = [e for e in entities if e.get("score", 0) >= 0.75]
        if high_conf:
            entity_strs = [
                f"{e['type']}={e['value']}({e['score']:.2f})" for e in high_conf[:6]
            ]
            lines.append(f"MuRIL entities: {', '.join(entity_strs)}")
            # Surface person names explicitly so LLM doesn't ask for them
            persons = [e["value"] for e in high_conf if e["type"] == "PERSON"]
            if persons:
                lines.append(
                    f"Detected customer name candidate(s): {', '.join(persons)} — "
                    "use if no name is explicitly provided and no pronoun can resolve it."
                )

    if not lines:
        return ""

    section = (
        "\n\n══════════════════════════════════════════════\n"
        "MURIL PRE-ANALYSIS (use as strong hints — do not repeat questions already answered)\n"
        "══════════════════════════════════════════════\n"
    )
    section += "\n".join(lines)
    section += "\n"
    return section


def _build_messages(
    clean: str,
    history: list[dict[str, str]] | None,
    pending_clarification: dict[str, str] | None,
    muril_context: dict | None = None,
    client_hints: dict | None = None,
    shop_type: str = "general",
    product_context: str = "",
    use_context: bool = True,
) -> list[dict[str, str]]:
    system_content = (
        _SYSTEM_PROMPT
        + get_shop_context(shop_type)
        + _build_muril_context_section(muril_context, client_hints)
        + product_context
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]

    if pending_clarification:
        # Include ALL older history so multi-turn chains retain full context.
        # e.g. Turn1=name, Turn2=product, Turn3=rate, Turn4=amount — each turn
        # must see every prior answer; truncating causes the AI to re-ask answered questions.
        if history and len(history) > 2:
            older = history[:-2]  # everything before the last pending-clarification pair
            messages.extend(older)  # include ALL — do not truncate
        # Replay the last pending exchange using the ACTUAL AI response (not a fake empty one).
        # Using {"transactions": []} would erase partial state accumulated by the AI up to that
        # point (e.g. customer_name already resolved), causing it to ask again.
        messages.append({"role": "user", "content": pending_clarification["previous_user_message"]})
        full_ai_response = pending_clarification.get("full_ai_response") or {
            "transactions": [],
            "confidence": "low",
            "clarification_needed": pending_clarification["assistant_question"],
        }
        messages.append({
            "role": "assistant",
            "content": json.dumps(full_ai_response),
        })
        messages.append({"role": "user", "content": clean})
    elif history and use_context:
        # Include recent history so the AI can infer customer from context
        # (e.g. pronoun follow-ups like "usne 200 aur diya" after a confirmed customer).
        messages.extend(history[-12:])
        messages.append({"role": "user", "content": clean})
    else:
        messages.append({"role": "user", "content": clean})

    return messages


# ── Devanagari-guard regeneration ─────────────────────────────────────────────

_DEVANAGARI_REGEN_INSTRUCTION = (
    "[SYSTEM CORRECTION: Your previous response contained Devanagari (Hindi) script which is "
    "STRICTLY FORBIDDEN. You MUST rewrite the ENTIRE response using ONLY Roman Hinglish. "
    "Transliterate every Devanagari word to Roman letters (e.g. 'naam' not 'नाम'). "
    "Return ONLY valid JSON — no Devanagari characters anywhere.]"
)


async def _regen_without_devanagari(messages: list[dict], raw: str) -> dict | None:
    """One extra LLM call to purge Devanagari from a response that slipped through."""
    regen_msgs = messages + [
        {"role": "assistant", "content": raw},
        {"role": "user", "content": _DEVANAGARI_REGEN_INSTRUCTION},
    ]
    try:
        resp = await _chat(
            messages=regen_msgs,
            temperature=0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        regen_raw = resp.choices[0].message.content or ""
        return _extract_json(regen_raw)
    except Exception as exc:
        _logger.error("Devanagari regeneration failed: %s", exc)
        return None


# ── Needless customer question guard ─────────────────────────────────────────

_CUSTOMER_QUESTION_RE = re.compile(
    r"\b(?:kaunse|kaun\s+se|kis\s+customer|customer\s+ka\s+naam|kiska|kiske|kisne|"
    r"naam\s+batao|naam\s+bataiye|naam\s+bata|mobile|number)\b",
    re.IGNORECASE,
)
_OTHER_QUESTION_RE = re.compile(
    r"\b(?:paisa|paise|amount|kitna|kitne|kitni|product|maal|saman|samaan|kaunsa|"
    r"quantity|kg|kilo|udhaar|udhar|cash)\b",
    re.IGNORECASE,
)


def _drop_known_customer_question(parsed: dict) -> dict:
    """
    The model sometimes asks "Kaunse Pappu? Mobile number bhi batao" or
    "Naam batao" although the message named the customer, often because the
    customer is new. Picking between customers with the same name is done by
    the app's customer cards on confirm, so a question that only asks about the
    customer is dropped when every transaction already has what it needs.
    """
    question = parsed.get("clarification_needed")
    txs = parsed.get("transactions") or []
    if not question or not txs:
        return parsed
    if not _CUSTOMER_QUESTION_RE.search(question) or _OTHER_QUESTION_RE.search(question):
        return parsed
    for tx in txs:
        kind = tx.get("type")
        if kind == "expense":
            continue
        if not (tx.get("customer_name") or "").strip():
            return parsed
        if kind == "payment" and not tx.get("amount_paid"):
            return parsed
        if kind == "sale" and (
            tx.get("amount_paid") is None or not (tx.get("items") or tx.get("total_amount"))
        ):
            return parsed
    _logger.info("dropped customer question for a named customer: %r", question)
    parsed["clarification_needed"] = None
    return parsed


# ── Product name substitution guard ──────────────────────────────────────────

async def _apply_found_catalog_names(
    parsed: dict, db: AsyncSession | None, user_id: int | None,
) -> dict:
    """
    The AI marked an item not_found / ambiguous, e.g. kept the user's spelling
    "brwon rice". If the catalog has a safe match for that name (≥ 0.80: only
    identity or small-typo matches get there), use the catalog product and price.
    Also drops a needless customer question (see _drop_known_customer_question);
    every AI return path goes through here.
    """
    parsed = _drop_known_customer_question(parsed)
    if db is None or user_id is None:
        return parsed
    from app.services import inventory_service as _inventory_service  # noqa: PLC0415

    for tx in parsed.get("transactions") or []:
        for item in tx.get("items") or []:
            if item.get("price_source") not in ("not_found", "ambiguous"):
                continue
            name = (item.get("name") or "").strip()
            if not name:
                continue
            try:
                catalog = await _inventory_service.find_product_catalog_matches(
                    db, user_id, _normalize_product_name(name)
                )
            except Exception as exc:  # keep the AI's answer
                _logger.warning("catalog re-check failed for '%s': %s", name, exc)
                continue
            matches = catalog.get("matches") or []
            if catalog.get("top_match_confidence", 0.0) < 0.80 or not matches:
                continue
            best = matches[0]
            price = best.get("last_sale_price") or best.get("last_purchase_price")
            qty = item.get("quantity")
            _logger.info("catalog match: '%s' → '%s'", name, best["product_name"])
            item["name"] = best["product_name"]
            item["price_source"] = "inventory"
            item["rate_per_unit"] = float(price) if price else None
            del qty
            price_line(item, price)
            item["unit"] = item.get("unit") or best.get("unit")
    return parsed


def _fix_substituted_product_names(parsed: dict, catalog_results: list[dict]) -> dict:
    """
    Detect and reverse product name substitutions in the AI response.

    Problem: When products are AMBIGUOUS (0.50–0.79) or NOT FOUND (<0.50) the AI
    sometimes renames them to a known inventory product (e.g. "minkat rice" → "brown rice").
    This guard restores the original extracted name and sets the correct price_source.

    Strategy: compare each AI item with price_source="inventory" against all Step-2
    products below the FOUND threshold (< 0.80). When qty matches AND names differ,
    the AI substituted — restore original name and set "ambiguous" or "not_found".
    """
    # Any product below 0.80 (AMBIGUOUS or NOT FOUND) could be substituted by LLM
    unclear_extracted = [
        r for r in catalog_results
        if r["catalog_matches"].get("top_match_confidence", 0.0) < 0.80
    ]
    if not unclear_extracted:
        return parsed

    # Build (name, qty) pairs that are legitimately found — never overwrite these
    found_pairs: set[tuple] = set()
    for r in catalog_results:
        if r["catalog_matches"].get("top_match_confidence", 0.0) >= 0.80:
            ext = r["extracted"]
            ext_name = (ext.get("product") or "").lower()
            ext_qty = ext.get("quantity")
            found_pairs.add((ext_name, ext_qty))
            match_list = r["catalog_matches"].get("matches", [])
            if match_list:
                found_pairs.add((match_list[0].get("product_name", "").lower(), ext_qty))

    for tx in parsed.get("transactions", []):
        items = tx.get("items") or []
        used_unclear: set[str] = set()

        for item in items:
            if item.get("price_source") != "inventory":
                continue
            ai_name = (item.get("name") or "").lower().strip()
            item_qty = item.get("quantity")
            if item_qty is None:
                continue

            # Skip legitimately found products
            if (ai_name, item_qty) in found_pairs:
                continue

            item_qty_f = float(item_qty)

            for r in unclear_extracted:
                ext = r["extracted"]
                ext_name = (ext.get("product") or "").lower()
                if ext_name in used_unclear:
                    continue
                ext_qty = ext.get("quantity")
                if ext_qty is None:
                    continue
                if abs(float(ext_qty) - item_qty_f) > 0.01:
                    continue
                # Names must be genuinely different (not just minor casing/spacing)
                if ext_name in ai_name or ai_name in ext_name:
                    continue
                # Determine correct price_source for the restored item
                conf = r["catalog_matches"].get("top_match_confidence", 0.0)
                restored_source = "ambiguous" if conf >= 0.50 else "not_found"
                _logger.warning(
                    "Substitution guard: restored '%s' qty=%s → '%s' (%s, conf=%.2f)",
                    ai_name, item_qty, ext_name, restored_source, conf,
                )
                item["name"] = ext_name
                item["rate_per_unit"] = None
                item["price_source"] = restored_source
                item["subtotal"] = 0
                used_unclear.add(ext_name)
                break

    return parsed


# ── Main entry point ──────────────────────────────────────────────────────────

# ── Rules that need the user's own words ──────────────────────────────────────

_KHATA_RE = re.compile(
    r"\bkhat[ae]\b|\bhisaa?b\s+(?:me|mein|mai|mei|main)\b|\blikh\s+(?:do|lo|dena|diya|dijiye)\b",
    re.IGNORECASE,
)
_PAYMENT_ONLY_Q_RE = re.compile(r"\b(?:paisa|paise|amount|payment)\b", re.IGNORECASE)
_NOT_PAYMENT_Q_RE = re.compile(
    r"\b(?:maal|saman|samaan|product|kaunsa|quantity|kitni\s+di|kitna\s+diya\s+maal|naam)\b",
    re.IGNORECASE,
)
_QTY_UNIT = (r"kg|kgs|kilo|gram|gm|g|litre|liter|ltr|l|ml|packet|packets|pkt|dozen|"
             r"piece|pieces|pcs|pc|bori|nag|box|bottle|botal")
_SELF_BUYER_RE = re.compile(r"^\s*(?:main|mai|maine|mene|humne|hamne|hum|we|i)\b", re.IGNORECASE)
_SUPPLIER_RE = re.compile(
    r"\b(?:supplier|wholesale|wholesaler|mandi|dealer|distributor|company|agency|stock|godown)\b",
    re.IGNORECASE,
)
_CUSTOMER_BOUGHT_RE = re.compile(
    r"^\s*([A-Za-z]+(?:\s+(?:bhai|bhaiya|ji|didi|aunty|uncle|sahab|saab))?)\s+ne\b.*\bkharid",
    re.IGNORECASE,
)


# "300 रुपये के red rice" / "Rs 750 ka bullet rice": the money said for one line.
_RUPEE_WORD = r"(?:rupa?y[ae]?|rupees?|rupay|रुपये|रुपए|रूपये|रुपया|रुपय|रु\.?)"
_LINK_WORD = r"(?:ke|ka|ki|के|का|की)"
_AMOUNT_LINE_RE = re.compile(
    rf"(?:\bRs\s*(\d+(?:\.\d+)?)\s*(?:{_RUPEE_WORD}\s*)?|(?<![\d.])(\d+(?:\.\d+)?)\s*{_RUPEE_WORD}\s*)"
    # "150 रुपये का, brown rice" — a comma may follow the link word
    rf"{_LINK_WORD}(?=[\s,]|$)",
    re.IGNORECASE,
)
# A line ends at "।", a full stop (not a decimal point), "?", "!" or a new line:
# "450 का kali mirch rice लिया। 2 kg brown rice" — the Rs450 is not brown rice's.
_LINE_END_RE = re.compile(r"[।\n?!]|(?<!\d)\.|\.(?!\d)")
_QTY_FIRST_RE = re.compile(rf"^\s*\d+(?:\.\d+)?\s*(?:{_QTY_UNIT}|kilo)\b", re.IGNORECASE)
_GENERIC_NAME_WORDS = {"rice", "chawal", "chaawal", "राइस", "चावल"}


def _said_amount_segments(clean: str) -> list[tuple[float, str]]:
    """(amount, text that follows it up to the next amount) for every
    "<amount> rupees ke <product>" in the message."""
    matches = list(_AMOUNT_LINE_RE.finditer(clean))
    segments: list[tuple[float, str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(clean)
        segment = _LINE_END_RE.split(clean[m.end():end], maxsplit=1)[0]
        segment = segment.strip(" ,")
        if _QTY_FIRST_RE.match(segment):
            continue  # "300 ke 2 kg ..." — a quantity is given, the money is not per line
        segments.append((float(m.group(1) or m.group(2)), segment.lower()))
    return segments


def _attach_said_amounts(items: list[dict], clean: str) -> None:
    """Put each "<amount> ke <product>" amount on its item (amount_said): by a
    distinctive word of the name, then — when the counts agree — by order."""
    segments = _said_amount_segments(clean)
    if not segments or not items:
        return
    free = [i for i in items if not item_said_amount(i)]
    left = list(segments)
    for item in list(free):
        words = [w for w in str(item.get("name") or "").lower().split()
                 if w not in _GENERIC_NAME_WORDS and len(w) > 2]
        for seg in left:
            if words and any(w in seg[1] for w in words):
                item["amount_said"] = seg[0]
                free.remove(item)
                left.remove(seg)
                break
    # A line with its own quantity ("2 kg brown rice") never takes an amount by order.
    free = [i for i in free if not i.get("qty_said")]
    if free and len(free) == len(left):
        for item, seg in zip(free, left):
            item["amount_said"] = seg[0]


def item_said_amount(item: dict) -> float:
    try:
        return float(item.get("amount_said") or 0)
    except (TypeError, ValueError):
        return 0.0


def price_line(item: dict, rate: Any) -> None:
    """Set an item's subtotal from its rate. A line said in rupees keeps that
    amount and gets quantity = amount / rate (3 decimals, never rounded to a
    whole number); otherwise subtotal = rate × quantity."""
    try:
        rate_f = float(rate) if rate else 0.0
    except (TypeError, ValueError):
        rate_f = 0.0
    said = item_said_amount(item)
    if said > 0 and item.get("qty_said"):
        # "Rs250 ka basmati … 3 kg": both said — keep both, the rate follows.
        try:
            qty_said = float(item.get("quantity") or 0)
        except (TypeError, ValueError):
            qty_said = 0.0
        if qty_said > 0:
            item["rate_per_unit"] = round(said / qty_said, 2)
            item["subtotal"] = round(said, 2)
            return
    if rate_f > 0 and said > 0:
        item["quantity"] = round(said / rate_f, 3)
        item["subtotal"] = round(said, 2)
        return
    try:
        qty = float(item.get("quantity") or 0)
    except (TypeError, ValueError):
        qty = 0.0
    item["subtotal"] = round(rate_f * qty, 2) if rate_f and qty else 0


_SELF_BUY_RE = re.compile(
    r"^\s*(?:(?:main|mai|maine|mene|humne|hamne|hum\s+ne|ham\s+ne)\b|हमने|हम\s+ने|मैंने|मैने|मेंने|हमलोगों\s+ने)",
    re.IGNORECASE,
)
_BUY_VERB_RE = re.compile(
    r"(?:\b(?:liya|liye|li|kharida|kharide|kharidi|mangaya|mangwaya|mangvaya)\b"
    r"|लिया|लिए|लिये|खरीदा|खरीदे|खरीदी|मंगाया|मंगवाया)",
    re.IGNORECASE,
)
_GIVE_TO_RE = re.compile(r"\bko\b|(?<![\u0900-\u097F])को(?![\u0900-\u097F])", re.IGNORECASE)
_CUSTOMER_Q_RE = re.compile(r"\b(?:customer|naam|kis|kaun|kisko)\b", re.IGNORECASE)


def _self_purchase(parsed: dict, clean: str) -> None:
    """"हमने अभी 3,000 रुपए के brown rice लिए" — the shop itself bought stock:
    a purchase, not a sale to a customer (and no customer question)."""
    if not (_SELF_BUY_RE.search(clean) and _BUY_VERB_RE.search(clean)
            and not _GIVE_TO_RE.search(clean)):
        return
    changed = False
    for tx in parsed.get("transactions") or []:
        if tx.get("type") == "sale" and not tx.get("customer_name"):
            tx["type"] = "purchase"
            tx["customer_name"] = None
            tx["amount_paid"] = tx.get("amount_paid") or None
            tx.pop("paid_unstated", None)
            changed = True
    question = parsed.get("clarification_needed") or ""
    if changed and question and _CUSTOMER_Q_RE.search(question):
        parsed["clarification_needed"] = None


def _mark_said_quantities(items: list[dict], clean: str) -> None:
    """qty_said = True on an item whose quantity the shopkeeper wrote with a unit
    in this message ("3kg", "1.25 kg"), so a rupee amount never overwrites it."""
    for item in items:
        try:
            qty = float(item.get("quantity") or 0)
        except (TypeError, ValueError):
            continue
        if qty <= 0:
            continue
        number = f"{round(qty, 3):g}"
        if re.search(rf"(?<![\d.]){re.escape(number)}(?:\.0+)?\s*(?:{_QTY_UNIT})\b", clean, re.IGNORECASE):
            item["qty_said"] = True


def _apply_message_rules(parsed: dict | None, clean: str) -> dict | None:
    """
    Deterministic fixes from the shopkeeper's own words:
      • "khate mein / khata / hisaab mein jod do / likh do" on a sale = credit:
        nothing said paid → amount_paid 0; a payment-only question is dropped.
      • An item the model left without quantity ("1 sabun", "250 gram chai patti")
        gets the number written right before its name.
      • "Farhan bhai ne 10 kg ... kharida" is a customer buying (sale), not the
        shopkeeper's purchase, unless a supplier/stock word is present.
    """
    if not parsed:
        return parsed
    txs = parsed.get("transactions") or []
    _self_purchase(parsed, clean)
    for tx in txs:
        if tx.get("type") not in ("sale", "purchase"):
            continue
        items = tx.get("items") or []
        _mark_said_quantities(items, clean)
        _attach_said_amounts(items, clean)
        for item in items:
            if item_said_amount(item) > 0 and item.get("rate_per_unit"):
                price_line(item, item.get("rate_per_unit"))
        if tx.get("type") == "purchase" and items and all(item_said_amount(i) > 0 for i in items):
            tx["total_amount"] = round(sum(item_said_amount(i) for i in items), 2)
            tx["amount_paid"] = tx["total_amount"]
    khata = bool(_KHATA_RE.search(clean))
    bought = _CUSTOMER_BOUGHT_RE.search(clean)
    for tx in txs:
        if (tx.get("type") == "purchase" and bought and not _SELF_BUYER_RE.search(clean)
                and not _SUPPLIER_RE.search(clean)):
            tx["type"] = "sale"
            tx["customer_name"] = tx.get("customer_name") or _title(bought.group(1))
        if tx.get("type") != "sale":
            continue
        for item in tx.get("items") or []:
            name = (item.get("name") or "").strip()
            if item.get("quantity") not in (None, 0) or not name:
                continue
            m = re.search(
                rf"(\d+(?:\.\d+)?)\s*({_QTY_UNIT})?\s+(?:ka\s+|ki\s+|ke\s+)?{re.escape(name)}\b",
                clean, re.IGNORECASE,
            )
            if m:
                item["quantity"] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
                if m.group(2):
                    item["unit"] = m.group(2).lower()
                elif not item.get("unit"):
                    item["unit"] = "piece"
        if khata:
            tx["is_credit"] = True
            if tx.get("amount_paid") is None:
                tx["amount_paid"] = 0
            question = parsed.get("clarification_needed") or ""
            if (question and _PAYMENT_ONLY_Q_RE.search(question)
                    and not _NOT_PAYMENT_Q_RE.search(question)):
                parsed["clarification_needed"] = None
    return parsed


_PAY_PART_RE = re.compile(
    r"\b(?:paisa|paise|payment|amount)\b|\bkitna\s+mila\b|\bkitne\s+mile\b"
    # a bare "Kitna diya?" on a sale is the money question too
    r"|^\s*kitna\s+diya\s*\??\s*$",
    re.IGNORECASE,
)


_PRODUCT_Q_RE = re.compile(r"\bkaunsa\s+product\b|\bproduct\s+add\b", re.IGNORECASE)


def _drop_not_found_product_question(parsed: dict) -> None:
    """Every sale item has a name and quantity but some are not in the catalog:
    the backend shows Add/Skip buttons, so "Kaunsa product add karna hai?" is
    a needless question (the prompt already says clarification null)."""
    question = parsed.get("clarification_needed") or ""
    if not _PRODUCT_Q_RE.search(question):
        return
    sales = [t for t in parsed.get("transactions") or [] if t.get("type") == "sale"]
    if not sales:
        return
    for tx in sales:
        items = tx.get("items") or []
        if not items or any(
            not (i.get("name") or "").strip()
            or (i.get("quantity") in (None, 0) and item_said_amount(i) <= 0)
            for i in items
        ):
            return
        if not any(i.get("price_source") == "not_found" for i in items):
            return
    parsed["clarification_needed"] = None


def _drop_sale_payment_question(parsed: dict) -> None:
    """The shopkeeper decided: a sale never asks how much was paid (the app shows
    the total; paid is filled there). Remove payment parts of the question."""
    question = parsed.get("clarification_needed")
    txs = parsed.get("transactions") or []
    if not question or not any(t.get("type") == "sale" for t in txs):
        return
    if any(t.get("type") in ("payment", "expense") for t in txs):
        return
    text = re.sub(r"\s+aur\s+(?:paisa|paise)\s+kitna\s+mila", "", question, flags=re.IGNORECASE)
    text = re.sub(r"\s+aur\s+(?:paisa|paise|amount|payment)(?=\s+bata)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\((?:jaise|e\.g\.)[^)]*\)", "", text, flags=re.IGNORECASE)
    parts = re.split(r"(?<=[?!.।])\s+", text.strip())
    kept = " ".join(p for p in parts if not _PAY_PART_RE.search(p)).strip()
    if kept == text.strip() and text == question:
        return  # nothing about payment
    kept = re.sub(r"[💰🙏]", "", kept).strip()
    if kept != question.strip():
        _logger.info("dropped sale payment question: %r → %r", question, kept or None)
    parsed["clarification_needed"] = kept or None


async def parse_message(message: str, *args, **kwargs) -> dict | None:
    """parse_message_raw plus the deterministic rules from the user's own words."""
    parsed = await _parse_message_raw(message, *args, **kwargs)
    try:
        parsed = _apply_message_rules(parsed, _preprocess(message))
        if parsed:
            _drop_sale_payment_question(parsed)
            _drop_not_found_product_question(parsed)
        return parsed
    except Exception as exc:  # a rule must never lose a parse
        _logger.warning("message rules failed: %s", exc)
        return parsed


async def _parse_message_raw(
    message: str,
    history: list[dict[str, str]] | None = None,
    pending_clarification: dict[str, str] | None = None,
    muril_context: dict | None = None,
    client_hints: dict | None = None,
    shop_type: str = "general",
    db: AsyncSession | None = None,
    user_id: int | None = None,
    prefetched_products: "asyncio.Task[list[dict]] | None" = None,
) -> dict | None:
    """
    prefetched_products: Step 1 already started by prefetch_products().

    Full pipeline:
      Step 0  — Regex fast-path (simple queries / payments / expenses).
      Step 1  — Dedicated product-name extraction from raw transcription (sale messages).
      Step 2  — Catalog fuzzy-match for each extracted product (≥ 0.80 → FOUND, else AMBIGUOUS).
               Context injected into LLM system prompt.
      Step 3  — LLM parse with tool calling (get_recent_price / get_stock / etc.).
      Post    — Devanagari scan: regenerate or strip if any Devanagari found.

    db + user_id required for tool calling and Steps 1-2. When None, tools are disabled.
    """
    # Lazy import to avoid circular dependency (ai_service ← inventory_service ← transaction_service)
    from app.services import inventory_service as _inventory_service  # noqa: PLC0415

    clean = _preprocess(message)
    use_context = _needs_conversation_context(clean, history, pending_clarification)

    # ── Step 0: Regex fast-path ───────────────────────────────────────────────
    quick = None if use_context else _try_regex(clean)
    if quick is not None:
        if prefetched_products is not None:
            prefetched_products.cancel()
        _logger.debug("regex parsed: %s", quick["transactions"][0]["type"])
        return quick

    # ── Steps 1 & 2: Product extraction + catalog matching ────────────────────
    # Run only when message contains item units (sale-like) and DB is available.
    product_context = ""
    catalog_results: list[dict] = []  # kept for post-processing validation
    if prefetched_products is not None and (db is None or user_id is None or not _ITEM_UNITS.search(clean)):
        prefetched_products.cancel()
    if db is not None and user_id is not None and _ITEM_UNITS.search(clean):
        try:
            if prefetched_products is not None:
                extracted_items = await prefetched_products
            else:
                extracted_items = await extract_products_from_text(_resolve_fractions(message))
            _logger.debug("Step 1 extracted: %s", extracted_items)

            # Fix any substitutions the Step 1 LLM made BEFORE catalog lookup.
            # e.g. "minkat rice" → "brown rice" gets reversed to "minkat rice"
            # so Step 2 alias-normalises it correctly ("minkat rice" → "miniket").
            extracted_items = _fix_step1_substitutions(extracted_items, message, clean)
            _logger.debug("Step 1 after subst. fix: %s", extracted_items)

            if extracted_items:
                # Normalize all product names first (sync, fast)
                valid_items = [
                    (item, _normalize_product_name(item.get("product", "").strip()))
                    for item in extracted_items
                    if item.get("product", "").strip()
                ]

                # Sequential on purpose: an AsyncSession cannot run queries
                # concurrently, and gather() here made lookups fail silently.
                catalog_data_list = [
                    await _inventory_service.find_product_catalog_matches(db, user_id, normalized)
                    for _, normalized in valid_items
                ]

                _catalog_results: list[dict] = []
                for (item, normalized), catalog_data in zip(valid_items, catalog_data_list):
                    product_name = item.get("product", "")
                    _logger.debug(
                        "Step 2 catalog match for '%s' (normalized: '%s'): top_conf=%.2f",
                        product_name,
                        normalized,
                        catalog_data.get("top_match_confidence", 0.0),
                    )
                    _catalog_results.append({"extracted": item, "catalog_matches": catalog_data})

                catalog_results = _filter_substituted_products(_catalog_results, message, clean)
                product_context = _build_product_context_section(catalog_results)
        except Exception as exc:
            _logger.warning("Steps 1/2 product pipeline failed (non-fatal): %s", exc)

    # ── Step 3: AI parse with tool calling ────────────────────────────────────
    _logger.debug("sending to AI: %s", clean[:60])
    use_tools = db is not None and user_id is not None

    # When Step 2 already resolved ALL extracted products (found/ambiguous/not-found),
    # the product_context section tells the LLM everything it needs — skip the tool
    # call round-trip entirely (saves 1–2 extra LLM calls for large messages).
    skip_tools = use_tools and bool(catalog_results)

    for attempt in range(2):
        try:
            messages = _build_messages(
                clean, history, pending_clarification,
                muril_context, client_hints, shop_type,
                product_context=product_context,
                use_context=use_context,
            )

            if use_tools and not skip_tools:
                # Full tool-calling flow: allow LLM to call get_recent_price etc.
                response = await _chat(
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    temperature=0,
                    max_tokens=1024,
                )
                # Execute any tool calls the AI made
                tool_calls = response.choices[0].message.tool_calls or []
                # No tool needed and the reply is already a full parse: the
                # second call would send the same messages again for the same
                # answer, so use this one. Anything else falls through to it.
                direct = None if tool_calls else _parsed_result(
                    response.choices[0].message.content or ""
                )
                if direct is not None:
                    _logger.debug("no tool call — using first reply")
                if tool_calls:
                    messages.append(response.choices[0].message)
                    # Sequential on purpose: all tools share one AsyncSession,
                    # which cannot run queries concurrently.
                    tool_results = [
                        await execute_tool(
                            tc.function.name,
                            json.loads(tc.function.arguments),
                            db,
                            user_id,
                        )
                        for tc in tool_calls
                    ]
                    for tc, tool_result in zip(tool_calls, tool_results):
                        _logger.debug("Tool %s → %s", tc.function.name, tool_result[:120])
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_result,
                        })
                # Final JSON call (with or without tool results injected)
                if direct is None:
                    response = await _chat(
                        messages=messages,
                        temperature=0,
                        max_tokens=2048,
                        response_format={"type": "json_object"},
                    )
            else:
                # skip_tools=True OR no DB: single call with product_context pre-loaded
                response = await _chat(
                    messages=messages,
                    temperature=0,
                    max_tokens=2048,
                    response_format={"type": "json_object"},
                )

            raw = response.choices[0].message.content or ""
            _logger.debug("AI raw response: %s", raw[:200])
            parsed = _extract_json(raw)

            if parsed is not None:
                # ── Product name substitution guard ───────────────────────────
                if catalog_results:
                    parsed = _fix_substituted_product_names(parsed, catalog_results)

                # ── Bug 1 post-processing: Devanagari scan ────────────────────
                if _any_devanagari(parsed):
                    _logger.warning(
                        "Devanagari detected in AI output — attempting regeneration"
                    )
                    regen = await _regen_without_devanagari(messages, raw)
                    if regen is not None and not _any_devanagari(regen):
                        _logger.debug("Regeneration succeeded — Devanagari removed")
                        if catalog_results:
                            regen = _fix_substituted_product_names(regen, catalog_results)
                        regen = await _apply_found_catalog_names(regen, db, user_id)
                        return regen
                    # Regeneration still had Devanagari or failed — strip characters
                    _logger.warning(
                        "Regeneration did not fully remove Devanagari — stripping characters"
                    )
                    stripped = _strip_devanagari_from_parsed(regen if regen is not None else parsed)
                    if catalog_results:
                        stripped = _fix_substituted_product_names(stripped, catalog_results)
                    stripped = await _apply_found_catalog_names(stripped, db, user_id)
                    return stripped

                parsed = await _apply_found_catalog_names(parsed, db, user_id)
                return parsed

            _logger.error("AI returned unparseable JSON: %s", raw[:300])
        except Exception as exc:
            _logger.error(
                "AI parse failed (attempt %d/%d) model=%s error=%s: %s",
                attempt + 1, 2, _MODEL, type(exc).__name__, exc,
            )
            if attempt == 1:
                return None

    return None

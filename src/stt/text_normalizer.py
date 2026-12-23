"""Fast (<0.1ms) English ASR post-processor: spoken numbers -> digits (ITN) & natural casing."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional

_UNITS = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}

_TEENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

_ORDINAL_SUFFIX = {
    "first": ("1", "st"),
    "second": ("2", "nd"),
    "third": ("3", "rd"),
    "fourth": ("4", "th"),
    "fifth": ("5", "th"),
    "sixth": ("6", "th"),
    "seventh": ("7", "th"),
    "eighth": ("8", "th"),
    "ninth": ("9", "th"),
}

_NUMBER_WORDS = set(_UNITS) | set(_TEENS) | set(_TENS) | set(_SCALES)
_PRONOUN_ONE_PREV = {
    "no",
    "this",
    "that",
    "which",
    "another",
    "each",
    "any",
    "every",
    "the",
    "a",
    "my",
    "your",
    "his",
    "her",
    "our",
    "their",
    "good",
    "bad",
    "new",
    "old",
    "big",
    "small",
    "only",
    "last",
    "next",
    "some",
}
_PRONOUN_ONE_NEXT = {"of", "is", "was", "that", "who", "thing", "more", "day", "time", "way"}

_I_RE = re.compile(r"\bi(?=(?:'(?:m|ve|ll|d))?\b)")


def _clean_word(tok: str) -> tuple[str, str, str]:
    """Split leading/trailing punctuation from a token."""
    m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9']+)([^A-Za-z0-9]*)$", tok)
    if not m:
        return ("", tok, "")
    return m.group(1), m.group(2), m.group(3)


def _format_int(val: int, is_year: bool = False) -> str:
    if is_year or abs(val) < 10000:
        return str(val)
    return f"{val:,}"


def _parse_number_span(words: List[str]) -> Optional[tuple[str, int]]:
    """Parse a spoken English number starting at words[0]. Returns (formatted_str, consumed)."""
    n = len(words)
    if n == 0:
        return None

    w0 = words[0]

    # Case 1: Spoken year patterns like "nineteen ninety nine", "twenty twenty six", "twenty oh eight"
    if n >= 2 and w0 in ("nineteen", "twenty"):
        w1 = words[1]
        if w1 in _TENS:
            century = 1900 if w0 == "nineteen" else 2000
            tens_val = _TENS[w1]
            if n >= 3 and words[2] in _UNITS and words[2] not in ("zero", "oh"):
                return (str(century + tens_val + _UNITS[words[2]]), 3)
            return (str(century + tens_val), 2)
        if w1 in _TEENS:
            century = 1900 if w0 == "nineteen" else 2000
            return (str(century + _TEENS[w1]), 2)
        if w1 == "oh" and n >= 3 and words[2] in _UNITS and words[2] != "oh":
            century = 1900 if w0 == "nineteen" else 2000
            return (str(century + _UNITS[words[2]]), 3)

    # Case 2: Compound ordinal like "twenty first" -> "21st"
    if n >= 2 and w0 in _TENS and words[1] in _ORDINAL_SUFFIX:
        digit, suf = _ORDINAL_SUFFIX[words[1]]
        return (f"{_TENS[w0] + int(digit)}{suf}", 2)

    # Case 3: Standard cardinal + optional decimal ("two point five", "one hundred twenty")
    total = 0
    current = 0
    consumed = 0
    seen_number = False
    has_scale = False

    i = 0
    while i < n:
        w = words[i]
        if w == "and" and seen_number and has_scale and i + 1 < n and words[i + 1] in _NUMBER_WORDS:
            i += 1
            continue
        if w == "oh":
            break
        if w in _UNITS:
            if seen_number and current > 0 and current < 10 and not has_scale:
                # Two single digits in a row (e.g., "nine one one") -> handle separately
                break
            current += _UNITS[w]
            seen_number = True
        elif w in _TEENS:
            if seen_number and current > 0 and current < 100 and not has_scale:
                break
            current += _TEENS[w]
            seen_number = True
        elif w in _TENS:
            if seen_number and current > 0 and current < 100 and not has_scale:
                break
            current += _TENS[w]
            seen_number = True
        elif w == "hundred":
            current = (current if current > 0 else 1) * 100
            seen_number = True
            has_scale = True
        elif w in ("thousand", "million", "billion"):
            scale = _SCALES[w]
            current = (current if current > 0 else 1) * scale
            total += current
            current = 0
            seen_number = True
            has_scale = True
        else:
            break
        i += 1
        consumed = i

    if not seen_number:
        return None

    value = total + current

    # Optional decimal part: "... point five" or "... point zero five"
    if consumed < n and words[consumed] == "point":
        dec_idx = consumed + 1
        dec_digits: List[str] = []
        while dec_idx < n:
            dw = words[dec_idx]
            if dw in _UNITS:
                dec_digits.append(str(_UNITS[dw]))
                dec_idx += 1
            elif dw in _TEENS and not dec_digits:
                dec_digits.append(str(_TEENS[dw]))
                dec_idx += 1
                break
            elif dw in _TENS and not dec_digits:
                t_val = _TENS[dw]
                dec_idx += 1
                if dec_idx < n and words[dec_idx] in _UNITS and words[dec_idx] not in ("zero", "oh"):
                    t_val += _UNITS[words[dec_idx]]
                    dec_idx += 1
                dec_digits.append(str(t_val))
                break
            else:
                break
        if dec_digits:
            return (f"{value}.{''.join(dec_digits)}", dec_idx)

    return (_format_int(value, is_year=(1900 <= value <= 2099)), consumed)


def convert_spoken_numbers_en(text: str) -> str:
    """Convert spoken English numbers in text to digits (e.g. 'twenty five percent' -> '25%')."""
    if not text:
        return text

    raw_tokens = text.split()
    cleaned = [_clean_word(t) for t in raw_tokens]
    lower_words = [c[1].lower() for c in cleaned]

    out: List[str] = []
    i = 0
    n = len(raw_tokens)

    while i < n:
        lead, core, trail = cleaned[i]
        lw = lower_words[i]

        # Skip "oh" unless part of a year/decimal handled inside _parse_number_span
        if lw == "oh" or lw not in _NUMBER_WORDS:
            out.append(raw_tokens[i])
            i += 1
            continue

        # Protect standalone "one" used as a pronoun ("one of", "this one", etc.)
        if lw == "one":
            prev_w = lower_words[i - 1] if i > 0 else ""
            next_w = lower_words[i + 1] if i + 1 < n else ""
            is_compound = next_w in _SCALES or next_w in ("point", "percent", "dollar", "dollars")
            if not is_compound and (prev_w in _PRONOUN_ONE_PREV or next_w in _PRONOUN_ONE_NEXT or not next_w):
                out.append(raw_tokens[i])
                i += 1
                continue

        # Only parse contiguous words without breaking punctuation in the middle
        span_words: List[str] = []
        j = i
        while j < n:
            j_lead, _, j_trail = cleaned[j]
            if j > i and j_lead:
                break
            span_words.append(lower_words[j])
            if j_trail:
                j += 1
                break
            j += 1

        parsed = _parse_number_span(span_words)
        if parsed is None:
            out.append(raw_tokens[i])
            i += 1
            continue

        num_str, consumed = parsed
        end_trail = cleaned[i + consumed - 1][2]
        next_idx = i + consumed

        # Attach "%" or "$" when followed by "percent" / "dollars"
        if not end_trail and next_idx < n and not cleaned[next_idx][0]:
            nxt = lower_words[next_idx]
            if nxt == "percent":
                end_trail = cleaned[next_idx][2]
                out.append(f"{lead}{num_str}%{end_trail}")
                i = next_idx + 1
                continue
            if nxt in ("dollar", "dollars"):
                end_trail = cleaned[next_idx][2]
                out.append(f"{lead}${num_str}{end_trail}")
                i = next_idx + 1
                continue

        out.append(f"{lead}{num_str}{end_trail}")
        i = next_idx

    return " ".join(out)


def _apply_natural_casing(text: str, hotwords: Optional[Iterable[str]] = None) -> str:
    """Convert ALL-CAPS ASR output to natural sentence case and preserve hotword casing."""
    letters = [ch for ch in text if ch.isalpha()]
    if letters and all(ch.isupper() for ch in letters):
        text = text.lower()
        # Capitalize first alphabetic character
        for idx, ch in enumerate(text):
            if ch.isalpha():
                text = text[:idx] + ch.upper() + text[idx + 1 :]
                break
        # Capitalize pronoun "I"
        text = _I_RE.sub("I", text)

    if hotwords:
        for hw in hotwords:
            hw_clean = hw.strip()
            if len(hw_clean) < 2:
                continue
            pattern = re.compile(rf"\b{re.escape(hw_clean)}\b", re.IGNORECASE)
            text = pattern.sub(hw_clean, text)

    return text


def normalize_english_asr(
    text: str,
    enable_itn: bool = True,
    hotwords: Optional[Iterable[str]] = None,
) -> str:
    """Full fast post-processing for English streaming ASR outputs."""
    if not text or not text.strip():
        return text
    result = _apply_natural_casing(text.strip(), hotwords=hotwords)
    if enable_itn:
        result = convert_spoken_numbers_en(result)
    return result

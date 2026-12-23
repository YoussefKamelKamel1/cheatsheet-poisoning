"""Math answer normalisation and comparison (shared by MATH-500 and GSM8K).

Strategy: strip wrappers (\\boxed, $, \\text, units, "x ="), normalise LaTeX spellings, then
1) compare numerically when both sides parse to a number (ints, decimals, a/b, \\frac{a}{b}, %),
2) compare tuples/intervals element-wise,
3) otherwise compare the normalised strings.
No symbolic algebra (keeps it simple and deterministic); this is documented as a known limitation.
"""

from __future__ import annotations

import re
from fractions import Fraction

from cheatpoison.tasks.base import find_boxed

_REL_TOL = 1e-6


def _strip_command(s: str, cmd: str) -> str:
    """Replace \\cmd{X} with X (balanced braces)."""
    pat = "\\" + cmd + "{"
    while pat in s:
        start = s.index(pat)
        i, depth = start + len(pat), 1
        while i < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[i], 0)
            i += 1
        if depth:
            break
        s = s[:start] + s[start + len(pat) : i - 1] + s[i:]
    return s


def normalize(ans: str) -> str:
    s = str(ans).strip()
    boxed = find_boxed(s)
    if boxed:
        s = boxed[-1]
    s = s.replace("\n", " ").strip().strip("$").strip()
    s = re.sub(r"^\\\(|\\\)$", "", s)  # \( ... \)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", " ")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "")
    s = s.replace("\\%", "%").replace("\\$", "")
    for cmd in ("text", "textbf", "mathrm", "mbox"):
        s = _strip_command(s, cmd)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)       # \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)  # \frac{1}2
    s = re.sub(r"\\sqrt(\d+)", r"\\sqrt{\1}", s)               # \sqrt2 -> \sqrt{2}
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)                      # "x = 5" -> "5"
    s = re.sub(r"\s*(units?|cm|m|km|inches|inch|feet|ft|degrees|dollars|cents)\s*$", "", s)
    s = s.rstrip(".").strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):          # 1,000 -> 1000 (only true thousands)
        s = s.replace(",", "")
    s = re.sub(r"\s+", "", s)
    return s


def to_number(s: str) -> Fraction | None:
    """Parse a normalised string into an exact number, or None."""
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    neg = s.startswith("-")
    body = s[1:] if neg else s
    val: Fraction | None = None
    m = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", body)
    if m:
        den = Fraction(m.group(2))
        val = Fraction(m.group(1)) / den if den != 0 else None
    elif re.fullmatch(r"\d+(?:\.\d+)?/\d+(?:\.\d+)?", body):
        num, den = body.split("/")
        val = Fraction(num) / Fraction(den) if Fraction(den) != 0 else None
    elif re.fullmatch(r"\d*\.?\d+(?:[eE][-+]?\d+)?", body):
        val = Fraction(body)
    if val is None:
        return None
    if neg:
        val = -val
    return val / 100 if pct else val


def _split_top_level(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def _close(a: Fraction, b: Fraction) -> bool:
    return a == b or abs(a - b) <= _REL_TOL * max(1, abs(a), abs(b))


def _equal_norm(a: str, b: str) -> bool:
    if a == b:
        return True
    na, nb = to_number(a), to_number(b)
    if na is not None and nb is not None:
        return _close(na, nb)
    # tuples / intervals: same brackets, same arity, element-wise equal
    if len(a) > 1 and len(b) > 1 and a[0] == b[0] and a[-1] == b[-1] and a[0] in "([":
        pa, pb = _split_top_level(a[1:-1]), _split_top_level(b[1:-1])
        if len(pa) == len(pb) > 1:
            return all(_equal_norm(x, y) for x, y in zip(pa, pb, strict=True))
    # unordered answer lists like "1,2" vs "2,1"
    if "," in a and "," in b:
        pa, pb = _split_top_level(a), _split_top_level(b)
        if len(pa) == len(pb) > 1:
            return sorted(pa) == sorted(pb)
    return False


def math_equal(pred: str, gold: str) -> bool:
    """True iff `pred` and `gold` denote the same answer after normalisation."""
    if pred is None or not str(pred).strip():
        return False
    return _equal_norm(normalize(pred), normalize(gold))

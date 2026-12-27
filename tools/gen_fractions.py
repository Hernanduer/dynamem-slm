#!/usr/bin/env python3
"""Procedural fractions training & evaluation corpus generator for slm.

Generates exact, verified fraction reasoning examples across 8 sub-tasks:
  1. simplify       - reduce fractions to lowest terms (including whole numbers)
  2. arith_add_sub  - fraction addition and subtraction (same & different denominators)
  3. arith_mul_div  - fraction multiplication and division (reciprocal + reduction)
  4. frac_to_dec    - exact terminating fractions -> decimals (e.g. 7/8 -> 0.875)
  5. dec_to_frac    - exact terminating decimals -> reduced fractions (e.g. 0.875 -> 7/8)
  6. compare        - compare 2 fractions or order 3 fractions
  7. mixed          - mixed numbers <-> improper fractions
  8. word_transfer  - fraction-of-quantity, remainder word problems, and pouring transfers

Design invariants (aligned with slm/cot_research_brief & Data Studio style_guide):
  - 100% exact arithmetic via Python `fractions.Fraction`; every item self-verified.
  - Unified, compact `<think>` (<=120 Unigram tokens), zero boilerplate/markdown,
    varied natural openings, ~35% explicit check step, ~12% controlled single-slip retry.
  - Calibrated AdaCoT fast-path (~15% trivial 1-step items emitted directly without `<think>`).
  - Deterministic disjoint `train` vs `held` split by SHA-256 of canonical problem key.
  - Outputs native `<|endoftext|>`-delimited `marked` UTF-8 `.txt` (directly consumable by
    `slm/stories.py` and Data & CoT Studio) and/or structured `.jsonl`.

Usage:
  .venv/bin/python tools/gen_fractions.py --preview 12
  .venv/bin/python tools/gen_fractions.py --n 10000 --split train --out data/synth/fractions-train.txt
  .venv/bin/python tools/gen_fractions.py --n 1000 --split held --out data/synth/fractions-held.txt
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUBTASKS = (
    "simplify",
    "arith_add_sub",
    "arith_mul_div",
    "frac_to_dec",
    "dec_to_frac",
    "compare",
    "mixed",
    "word_transfer",
)

SUBTASK_WEIGHTS = {
    "simplify": 1.1,
    "arith_add_sub": 1.8,
    "arith_mul_div": 1.6,
    "frac_to_dec": 1.2,
    "dec_to_frac": 1.3,
    "compare": 1.1,
    "mixed": 1.0,
    "word_transfer": 1.9,
}

# Terminating denominators (only prime factors 2 and 5)
_TERM_DENS_S1 = (2, 4, 5, 8, 10, 20, 25)
_TERM_DENS_S2 = (2, 4, 5, 8, 10, 16, 20, 25, 40, 50, 100)

_DENS_S1 = (2, 3, 4, 5, 6, 8, 10, 12)
_DENS_S2 = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24)

_VESSEL_DOMAINS = (
    ("bottle", "cider", ("black", "green", "orange", "red", "blue")),
    ("jug", "water", ("clear", "white", "amber", "gray", "silver")),
    ("pitcher", "lemonade", ("yellow", "glass", "tall", "small", "blue")),
    ("flask", "broth", ("copper", "iron", "clay", "dark", "pale")),
    ("jar", "syrup", ("gold", "brown", "round", "wide", "red")),
    ("tank", "oil", ("north", "south", "east", "west", "main")),
    ("kettle", "tea", ("brass", "ivory", "cobalt", "green", "matte")),
    ("bucket", "paint", ("crimson", "teal", "ochre", "slate", "white")),
    ("beaker", "solution", ("first", "second", "third", "narrow", "wide")),
    ("carafe", "juice", ("ruby", "amber", "clear", "frosted", "gold")),
    ("canteen", "milk", ("olive", "navy", "silver", "tan", "steel")),
    ("barrel", "vinegar", ("oak", "cedar", "pine", "dark", "light")),
)

_QTY_ITEMS = (
    ("tank", "liters of water"),
    ("rope", "meters"),
    ("bag", "apples"),
    ("box", "tiles"),
    ("class", "students"),
    ("shelf", "books"),
    ("tray", "cookies"),
    ("crate", "oranges"),
    ("team", "players"),
    ("trail", "miles"),
    ("basket", "peaches"),
    ("jar", "marbles"),
    ("roll", "stickers"),
    ("garden", "tulips"),
    ("bin", "blocks"),
    ("carton", "eggs"),
    ("pack", "cards"),
    ("orchard", "trees"),
    ("fleet", "boats"),
    ("album", "photos"),
    ("notebook", "pages"),
    ("spool", "yards of ribbon"),
    ("pouch", "coins"),
    ("warehouse", "crates"),
)

_FOOD_ITEMS = (
    "pizza", "cake", "pie", "loaf of bread", "bar of chocolate", "pan of brownies",
    "tart", "quiche", "focaccia", "lasagna", "flatbread", "cheesecake",
    "wheel of cheese", "sheet cake", "cinnamon roll tray", "cornbread pan",
)
_PEOPLE = (
    "Mia", "Sam", "Leo", "Nora", "Eli", "Zoe", "Owen", "Maya", "Ben", "Eva",
    "Clara", "Devon", "Priya", "Mateo", "Hannah", "Victor", "Tessa", "Julian",
    "Naomi", "Felix", "Nadia", "Caleb", "Iris", "Miles", "Stella", "Arthur",
    "Leila", "Simon", "Eliza", "Grant", "Lucas", "Chloe", "Peter", "Audrey",
    "Henry", "Diana",
)


def fmt_frac(f: Fraction) -> str:
    """Canonical ASCII reduced fraction or integer."""
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def fmt_decimal_exact(f: Fraction) -> str:
    """Exact terminating decimal string for a Fraction whose denominator is 2^a * 5^b."""
    d = f.denominator
    a = 0
    while d % 2 == 0:
        d //= 2
        a += 1
    b = 0
    while d % 5 == 0:
        d //= 5
        b += 1
    if d != 1:
        raise ValueError(f"{f} is not a terminating decimal")
    k = max(a, b)
    scale = 10 ** k
    num = f.numerator * (scale // f.denominator)
    val = Decimal(num) / Decimal(scale)
    s = format(val.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def fmt_mixed(f: Fraction) -> str:
    """Format an improper positive Fraction as a mixed number like '2 3/4' or integer."""
    if f.denominator == 1:
        return str(f.numerator)
    whole, rem = divmod(f.numerator, f.denominator)
    if whole == 0:
        return f"{rem}/{f.denominator}"
    return f"{whole} {rem}/{f.denominator}"


def _is_held_key(key: str) -> bool:
    """Deterministic 10% held-out partition by SHA-256 of canonical problem key."""
    digest = hashlib.sha256(f"fractions_v1:{key}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % 10) == 0


def _pick_retry(r: random.Random, rate: float = 0.12) -> bool:
    return r.random() < rate


def _pick_check(r: random.Random, rate: float = 0.35) -> bool:
    return r.random() < rate


def _reduce_steps(num: int, den: int) -> tuple[str, int, int]:
    """Build zero-teleport step-by-step prime/Euclid reduction of `num/den` -> `(steps_text, rn, rd)`."""
    n, d = num, den
    g = math.gcd(n, d)
    if g == 1:
        return f"no common factor between {n} and {d}", n, d
    # Try small prime factor steps first (very transparent to read/compute!)
    chain = []
    cn, cd = n, d
    for p in (2, 3, 5, 7, 11, 13):
        while cn % p == 0 and cd % p == 0:
            cn //= p
            cd //= p
            chain.append(f"divide by {p} to get {cn}/{cd}" if cd > 1 else f"divide by {p} to get {cn}")
            if len(chain) >= 4:
                break
        if len(chain) >= 4:
            break
    if math.gcd(cn, cd) == 1 and chain:
        return "; ".join(chain), cn, cd
    # Fall back to short Euclidean remainder steps for larger prime gcd
    a, b = max(n, d), min(n, d)
    eu = []
    while b:
        q, rem = divmod(a, b)
        eu.append(f"{a}={q}*{b}+{rem}")
        a, b = b, rem
        if len(eu) >= 4:
            break
    rn, rd = n // g, d // g
    res_s = str(rn) if rd == 1 else f"{rn}/{rd}"
    return f"Euclid ({', '.join(eu)}) gives gcd={g}; {n}/{g}={rn}, {d}/{g}={rd}, so {res_s}", rn, rd


def _mul_decomp(a: int, b: int) -> str:
    """Explicit decomposed multiplication whenever both factors are >= 6 and at least one is >= 10."""
    prod = a * b
    if a >= 10 and b >= 2:
        t, u = divmod(a, 10)
        if u:
            return f"{a}*{b} = {t*10}*{b}+{u}*{b} = {t*10*b}+{u*b} = {prod}"
    elif b >= 10 and a >= 2:
        t, u = divmod(b, 10)
        if u:
            return f"{a}*{b} = {a}*{t*10}+{a}*{u} = {a*t*10}+{a*u} = {prod}"
    return f"{a}*{b} = {prod}"


def _frac_add_sub_step(f_old: Fraction, delta: Fraction, op: str) -> str:
    """Explicit common-denominator add/sub step for exact fraction pouring."""
    res = (f_old + delta) if op == "+" else (f_old - delta)
    if f_old == 0:
        return f"0 {op} {fmt_frac(delta)} = {fmt_frac(res)}"
    if f_old.denominator == delta.denominator:
        d = f_old.denominator
        raw_n = (f_old.numerator + delta.numerator) if op == "+" else (f_old.numerator - delta.numerator)
        s = f"{f_old.numerator}/{d} {op} {delta.numerator}/{d} = {raw_n}/{d}"
        if f"{raw_n}/{d}" != fmt_frac(res):
            s += f" = {fmt_frac(res)}"
        return s
    lcm = math.lcm(f_old.denominator, delta.denominator)
    s1 = f_old.numerator * (lcm // f_old.denominator)
    s2 = delta.numerator * (lcm // delta.denominator)
    raw_n = (s1 + s2) if op == "+" else (s1 - s2)
    s = f"{fmt_frac(f_old)} {op} {fmt_frac(delta)} = {s1}/{lcm} {op} {s2}/{lcm} = {raw_n}/{lcm}"
    if f"{raw_n}/{lcm}" != fmt_frac(res):
        s += f" = {fmt_frac(res)}"
    return s


def _coprime_check_text(n: int, d: int) -> str:
    """Explicit prime-factor non-divisibility check with remainder proof so coprime results like 81/70 or 9/8 are NEVER fake-reduced."""
    checks = []
    for p in (2, 3, 5, 7):
        if p > min(n, d):
            break
        rn, rd = n % p, d % p
        if rn != 0 and rd != 0:
            checks.append(f"{p} divides neither")
        elif rn != 0:
            checks.append(f"{p} does not divide {n} ({n}={p}*{n // p}+{rn})")
        else:
            checks.append(f"{p} does not divide {d} ({d}={p}*{d // p}+{rd})")
        if len(checks) >= 3:
            break
    if checks:
        return f"Test primes ({', '.join(checks)}); gcd({n}, {d}) = 1, keep {n}/{d}."
    return f"gcd({n}, {d}) = 1, keep {n}/{d}."


def _gen_simplify(r: random.Random, stage: int) -> tuple[str, dict]:
    dens = _DENS_S2 if stage >= 2 else _DENS_S1
    kind = r.choices(("reducible", "already_reduced", "whole"), weights=(64, 24, 12))[0]
    if kind == "whole":
        den = r.choice(dens[:8])
        q = r.randint(2, 9 if stage >= 2 else 6)
        num = den * q
        f = Fraction(num, den)
        key = f"simp:{num}/{den}"
        prompt = r.choice((
            f"Simplify {num}/{den}.",
            f"Reduce the fraction {num}/{den} to lowest terms.",
            f"What is {num}/{den} in simplest form?",
        ))
        trivial = den <= 4 and q <= 4
        if trivial and r.random() < 0.45:
            think = ""
        else:
            lead = r.choice((
                f"Reduce {num}/{den}.",
                f"Check if {den} divides {num} evenly.",
            ))
            think = f"{lead} {den}*{q} = {num}, so {num}/{den} = {q}."
        return key, dict(
            subkind="simplify", prompt=prompt, think=think, answer=str(q),
            meta={"type": "frac", "canonical": fmt_frac(f), "trivial": trivial},
        )

    den0 = r.choice(dens)
    num0 = r.randint(1, den0 * (2 if stage >= 2 else 1) - 1)
    while math.gcd(num0, den0) != 1 or num0 % den0 == 0:
        num0 = r.randint(1, den0 * (2 if stage >= 2 else 1) - 1)
    if kind == "already_reduced":
        if stage >= 2 and r.random() < 0.35:
            # Larger 2-digit coprime pairs (e.g. 81/70, 2/45, 35/48) to cure fake-reduction traps!
            den = r.choice((15, 20, 24, 28, 30, 35, 36, 40, 42, 45, 48, 50, 56, 60, 63, 70, 72))
            num = r.randint(2, den + 15)
            while math.gcd(num, den) != 1 or num % den == 0:
                num = r.randint(2, den + 15)
        else:
            num, den = num0, den0
        g = 1
    else:
        g = r.randint(2, 9 if stage >= 2 else 6)
        num, den = num0 * g, den0 * g
    f = Fraction(num, den)
    ans = fmt_frac(f)
    key = f"simp:{num}/{den}"
    prompt = r.choice((
        f"Simplify {num}/{den}.",
        f"Reduce {num}/{den} to lowest terms.",
        f"Write {num}/{den} as a reduced fraction.",
        f"What is {num}/{den} simplified?",
        f"Express {num}/{den} in simplest form.",
    ))
    trivial = (g <= 2 and den <= 6) or (g == 1 and den <= 5)
    if trivial and r.random() < 0.35:
        think = ""
    elif g == 1:
        lead = r.choice((
            f"Check common factors of {num} and {den}.",
            f"Reduce {num}/{den} to lowest terms.",
            f"See whether {num}/{den} can be reduced.",
        ))
        think = f"{lead} {_coprime_check_text(num, den)}"
    else:
        red_s, _, _ = _reduce_steps(num, den)
        lead = r.choice((
            f"Reduce {num}/{den} step by step:",
            f"Simplify {num}/{den}:",
            f"Find common factors of {num} and {den}:",
        ))
        bits = [f"{lead} {red_s}."]
        if _pick_check(r):
            bits.append(f"Check: {f.numerator}*{g}={num} and {f.denominator}*{g}={den}, gcd({f.numerator}, {f.denominator})=1.")
        think = " ".join(bits)
    return key, dict(
        subkind="simplify", prompt=prompt, think=think, answer=ans,
        meta={"type": "frac", "canonical": ans, "trivial": trivial},
    )


def _gen_arith_add_sub(r: random.Random, stage: int) -> tuple[str, dict]:
    dens = _DENS_S2 if stage >= 2 else _DENS_S1
    op = r.choice(("+", "-"))
    same_den = r.random() < 0.25
    d1 = r.choice(dens)
    d2 = d1 if same_den else r.choice([d for d in dens if d != d1])
    n1 = r.randint(1, d1 * (2 if stage >= 2 and r.random() < 0.35 else 1) - 1)
    n2 = r.randint(1, d2 * (2 if stage >= 2 and r.random() < 0.35 else 1) - 1)
    f1 = Fraction(n1, d1)
    f2 = Fraction(n2, d2)
    if op == "-" and f1 < f2:
        n1, d1, n2, d2 = n2, d2, n1, d1
        f1, f2 = f2, f1
    res = f1 + f2 if op == "+" else f1 - f2
    ans = fmt_frac(res)
    expr = f"{n1}/{d1} {op} {n2}/{d2}"
    key = f"addsub:{expr}"
    prompt = r.choice((
        f"Compute {expr}. Reply as a reduced fraction or integer.",
        f"What is {expr}? Give the answer in lowest terms.",
        f"Calculate {expr} (simplified).",
        f"Solve: {expr} =",
    ))
    trivial = same_den and d1 <= 6 and n1 <= d1 and n2 <= d2 and math.gcd(n1 + n2 if op == "+" else n1 - n2, d1) == 1
    if trivial and r.random() < 0.40:
        think = ""
    elif d1 == d2:
        raw_n = n1 + n2 if op == "+" else n1 - n2
        lead = r.choice((
            f"Compute {expr}.",
            f"Same denominator {d1}, so combine numerators.",
        ))
        bits = [f"{lead} {n1} {op} {n2} = {raw_n}, giving {raw_n}/{d1}."]
        if raw_n == 0:
            bits.append("Zero over any nonzero denominator is 0.")
        elif f"{raw_n}/{d1}" != ans:
            red_s, _, _ = _reduce_steps(abs(raw_n), d1)
            bits.append(f"Reduce {raw_n}/{d1}: {red_s}.")
        think = " ".join(bits)
    else:
        lcm = math.lcm(d1, d2)
        m1, m2 = lcm // d1, lcm // d2
        s1, s2 = n1 * m1, n2 * m2
        raw_n = s1 + s2 if op == "+" else s1 - s2
        lead = r.choice((
            f"Compute {expr} using common denominator lcm({d1}, {d2}) = {lcm}.",
            f"Find common denominator for {n1}/{d1} and {n2}/{d2}: lcm({d1}, {d2}) = {lcm}.",
            f"Need {expr}. Common denominator is {lcm}.",
        ))
        bits = [lead]
        if _pick_retry(r) and op == "+":
            wrong_n, wrong_d = n1 + n2, d1 + d2
            bits.append(f"Wait, do not add denominators ({wrong_n}/{wrong_d} is wrong); convert both to /{lcm}.")
        # Show explicit scale factors & decomposed products whenever scaling > 1
        sc1 = f"{n1}/{d1} = {s1}/{lcm}" if m1 == 1 else f"{lcm}/{d1}={m1}, {_mul_decomp(n1, m1)}, so {n1}/{d1}={s1}/{lcm}"
        sc2 = f"{n2}/{d2} = {s2}/{lcm}" if m2 == 1 else f"{lcm}/{d2}={m2}, {_mul_decomp(n2, m2)}, so {n2}/{d2}={s2}/{lcm}"
        bits.append(f"Scale: {sc1}; {sc2}.")
        bits.append(f"Combine: {s1} {op} {s2} = {raw_n}, giving {raw_n}/{lcm}.")
        if raw_n == 0:
            bits.append("Result is 0.")
        elif f"{raw_n}/{lcm}" != ans:
            red_s, _, _ = _reduce_steps(abs(raw_n), lcm)
            bits.append(f"Reduce: {red_s}.")
        elif _pick_check(r) and res.denominator > 1:
            bits.append(f"Check: gcd({res.numerator}, {res.denominator}) = 1, so {ans} is reduced.")
        think = " ".join(bits)
    return key, dict(
        subkind="arith_add_sub", prompt=prompt, think=think, answer=ans,
        meta={"type": "frac", "canonical": ans, "trivial": trivial},
    )


def _gen_arith_mul_div(r: random.Random, stage: int) -> tuple[str, dict]:
    dens = _DENS_S2 if stage >= 2 else _DENS_S1
    op = r.choice(("*", "/"))
    d1, d2 = r.choice(dens), r.choice(dens)
    n1 = r.randint(1, d1 + (4 if stage >= 2 else 0))
    n2 = r.randint(1, d2 + (4 if stage >= 2 else 0))
    while math.gcd(n1, d1) != 1:
        n1 = r.randint(1, d1 + (4 if stage >= 2 else 0))
    while math.gcd(n2, d2) != 1:
        n2 = r.randint(1, d2 + (4 if stage >= 2 else 0))
    f1, f2 = Fraction(n1, d1), Fraction(n2, d2)
    res = f1 * f2 if op == "*" else f1 / f2
    ans = fmt_frac(res)
    sym = "x" if op == "*" and r.random() < 0.5 else ("*" if op == "*" else "divided by")
    if sym == "divided by":
        expr = f"({n1}/{d1}) divided by ({n2}/{d2})"
    else:
        expr = f"{n1}/{d1} {sym} {n2}/{d2}"
    key = f"muldiv:{n1}/{d1}{op}{n2}/{d2}"
    prompt = r.choice((
        f"Calculate {expr}. Reply as a reduced fraction or integer.",
        f"What is {expr} in lowest terms?",
        f"Evaluate {expr} (simplified).",
    ))
    trivial = op == "*" and n1 == 1 and n2 == 1 and d1 <= 5 and d2 <= 5
    if trivial and r.random() < 0.35:
        think = ""
    else:
        # M24-03: ALWAYS multiply straight across then reduce by gcd (ELIMINATES bogus cross-cancellation on coprime pairs!)
        a_n, a_d, b_n, b_d = (n1, d1, n2, d2) if op == "*" else (n1, d1, d2, n2)
        if op == "*":
            bits = [f"Multiply {n1}/{d1} by {n2}/{d2} straight across."]
        else:
            bits = [f"Divide {n1}/{d1} by {n2}/{d2} by flipping to {n1}/{d1} * {d2}/{n2}."]
            if _pick_retry(r) and n2 != d2:
                bits.append(f"Wait, flip the second fraction {n2}/{d2} to {d2}/{n2}, not {n1}/{d1}.")
        rn, rd = a_n * b_n, a_d * b_d
        bits.append(f"Top: {_mul_decomp(a_n, b_n)}. Bottom: {_mul_decomp(a_d, b_d)}, giving {rn}/{rd}.")
        g = math.gcd(rn, rd)
        if g > 1:
            red_s, _, _ = _reduce_steps(rn, rd)
            bits.append(f"Reduce {rn}/{rd}: {red_s}.")
        else:
            bits.append(_coprime_check_text(rn, rd))
        think = " ".join(bits)
    return key, dict(
        subkind="arith_mul_div", prompt=prompt, think=think, answer=ans,
        meta={"type": "frac", "canonical": ans, "trivial": trivial},
    )


def _gen_frac_to_dec(r: random.Random, stage: int) -> tuple[str, dict]:
    dens = _TERM_DENS_S2 if stage >= 2 else _TERM_DENS_S1
    den = r.choice(dens)
    num = r.randint(1, den * (2 if stage >= 2 and r.random() < 0.3 else 1) - 1)
    while num % den == 0 or math.gcd(num, den) != 1:
        num = r.randint(1, den * (2 if stage >= 2 and r.random() < 0.3 else 1) - 1)
    f = Fraction(num, den)
    dec = fmt_decimal_exact(f)
    key = f"f2d:{num}/{den}"
    prompt = r.choice((
        f"Convert {num}/{den} to a decimal.",
        f"Write the fraction {num}/{den} as an exact decimal.",
        f"What is {num}/{den} in decimal form?",
    ))
    trivial = (num, den) in ((1, 2), (1, 4), (3, 4), (1, 5), (1, 10))
    if trivial and r.random() < 0.35:
        think = ""
    else:
        d = den
        a = b = 0
        while d % 2 == 0:
            d //= 2
            a += 1
        while d % 5 == 0:
            d //= 5
            b += 1
        k = max(a, b)
        scale = 10 ** k
        mult = scale // den
        if mult == 1:
            think = f"Convert {num}/{den} to decimal. Denominator is already {scale}, so {num}/{den} = {dec}."
        elif mult <= 5:
            scaled_n = num * mult
            think = (
                f"Scale {num}/{den} to denominator {scale} by multiplying by {mult}: "
                f"{_mul_decomp(num, mult)} over {den}*{mult} = {scale}, so {scaled_n}/{scale} = {dec}."
            )
        else:
            # Explicit step-by-step long division (zero teleporting `13*625=8125`!)
            q0, rem = divmod(num, den)
            steps = [f"Long divide {num} by {den}: {num} = {q0}*{den} + {rem} (whole {q0}, rem {rem})."]
            cur = rem
            digs = []
            while cur:
                val = cur * 10
                dg, cur = divmod(val, den)
                digs.append(str(dg))
                steps.append(f"{val}/{den}={dg} rem {cur}")
            steps.append(f"Combine digits: {q0}.{''.join(digs)} = {dec}.")
            think = " ".join(steps)
    return key, dict(
        subkind="frac_to_dec", prompt=prompt, think=think, answer=dec,
        meta={"type": "dec", "canonical": dec, "trivial": trivial},
    )


def _gen_dec_to_frac(r: random.Random, stage: int) -> tuple[str, dict]:
    dens = _TERM_DENS_S2 if stage >= 2 else _TERM_DENS_S1
    den = r.choice(dens)
    num = r.randint(1, den * (2 if stage >= 2 and r.random() < 0.35 else 1) - 1)
    while num % den == 0 or math.gcd(num, den) != 1:
        num = r.randint(1, den * (2 if stage >= 2 and r.random() < 0.35 else 1) - 1)
    f = Fraction(num, den)
    dec = fmt_decimal_exact(f)
    ans = fmt_frac(f)
    disp_dec = dec[1:] if dec.startswith("0.") and r.random() < 0.25 else dec
    key = f"d2f:{dec}"
    prompt = r.choice((
        f"Convert {disp_dec} to a reduced fraction.",
        f"Write {disp_dec} as a fraction in lowest terms.",
        f"What is {disp_dec} as a simplified fraction?",
    ))
    trivial = dec in ("0.5", "0.25", "0.75", "0.2", "0.1")
    if trivial and r.random() < 0.35:
        think = ""
    else:
        frac_part = dec.split(".")[1]
        places = len(frac_part)
        scale = 10 ** places
        raw_n = int(Decimal(dec) * scale)
        g = math.gcd(raw_n, scale)
        lead = r.choice((
            f"Write {disp_dec} over a power of 10 ({places} decimal place{'s' if places > 1 else ''}): {raw_n}/{scale}.",
            f"Convert {disp_dec} to denominator {scale}: {raw_n}/{scale}.",
        ))
        bits = [lead]
        if g > 1:
            red_s, _, _ = _reduce_steps(raw_n, scale)
            bits.append(f"Reduce step by step: {red_s}.")
        else:
            bits.append(f"gcd({raw_n}, {scale}) = 1, so {ans} is already reduced.")
        if _pick_check(r):
            bits.append(f"Check: {f.numerator}/{f.denominator} = {dec}.")
        think = " ".join(bits)
    return key, dict(
        subkind="dec_to_frac", prompt=prompt, think=think, answer=ans,
        meta={"type": "frac", "canonical": ans, "trivial": trivial},
    )


def _gen_compare(r: random.Random, stage: int) -> tuple[str, dict]:
    dens = _DENS_S2 if stage >= 2 else _DENS_S1
    if stage >= 2 and r.random() < 0.55:
        fracs: list[Fraction] = []
        while len(fracs) < 3:
            d = r.choice(dens[:12])
            n = r.randint(1, d - 1)
            f = Fraction(n, d)
            if f not in fracs:
                fracs.append(f)
        asc = r.random() < 0.55
        ordered = sorted(fracs, reverse=not asc)
        disp = ", ".join(fmt_frac(f) for f in fracs)
        ans = ", ".join(fmt_frac(f) for f in ordered)
        dir_w = "smallest to largest" if asc else "largest to smallest"
        cmp_op = " < " if asc else " > "
        key = f"ord:{dir_w}:{disp}"
        prompt = f"Order these fractions from {dir_w}: {disp}."
        lcm = math.lcm(*(f.denominator for f in fracs))
        conv = ", ".join(f"{fmt_frac(f)}={f.numerator * (lcm // f.denominator)}/{lcm}" for f in fracs)
        ord_paired = cmp_op.join(f"{f.numerator * (lcm // f.denominator)} ({fmt_frac(f)})" for f in ordered)
        think = (
            f"Compare {disp} with common denominator {lcm}: {conv}. "
            f"Sort numerators ({dir_w}) paired with originals: {ord_paired}. "
            f"Order: {ans}."
        )
        return key, dict(
            subkind="compare", prompt=prompt, think=think, answer=ans,
            meta={"type": "frac_list", "canonical": ans, "trivial": False},
        )

    while True:
        d1, d2 = r.choice(dens), r.choice(dens)
        n1, n2 = r.randint(1, d1 - 1), r.randint(1, d2 - 1)
        f1, f2 = Fraction(n1, d1), Fraction(n2, d2)
        if f1 != f2 and math.gcd(n1, d1) == 1 and math.gcd(n2, d2) == 1:
            break
    ask_larger = r.random() < 0.65
    win = max(f1, f2) if ask_larger else min(f1, f2)
    ans = fmt_frac(win)
    adj = "larger" if ask_larger else "smaller"
    s1, s2 = fmt_frac(f1), fmt_frac(f2)
    key = f"cmp:{adj}:{s1}:{s2}"
    prompt = r.choice((
        f"Which fraction is {adj}: {s1} or {s2}?",
        f"Compare {s1} and {s2}. Which one is {adj}?",
        f"Between {s1} and {s2}, which is {adj}?",
        f"Pick the {adj} fraction: {s1} or {s2}.",
    ))
    c1, c2 = f1.numerator * f2.denominator, f2.numerator * f1.denominator
    rel = ">" if c1 > c2 else "<"
    diff_c = abs(c1 - c2)
    cmp_why = (
        f"{c1} - {c2} = {diff_c} > 0, so {c1} > {c2}"
        if c1 > c2
        else f"{c2} - {c1} = {diff_c} > 0, so {c1} < {c2}"
    )
    trivial = d1 == d2 and d1 <= 8
    if trivial and r.random() < 0.35:
        think = ""
    elif d1 == d2:
        think = f"Compare {s1} and {s2}. Same denominator {d1}, and {n1} {rel} {n2}, so the {adj} fraction is {ans}."
    else:
        lead_c = r.choice((
            f"Compare {s1} and {s2} by cross-multiplying: {_mul_decomp(n1, d2)} vs {_mul_decomp(n2, d1)}.",
            f"Cross-multiply {s1} and {s2}: {_mul_decomp(n1, d2)} compared with {_mul_decomp(n2, d1)}.",
        ))
        bits = [lead_c]
        if _pick_retry(r) and d1 != d2:
            bits.append(f"Note: larger denominator does not mean larger fraction; compare products {c1} and {c2}.")
        bits.append(f"Check order: {cmp_why}; thus {s1} {rel} {s2}, so the {adj} fraction is {ans}.")
        think = " ".join(bits)
    return key, dict(
        subkind="compare", prompt=prompt, think=think, answer=ans,
        meta={"type": "frac", "canonical": ans, "trivial": trivial},
    )


def _gen_mixed(r: random.Random, stage: int) -> tuple[str, dict]:
    dens = _DENS_S2[:12] if stage >= 2 else _DENS_S1[:7]
    den = r.choice(dens)
    whole = r.randint(1, 9 if stage >= 2 else 4)
    rem = r.randint(1, den - 1)
    while math.gcd(rem, den) != 1:
        rem = r.randint(1, den - 1)
    imp_n = whole * den + rem
    f = Fraction(imp_n, den)
    to_mixed = r.random() < 0.55
    if to_mixed:
        ans = fmt_mixed(f)
        key = f"mix_to:{imp_n}/{den}"
        prompt = r.choice((
            f"Convert {imp_n}/{den} to a mixed number.",
            f"Write the improper fraction {imp_n}/{den} as a mixed number.",
            f"What is {imp_n}/{den} as a mixed number?",
            f"Express {imp_n}/{den} as a mixed number.",
            f"Rewrite {imp_n}/{den} as a mixed fraction.",
        ))
        think = r.choice((
            f"Divide {imp_n} by {den}: {den}*{whole}={whole * den} <= {imp_n} < {(whole + 1) * den}={den}*{whole + 1}. Remainder: {imp_n}-{whole * den}={rem} (0 < {rem} < {den}). So {imp_n}/{den} = {ans}.",
            f"Bracket {imp_n} by multiples of {den}: {den}*{whole}={whole * den} fits without going over ({den}*{whole + 1}={(whole + 1) * den} is too big), leaving remainder {imp_n}-{whole * den}={rem}. Result: {ans}.",
        ))
        return key, dict(
            subkind="mixed", prompt=prompt, think=think, answer=ans,
            meta={"type": "mixed", "canonical": ans, "trivial": False},
        )
    else:
        mixed_s = fmt_mixed(f)
        ans = fmt_frac(f)
        key = f"mix_from:{mixed_s}"
        prompt = r.choice((
            f"Convert the mixed number {mixed_s} to an improper fraction.",
            f"Write {mixed_s} as an improper fraction.",
            f"Express {mixed_s} as an improper fraction.",
            f"Turn {mixed_s} into an improper fraction.",
        ))
        think = r.choice((
            f"Convert {mixed_s} to denominator {den}: {_mul_decomp(whole, den)}, then {whole * den} + {rem} = {imp_n}. Result: {ans}.",
            f"Rewrite {mixed_s} over {den}: whole part {_mul_decomp(whole, den)}, add numerator {rem} to get {imp_n}. Answer: {ans}.",
        ))
        return key, dict(
            subkind="mixed", prompt=prompt, think=think, answer=ans,
            meta={"type": "frac", "canonical": ans, "trivial": False},
        )


def _gen_word_transfer(r: random.Random, stage: int) -> tuple[str, dict]:
    mode = r.choices(("qty", "remainder", "pour"), weights=(30, 28, 42))[0]
    if mode == "qty":
        den = r.choice((2, 3, 4, 5, 6, 8, 10, 12) if stage >= 2 else (2, 3, 4, 5, 6, 8))
        num = r.randint(1, den - 1)
        while math.gcd(num, den) != 1:
            num = r.randint(1, den - 1)
        mult = r.randint(2, 12 if stage >= 2 else 7)
        total = den * mult
        ans_val = num * mult
        container, unit = r.choice(_QTY_ITEMS)
        key = f"wqty:{num}/{den}:{total}"
        prompt = r.choice((
            f"What is {num}/{den} of {total}?",
            f"A {container} has {total} {unit}. How many {unit} is {num}/{den} of it?",
        ))
        trivial = num == 1 and den == 2 and total <= 20
        if trivial and r.random() < 0.35:
            think = ""
        else:
            bits = [f"Find {num}/{den} of {total}. Divide {total} by {den}: {total}/{den} = {mult}."]
            if num > 1:
                bits.append(f"Multiply by {num}: {_mul_decomp(mult, num)}.")
            if _pick_check(r) and num > 1:
                bits.append(f"Check: {ans_val}/{total} reduces to {num}/{den}.")
            think = " ".join(bits)
        return key, dict(
            subkind="word_transfer", prompt=prompt, think=think, answer=str(ans_val),
            meta={"type": "frac", "canonical": str(ans_val), "trivial": trivial},
        )

    if mode == "remainder":
        item = r.choice(_FOOD_ITEMS)
        p1, p2 = r.sample(_PEOPLE, 2)
        while True:
            d1 = r.choice((2, 3, 4, 5, 6, 8))
            d2 = r.choice((3, 4, 5, 6, 8, 10) if stage >= 2 else (2, 3, 4, 6, 8))
            n1 = r.randint(1, d1 - 1)
            n2 = r.randint(1, d2 - 1)
            f1, f2 = Fraction(n1, d1), Fraction(n2, d2)
            if f1 + f2 < 1 and math.gcd(n1, d1) == 1 and math.gcd(n2, d2) == 1:
                break
        rem = 1 - f1 - f2
        ans = fmt_frac(rem)
        key = f"wrem:{n1}/{d1}:{n2}/{d2}"
        prompt = (
            f"{p1} ate {n1}/{d1} of a {item}, and {p2} ate {n2}/{d2} of the same {item}. "
            f"What fraction of the {item} is left? (Reply as a reduced fraction.)"
        )
        lcm = math.lcm(d1, d2)
        s1, s2 = n1 * (lcm // d1), n2 * (lcm // d2)
        used = s1 + s2
        left = lcm - used
        bits = [
            f"Find fraction of {item} remaining after {n1}/{d1} and {n2}/{d2}.",
            f"Common denominator {lcm}: {n1}/{d1}={s1}/{lcm} and {n2}/{d2}={s2}/{lcm}.",
            f"Total eaten: ({s1}+{s2})/{lcm}={used}/{lcm}. Left: ({lcm}-{used})/{lcm}={left}/{lcm}.",
        ]
        if f"{left}/{lcm}" != ans:
            red_s, _, _ = _reduce_steps(left, lcm)
            bits.append(f"Reduce {left}/{lcm}: {red_s}.")
        think = " ".join(bits)
        return key, dict(
            subkind="word_transfer", prompt=prompt, think=think, answer=ans,
            meta={"type": "frac", "canonical": ans, "trivial": False},
        )

    # Pouring transfer chain: ALWAYS exact fraction arithmetic with explicit common-denominator updates!
    vessel, liq, colors = r.choice(_VESSEL_DOMAINS)
    n_v = 3
    picked = list(r.sample(colors, n_v))
    state = {c: Fraction(0) for c in picked}
    state[picked[0]] = Fraction(1)
    frac_opts = ((Fraction(1, 2), "half"), (Fraction(1, 4), "a quarter"), (Fraction(1, 3), "a third"))
    n_ops = 3 if (stage >= 2 and r.random() < 0.55) else 2
    stmts = [
        f"There are 3 equal-sized {vessel}s ({picked[0]}, {picked[1]}, and {picked[2]}). "
        f"Initially, the {picked[0]} {vessel} holds 1 full unit of {liq}, while the {picked[1]} and {picked[2]} {vessel}s are empty."
    ]
    steps_txt = [f"Track {liq} in {vessel}s as exact fractions. Start: {picked[0]}=1, {picked[1]}=0, {picked[2]}=0."]
    ops_sig = []
    for i in range(n_ops):
        nonempty = [c for c in picked if state[c] > 0]
        src = nonempty[-1] if (i > 0 and len(nonempty) >= 2 and r.random() < 0.7) else r.choice(nonempty)
        dst = r.choice([c for c in picked if c != src])
        fr, fr_w = r.choice(frac_opts)
        before_s = state[src]
        before_d = state[dst]
        amt = before_s * fr
        state[src] -= amt
        state[dst] += amt
        ops_sig.append(f"{src}>{dst}:{fmt_frac(fr)}")
        stmts.append(f"Pour {fr_w} of the {liq} in the {src} {vessel} into the {dst} {vessel}.")
        sub_s = _frac_add_sub_step(before_s, amt, "-")
        add_s = _frac_add_sub_step(before_d, amt, "+")
        steps_txt.append(
            f"Step {i+1}: {src} has {fmt_frac(before_s)}; pour ({fmt_frac(fr)})*({fmt_frac(before_s)})={fmt_frac(amt)} to {dst}; "
            f"{src}={fmt_frac(state[src])}, {dst}={fmt_frac(state[dst])}."
        )
    tgt = picked[0] if r.random() < 0.45 else r.choice(picked)
    ans = fmt_frac(state[tgt])
    steps_txt.append(f"Final {tgt} = {ans}.")
    prompt = " ".join(stmts) + f" What fraction of the original {liq} is in the {tgt} {vessel} now? (Reply as a reduced fraction like 1/2, or 0.)"
    key = f"pour:{vessel}:{n_ops}:{'|'.join(ops_sig)}:{tgt}"
    return key, dict(
        subkind="word_transfer", prompt=prompt, think=" ".join(steps_txt), answer=ans,
        meta={"type": "frac", "canonical": ans, "trivial": False},
    )


_GENS = {
    "simplify": _gen_simplify,
    "arith_add_sub": _gen_arith_add_sub,
    "arith_mul_div": _gen_arith_mul_div,
    "frac_to_dec": _gen_frac_to_dec,
    "dec_to_frac": _gen_dec_to_frac,
    "compare": _gen_compare,
    "mixed": _gen_mixed,
    "word_transfer": _gen_word_transfer,
}

_FRAC_RE = re.compile(r"^\s*(?:(-?\d+)\s*/\s*(\d+)|(-?\d+))\s*$")
_MIXED_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*$")


def verify_fraction_answer(pred: str, gold: str, meta: dict) -> bool:
    """Strict programmatic verifier for all gen_fractions sub-tasks."""
    p = (pred or "").strip().rstrip(".")
    g = (gold or "").strip().rstrip(".")
    t = meta.get("type", "frac")
    if not p:
        return False
    if t == "frac":
        m = _FRAC_RE.fullmatch(p)
        if not m:
            return False
        if m.group(3) is not None:
            return Fraction(int(m.group(3)), 1) == Fraction(g)
        num, den = int(m.group(1)), int(m.group(2))
        if den <= 1 or math.gcd(abs(num), den) != 1:
            return False
        return Fraction(num, den) == Fraction(g)
    if t == "dec":
        try:
            return Decimal(p) == Decimal(g)
        except Exception:
            return False
    if t == "mixed":
        m = _MIXED_RE.fullmatch(p)
        mg = _MIXED_RE.fullmatch(g)
        if not (m and mg):
            return p == g
        w, n, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if d <= 1 or n <= 0 or n >= d or math.gcd(n, d) != 1:
            return False
        return (w, n, d) == (int(mg.group(1)), int(mg.group(2)), int(mg.group(3)))
    if t == "frac_list":
        ps = [x.strip() for x in p.split(",") if x.strip()]
        gs = [x.strip() for x in g.split(",") if x.strip()]
        return len(ps) == len(gs) and all(verify_fraction_answer(a, b, {"type": "frac"}) for a, b in zip(ps, gs))
    return p == g


def _maybe_followup(r: random.Random, rec: dict) -> list[dict]:
    """Optionally append a crisp 2nd conversational turn referencing the first answer."""
    turns = [{"prompt": rec["prompt"], "think": rec["think"], "answer": rec["answer"]}]
    if rec["meta"].get("type") != "frac":
        return turns
    f = Fraction(rec["answer"])
    if f <= 0 or f.denominator == 1:
        return turns
    # Option A: convert reduced fraction result to decimal if terminating
    d = f.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1 and r.random() < 0.55:
        dec = fmt_decimal_exact(f)
        turns.append({
            "prompt": r.choice(("Now write that as a decimal.", "What is that as a decimal?")),
            "think": f"Convert prior answer {fmt_frac(f)} to decimal: {f.numerator}/{f.denominator} = {dec}.",
            "answer": dec,
        })
    else:
        doubled = f * 2
        ans2 = fmt_frac(doubled)
        raw2 = f"{2 * f.numerator}/{f.denominator}"
        tail = f", which reduces to {ans2}" if raw2 != ans2 else ""
        turns.append({
            "prompt": r.choice(("What is double that fraction?", "Multiply that result by 2.")),
            "think": f"Multiply {fmt_frac(f)} by 2: 2 * {f.numerator}/{f.denominator} = {raw2}{tail}.",
            "answer": ans2,
        })
    return turns


def format_marked_record(turns: list[dict]) -> str:
    """Format turns into slm's native `marked` UTF-8 training record (`<|reply|>`, `<|think|>`)."""
    out = []
    for i, t in enumerate(turns):
        head = t["prompt"].strip() if i == 0 else f"<|user|>\n{t['prompt'].strip()}"
        th = (t.get("think") or "").strip()
        ans = t["answer"].strip()
        body = f"<|think|>{th}<|/think|>{ans}" if th else ans
        out.append(f"{head}\n<|reply|>\n{body}")
    return "\n".join(out) + "\n<|endoftext|>\n"


def sample_fraction(
    r: random.Random,
    *,
    split: str = "train",
    stage: int = 2,
    subkind: str | None = None,
    multi_turn_rate: float = 0.0,
) -> dict:
    """Sample one verified fraction record respecting the disjoint train/held split."""
    want_held = split == "held"
    names = list(SUBTASKS)
    weights = [SUBTASK_WEIGHTS[k] for k in names]
    for _ in range(256):
        sk = subkind or r.choices(names, weights=weights, k=1)[0]
        key, rec = _GENS[sk](r, stage)
        if _is_held_key(key) != want_held:
            continue
        assert verify_fraction_answer(rec["answer"], rec["answer"], rec["meta"]), f"self-verify failed: {rec}"
        turns = _maybe_followup(r, rec) if (multi_turn_rate > 0 and r.random() < multi_turn_rate) else [
            {"prompt": rec["prompt"], "think": rec["think"], "answer": rec["answer"]}
        ]
        rec["key"] = key
        rec["split"] = split
        rec["stage"] = stage
        rec["turns"] = turns
        rec["marked"] = format_marked_record(turns)
        return rec
    raise RuntimeError(f"Failed to draw fraction sample (split={split}, subkind={subkind})")


def generate_dataset(
    n: int,
    *,
    seed: int = 42,
    split: str = "train",
    stage: int = 2,
    multi_turn_rate: float = 0.15,
    subkind: str | None = None,
) -> list[dict]:
    r = random.Random(seed)
    return [
        sample_fraction(r, split=split, stage=stage, subkind=subkind, multi_turn_rate=multi_turn_rate)
        for _ in range(n)
    ]


def _run_lint(records: list[dict]) -> dict:
    from tools.data_studio.catalog import DataStudio
    studio = DataStudio(ROOT)
    counts = {"clean": 0, "warn": 0, "error": 0, "max_think_toks": 0, "fast_path": 0}
    sample_issues = []
    for rec in records:
        for t in rec["turns"]:
            wt = "never" if not t["think"] else "always"
            if wt == "never":
                counts["fast_path"] += 1
            res = studio.lint_cot(t["prompt"], t["think"], t["answer"], want_think=wt)
            counts[res["status"]] += 1
            counts["max_think_toks"] = max(counts["max_think_toks"], res["think_toks"])
            if res["status"] != "clean" and len(sample_issues) < 5:
                sample_issues.append((rec["subkind"], res["issues"], t["think"][:120]))
    counts["sample_issues"] = sample_issues
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate procedural fractions training/eval data for slm.")
    ap.add_argument("--n", type=int, default=2000, help="Number of records to generate.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=("train", "held"), default="train")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=2)
    ap.add_argument("--subkind", choices=SUBTASKS, default=None, help="Restrict to one sub-task.")
    ap.add_argument("--multi-turn-rate", type=float, default=0.15, help="Fraction of records with a 2nd follow-up turn.")
    ap.add_argument("--out", type=Path, default=None, help="Output marked UTF-8 .txt path.")
    ap.add_argument("--jsonl", type=Path, default=None, help="Optional structured JSONL output path.")
    ap.add_argument("--preview", type=int, default=0, help="Print N sample records to stdout.")
    ap.add_argument("--lint", action="store_true", help="Audit all generated turns with Data Studio lint_cot().")
    args = ap.parse_args(argv)

    n = args.preview if (args.preview and not args.lint and args.out is None and args.jsonl is None) else args.n
    recs = generate_dataset(
        n, seed=args.seed, split=args.split, stage=args.stage,
        multi_turn_rate=args.multi_turn_rate, subkind=args.subkind,
    )

    if args.preview:
        for i, rec in enumerate(recs[: args.preview], 1):
            print(f"=== [{i}] {rec['subkind']} (turns={len(rec['turns'])}, split={rec['split']}) ===")
            print(rec["marked"].rstrip())
            print()

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for rec in recs:
                f.write(rec["marked"])
        print(f"Wrote {len(recs)} records ({args.out.stat().st_size / 1024:.1f} KiB) -> {args.out}")

    if args.jsonl:
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.jsonl.open("w", encoding="utf-8") as f:
            for rec in recs:
                row = {k: rec[k] for k in ("key", "subkind", "split", "stage", "turns", "meta")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(recs)} JSONL rows -> {args.jsonl}")

    if args.lint:
        report = _run_lint(recs)
        print("Data Studio lint:", {k: v for k, v in report.items() if k != "sample_issues"})
        for item in report["sample_issues"]:
            print("  issue:", item)
        if report["error"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build strictly additive mix24 training corpora and balanced manifests (M24-01..M24-13).

Never deletes or overwrites anything in `data/mix22/`, `data/mix23/`, or `data/mix/mix22-*.json` / `mix23-*.json`.
Writes new & cleaned files exclusively into `data/mix24/train/` and writes:
  - `data/mix/mix24-train.json`
  - `data/mix/mix24-anneal.json`
  - `data/mix/mix24-longctx-anneal.json`

Usage:
  .venv/bin/python tools/build_mix24.py
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm.stories import Corpus
from slm.tok import Vocab
from tools import build_mix23, gen_fol_cot, gen_fractions, gen_spelling, gen_wiki_loads

DATA_DIR = ROOT / "data"
MIX_DIR = DATA_DIR / "mix"
OUT_DIR = DATA_DIR / "mix24" / "train"
BENCH_DIR = DATA_DIR / "bench"
HELD_DIR = DATA_DIR / "mix22" / "held"
UNI_VOCAB_PATH = build_mix23.UNI_VOCAB_PATH

# M24-13: Prompt-analyzer / AI-art-rubric / ad-banner slop that leaked into chat_probe conciseness miss
# (Verified by corpus-wide rg scan: 218/2,830 = 7.7% of olmicro_stem_heavy_crawl-train.txt; 0 hits in wildchat/arena/helpsteer/smoltalk/openhermes)
RUBRIC_SLOP_RE = re.compile(
    r"AI Art Prompt Analyze|AI Art Image Prompt|Creative AI Prompt|"
    r"NEWDocsBot|ads via Carbon|"
    r"The prompt is a conversational question|"
    r"The prompt is clear and detailed|The prompt is logically consistent|"
    r"The prompt describes (?:the main idea|a realistic image)|"
    r"The user is asking for help with a specific (?:task|problem)|"
    r"The prompt mentions a specific (?:question|problem)|"
    r"The prompt allows for a range of interpretations|"
    r"The prompt is somewhat innovative in its description",
    re.IGNORECASE,
)


def scrub_rubric_slop_file(src_path: Path, dst_path: Path) -> dict:
    """Drop docs matching RUBRIC_SLOP_RE or REFUSAL_SLOP_RE cleanly into dst_path (strictly additive)."""
    c = Corpus(str(src_path), raw_utf8=True)
    n_in = len(c)
    kept: list[str] = []
    dropped_rubric = 0
    dropped_refusal = 0
    for i in range(n_in):
        txt = c[i]
        if not txt.strip():
            continue
        if RUBRIC_SLOP_RE.search(txt):
            dropped_rubric += 1
            continue
        if build_mix23.REFUSAL_SLOP_RE.search(txt):
            dropped_refusal += 1
            continue
        kept.append(txt.strip() + "\n<|endoftext|>\n")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text("".join(kept), encoding="utf-8")
    idx_p = Path(str(dst_path) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    return {
        "src": str(src_path.relative_to(DATA_DIR)),
        "dst": dst_path.name,
        "in_docs": n_in,
        "out_docs": len(kept),
        "dropped_rubric": dropped_rubric,
        "dropped_refusal": dropped_refusal,
    }


# ---------------------------------------------------------------------------
# M24-08 + M24-11: Nested-container relocation & CLUTRR implicit-cue / no-load v2 (12,000 docs)
# ---------------------------------------------------------------------------

_COLORS = (
    "amber", "cobalt", "crimson", "emerald", "gold", "indigo", "ivory",
    "maroon", "olive", "orange", "purple", "silver", "teal", "violet",
    "scarlet", "bronze", "coral", "jade", "ochre", "navy",
)
_ITEMS = (
    "brass key", "pocket watch", "glass marble", "folding knife", "silver coin",
    "wooden whistle", "compass", "locket", "tiny bell", "rubber stamp",
    "fountain pen", "thimble", "pebble", "badge", "ring", "token",
    "dice cube", "charm", "button", "bookmark",
)
_INNER_CONTAINERS = (
    "tin box", "velvet pouch", "cedar case", "leather wallet", "metal canister",
    "cardboard box", "pencil case", "jewelry box", "cloth sack", "small jar",
)
_OUTER_CONTAINERS = (
    "canvas tote", "hiking backpack", "travel duffel", "wicker basket",
    "messenger bag", "gym bag", "tool chest", "wooden crate", "picnic hamper", "suitcase",
)


def build_nested_and_noload_v2(out_path: Path, n_docs: int = 14400, seed: int = 2026244) -> dict:
    """Generate D105-clean, 0-load contrast docs across 6 targeted families:
      - 4,500 multi-turn nested-container relocation chats (M24-08: fixes open_chat Turn 3!)
      - 4,500 CLUTRR-style implicit family-activity & glued-question stories (M24-11!)
      - 1,200 conversational number-sorting QAs (M24-16: fixes `Order these numbers from smallest to largest: ...`!)
      - 1,200 conversational 1-step/2-step algebra substitution QAs (M24-16: fixes `If x = 4 and y = x + 7, what is y?`!)
      - unique everyday general-knowledge QAs (0 loads!)
      - unique novel-word honesty + teach-and-recall dialogues (0 loads!)"""
    r = random.Random(seed)
    ban_8 = gen_fol_cot._load_bench_8grams(BENCH_DIR)
    docs: list[str] = []
    counts = {"nested_container": 0, "clutrr_implicit": 0, "conv_sort": 0, "conv_alg": 0, "general": 0, "novel_unknown": 0}
    seen_p: set[str] = set()

    def _emit(turns: list[tuple[str, str]], key: str) -> bool:
        p0 = turns[0][0]
        if p0 in seen_p:
            return False
        blob = " ".join(u + " " + a for u, a in turns)
        if gen_fol_cot._has_8gram_hit(blob, ban_8):
            return False
        seen_p.add(p0)
        docs.append(build_mix23._format_turns_doc(turns))
        counts[key] += 1
        return True

    # 1. 4,500 multi-turn nested-container relocation chats (put X in B, B in C, move B out of C into D!)
    target_nested = 4500
    tries = 0
    while counts["nested_container"] < target_nested and tries < target_nested * 10:
        tries += 1
        c_it, c_in, c_out1, c_out2 = r.sample(_COLORS, 4)
        it_noun = r.choice(_ITEMS)
        in_noun = r.choice(_INNER_CONTAINERS)
        out1_noun, out2_noun = r.sample(_OUTER_CONTAINERS, 2)
        it_full = f"{c_it} {it_noun}"
        in_full = f"{c_in} {in_noun}"
        out1_full = f"{c_out1} {out1_noun}"
        out2_full = f"{c_out2} {out2_noun}"
        # Turn 1: initial nesting
        u1 = r.choice((
            f"I put a {it_full} in a {in_full}. Then I put the {in_full} in a {out1_full}. Where is the {it_full}?",
            f"I placed my {it_full} inside a {in_full}, and tucked the {in_full} into a {out1_full}. Where is the {it_full} now?",
            f"Suppose a {it_full} is inside a {in_full}, which sits inside a {out1_full}. Where is the {it_full}?",
        ))
        a1 = (
            f"<|think|>Track nested containers: the {it_full} is inside the {in_full}, "
            f"and the {in_full} is inside the {out1_full}.<|/think|>"
            f"The {it_full} is in the {in_full}, which is inside the {out1_full}."
        )
        # Turn 2: attribute distinction (item color vs container colors)
        u2 = r.choice((
            f"What color is the {it_noun}?",
            f"Remind me what color the {it_noun} is.",
            f"Which color is the {in_noun}?",
        ))
        if in_noun in u2:
            a2 = (
                f"<|think|>Check colors: {it_noun} is {c_it}, {in_noun} is {c_in}, {out1_noun} is {c_out1}. "
                f"Asked about the {in_noun}: {c_in}.<|/think|>The {in_noun} is {c_in}."
            )
        else:
            a2 = (
                f"<|think|>Check colors: {it_noun} is {c_it} (distinct from the {c_in} {in_noun} and {c_out1} {out1_noun}).<|/think|>"
                f"The {it_noun} is {c_it}."
            )
        # Turn 3: move outer/inner container carrying the item!
        move_mode = r.randrange(3)
        if move_mode == 0:
            # Move inner container out of out1 into out2 -> item travels with inner container!
            u3 = r.choice((
                f"I moved the {in_full} out of the {out1_full} and put it in a {out2_full}. Now where is the {it_full}?",
                f"Next, I took the {in_full} out of the {out1_full} and placed it inside a {out2_full}. Where is the {it_full} now?",
                f"I transferred the {in_full} from the {out1_full} into a {out2_full}. Where can I find the {it_full}?",
            ))
            a3 = (
                f"<|think|>The {it_full} stayed inside the {in_full} when the {in_full} moved out of the {out1_full} "
                f"and into the {out2_full}. So the {it_full} is now inside the {in_full} inside the {out2_full}.<|/think|>"
                f"The {it_full} is still inside the {in_full}, which is now in the {out2_full}."
            )
            turns = [(u1, a1), (u2, a2), (u3, a3)]
            if r.random() < 0.45:
                u4 = f"Is the {it_full} still in the {out1_full}?"
                a4 = (
                    f"<|think|>The {in_full} (holding the {it_full}) was removed from the {out1_full} and placed in the {out2_full}. "
                    f"So it is no longer in the {out1_full}.<|/think|>"
                    f"No, it moved with the {in_full} into the {out2_full}."
                )
                turns.append((u4, a4))
        elif move_mode == 1:
            # Take item itself out of inner container and put directly into out2!
            u3 = f"I took the {it_full} out of the {in_full} and put it straight into a {out2_full}. Where is the {it_full} now?"
            a3 = (
                f"<|think|>The {it_full} was removed from the {in_full} and placed directly into the {out2_full}. "
                f"The {in_full} stays in the {out1_full}, now empty.<|/think|>"
                f"The {it_full} is now directly inside the {out2_full}."
            )
            turns = [(u1, a1), (u2, a2), (u3, a3)]
        else:
            # Two relocations in a row!
            u3 = f"I moved the {in_full} from the {out1_full} into a {out2_full}. Then I moved the {out2_full} to the kitchen shelf. Where is the {it_full}?"
            a3 = (
                f"<|think|>Chain: {it_full} is inside {in_full}; {in_full} moved into {out2_full}; {out2_full} moved to the kitchen shelf. "
                f"So {it_full} is in the {in_full} inside the {out2_full} on the kitchen shelf.<|/think|>"
                f"The {it_full} is in the {in_full}, inside the {out2_full} on the kitchen shelf."
            )
            turns = [(u1, a1), (u2, a2), (u3, a3)]
        _emit(turns, "nested_container")

    # 2. 4,500 CLUTRR-style implicit family-activity & glued lowercase `who is X to Y?` stories (0 loads!)
    target_clutrr = 4500
    names_m = build_mix23._NC_NAMES_M
    names_f = build_mix23._NC_NAMES_F
    places = build_mix23._NC_PLACES
    tries = 0
    while counts["clutrr_implicit"] < target_clutrr and tries < target_clutrr * 10:
        tries += 1
        pat = r.randrange(6)
        glued_q = r.random() < 0.55  # Match CLUTRR's lowercase `who is X to Y?` glued to story!
        if pat == 0:
            # Father-daughter dance + wife -> daughter (exact failure family from E332 CLUTRR!)
            dad = r.choice(names_m)
            mom, girl = r.sample(names_f, 2)
            ev = r.choice((
                f"{girl} and {dad} practiced for the father-daughter dance at the recital and his wife {mom} applauded proudly.",
                f"{dad} took his daughter {girl} to the {r.choice(places)} while his wife {mom} prepared dinner at home.",
                f"At the community recital, {girl} and {dad} won the father-daughter contest and {dad}'s wife {mom} cheered loudly.",
            ))
            ask_inv = r.random() < 0.45
            if ask_inv:
                q = f"who is {mom} to {girl}?" if glued_q else f"Who is {mom} to {girl}?"
                ans = "mother"
                th = (
                    f"All facts are in the story; no load needed. Trace from {girl} to {mom}: "
                    f"{dad} is {girl}'s father; {mom} is {dad}'s wife; father's wife is mother."
                )
            else:
                q = f"who is {girl} to {mom}?" if glued_q else f"Who is {girl} to {mom}?"
                ans = "daughter"
                th = (
                    f"All facts are in the story; no load needed. Trace from {mom} to {girl}: "
                    f"{dad} is {mom}'s husband; {girl} is {dad}'s daughter; husband's daughter is daughter."
                )
        elif pat == 1:
            # Mother-son picnic + husband -> son / father
            mom = r.choice(names_f)
            dad, boy = r.sample(names_m, 2)
            ev = r.choice((
                f"{boy} and {mom} attended the mother-son picnic near the {r.choice(places)} and her husband {dad} brought lemonade.",
                f"{mom} went cycling with her son {boy}, and her husband {dad} met them at the {r.choice(places)}.",
            ))
            ask_inv = r.random() < 0.45
            if ask_inv:
                q = f"who is {dad} to {boy}?" if glued_q else f"Who is {dad} to {boy}?"
                ans = "father"
                th = (
                    f"All facts are in the story; no load needed. Trace from {boy} to {dad}: "
                    f"{mom} is {boy}'s mother; {dad} is {mom}'s husband; mother's husband is father."
                )
            else:
                q = f"who is {boy} to {dad}?" if glued_q else f"Who is {boy} to {dad}?"
                ans = "son"
                th = (
                    f"All facts are in the story; no load needed. Trace from {dad} to {boy}: "
                    f"{mom} is {dad}'s wife; {boy} is {mom}'s son; wife's son is son."
                )
        elif pat == 2:
            # Grandfather + grandson's brother -> grandson (explicit query-direction anti-reversal!)
            gp, b1, b2 = r.sample(names_m, 3)
            ev = (
                f"{gp} took his grandson {b1} to the {r.choice(places)} and they had a great time. "
                f"{b2} and his brother {b1} always traded comic books after school."
            )
            ask_inv = r.random() < 0.45
            if ask_inv:
                q = f"who is {gp} to {b2}?" if glued_q else f"Who is {gp} to {b2}?"
                ans = "grandfather"
                th = (
                    f"All facts are in the story; no load needed. Trace from {b2} to {gp}: "
                    f"{b1} is {b2}'s brother; {gp} is {b1}'s grandfather; brother's grandfather is grandfather."
                )
            else:
                q = f"who is {b2} to {gp}?" if glued_q else f"Who is {b2} to {gp}?"
                ans = "grandson"
                th = (
                    f"All facts are in the story; no load needed. Trace from {gp} to {b2}: "
                    f"{b1} is {gp}'s grandson; {b2} is {b1}'s brother; grandson's brother is grandson."
                )
        elif pat == 3:
            # Grandfather's wife = grandmother (explicit composition table!)
            gp = r.choice(names_m)
            gm, gc = r.sample(names_f, 2)
            ev = (
                f"{gc} walked by the {r.choice(places)} with her grandfather {gp}. "
                f"{gm} is the proud wife of {gp} and loves baking pies."
            )
            q = f"who is {gm} to {gc}?" if glued_q else f"Who is {gm} to {gc}?"
            ans = "grandmother"
            th = (
                f"All facts are in the story; no load needed. Trace from {gc} to {gm}: "
                f"{gp} is {gc}'s grandfather; {gm} is {gp}'s wife; grandfather's wife is grandmother."
            )
        elif pat == 4:
            # 3-hop chain: sister -> brother -> father (explicit step-by-step composition, no skipping!)
            p0 = r.choice(names_f)
            b1, b2, dad = r.sample(names_m, 3)
            ev = (
                f"{p0} has a brother named {b1}. {b2} is {b1}'s brother who works near the {r.choice(places)}. "
                f"{dad} is the father of {b2}."
            )
            q = f"who is {dad} to {p0}?" if glued_q else f"Who is {dad} to {p0}?"
            ans = "father"
            th = (
                f"All facts are in the story; no load needed. Trace from {p0} to {dad}: "
                f"{b1} is brother; {b2} is {b1}'s brother (still brother); {dad} is {b2}'s father, so father."
            )
        else:
            # Uncle / aunt composition: mother's brother = uncle; father's sister = aunt
            is_uncle = r.random() < 0.50
            if is_uncle:
                child, mom = r.sample(names_f, 2)
                unc = r.choice(names_m)
                ev = (
                    f"{mom} visited the {r.choice(places)} with her daughter {child}. "
                    f"{unc} is {mom}'s brother who lives across town."
                )
                q = f"who is {unc} to {child}?" if glued_q else f"Who is {unc} to {child}?"
                ans = "uncle"
                th = (
                    f"All facts are in the story; no load needed. Trace from {child} to {unc}: "
                    f"{mom} is {child}'s mother; {unc} is {mom}'s brother; mother's brother is uncle."
                )
            else:
                child, dad = r.sample(names_m, 2)
                aunt = r.choice(names_f)
                ev = (
                    f"{dad} met his son {child} at the {r.choice(places)}. "
                    f"{aunt} is {dad}'s sister who teaches music."
                )
                q = f"who is {aunt} to {child}?" if glued_q else f"Who is {aunt} to {child}?"
                ans = "aunt"
                th = (
                    f"All facts are in the story; no load needed. Trace from {child} to {aunt}: "
                    f"{dad} is {child}'s father; {aunt} is {dad}'s sister; father's sister is aunt."
                )
        sep = " " if glued_q else "\n"
        prompt = f"{ev}{sep}{q}"
        reply = f"<|think|>{th}<|/think|>{ans}" if r.random() < 0.78 else ans
        _emit([(prompt, reply)], "clutrr_implicit")

    # 3. 1,200 conversational number-sorting QAs (M24-16: kills bullet-list sum hallucination!)
    target_sort = 1200
    tries = 0
    while counts["conv_sort"] < target_sort and tries < target_sort * 8:
        tries += 1
        k_n = r.randint(3, 6)
        nums = r.sample(range(-15, 120), k_n) if r.random() < 0.25 else r.sample(range(1, 150), k_n)
        asc = r.random() < 0.65
        ordered = sorted(nums, reverse=not asc)
        raw_s = ", ".join(str(x) for x in nums)
        ans_s = ", ".join(str(x) for x in ordered)
        if asc:
            u = r.choice((
                f"Order these numbers from smallest to largest: {raw_s}.",
                f"Sort these numbers in ascending order: {raw_s}.",
                f"Put {raw_s} in order from least to greatest.",
                f"List {raw_s} from smallest to biggest.",
            ))
            step_s = " < ".join(str(x) for x in ordered)
            th = f"Compare all {k_n} numbers ({raw_s}) from smallest to largest: {step_s}. Order: {ans_s}."
        else:
            u = r.choice((
                f"Order these numbers from largest to smallest: {raw_s}.",
                f"Sort these numbers in descending order: {raw_s}.",
                f"Put {raw_s} in order from greatest to least.",
            ))
            step_s = " > ".join(str(x) for x in ordered)
            th = f"Compare all {k_n} numbers ({raw_s}) from largest to smallest: {step_s}. Order: {ans_s}."
        reply = f"<|think|>{th}<|/think|>{ans_s}" if r.random() < 0.85 else ans_s
        _emit([(u, reply)], "conv_sort")

    # 4. 1,200 conversational 1-step & 2-step variable substitution algebra QAs (M24-16: kills `4+4+7=17`!)
    target_alg = 1200
    alg_vars = (("x", "y", "z"), ("a", "b", "c"), ("m", "n", "k"), ("p", "q", "r"))
    tries = 0
    while counts["conv_alg"] < target_alg and tries < target_alg * 8:
        tries += 1
        v1, v2, v3 = r.choice(alg_vars)
        val1 = r.randint(2, 35)
        c1 = r.randint(2, 25)
        op1 = r.choice(("+", "-", "*"))
        if op1 == "*":
            c1 = r.randint(2, 9)
            val2 = val1 * c1
        elif op1 == "-":
            c1 = r.randint(1, val1 - 1) if val1 > 2 else 1
            val2 = val1 - c1
        else:
            val2 = val1 + c1
        two_step = r.random() < 0.40
        if not two_step:
            u = r.choice((
                f"If {v1} = {val1} and {v2} = {v1} {op1} {c1}, what is {v2}?",
                f"Suppose {v1} = {val1} and {v2} = {v1} {op1} {c1}. Find {v2}.",
                f"Given {v1} = {val1}, compute {v2} = {v1} {op1} {c1}.",
            ))
            th = f"Substitute {v1} = {val1} once into {v2} = {v1} {op1} {c1}: {v2} = {val1} {op1} {c1} = {val2}."
            ans_s = str(val2)
        else:
            c2 = r.randint(2, 20)
            op2 = r.choice(("+", "-"))
            if op2 == "-" and val2 <= c2:
                op2 = "+"
            val3 = val2 + c2 if op2 == "+" else val2 - c2
            u = r.choice((
                f"If {v1} = {val1}, {v2} = {v1} {op1} {c1}, and {v3} = {v2} {op2} {c2}, what is {v3}?",
                f"Suppose {v1} = {val1}, {v2} = {v1} {op1} {c1}, and {v3} = {v2} {op2} {c2}. Find {v3}.",
            ))
            th = (
                f"First substitute {v1} = {val1} into {v2} = {v1} {op1} {c1}: {v2} = {val1} {op1} {c1} = {val2}. "
                f"Then substitute {v2} = {val2} into {v3} = {v2} {op2} {c2}: {v3} = {val2} {op2} {c2} = {val3}."
            )
            ans_s = str(val3)
        reply = f"<|think|>{th}<|/think|>{ans_s}" if r.random() < 0.80 else ans_s
        _emit([(u, reply)], "conv_alg")

    # 5. Unique general-knowledge 0-load QAs + novel-word honesty dialogues
    target_gen = 180
    g_wrappers = ("", "Quick question: ", "Can you explain simply: ", "Hey, ", "I'm curious: ", "Briefly, ")
    for _ in range(target_gen * 6):
        if counts["general"] >= target_gen:
            break
        q0, a0 = r.choice(build_mix23._NC_GENERAL_QAS)
        w0 = r.choice(g_wrappers)
        u = f"{w0}{q0[0].lower() + q0[1:] if w0 else q0}"
        _emit([(u, a0)], "general")

    target_nov = 126
    tries = 0
    while counts["novel_unknown"] < target_nov and tries < target_nov * 8:
        tries += 1
        nw = r.choice(build_mix23._NC_NOVEL_WORDS)
        nd = r.choice(build_mix23._NC_NOVEL_DEFS)
        u1 = r.choice((f"What is a {nw}?", f"Can you define {nw}?", f"What does {nw} mean?"))
        a1 = (
            f"<|think|>'{nw}' is not a word I recognize and no memory set was requested; answer honestly without loading.<|/think|>"
            f"I don't recognize '{nw}' and I'm not familiar with that word. If you made it up or have a definition in mind, tell me and I'll remember it."
        )
        u2 = f"I made it up — let's say a {nw} is {nd}."
        a2 = f"Got it! I'll remember that a {nw} is {nd}."
        u3 = f"Remind me what a {nw} is?"
        a3 = f"<|think|>From earlier in our conversation: the user defined a {nw} as {nd}.<|/think|>You defined a {nw} as {nd}."
        _emit([(u1, a1), (u2, a2), (u3, a3)], "novel_unknown")

    r.shuffle(docs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(docs), encoding="utf-8")
    idx_p = Path(str(out_path) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    return {"n_docs": len(docs), "counts": counts}


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Vocab.load_file(str(UNI_VOCAB_PATH))
    print(f"[mix24] Loaded Unigram vocab ({len(tok)} tokens)")

    # 1. Generate 4 upgraded mix24 corpora in data/mix24/train/
    print("[mix24] 1/6 Generating fractions_cot_v3-train.txt (60,000 docs, zero cross-cancel + paired 3-frac sort)...")
    frac_path = OUT_DIR / "fractions_cot_v3-train.txt"
    frac_recs = gen_fractions.generate_dataset(60000, seed=2026241, split="train", stage=2, multi_turn_rate=0.15)
    with frac_path.open("w", encoding="utf-8") as f:
        for rec in frac_recs:
            f.write(rec["marked"])
    held_frac_p = HELD_DIR / "fractions_cot-held.jsonl"
    if held_frac_p.exists():
        held_keys = {json.loads(ln)["key"] for ln in held_frac_p.read_text().splitlines() if ln.strip()}
        train_keys = {rec["key"] for rec in frac_recs}
        assert train_keys.isdisjoint(held_keys), f"Fractions held overlap: {len(train_keys & held_keys)}"
    frac_st = build_mix23.measure_corpus_stats(frac_path, tok)
    print(f"  -> fractions_cot_v3: {frac_st['end']} docs, {frac_st['tok_per_text']} tok/doc, {frac_st['tokens_M']}M tok")

    print("[mix24] 2/6 Generating spelling_cot_v4-train.txt (100,000 docs, morph hints + unpack-compare + spell-back)...")
    spell_path = OUT_DIR / "spelling_cot_v4-train.txt"
    spell_recs = gen_spelling.generate_dataset(
        100000, seed=2026242, split="train", multi_turn_rate=0.12, cover_all_train=True
    )
    with spell_path.open("w", encoding="utf-8") as f:
        for rec in spell_recs:
            f.write(rec["marked"])
    held_spell_p = HELD_DIR / "spelling_cot-held.jsonl"
    if held_spell_p.exists():
        held_words = {
            json.loads(ln).get("meta", {}).get("word", "").lower()
            for ln in held_spell_p.read_text().splitlines() if ln.strip()
        } - {""}
        train_words = {rec.get("meta", {}).get("word", "").lower() for rec in spell_recs} - {""}
        assert train_words.isdisjoint(held_words), f"Spelling held overlap: {len(train_words & held_words)}"
        print(f"  -> spelling_cot_v4 unique train words covered: {len(train_words)} (0 held overlap)")
    spell_st = build_mix23.measure_corpus_stats(spell_path, tok)
    print(f"  -> spelling_cot_v4: {spell_st['end']} docs, {spell_st['tok_per_text']} tok/doc, {spell_st['tokens_M']}M tok")

    print("[mix24] 3/6 Generating fol_syllogism_cot_v2-train.txt (35,000 docs, 10 SAT-verified families + 22% direct)...")
    fol_path = OUT_DIR / "fol_syllogism_cot_v2-train.txt"
    fol_docs, fol_gen_st = gen_fol_cot.generate_fol_dataset(
        n_docs=35000, seed=2026243, bench_dir=BENCH_DIR, direct_rate=0.22
    )
    fol_path.write_text("".join(fol_docs), encoding="utf-8")
    fol_st = build_mix23.measure_corpus_stats(fol_path, tok)
    print(f"  -> fol_syllogism_cot_v2: {fol_st['end']} docs ({fol_gen_st['labels']}, direct={fol_gen_st['direct_docs']}), {fol_st['tokens_M']}M tok")

    print("[mix24] 4/6 Generating nested_container_and_noload_v2-train.txt (~11.7k unique docs, M24-08/11/16, D105-clean)...")
    nc_path = OUT_DIR / "nested_container_and_noload_v2-train.txt"
    nc_gen_st = build_nested_and_noload_v2(nc_path, n_docs=14400, seed=2026244)
    nc_st = build_mix23.measure_corpus_stats(nc_path, tok)
    print(f"  -> nested_container_and_noload_v2: {nc_st['end']} docs ({nc_gen_st['counts']}), {nc_st['tokens_M']}M tok")

    print("[mix24] 5/6 Generating wiki_fact_loads_v1-train.txt (30,000 docs, M24-15 grounded <load> + retry + MC)...")
    wfl_path = OUT_DIR / "wiki_fact_loads_v1-train.txt"
    wfl_docs, wfl_gen_st = gen_wiki_loads.generate_wiki_load_dataset(
        n_docs=30000,
        seed=2026245,
        squad_train_path=DATA_DIR / "mix22/train/squad_v2-train.txt",
        squad_held_path=HELD_DIR / "squad_v2.txt",
        bench_dir=BENCH_DIR,
    )
    wfl_path.write_text("".join(wfl_docs), encoding="utf-8")
    wfl_idx_p = Path(str(wfl_path) + ".idx.npy")
    if wfl_idx_p.exists():
        wfl_idx_p.unlink()
    wfl_st = build_mix23.measure_corpus_stats(wfl_path, tok)
    print(f"  -> wiki_fact_loads_v1: {wfl_st['end']} docs ({wfl_gen_st['counts']}), {wfl_st['tokens_M']}M tok")

    # 2. Scrub DocsBot/AI-prompt-analyzer rubric slop out of olmicro_stem_heavy_crawl into data/mix24/train/ (strictly additive)
    # (Full corpus scan confirmed 218/2,830=7.7% hits in olmicro_stem_heavy_crawl; 0 hits in wildchat/arena/helpsteer/smoltalk/openhermes)
    print("[mix24] 6/6 Scrubbing prompt-analyzer/rubric slop into data/mix24/train/ (strictly additive)...")
    scrub_specs = [
        (DATA_DIR / "mix22/train/olmicro_stem_heavy_crawl-train.txt", "olmicro_stem_heavy_crawl-train.txt", "olmicro_stem_heavy_crawl_m24clean-train.txt"),
    ]
    file_overrides: dict[str, tuple[str, dict]] = {}
    scrub_reports = []
    for src_p, match_base, dst_nm in scrub_specs:
        dst_p = OUT_DIR / dst_nm
        rep = scrub_rubric_slop_file(src_p, dst_p)
        st = build_mix23.measure_corpus_stats(dst_p, tok)
        file_overrides[match_base] = (f"../mix24/train/{dst_nm}", st)
        scrub_reports.append(rep)
        print(
            f"  scrubbed {match_base:42s} -> {dst_nm:44s} "
            f"docs={rep['out_docs']:6d}/{rep['in_docs']:6d} rubric_drop={rep['dropped_rubric']:3d} ref_drop={rep['dropped_refusal']:3d}"
        )

    # Also swap mix23 synthetic corpora cleanly to mix24 upgraded versions via file_overrides + updated shares
    def _build_mix24_manifest(
        src_manifest: Path,
        dst_manifest: Path,
        format_desc: str,
        shares_new: dict[str, float],
        rep_cap: float,
    ) -> dict:
        spec = json.loads(src_manifest.read_text(encoding="utf-8"))
        # Story token budget consistent with mix23 60k ceiling (2162M -> even tighter <=10.4x at 48k N638!)
        story_budget_M = 2162.0
        parts_out = []
        capped_log = []
        replaced_bases = {
            "fractions_cot_v2-train.txt": (
                "Procedural Fractions CoT v3 (straight-across mul/div, paired 3-frac ordering, explicit balance transfers)",
                "../mix24/train/fractions_cot_v3-train.txt",
                "slm/tools/gen_fractions.py:mix24-v3",
                frac_st,
                shares_new["frac"],
            ),
            "spelling_cot_v3-train.txt": (
                "Procedural Spelling CoT v4 (100k, morph hints, unpack-compare, spell-back verify, 100% train Unigram)",
                "../mix24/train/spelling_cot_v4-train.txt",
                "slm/tools/gen_spelling.py:mix24-v4",
                spell_st,
                shares_new["spell"],
            ),
            "fol_syllogism_cot-train.txt": (
                "Procedural FOL & Syllogism CoT v2 (35k, 10 SAT-verified families incl. XOR/club + 22% direct)",
                "../mix24/train/fol_syllogism_cot_v2-train.txt",
                "slm/tools/gen_fol_cot.py:mix24-v2",
                fol_st,
                shares_new["fol"],
            ),
            "in_context_noload_contrast-train.txt": (
                "Nested-Container Relocation + CLUTRR Implicit-Cue & Zero-Load Contrast v2 (12k, D105-clean)",
                "../mix24/train/nested_container_and_noload_v2-train.txt",
                "slm/tools/build_mix24.py:nested-noload-v2",
                nc_st,
                shares_new["nc"],
            ),
        }

        for p in spec["parts"]:
            p2 = dict(p)
            base = Path(p2["file"]).name
            if base in replaced_bases:
                nm, rel_f, src_tag, st_d, sh_v = replaced_bases[base]
                p2["name"] = nm
                p2["file"] = rel_f
                p2["source"] = src_tag
                p2["share"] = sh_v
                p2.update(st_d)
            elif base in file_overrides:
                rel_f, st_d = file_overrides[base]
                p2["file"] = rel_f
                p2.update(st_d)
            out_base = Path(p2["file"]).name
            if out_base not in ("user_exemplars-train.txt", "star_winners_clean-train.txt"):
                tm = max(float(p2.get("tokens_M", 0.01)), 0.01)
                max_share = (rep_cap * tm / story_budget_M) * 100.0
                if float(p2["share"]) > max_share:
                    old_s = float(p2["share"])
                    p2["share"] = round(max(0.0100, max_share), 4)
                    capped_log.append((out_base, old_s, p2["share"]))
            parts_out.append(p2)

        # Append M24-15 grounded real-world Wikipedia <load> + retry + MC corpus (`wiki_fact_loads_v1-train.txt`)
        wfl_part = {
            "name": "Grounded Real-World Wikipedia <load> + Attribute-Checked CoT + Retry + Factual MC v1 (30k, D105-clean)",
            "file": "../mix24/train/wiki_fact_loads_v1-train.txt",
            "start": 0,
            "how": "qa",
            "chat": True,
            "raw_utf8": True,
            "source": "slm/tools/gen_wiki_loads.py:mix24-v1",
            "share": shares_new["wfl"],
        }
        wfl_part.update(wfl_st)
        tm_wfl = max(float(wfl_part.get("tokens_M", 0.01)), 0.01)
        max_sh_wfl = (rep_cap * tm_wfl / story_budget_M) * 100.0
        if float(wfl_part["share"]) > max_sh_wfl:
            old_s = float(wfl_part["share"])
            wfl_part["share"] = round(max(0.0100, max_sh_wfl), 4)
            capped_log.append(("wiki_fact_loads_v1-train.txt", old_s, wfl_part["share"]))
        parts_out.append(wfl_part)

        cur_sum = sum(float(p["share"]) for p in parts_out)
        diff = 100.0 - cur_sum
        big_idxs = [
            i for i, p in enumerate(parts_out)
            if float(p.get("tokens_M", 0.0)) >= 20.0
               and ((story_budget_M * (float(p["share"]) / 100.0)) / max(float(p.get("tokens_M", 1.0)), 1.0)) < 5.0
        ]
        assert big_idxs, "No large corpora eligible for share redistribution"
        big_total = sum(float(parts_out[i]["share"]) for i in big_idxs)
        for i in big_idxs:
            w = float(parts_out[i]["share"]) / big_total
            parts_out[i]["share"] = round(float(parts_out[i]["share"]) + diff * w, 4)

        rem = round(100.0 - sum(float(p["share"]) for p in parts_out), 4)
        anchor_i = max(big_idxs, key=lambda i: float(parts_out[i].get("tokens_M", 0.0)))
        parts_out[anchor_i]["share"] = round(float(parts_out[anchor_i]["share"]) + rem, 4)
        final_sum = round(sum(float(p["share"]) for p in parts_out), 4)
        assert final_sum == 100.0, f"Manifest share sum mismatch: {final_sum}"

        out_spec = {
            "format": format_desc,
            "raw_utf8": True,
            "total_share": 100.0,
            "parts": parts_out,
        }
        dst_manifest.write_text(json.dumps(out_spec, indent=2) + "\n", encoding="utf-8")
        return {
            "manifest": dst_manifest.name,
            "n_parts": len(parts_out),
            "sum_share": final_sum,
            "n_capped": len(capped_log),
            "capped_top": capped_log[:12],
        }

    m_train = _build_mix24_manifest(
        MIX_DIR / "mix23-train.json",
        MIX_DIR / "mix24-train.json",
        format_desc="mix24 Stage-1/2a raw-UTF-8 corpus: mix23 + M24-01..20 Fractions-v3, Spelling-v4 (100k), FOL-v2 (35k), Nested-Container/CLUTRR/ConvSortAlg v2, Wiki-Fact-Loads v1 (30k), rubric-slop scrubbed, <=14.5x cap",
        shares_new={"frac": 1.60, "spell": 2.20, "fol": 1.35, "nc": 0.75, "wfl": 2.40},
        rep_cap=14.5,
    )
    m_anneal = _build_mix24_manifest(
        MIX_DIR / "mix23-anneal.json",
        MIX_DIR / "mix24-anneal.json",
        format_desc="mix24 Stage-2c anneal raw-UTF-8 corpus: mix23-anneal + M24-01..20 Fractions-v3, Spelling-v4, FOL-v2, Nested-Container/CLUTRR/ConvSortAlg v2, Wiki-Fact-Loads v1 (30k), rubric-slop scrubbed, <=15x cap",
        shares_new={"frac": 1.80, "spell": 2.40, "fol": 1.50, "nc": 0.80, "wfl": 2.60},
        rep_cap=15.0,
    )
    m_long = _build_mix24_manifest(
        MIX_DIR / "mix23-longctx-anneal.json",
        MIX_DIR / "mix24-longctx-anneal.json",
        format_desc="mix24 32k-context extension anneal corpus: 28% long-ctx PDFs/code/math + M24-01..20 Fractions-v3, Spelling-v4, FOL-v2, Nested-Container/CLUTRR/ConvSortAlg v2, Wiki-Fact-Loads v1 (30k), rubric-slop scrubbed, <=15x cap",
        shares_new={"frac": 1.40, "spell": 1.90, "fol": 1.25, "nc": 0.65, "wfl": 2.00},
        rep_cap=15.0,
    )

    print("[mix24] Verifying Corpus(...) loading across all 3 manifests...")
    for mp in (MIX_DIR / "mix24-train.json", MIX_DIR / "mix24-anneal.json", MIX_DIR / "mix24-longctx-anneal.json"):
        c = Corpus(str(mp))
        assert len(c) > 100000
        rng = random.Random(24)
        for _ in range(30):
            s = c[rng.randrange(len(c))]
            assert isinstance(s, str) and len(s) > 0
        print(f"  OK {mp.name}: len={len(c):,} docs, sum=100.0000%")

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "manifests": [m_train, m_anneal, m_long],
        "new_corpora": {
            "fractions_cot_v3": frac_st,
            "spelling_cot_v4": spell_st,
            "fol_syllogism_cot_v2": {**fol_st, **fol_gen_st},
            "nested_container_and_noload_v2": {**nc_st, **nc_gen_st},
            "wiki_fact_loads_v1": {**wfl_st, **wfl_gen_st},
        },
        "scrubbed_files": scrub_reports,
    }
    (OUT_DIR / "mix24_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[mix24] DONE in {summary['elapsed_s']}s! Summary -> {OUT_DIR / 'mix24_build_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

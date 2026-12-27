#!/usr/bin/env python3
"""Build strictly additive mix26 training corpora and balanced manifests (M26-01..M26-06).

Never deletes or overwrites anything in `data/mix22/`, `data/mix23/`, `data/mix24/`, `data/mix25/`, or prior manifests.
Writes 6 upgraded/new corpora exclusively into `data/mix26/train/` (~416k docs / ~75M tokens) and writes:
  - `data/mix/mix26-train.json`
  - `data/mix/mix26-anneal.json`
  - `data/mix/mix26-longctx-anneal.json`

Upgrades in mix26 (`M26-01..M26-06`):
  1. `fractions_cot_v5-train.txt` (85k): remainder-verified coprime prime tests, bracketed mixed-number quotients,
     concise non-spilling pouring CoT.
  2. `spelling_cot_v6-train.txt` (130k): 100% train Unigram + dedicated 2nd pass over ALL >=8-letter train words
     (pairs with N649 SpellEncoder `spell_slots=4`), 18% Title-Case unpacking, 0 held overlap.
  3. `fol_syllogism_cot_v4-train.txt` (66k): 15 SAT-verified families (adds `verb_animal_pw`, `converse_inverse_traps`,
     `long_folio_chain`), exact 22k/22k/22k True/False/Uncertain balance, 0 bench 8-gram overlap.
  4. `wiki_fact_loads_v3-train.txt` (65k): unlocks full 63k `local_wiki.sqlite` with 18 deep-body patterns (sents[1:18],
     up to 5 facts/article), >=78% SQuAD deep-body bias (cures lead-sentence recital), boosted imperative (22%) &
     unanswerable abstention, multi-word & numbered entity slug preservation.
  5. `world_state_cot_v1-train.txt` (32k, BRAND NEW): dedicated bAbI-style multi-hop latest-location/yes-no, silent
     object-carry tracking, chronological `before`-room trace, direct+inverse 2-arg spatial, and 3-arg transfer-role CoT.
  6. `reasoning_variety_v4-train.txt` (~38k, D105-clean, 0-load contrast):
     - CLUTRR Kinship Graph (14k): possessive-chain parsing ("her daughter's son"), grounded anti-load CoT, 2-4 hops.
     - Multi-Paragraph 4-Choice Paraphrase Reading Comprehension (12k): 150-360 word stories, 1- & 2-sent synthesis,
       story-derived plausible distractors, MCTest `"which one: A, B, C or D?"` & `A./B./C./D.` formats.
     - Multi-Item Boxes (`size=0..4`, strict `"contains the A and the B and the C"` formatting) + 4-Level Nested Containers (6k).
     - StepGame Compact `(dx, dy)` Coordinate-Chain `k=4..12` with clock-face / 45-degree / inverse phrasing (4k).
     - Conversational sort, algebra, letter-variable equality chains, casual greetings, everyday QAs & novel-word honesty (2k).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm.stories import Corpus
from slm.tok import Vocab
from tools import (
    build_mix23,
    build_mix24,
    build_mix25,
    gen_fol_cot,
    gen_fractions,
    gen_spelling,
    gen_wiki_loads,
    gen_world_state,
)

DATA_DIR = ROOT / "data"
MIX_DIR = DATA_DIR / "mix"
OUT_DIR = DATA_DIR / "mix26" / "train"
BENCH_DIR = DATA_DIR / "bench"
HELD_DIR = DATA_DIR / "mix22" / "held"
UNI_VOCAB_PATH = build_mix23.UNI_VOCAB_PATH


# ---------------------------------------------------------------------------
# A. Upgraded CLUTRR Kinship with Possessive Chains & Anti-Load Grounding
# ---------------------------------------------------------------------------

_POSS_CHAINS = (
    ("daughter", "son", "grandson", "M"),
    ("daughter", "daughter", "granddaughter", "F"),
    ("son", "son", "grandson", "M"),
    ("son", "daughter", "granddaughter", "F"),
    ("brother", "wife", "sister-in-law", "F"),
    ("sister", "husband", "brother-in-law", "M"),
    ("father", "sister", "aunt", "F"),
    ("father", "brother", "uncle", "M"),
    ("mother", "sister", "aunt", "F"),
    ("mother", "brother", "uncle", "M"),
    ("brother", "son", "nephew", "M"),
    ("brother", "daughter", "niece", "F"),
    ("sister", "son", "nephew", "M"),
    ("sister", "daughter", "niece", "F"),
    ("husband", "mother", "mother-in-law", "F"),
    ("husband", "father", "father-in-law", "M"),
    ("wife", "mother", "mother-in-law", "F"),
    ("wife", "father", "father-in-law", "M"),
)


def _gen_possessive_kinship_story(r: random.Random) -> tuple[str, str, str]:
    """Explicit possessive-chain kinship story (e.g. 'her daughter's son. His name is David. Joe is David's brother.')"""
    r1, r2, comp_rel, g_mid = r.choice(_POSS_CHAINS)
    g0 = "F" if r1 == "husband" else ("M" if r1 == "wife" else r.choice(("M", "F")))
    p0 = r.choice(build_mix25._KIN_NAMES_M if g0 == "M" else build_mix25._KIN_NAMES_F)
    poss0 = "his" if g0 == "M" else "her"
    p_mid = r.choice([n for n in (build_mix25._KIN_NAMES_M if g_mid == "M" else build_mix25._KIN_NAMES_F) if n != p0])
    pron_mid = "His" if g_mid == "M" else "Her"
    pl = r.choice(build_mix25._KIN_PLACES)

    sent1 = r.choice((
        f"{p0} loves baking treats for {poss0} {r1}'s {r2}. {pron_mid} name is {p_mid}.",
        f"{p0} brought a gift from the {pl} for {poss0} {r1}'s {r2}, {p_mid}.",
        f"Every weekend, {p0} visits {poss0} {r1}'s {r2}. {pron_mid} name is {p_mid}.",
    ))

    # Add 1 extra hop (sibling or spouse of p_mid) so total chain is 2-3 hops!
    extra_cands = []
    for cand in ("brother", "sister", "wife", "husband"):
        if cand == "wife" and g_mid != "M":
            continue
        if cand == "husband" and g_mid != "F":
            continue
        fin = build_mix25._KIN_COMP.get((comp_rel, cand))
        if fin:
            extra_cands.append((cand, fin))

    if extra_cands and r.random() < 0.72:
        hop_rel, fin_rel = r.choice(extra_cands)
        g_fin = build_mix25._REL_GENDER[hop_rel]
        p_fin = r.choice([n for n in (build_mix25._KIN_NAMES_M if g_fin == "M" else build_mix25._KIN_NAMES_F) if n not in (p0, p_mid)])
        poss_m = "his" if g_mid == "M" else "her"
        sent2 = r.choice((
            f"{p_mid} went to the {pl} with {poss_m} {hop_rel} {p_fin}.",
            f"{p_fin} is {p_mid}'s {hop_rel}, and they met near the {pl}.",
            f"Later, {p_mid} called {poss_m} {hop_rel}. {'His' if g_fin == 'M' else 'Her'} name is {p_fin}.",
        ))
        sents = [sent1, sent2]
        r.shuffle(sents)
        story = " ".join(sents)
        q = r.choice((f"who is {p_fin} to {p0}?", f"how is {p_fin} related to {p0}?"))
        prompt = f"{story} {q}" if r.random() < 0.55 else f"{story}\n{q}"
        think = (
            f"The story gives the family links directly (no lookup needed). "
            f"Parse the possessive phrase carefully: {p0}'s {r1}'s {r2} is {p0}'s {comp_rel}, so {p_mid} is {p0}'s {comp_rel}. "
            f"Next, {p_fin} is {p_mid}'s {hop_rel}, and a {comp_rel}'s {hop_rel} is {fin_rel}. "
            f"So {p_fin} is {p0}'s {fin_rel}."
        )
        return prompt, think, fin_rel

    q = r.choice((f"who is {p_mid} to {p0}?", f"how is {p_mid} related to {p0}?"))
    prompt = f"{sent1} {q}" if r.random() < 0.55 else f"{sent1}\n{q}"
    think = (
        f"Read the family link directly from the story (no lookup needed). "
        f"{p_mid} is {p0}'s {r1}'s {r2}. A {r1}'s {r2} is a {comp_rel}. "
        f"So {p_mid} is {p0}'s {comp_rel}."
    )
    return prompt, think, comp_rel


# ---------------------------------------------------------------------------
# B. Multi-Paragraph Reading Comprehension 4-Choice (MCTest + Long Story MC)
# ---------------------------------------------------------------------------

_MC_NAMES = (
    "Todd", "Logan", "Sophie", "Hannah", "Owen", "Maya", "Caleb", "Ruby",
    "Miles", "Nora", "Simon", "Elena", "Lucas", "Clara", "Henry", "Tessa",
    "Gavin", "Alice", "Theo", "Grace", "Victor", "Lydia", "Jonas", "Iris",
)
_MC_SPOTS = (
    "Pine Creek", "Lake Willow", "Cedar Hill", "Oak Ridge", "Maple Park",
    "Silver Bay", "Meadow Pond", "Stone Bridge", "Birch Woods", "Sunset Pier",
    "Clover Field", "Harbor Cove", "Redwood Trail", "Sunny Valley",
)
_MC_FAVS = (
    ("climbing the tall boulder by the shore", "The big rock", "The tall boulder"),
    ("watching silver minnows dart under the dock", "The small fish", "The tiny minnows"),
    ("collecting smooth speckled pebbles along the bank", "The smooth stones", "The speckled rocks"),
    ("listening to green frogs croak in the reeds", "The frogs in the reeds", "The noisy frogs"),
    ("spotting blue dragonflies skimming over the water", "The blue dragonflies", "The bright insects"),
    ("building a wooden fort beside the fallen pine", "The wooden fort", "The fort by the pine"),
    ("painting bright signs on the old boathouse wall", "Painting the boathouse", "The painted signs"),
    ("feeding breadcrumbs to the shy brown ducks", "Feeding the ducks", "The brown ducks"),
)
_MC_COLORS = ("red", "green", "pink", "blue", "yellow", "orange", "purple", "white")
_MC_TOYS = ("rubber ball", "wooden kite", "toy sailboat", "tin whistle", "glass marble", "brass compass", "striped frisbee", "clay figurine")
_MC_ACTIVITIES = (
    ("doing jumping jacks and jogging around the yard", "Jumping jacks and running.", "Exercising outside in the yard."),
    ("baking blueberry muffins and slicing ripe peaches", "Baking muffins and cutting fruit.", "Making a fruit snack in the kitchen."),
    ("sketching tall pine trees and watercolor clouds", "Drawing trees and painting clouds.", "Making nature pictures."),
    ("fixing a loose bicycle chain and oiling the gears", "Repairing the bicycle chain.", "Working on the bike gears."),
    ("sorting comic books and stacking board games neatly", "Organizing comics and games.", "Tidying up the games shelf."),
    ("planting marigold seeds and watering the tomato vines", "Planting flowers and watering tomatoes.", "Working in the vegetable garden."),
)
_MC_REASONS = (
    ("forgot to pack rain boots before the storm rolled in", "They left their rain boots behind.", "No rain boots were packed."),
    ("wanted to surprise their grandfather with a handmade gift", "To give their grandfather a surprise gift.", "Making a surprise for grandfather."),
    ("needed extra coins to repair the broken wooden wagon", "To save money to fix the wagon.", "Paying for wagon repairs."),
    ("promised to help the neighbor walk two energetic puppies", "To help walk the neighbor's puppies.", "Taking care of the neighbor's dogs."),
    ("hoped to finish reading the adventure novel before bedtime", "To finish the book before sleep.", "Completing the story before night."),
)


def _gen_multiparagraph_mc(r: random.Random) -> tuple[str, str, str]:
    """Rich 150-350 word multi-paragraph reading comprehension with plausible story-derived distractors (MCTest style)."""
    hero, friend, sibling = r.sample(_MC_NAMES, 3)
    spot = r.choice(_MC_SPOTS)
    favs = r.sample(_MC_FAVS, 4)
    gold_fav, gold_lbl, gold_para = favs[0]
    cols = r.sample(_MC_COLORS, 4)
    toy = r.choice(_MC_TOYS)
    acts = r.sample(_MC_ACTIVITIES, 4)
    reas = r.sample(_MC_REASONS, 4)

    # Build a rich 3-paragraph story where ALL distractors are actually mentioned in the story (exact MCTest challenge!)
    p1 = (
        f"On Saturday morning, {hero} and {friend} packed lunches and walked down to {spot}. "
        f"Along the path, {friend} spent twenty minutes {favs[1][0]}, while {sibling} stayed near the bench {favs[2][0]}. "
        f"Earlier that week, {hero} had tried {favs[3][0]}, which was fun at first, "
        f"but {hero}'s absolute favorite part of {spot} was always {gold_fav}."
    )
    p2 = (
        f"After lunch, {hero} opened a canvas backpack holding a {cols[1]} scarf, a {cols[2]} cap, and a {cols[3]} lunchbox. "
        f"To play a harmless prank, {hero} tucked a {cols[0]} {toy} behind the picnic bench so {sibling} would have to search for it. "
        f"{friend} laughed and suggested {acts[1][0]} next, while {sibling} remembered {acts[2][0]} from the previous afternoon. "
        f"Instead, {hero} spent the rest of the afternoon {acts[0][0]} because {hero} {reas[0][0]}."
    )
    p3 = (
        f"Before heading home at dusk, {friend} mentioned having {acts[3][0]} the day before, and {sibling} talked about how they {reas[1][0]}. "
        f"A park ranger walked past and smiled at all three kids, noting that earlier visitors had {reas[2][0]} and others had {reas[3][0]}. "
        f"Tired but cheerful, {hero} promised to return to {spot} next weekend."
    )
    story = f"{p1}\n\n{p2}\n\n{p3}"

    q_kind = r.choice(("fav", "color", "act", "why"))
    if q_kind == "fav":
        q = f"What was {hero}'s favorite part of {spot}?"
        gold_opt = r.choice((gold_lbl, gold_para))
        dists = [f[1] for f in favs[1:4]]
        ev = f"the story says {hero}'s absolute favorite part of {spot} was {gold_fav}"
    elif q_kind == "color":
        q = f"What color {toy} did {hero} hide from {sibling}?"
        gold_opt = cols[0].capitalize()
        dists = [c.capitalize() for c in cols[1:4]]
        ev = f"{hero} tucked a {cols[0]} {toy} behind the picnic bench (the {cols[1]}, {cols[2]}, and {cols[3]} items were other belongings)"
    elif q_kind == "act":
        q = f"What did {hero} spend the rest of the afternoon doing?"
        gold_opt = r.choice((acts[0][1], acts[0][2]))
        dists = [a[1] for a in acts[1:4]]
        ev = f"{hero} spent the rest of the afternoon {acts[0][0]}"
    else:
        q = f"Why did {hero} do that during the afternoon?"
        gold_opt = r.choice((reas[0][1], reas[0][2]))
        dists = [x[1] for x in reas[1:4]]
        ev = f"the story states {hero} did so because {hero} {reas[0][0]}"

    opts = [gold_opt] + dists
    r.shuffle(opts)
    g_idx = opts.index(gold_opt)
    letters = ("A", "B", "C", "D")

    if r.random() < 0.65:
        # Exact MCTest inline "which one: A, B, C or D?" format!
        opt_str = f"{opts[0]}, {opts[1]}, {opts[2]} or {opts[3]}"
        prompt = f"{story}\n\n{q} which one: {opt_str}?"
        ans = gold_opt
        think = (
            f"Read the story carefully for {hero} (do not mix up {friend} or {sibling}). "
            f"Evidence: {ev}. Paraphrases count as matches: among the four choices, '{gold_opt}' matches the evidence best."
        )
    else:
        prompt = (
            f"{story}\n\nQuestion: {q}\n"
            f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
            f"Reply with the letter A, B, C, or D."
        )
        ans = letters[g_idx]
        think = (
            f"Match the question against the story for {hero}: {ev}. "
            f"Option {ans} ('{gold_opt}') paraphrases this directly while the other options refer to other people or details. Answer is {ans}."
        )
    return prompt, think, ans


# ---------------------------------------------------------------------------
# C. Multi-Item Boxes (size=0..4 strict formatting + cross-box filtering)
# ---------------------------------------------------------------------------

_BOX_ITEMS = (
    "bus", "camera", "wire", "apple", "ring", "plate", "clock", "hat",
    "bell", "cup", "pen", "leaf", "key", "ball", "shoe", "book",
    "stone", "coin", "brush", "bottle", "spoon", "card", "comb", "mirror",
)


_BOX_CONTAINERS = ("Bin", "Crate", "Locker", "Drawer", "Chest", "Tray", "Case", "Cabinet", "Basket")


def _fmt_box_contents(items: list[str]) -> str:
    if not items:
        return "contains nothing"
    s = sorted(items)
    return "contains " + " and ".join(f"the {it}" for it in s)


def _gen_boxes_doc(r: random.Random) -> tuple[str, str, str]:
    """Multi-item container state-tracking (size=0..4) with cross-container distractor ops & strict sorted output."""
    n_boxes = r.randint(4, 6)
    cname = r.choice(_BOX_CONTAINERS)
    pool = r.sample(_BOX_ITEMS, min(len(_BOX_ITEMS), n_boxes * 3 + 4))
    idx_p = 0
    boxes: dict[int, list[str]] = {}
    init_sents = []
    for b in range(1, n_boxes + 1):
        k0 = r.choices((0, 1, 2, 3), weights=(15, 35, 35, 15), k=1)[0]
        its = pool[idx_p:idx_p + k0]
        idx_p += k0
        boxes[b] = list(its)
        if not its:
            init_sents.append(f"{cname} {b} starts empty.")
        else:
            init_sents.append(f"{cname} {b} starts with " + " and ".join(f"the {it}" for it in its) + ".")

    unused = list(pool[idx_p:])
    tgt = r.randint(1, n_boxes)
    tgt_log = [f"Initially {cname} {tgt} has " + (", ".join(sorted(boxes[tgt])) if boxes[tgt] else "nothing")]

    op_sents = []
    n_ops = r.randint(4, 8)
    for _ in range(n_ops):
        op_kind = r.choices(("put", "remove", "move"), weights=(36, 26, 38), k=1)[0]
        if op_kind == "put" and unused:
            b = tgt if r.random() < 0.35 else r.randint(1, n_boxes)
            cnt = min(len(unused), 2 if (len(boxes[b]) <= 2 and r.random() < 0.4) else 1)
            add_its = [unused.pop() for _ in range(cnt)]
            boxes[b].extend(add_its)
            its_txt = " and ".join(f"the {x}" for x in add_its)
            op_sents.append(r.choice((f"Place {its_txt} inside {cname} {b}.", f"Add {its_txt} into {cname} {b}.")))
            if b == tgt:
                tgt_log.append(f"add {', '.join(add_its)} to {cname} {tgt} leaving {', '.join(sorted(boxes[tgt]))}")
        elif op_kind == "remove":
            nonempty = [b for b in range(1, n_boxes + 1) if boxes[b]]
            if nonempty:
                b = tgt if (tgt in nonempty and r.random() < 0.30) else r.choice(nonempty)
                rem_it = r.choice(boxes[b])
                boxes[b].remove(rem_it)
                unused.append(rem_it)
                op_sents.append(r.choice((f"Take the {rem_it} out of {cname} {b}.", f"Pull the {rem_it} from {cname} {b}.")))
                if b == tgt:
                    rem_s = ", ".join(sorted(boxes[tgt])) if boxes[tgt] else "nothing"
                    tgt_log.append(f"take {rem_it} out of {cname} {tgt} leaving {rem_s}")
        else:
            nonempty = [b for b in range(1, n_boxes + 1) if boxes[b]]
            if nonempty:
                src = tgt if (tgt in nonempty and r.random() < 0.25) else r.choice(nonempty)
                dst = tgt if (src != tgt and r.random() < 0.45) else r.choice([b for b in range(1, n_boxes + 1) if b != src])
                mv_it = r.choice(boxes[src])
                boxes[src].remove(mv_it)
                boxes[dst].append(mv_it)
                op_sents.append(r.choice((
                    f"Transfer the {mv_it} from {cname} {src} over to {cname} {dst}.",
                    f"Shift the {mv_it} out of {cname} {src} and into {cname} {dst}.",
                )))
                if src == tgt:
                    rem_s = ", ".join(sorted(boxes[tgt])) if boxes[tgt] else "nothing"
                    tgt_log.append(f"shift {mv_it} out of {cname} {tgt} leaving {rem_s}")
                elif dst == tgt:
                    tgt_log.append(f"shift {mv_it} into {cname} {tgt} leaving {', '.join(sorted(boxes[tgt]))}")

    story = " ".join(init_sents + op_sents)
    q = r.choice((f"What is inside {cname} {tgt} now?", f"List what {cname} {tgt} holds now."))
    ans = _fmt_box_contents(boxes[tgt])
    n_final = len(boxes[tgt])
    think = (
        f"Track {cname} {tgt} only (ignore operations on other {cname.lower()}s). "
        f"{'; '.join(tgt_log)}. "
        f"Final count = {n_final} item(s), sorted: {ans}."
    )
    prompt = f"{story} {q}"
    return prompt, think, ans


# ---------------------------------------------------------------------------
# D. StepGame Compact Coordinate-Chain k=4..12 (with clock-face & 45-deg cues)
# ---------------------------------------------------------------------------

_SG_DIRS = {
    "above": (0, 1),
    "below": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
    "upper-left": (-1, 1),
    "upper-right": (1, 1),
    "lower-left": (-1, -1),
    "lower-right": (1, -1),
}
_SG_INV = {v: k for k, v in _SG_DIRS.items()}


def _sg_vec_to_label(dx: int, dy: int) -> str:
    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
    sy = 0 if dy == 0 else (1 if dy > 0 else -1)
    if sx == 0 and sy == 0:
        return "overlap"
    return _SG_INV[(sx, sy)]


def _render_sg_edge(r: random.Random, a: str, b: str, dname: str) -> str:
    """Render `a is dname of b` with diverse generalizable spatial/clock/diagonal wording (0 bench 8-gram overlap)."""
    if dname == "upper-right" and r.random() < 0.45:
        return r.choice((
            f"Marker {a} lies diagonally up and right from marker {b}.",
            f"On a dial centered at {b}, point {a} falls between 1 and 2.",
            f"Point {a} sits one step north and one step east of {b}.",
        ))
    if dname == "lower-right" and r.random() < 0.45:
        return r.choice((
            f"On a dial centered at {b}, point {a} falls between 4 and 5.",
            f"Marker {a} lies diagonally down and right from marker {b}.",
        ))
    if dname == "lower-left" and r.random() < 0.45:
        return r.choice((
            f"On a dial centered at {b}, point {a} falls between 7 and 8.",
            f"Marker {a} lies diagonally down and left from marker {b}.",
        ))
    if dname == "upper-left" and r.random() < 0.45:
        return r.choice((
            f"On a dial centered at {b}, point {a} falls between 10 and 11.",
            f"Marker {a} lies diagonally up and left from marker {b}.",
        ))
    if dname == "below" and r.random() < 0.4:
        return f"Marker {a} sits directly underneath {b}."
    if dname == "above" and r.random() < 0.4:
        return f"Marker {a} sits directly over {b}."
    if dname == "right" and r.random() < 0.35:
        return f"On a dial centered at {b}, point {a} is at 3 o'clock."
    if dname == "left" and r.random() < 0.35:
        return f"On a dial centered at {b}, point {a} is at 9 o'clock."
    return f"Point {a} lies {dname} of point {b}."


def _gen_stepgame_compact(r: random.Random) -> tuple[str, str, str]:
    """Compact `(dx, dy)` StepGame coordinate-chain k=4..11 with distractors, cycle guards & <180-tok CoT."""
    k = r.randint(4, 11)
    n_dist = r.randint(1, 3)
    letters = r.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k + 1 + n_dist)
    chain = letters[:k + 1]  # chain[0] = origin (B), chain[-1] = target (A)
    dists = letters[k + 1:]

    coords = {chain[0]: (0, 0)}
    edges = []  # (u, v, dname) where u = v + delta
    steps_log = []
    for i in range(k):
        prev_n, cur_n = chain[i], chain[i + 1]
        dname = r.choice(tuple(_SG_DIRS.keys()))
        ddx, ddy = _SG_DIRS[dname]
        px, py = coords[prev_n]
        nx, ny = px + ddx, py + ddy
        coords[cur_n] = (nx, ny)
        # 45% present reversed edge (prev_n is opp of cur_n) to train clean inversion!
        if r.random() < 0.45:
            opp_name = _SG_INV[(-ddx, -ddy)]
            edges.append(_render_sg_edge(r, prev_n, cur_n, opp_name))
            steps_log.append(f"{cur_n} is {dname} of {prev_n} (reverse {opp_name}): ({nx:+d},{ny:+d})")
        else:
            edges.append(_render_sg_edge(r, cur_n, prev_n, dname))
            steps_log.append(f"{cur_n} is {dname} of {prev_n}: ({nx:+d},{ny:+d})")

    # Add 1-3 distractor branch edges (never forming conflicting cycle on chain!)
    for dn in dists:
        anc = r.choice(chain[:-1])
        edges.append(_render_sg_edge(r, dn, anc, r.choice(tuple(_SG_DIRS.keys()))))

    r.shuffle(edges)
    src, dst = chain[0], chain[-1]
    dx, dy = coords[dst]
    ans = _sg_vec_to_label(dx, dy)
    story = " ".join(edges)
    q = r.choice((
        f"Where is point {dst} relative to point {src}?",
        f"In which direction does {dst} lie from {src}?",
        f"What is the relative position of {dst} from {src}?",
    ))
    think = (
        f"Find {dst} relative to {src}: set {src}=(0,0) and walk strictly along unvisited nodes toward {dst}. "
        + "; ".join(steps_log)
        + f". Net offset ({dx:+d},{dy:+d}) gives {ans}."
    )
    return f"{story} {q}", think, ans


_SORT_WORDS = (
    "apple", "apricot", "almond", "amber", "anchor", "arrow", "breeze", "bridge", "brook", "bucket",
    "candle", "canyon", "cedar", "cherry", "clover", "cobalt", "compass", "copper", "coral", "crane",
    "daisy", "delta", "desert", "dolphin", "ember", "emerald", "falcon", "feather", "fern", "flute",
    "forest", "fossil", "garden", "glacier", "granite", "harbor", "hazel", "heron", "hollow", "indigo",
    "island", "ivory", "jasper", "juniper", "kestrel", "kettle", "lantern", "larch", "laurel", "lemon",
    "linden", "maple", "marble", "meadow", "melon", "mint", "mirror", "moss", "nectar", "nutmeg",
)


def _gen_nested_container_v4(r: random.Random) -> list[tuple[str, str]]:
    c_it, c_dec, c_in, c_out1, c_out2 = r.sample(build_mix24._COLORS, 5)
    it_noun, dec_noun = r.sample(build_mix24._ITEMS, 2)
    in_noun = r.choice(build_mix24._INNER_CONTAINERS)
    out1_noun, out2_noun = r.sample(build_mix24._OUTER_CONTAINERS, 2)
    it_full = f"{c_it} {it_noun}"
    dec_full = f"{c_dec} {dec_noun}"
    in_full = f"{c_in} {in_noun}"
    out1_full = f"{c_out1} {out1_noun}"
    out2_full = f"{c_out2} {out2_noun}"
    has_decoy = r.random() < 0.40
    dec_s = f" I also left a {dec_full} loose inside the {out1_full}." if has_decoy else ""
    u1 = r.choice((
        f"I put a {it_full} in a {in_full}. Then I put the {in_full} in a {out1_full}.{dec_s} Where is the {it_full}?",
        f"I placed my {it_full} inside a {in_full}, and tucked the {in_full} into a {out1_full}.{dec_s} Where is the {it_full} now?",
        f"Suppose a {it_full} is inside a {in_full}, which sits inside a {out1_full}.{dec_s} Where is the {it_full}?",
    ))
    a1 = (
        f"<|think|>Track nested containers: the {it_full} is inside the {in_full}, "
        f"and the {in_full} is inside the {out1_full}.<|/think|>"
        f"The {it_full} is in the {in_full}, which is inside the {out1_full}."
    )
    u2 = r.choice((f"What color is the {it_noun}?", f"Which color is the {in_noun}?"))
    if in_noun in u2:
        a2 = f"<|think|>Check colors: {in_noun} is {c_in} ({it_noun} is {c_it}).<|/think|>The {in_noun} is {c_in}."
    else:
        a2 = f"<|think|>Check colors: {it_noun} is {c_it} ({in_noun} is {c_in}).<|/think|>The {it_noun} is {c_it}."
    move_mode = r.randrange(4)
    if move_mode == 0:
        u3 = f"I moved the {in_full} out of the {out1_full} and put it in a {out2_full}. Now where is the {it_full}?"
        a3 = (
            f"<|think|>The {it_full} stayed inside the {in_full} when the {in_full} moved to the {out2_full}.<|/think|>"
            f"The {it_full} is still inside the {in_full}, which is now in the {out2_full}."
        )
        turns = [(u1, a1), (u2, a2), (u3, a3)]
        if has_decoy:
            u4 = f"And where is the {dec_full} now?"
            a4 = (
                f"<|think|>Only the {in_full} moved to the {out2_full}; the loose {dec_full} was never moved out of the {out1_full}.<|/think|>"
                f"The {dec_full} is still in the {out1_full}."
            )
            turns.append((u4, a4))
        return turns
    if move_mode == 1:
        u3 = f"I took the {it_full} out of the {in_full} and placed it straight into a {out2_full}. Where is the {it_full} now?"
        a3 = (
            f"<|think|>The {it_full} was removed from the {in_full} and put directly inside the {out2_full}.<|/think|>"
            f"The {it_full} is now directly inside the {out2_full}."
        )
        return [(u1, a1), (u2, a2), (u3, a3)]
    if move_mode == 2:
        room_dst = r.choice(("hallway closet", "kitchen shelf", "study desk", "attic trunk", "garage bench"))
        u3 = f"I moved the {in_full} from the {out1_full} into a {out2_full}, and set the {out2_full} on the {room_dst}. Where is the {it_full}?"
        a3 = (
            f"<|think|>Follow all 4 levels: {it_full} inside {in_full}, inside {out2_full}, resting on the {room_dst}.<|/think|>"
            f"The {it_full} is in the {in_full}, inside the {out2_full} on the {room_dst}."
        )
        return [(u1, a1), (u2, a2), (u3, a3)]
    u3 = f"First I took the {it_full} out of the {in_full} and left it in the {out1_full}. Then I moved the empty {in_full} into a {out2_full}. Where is the {it_full}?"
    a3 = (
        f"<|think|>Order matters: {it_full} was taken out of {in_full} and left in {out1_full} before {in_full} moved. "
        f"So {it_full} stayed in the {out1_full}.<|/think|>"
        f"The {it_full} stayed in the {out1_full}; only the empty {in_full} moved to the {out2_full}."
    )
    return [(u1, a1), (u2, a2), (u3, a3)]


def _gen_conv_sort_v4(r: random.Random) -> tuple[str, str]:
    kind_s = r.choices(("int", "neg", "dec", "word"), weights=(40, 22, 20, 18), k=1)[0]
    k_n = r.randint(3, 6)
    asc = r.random() < 0.65
    if kind_s == "word":
        ws = r.sample(_SORT_WORDS, k_n)
        ordered = sorted(ws, reverse=not asc)
        raw_s, ans_s = ", ".join(ws), ", ".join(ordered)
        if asc:
            u = r.choice((f"Sort these words in alphabetical order: {raw_s}.", f"Put these words in order from A to Z: {raw_s}."))
            th = f"Compare words alphabetically: {' < '.join(ordered)}. Order: {ans_s}."
        else:
            u = f"Sort these words in reverse alphabetical order (Z to A): {raw_s}."
            th = f"Compare words from Z to A: {' > '.join(ordered)}. Order: {ans_s}."
    else:
        if kind_s == "dec":
            vals = r.sample([round(x / 100.0, 2) for x in range(15, 450, 5)], k_n)
            fmt = lambda v: f"{v:g}"
        elif kind_s == "neg":
            vals = r.sample(range(-40, 60), k_n)
            fmt = str
        else:
            vals = r.sample(range(1, 200), k_n)
            fmt = str
        ordered = sorted(vals, reverse=not asc)
        raw_s = ", ".join(fmt(x) for x in vals)
        ans_s = ", ".join(fmt(x) for x in ordered)
        if asc:
            u = r.choice((f"Order these numbers from smallest to largest: {raw_s}.", f"Sort these numbers in ascending order: {raw_s}."))
            th = f"Compare all {k_n} values ascending: {' < '.join(fmt(x) for x in ordered)}. Order: {ans_s}."
        else:
            u = r.choice((f"Order these numbers from largest to smallest: {raw_s}.", f"Sort these numbers in descending order: {raw_s}."))
            th = f"Compare all {k_n} values descending: {' > '.join(fmt(x) for x in ordered)}. Order: {ans_s}."
    return u, (f"<|think|>{th}<|/think|>{ans_s}" if r.random() < 0.85 else ans_s)


def _gen_conv_algebra_v4(r: random.Random) -> tuple[str, str]:
    v1, v2, v3 = r.choice((("x", "y", "z"), ("a", "b", "c"), ("m", "n", "k"), ("p", "q", "r"), ("u", "v", "w")))
    val1 = r.randint(2, 35)
    mode_a = r.choices(("one", "two", "linear_word"), weights=(40, 35, 25), k=1)[0]
    if mode_a == "linear_word":
        coef = r.randint(2, 7)
        c_add = r.randint(1, 20)
        op = r.choice(("+", "-"))
        if op == "-" and coef * val1 <= c_add:
            op = "+"
        ans_v = coef * val1 + c_add if op == "+" else coef * val1 - c_add
        word_op = f"plus {c_add}" if op == "+" else f"minus {c_add}"
        u = r.choice((
            f"If {v1} = {val1}, what is {coef}{v1} {op} {c_add}?",
            f"Given {v1} = {val1}, evaluate {coef} times {v1} {word_op}.",
        ))
        th = f"Substitute {v1} = {val1}: first compute {coef}*{val1} = {coef * val1}, then {coef * val1} {op} {c_add} = {ans_v}."
        ans_s = str(ans_v)
    elif mode_a == "one":
        op1 = r.choice(("+", "-", "*"))
        c1 = r.randint(2, 9) if op1 == "*" else (r.randint(1, max(1, val1 - 1)) if op1 == "-" else r.randint(2, 25))
        val2 = val1 * c1 if op1 == "*" else (val1 - c1 if op1 == "-" else val1 + c1)
        u = f"If {v1} = {val1} and {v2} = {v1} {op1} {c1}, what is {v2}?"
        th = f"Substitute {v1} = {val1} into {v2} = {v1} {op1} {c1}: {v2} = {val1} {op1} {c1} = {val2}."
        ans_s = str(val2)
    else:
        op1 = r.choice(("+", "-", "*"))
        c1 = r.randint(2, 8) if op1 == "*" else (r.randint(1, max(1, val1 - 1)) if op1 == "-" else r.randint(2, 20))
        val2 = val1 * c1 if op1 == "*" else (val1 - c1 if op1 == "-" else val1 + c1)
        op2 = r.choice(("+", "-"))
        c2 = r.randint(2, 20)
        if op2 == "-" and val2 <= c2:
            op2 = "+"
        val3 = val2 + c2 if op2 == "+" else val2 - c2
        u = f"If {v1} = {val1}, {v2} = {v1} {op1} {c1}, and {v3} = {v2} {op2} {c2}, what is {v3}?"
        th = f"First substitute {v1} = {val1} into {v2} to get {val2}. Then substitute {v2} = {val2} into {v3} to get {val3}."
        ans_s = str(val3)
    return u, (f"<|think|>{th}<|/think|>{ans_s}" if r.random() < 0.80 else ans_s)


# ---------------------------------------------------------------------------
# E. Reasoning Variety v4 Builder (~38,000 docs)
# ---------------------------------------------------------------------------

def build_reasoning_variety_v4(out_path: Path, seed: int = 2026264) -> dict:
    r = random.Random(seed)
    ban_8 = gen_fol_cot._load_bench_8grams(BENCH_DIR) if BENCH_DIR.exists() else set()
    docs: list[str] = []
    seen_p: set[str] = set()
    counts: Counter = Counter()

    def _emit(turns: list[tuple[str, str]], tag: str) -> bool:
        key = turns[0][0].strip()
        if key in seen_p:
            return False
        if ban_8 and gen_fol_cot._has_8gram_hit(key, ban_8):
            return False
        seen_p.add(key)
        docs.append(build_mix23._format_turns_doc(turns))
        counts[tag] += 1
        return True

    # 1. CLUTRR Kinship Graph (14,000 docs: 10,000 graph + 4,000 possessive-chain)
    tries = 0
    while counts["clutrr_graph"] < 10000 and tries < 10000 * 6:
        tries += 1
        got = build_mix25._gen_kinship_story(r)
        if got is None:
            continue
        pr, th, ans = got
        # Reinforce grounded-story anti-load framing on 35% of traces
        if r.random() < 0.35:
            th = "All family facts are in the story (no lookup needed). " + th
        _emit([(pr, f"<|think|>{th}<|/think|>{ans}")], "clutrr_graph")

    tries = 0
    while counts["clutrr_possessive"] < 4000 and tries < 4000 * 6:
        tries += 1
        pr, th, ans = _gen_possessive_kinship_story(r)
        _emit([(pr, f"<|think|>{th}<|/think|>{ans}")], "clutrr_possessive")

    # 2. Multi-Paragraph 4-Choice Paraphrase Reading Comprehension (12,000 docs: 9,000 rich multi-para + 3,000 mix25 style)
    tries = 0
    while counts["paraphrase_mc_long"] < 9000 and tries < 9000 * 5:
        tries += 1
        pr, th, ans = _gen_multiparagraph_mc(r)
        _emit([(pr, f"<|think|>{th}<|/think|>{ans}")], "paraphrase_mc_long")

    tries = 0
    while counts["paraphrase_mc_short"] < 3000 and tries < 3000 * 5:
        tries += 1
        pr, th, ans = build_mix25._gen_paraphrase_mc_doc(r)
        _emit([(pr, f"<|think|>{th}<|/think|>{ans}")], "paraphrase_mc_short")

    # 3. Multi-Item Boxes (3,600 docs) + 4-Level Nested Containers (2,400 docs)
    tries = 0
    while counts["boxes_multi"] < 3600 and tries < 3600 * 5:
        tries += 1
        pr, th, ans = _gen_boxes_doc(r)
        _emit([(pr, f"<|think|>{th}<|/think|>{ans}")], "boxes_multi")

    tries = 0
    while counts["nested_container"] < 2400 and tries < 2400 * 5:
        tries += 1
        turns = _gen_nested_container_v4(r)
        _emit(turns, "nested_container")

    # 4. StepGame Compact Coordinate-Chain k=4..11 (4,000 docs)
    tries = 0
    while counts["stepgame_compact"] < 4000 and tries < 4000 * 5:
        tries += 1
        pr, th, ans = _gen_stepgame_compact(r)
        _emit([(pr, f"<|think|>{th}<|/think|>{ans}")], "stepgame_compact")

    # 5. Conversational sort (600) + algebra (600) + letter-equality chains (350) + casual greetings (150) + everyday/novel (300)
    tries = 0
    while counts["conv_sort"] < 600 and tries < 600 * 5:
        tries += 1
        _emit([_gen_conv_sort_v4(r)], "conv_sort")

    tries = 0
    while counts["conv_alg"] < 600 and tries < 600 * 5:
        tries += 1
        _emit([_gen_conv_algebra_v4(r)], "conv_alg")

    # Informal letter-variable equality chains (directly fixes chat_probe `if P is q and R is S, and q == R, what is S?`)
    alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    tries = 0
    while counts["letter_eq"] < 350 and tries < 350 * 8:
        tries += 1
        a, b, c, d = r.sample(alpha, 4)
        b_l = b.lower() if r.random() < 0.6 else b
        c_l = c.lower() if r.random() < 0.35 else c
        u = r.choice((
            f"if {a} is {b_l} and {c_l} is {d}, and if {b_l} == {c_l}, then what is {d}?",
            f"If {a} = {b_l}, {c_l} = {d}, and {b_l} == {c_l}, what does {d} equal?",
            f"Suppose {a} is {b_l} and {c_l} is {d}. If {b_l} equals {c_l}, what is {d}?",
        ))
        th = f"Chain the equalities: {a} = {b_l}, {b_l} = {c_l}, and {c_l} = {d}. By transitivity, {d} equals {a}."
        ans = f"{a}. Since {a} = {b_l} = {c_l} = {d}, {d} equals {a}."
        _emit([(u, f"<|think|>{th}<|/think|>{ans}")], "letter_eq")

    # Casual intro greetings (fixes chat_probe `hi im Sam`)
    greet_names = ("Sam", "Alex", "Jordan", "Taylor", "Riley", "Casey", "Morgan", "Quinn", "Jamie", "Avery", "Drew", "Chris", "Dana", "Pat", "Lee", "Robin", "Kai", "Max", "Ben", "Leo")
    greet_u = ("hi im {n}", "hey im {n}", "hello, I'm {n}", "hi! my name is {n}", "hey there, im {n}", "hi, call me {n}")
    greet_a = (
        "Hi {n}! Nice to meet you. How can I help today?",
        "Hey {n}! Good to meet you — what's on your mind?",
        "Hello {n}! Nice to meet you. What would you like to work on?",
    )
    for n in greet_names:
        for gu in greet_u:
            if counts["casual_greet"] >= 150:
                break
            _emit([(gu.format(n=n), r.choice(greet_a).format(n=n))], "casual_greet")

    all_gen = list(build_mix23._NC_GENERAL_QAS) + list(gen_wiki_loads._EVERYDAY_CONCISE_QAS)
    g_wrappers = ("", "Quick question: ", "Can you explain simply: ", "Briefly, ")
    for _ in range(200 * 6):
        if counts["general"] >= 180:
            break
        q0, a0 = r.choice(all_gen)
        w0 = r.choice(g_wrappers)
        u = f"{w0}{q0[0].lower() + q0[1:] if w0 else q0}"
        _emit([(u, a0)], "general")

    tries = 0
    while counts["novel_unknown"] < 120 and tries < 120 * 8:
        tries += 1
        nw = r.choice(build_mix23._NC_NOVEL_WORDS)
        nd = r.choice(build_mix23._NC_NOVEL_DEFS)
        u1 = r.choice((f"What is a {nw}?", f"Can you define {nw}?", f"Do you know what a {nw} is?"))
        a1 = (
            f"<|think|>'{nw}' is not a word I recognize and no memory set was requested; answer honestly without loading.<|/think|>"
            f"I don't recognize '{nw}' and I'm not familiar with that word. If you tell me what it means, I'll remember it."
        )
        u2 = f"I made it up — let's say a {nw} is {nd}."
        a2 = f"Got it! I'll remember that a {nw} is {nd}."
        u3 = f"Remind me what a {nw} is?"
        a3 = f"<|think|>From earlier in our conversation: the user defined a {nw} as {nd}.<|/think|>You defined a {nw} as {nd}."
        _emit([(u1, a1), (u2, a2), (u3, a3)], "novel_unknown")

    assert counts["boxes_multi"] >= 3000, counts
    assert counts["stepgame_compact"] >= 3500, counts
    r.shuffle(docs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(docs), encoding="utf-8")
    idx_p = Path(str(out_path) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    return {"n_docs": len(docs), "counts": dict(counts)}


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Vocab.load_file(str(UNI_VOCAB_PATH))
    print(f"[mix26] Loaded Unigram vocab ({len(tok)} tokens)")

    # 1. Fractions v5 (85,000 docs)
    print("[mix26] 1/6 Generating fractions_cot_v5-train.txt (85,000 docs)...")
    frac_path = OUT_DIR / "fractions_cot_v5-train.txt"
    frac_recs = gen_fractions.generate_dataset(85000, seed=2026261, split="train", stage=2, multi_turn_rate=0.15)
    with frac_path.open("w", encoding="utf-8") as f:
        for rec in frac_recs:
            f.write(rec["marked"])
    held_frac_p = HELD_DIR / "fractions_cot-held.jsonl"
    if held_frac_p.exists():
        held_keys = {json.loads(ln)["key"] for ln in held_frac_p.read_text().splitlines() if ln.strip()}
        assert {rec["key"] for rec in frac_recs}.isdisjoint(held_keys), "Fractions held overlap!"
    frac_st = build_mix23.measure_corpus_stats(frac_path, tok)
    print(f"  -> fractions_cot_v5: {frac_st['end']} docs, {frac_st['tok_per_text']} tok/doc, {frac_st['tokens_M']}M tok")

    # 2. Spelling v6 (130,000 docs — 100% train Unigram + dedicated 2nd pass over ALL >=8-letter words)
    print("[mix26] 2/6 Generating spelling_cot_v6-train.txt (130,000 docs)...")
    spell_path = OUT_DIR / "spelling_cot_v6-train.txt"
    spell_recs = gen_spelling.generate_dataset(
        130000, seed=2026262, split="train", multi_turn_rate=0.12, cover_all_train=True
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
        print(f"  -> spelling_cot_v6 unique train words: {len(train_words)} (0 held overlap)")
    spell_st = build_mix23.measure_corpus_stats(spell_path, tok)
    print(f"  -> spelling_cot_v6: {spell_st['end']} docs, {spell_st['tok_per_text']} tok/doc, {spell_st['tokens_M']}M tok")

    # 3. FOL v4 (66,000 docs, 15 SAT-verified families)
    print("[mix26] 3/6 Generating fol_syllogism_cot_v4-train.txt (66,000 docs, 15 SAT-verified families)...")
    fol_path = OUT_DIR / "fol_syllogism_cot_v4-train.txt"
    fol_docs, fol_gen_st = gen_fol_cot.generate_fol_dataset(
        n_docs=66000, seed=2026263, bench_dir=BENCH_DIR, direct_rate=0.20
    )
    fol_path.write_text("".join(fol_docs), encoding="utf-8")
    fol_st = build_mix23.measure_corpus_stats(fol_path, tok)
    print(f"  -> fol_syllogism_cot_v4: {fol_st['end']} docs ({fol_gen_st['labels']}, direct={fol_gen_st['direct_docs']}), {fol_st['tokens_M']}M tok")

    # 4. World-State v1 (32,000 docs — BRAND NEW!)
    print("[mix26] 4/6 Generating world_state_cot_v1-train.txt (32,000 docs: qa1-6 location/carry/before/spatial/transfer)...")
    ws_path = OUT_DIR / "world_state_cot_v1-train.txt"
    ws_docs, ws_gen_st = gen_world_state.generate_world_state_dataset(
        n_docs=32000, seed=2026264, bench_dir=BENCH_DIR
    )
    ws_path.write_text("".join(ws_docs), encoding="utf-8")
    ws_st = build_mix23.measure_corpus_stats(ws_path, tok)
    print(f"  -> world_state_cot_v1: {ws_st['end']} docs ({ws_gen_st['counts']}), {ws_st['tokens_M']}M tok")

    # 5. Reasoning Variety v4 (38,000 docs)
    print("[mix26] 5/6 Generating reasoning_variety_v4-train.txt (~38,000 docs: CLUTRR+possessive, Multi-Para MC, Boxes, StepGame)...")
    rv_path = OUT_DIR / "reasoning_variety_v4-train.txt"
    rv_gen_st = build_reasoning_variety_v4(rv_path, seed=2026265)
    rv_st = build_mix23.measure_corpus_stats(rv_path, tok)
    print(f"  -> reasoning_variety_v4: {rv_st['end']} docs ({rv_gen_st['counts']}), {rv_st['tokens_M']}M tok")

    # 6. Wiki Fact Loads v3 (65,000 docs — full 63k wiki DB deep-body + SQuAD deep-body bias)
    print("[mix26] 6/6 Generating wiki_fact_loads_v3-train.txt (65,000 docs, full 63k wiki DB deep-body + imperative + multi-word)...")
    wfl_path = OUT_DIR / "wiki_fact_loads_v3-train.txt"
    wfl_docs, wfl_gen_st = gen_wiki_loads.generate_wiki_load_dataset(
        n_docs=65000,
        seed=2026266,
        squad_train_path=DATA_DIR / "mix22/train/squad_v2-train.txt",
        squad_held_path=HELD_DIR / "squad_v2.txt",
        bench_dir=BENCH_DIR,
    )
    wfl_path.write_text("".join(wfl_docs), encoding="utf-8")
    wfl_idx_p = Path(str(wfl_path) + ".idx.npy")
    if wfl_idx_p.exists():
        wfl_idx_p.unlink()
    wfl_st = build_mix23.measure_corpus_stats(wfl_path, tok)
    print(f"  -> wiki_fact_loads_v3: {wfl_st['end']} docs (wiki_arts={wfl_gen_st['wiki_articles']}, multi={wfl_gen_st['wiki_multi_fact']}), {wfl_st['tokens_M']}M tok")

    def _build_mix26_manifest(
        src_manifest: Path,
        dst_manifest: Path,
        format_desc: str,
        shares_new: dict[str, float],
        rep_cap: float,
    ) -> dict:
        spec = json.loads(src_manifest.read_text(encoding="utf-8"))
        story_budget_M = 2162.0
        parts_out = []
        capped_log = []
        replaced_bases = {
            "fractions_cot_v4-train.txt": (
                "Procedural Fractions CoT v5 (85k, remainder-checked coprime, bracketed mixed, concise pouring)",
                "../mix26/train/fractions_cot_v5-train.txt",
                "slm/tools/gen_fractions.py:mix26-v5",
                frac_st,
                shares_new["frac"],
            ),
            "spelling_cot_v5-train.txt": (
                "Procedural Spelling CoT v6 (130k, 100% train Unigram + 2x >=8-letter pass for spell_slots=4, 18% Title-Case)",
                "../mix26/train/spelling_cot_v6-train.txt",
                "slm/tools/gen_spelling.py:mix26-v6",
                spell_st,
                shares_new["spell"],
            ),
            "fol_syllogism_cot_v3-train.txt": (
                "Procedural FOL & Syllogism CoT v4 (66k, 15 SAT-verified families incl. verb_animal_pw & fallacy traps)",
                "../mix26/train/fol_syllogism_cot_v4-train.txt",
                "slm/tools/gen_fol_cot.py:mix26-v4",
                fol_st,
                shares_new["fol"],
            ),
            "reasoning_variety_v3-train.txt": (
                "Reasoning Variety v4: CLUTRR+Possessive (14k), Multi-Para 4-Choice MC (12k), Boxes+Nested (6k), StepGame k4-11 (4k), Chat/Alg (2k)",
                "../mix26/train/reasoning_variety_v4-train.txt",
                "slm/tools/build_mix26.py:reasoning-variety-v4",
                rv_st,
                shares_new["rv"],
            ),
            "wiki_fact_loads_v2-train.txt": (
                "Grounded Real-World Wikipedia <load> v3 (65k, 18-pattern deep-body wiki + >=78% SQuAD body + imperative + multi-word)",
                "../mix26/train/wiki_fact_loads_v3-train.txt",
                "slm/tools/gen_wiki_loads.py:mix26-v3",
                wfl_st,
                shares_new["wfl"],
            ),
        }

        has_ws = False
        for p in spec["parts"]:
            p2 = dict(p)
            base = Path(p2["file"]).name
            if base == "world_state_cot_v1-train.txt":
                has_ws = True
            if base in replaced_bases:
                nm, rel_f, src_tag, st_d, sh_v = replaced_bases[base]
                p2["name"] = nm
                p2["file"] = rel_f
                p2["source"] = src_tag
                p2["share"] = sh_v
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

        if not has_ws:
            ws_part = {
                "name": "Procedural World-State Multi-Hop CoT v1 (32k: latest-loc/yn, silent object-carry, before-room, spatial inverse, transfer roles)",
                "file": "../mix26/train/world_state_cot_v1-train.txt",
                "source": "slm/tools/gen_world_state.py:mix26-v1",
                "how": "marked",
                "share": shares_new["ws"],
                **ws_st,
            }
            tm = max(float(ws_part.get("tokens_M", 0.01)), 0.01)
            max_share = (rep_cap * tm / story_budget_M) * 100.0
            if float(ws_part["share"]) > max_share:
                old_s = float(ws_part["share"])
                ws_part["share"] = round(max(0.0100, max_share), 4)
                capped_log.append(("world_state_cot_v1-train.txt", old_s, ws_part["share"]))
            parts_out.append(ws_part)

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

    m_train = _build_mix26_manifest(
        MIX_DIR / "mix25-train.json",
        MIX_DIR / "mix26-train.json",
        format_desc="mix26 Stage-1/2a raw-UTF-8 corpus: M26-01..06 Fractions-v5 (85k), Spelling-v6 (130k, 2x long-word), FOL-v4 (66k/15fam), World-State-v1 (32k), Reasoning-Variety-v4 (38k), Wiki-Fact-Loads-v3 (65k deep-body), <=14.5x cap",
        shares_new={"frac": 1.80, "spell": 2.45, "fol": 2.15, "ws": 1.95, "rv": 2.45, "wfl": 3.40},
        rep_cap=14.5,
    )
    m_anneal = _build_mix26_manifest(
        MIX_DIR / "mix25-anneal.json",
        MIX_DIR / "mix26-anneal.json",
        format_desc="mix26 Stage-2c anneal raw-UTF-8 corpus: M26-01..06 Fractions-v5, Spelling-v6, FOL-v4, World-State-v1, Reasoning-Variety-v4, Wiki-Fact-Loads-v3, <=15x cap",
        shares_new={"frac": 1.95, "spell": 2.65, "fol": 2.35, "ws": 2.15, "rv": 2.65, "wfl": 3.65},
        rep_cap=15.0,
    )
    m_long = _build_mix26_manifest(
        MIX_DIR / "mix25-longctx-anneal.json",
        MIX_DIR / "mix26-longctx-anneal.json",
        format_desc="mix26 32k-context extension anneal corpus: 28% long-ctx PDFs/code/math + M26-01..06 upgraded synthetic corpora, <=15x cap",
        shares_new={"frac": 1.55, "spell": 2.10, "fol": 1.85, "ws": 1.70, "rv": 2.15, "wfl": 2.90},
        rep_cap=15.0,
    )

    print("[mix26] Verifying Corpus(...) loading across all 3 manifests...")
    for mp in (MIX_DIR / "mix26-train.json", MIX_DIR / "mix26-anneal.json", MIX_DIR / "mix26-longctx-anneal.json"):
        c = Corpus(str(mp))
        assert len(c) > 100000
        rng = random.Random(26)
        for _ in range(30):
            s = c[rng.randrange(len(c))]
            assert isinstance(s, str) and len(s) > 0
        print(f"  OK {mp.name}: len={len(c):,} docs, sum=100.0000%")

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "manifests": [m_train, m_anneal, m_long],
        "new_corpora": {
            "fractions_cot_v5": frac_st,
            "spelling_cot_v6": spell_st,
            "fol_syllogism_cot_v4": {**fol_st, **fol_gen_st},
            "world_state_cot_v1": {**ws_st, **ws_gen_st},
            "reasoning_variety_v4": {**rv_st, **rv_gen_st},
            "wiki_fact_loads_v3": {**wfl_st, **wfl_gen_st},
        },
    }
    (OUT_DIR / "mix26_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[mix26] DONE in {summary['elapsed_s']}s! Summary -> {OUT_DIR / 'mix26_build_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

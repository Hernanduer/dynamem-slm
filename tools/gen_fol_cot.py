#!/usr/bin/env python3
"""Procedural, truth-table-verified First-Order Logic & Syllogism CoT generator (mix23, FF-16).

Generates balanced (33.3% True / 33.3% False / 33.3% Uncertain) logical reasoning examples across
8 distinct deductive and fallacy-detection families:
  1. Universal chains & converse fallacy (All A are B; X is B -> X is A is Uncertain)
  2. Contraposition & inverse fallacy (All A are B; X is not B -> not A [True]; not A -> not B [Uncertain])
  3. Disjunctive syllogism & inclusive-OR counterexamples
  4. Conjunction, missing-premise Uncertain, & De Morgan rules
  5. Existential + universal syllogisms & undistributed middle
  6. Biconditional (`if and only if`) & 2-step contrapositive chains
  7. Multi-entity club/membership theories with distractor people
  8. Quantifier negation (`Not all A are B`, `No A is B`)

Every single generated instance is verified by an exhaustive finite-model SAT checker before emission
(zero inconsistent premises, zero mislabeled answers) and screened for zero 8-gram overlap against
FOLIO v2 and all 8 D105 benchmark families.
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random
import re

NAMES = (
    "Clara", "Nora", "Owen", "Marcus", "Elena", "Priya", "Devon", "Mateo",
    "Hannah", "Victor", "Tessa", "Julian", "Sonia", "Gideon", "Naomi", "Felix",
    "Nadia", "Caleb", "Iris", "Miles", "Stella", "Arthur", "Leila", "Simon",
    "Eliza", "Grant", "Maya", "Lucas", "Roman", "Chloe", "Peter", "Audrey",
    "Henry", "Diana", "Oscar", "Grace", "Isaac", "Hazel", "Alice", "Ethan",
    "Miriam", "Colin", "Daria", "Bram", "Lydia", "Theo", "Freya", "Jonas",
    "Vera", "Milo", "Sora", "Kieran", "Amina", "Rowan", "Cedric", "Rhea",
    "Nolan", "Talia", "Hugo", "Maren", "Silas", "Yara", "Emil", "Cora",
    "Gavin", "Anya", "Damon", "Linnea", "Tobias", "Zora", "Elias", "Petra",
)

# (singular_noun, plural_noun, article_sg) — crisp, natural, distinct everyday groups
GROUPS = (
    ("baker", "bakers", "a baker"),
    ("violinist", "violinists", "a violinist"),
    ("hiker", "hikers", "a hiker"),
    ("astronomer", "astronomers", "an astronomer"),
    ("gardener", "gardeners", "a gardener"),
    ("swimmer", "swimmers", "a swimmer"),
    ("architect", "architects", "an architect"),
    ("sculptor", "sculptors", "a sculptor"),
    ("botanist", "botanists", "a botanist"),
    ("linguist", "linguists", "a linguist"),
    ("potter", "potters", "a potter"),
    ("cyclist", "cyclists", "a cyclist"),
    ("painter", "painters", "a painter"),
    ("geologist", "geologists", "a geologist"),
    ("watchmaker", "watchmakers", "a watchmaker"),
    ("beekeeper", "beekeepers", "a beekeeper"),
    ("librarian", "librarians", "a librarian"),
    ("photographer", "photographers", "a photographer"),
    ("navigator", "navigators", "a navigator"),
    ("calligrapher", "calligraphers", "a calligrapher"),
    ("carpenter", "carpenters", "a carpenter"),
    ("cellist", "cellists", "a cellist"),
    ("flutist", "flutists", "a flutist"),
    ("rower", "rowers", "a rower"),
    ("skater", "skaters", "a skater"),
    ("archer", "archers", "an archer"),
    ("weaver", "weavers", "a weaver"),
    ("tailor", "tailors", "a tailor"),
    ("florist", "florists", "a florist"),
    ("glassblower", "glassblowers", "a glassblower"),
    ("cartographer", "cartographers", "a cartographer"),
    ("historian", "historians", "a historian"),
    ("chemist", "chemists", "a chemist"),
    ("physicist", "physicists", "a physicist"),
    ("biologist", "biologists", "a biologist"),
    ("mathematician", "mathematicians", "a mathematician"),
    ("meteorologist", "meteorologists", "a meteorologist"),
    ("archeologist", "archeologists", "an archeologist"),
    ("ornithologist", "ornithologists", "an ornithologist"),
    ("pianist", "pianists", "a pianist"),
    ("drummer", "drummers", "a drummer"),
    ("singer", "singers", "a singer"),
    ("poet", "poets", "a poet"),
    ("novelist", "novelists", "a novelist"),
    ("essayist", "essayists", "an essayist"),
    ("journalist", "journalists", "a journalist"),
    ("editor", "editors", "an editor"),
    ("translator", "translators", "a translator"),
    ("mentor", "mentors", "a mentor"),
    ("volunteer", "volunteers", "a volunteer"),
    ("climber", "climbers", "a climber"),
    ("diver", "divers", "a diver"),
    ("sailor", "sailors", "a sailor"),
    ("pilot", "pilots", "a pilot"),
    ("mechanic", "mechanics", "a mechanic"),
    ("electrician", "electricians", "an electrician"),
    ("blacksmith", "blacksmiths", "a blacksmith"),
    ("jeweler", "jewelers", "a jeweler"),
    ("bookbinder", "bookbinders", "a bookbinder"),
    ("woodcarver", "woodcarvers", "a woodcarver"),
    ("engraver", "engravers", "an engraver"),
    ("printmaker", "printmakers", "a printmaker"),
    ("ceramist", "ceramists", "a ceramist"),
    ("origamist", "origamists", "an origamist"),
    ("runner", "runners", "a runner"),
    ("fencer", "fencers", "a fencer"),
    ("juggler", "jugglers", "a juggler"),
    ("magician", "magicians", "a magician"),
    ("collector", "collectors", "a collector"),
    ("curator", "curators", "a curator"),
    ("archivist", "archivists", "an archivist"),
    ("naturalist", "naturalists", "a naturalist"),
    ("forester", "foresters", "a forester"),
    ("surveyor", "surveyors", "a surveyor"),
    ("diplomat", "diplomats", "a diplomat"),
    ("auditor", "auditors", "an auditor"),
    ("pharmacist", "pharmacists", "a pharmacist"),
    ("optician", "opticians", "an optician"),
    ("dentist", "dentists", "a dentist"),
    ("veterinarian", "veterinarians", "a veterinarian"),
)

# (verb_sg, verb_pl, neg_sg) — crisp predicate phrases for richer FOL variety (54 predicates in M25-02)
VERBS = (
    ("speaks French", "speak French", "does not speak French"),
    ("plays chess", "play chess", "does not play chess"),
    ("drinks green tea", "drink green tea", "does not drink green tea"),
    ("reads maps", "read maps", "does not read maps"),
    ("sketches landscapes", "sketch landscapes", "does not sketch landscapes"),
    ("wakes before dawn", "wake before dawn", "does not wake before dawn"),
    ("keeps a journal", "keep a journal", "does not keep a journal"),
    ("collects stamps", "collect stamps", "does not collect stamps"),
    ("rides a bicycle", "ride a bicycle", "does not ride a bicycle"),
    ("studies stars", "study stars", "does not study stars"),
    ("bakes sourdough", "bake sourdough", "does not bake sourdough"),
    ("plays the cello", "play the cello", "does not play the cello"),
    ("swims laps", "swim laps", "does not swim laps"),
    ("grows herbs", "grow herbs", "does not grow herbs"),
    ("solves crosswords", "solve crosswords", "does not solve crosswords"),
    ("writes letters", "write letters", "does not write letters"),
    ("visits museums", "visit museums", "does not visit museums"),
    ("repairs clocks", "repair clocks", "does not repair clocks"),
    ("folds origami", "fold origami", "does not fold origami"),
    ("paints watercolors", "paint watercolors", "does not paint watercolors"),
    ("hikes mountain trails", "hike mountain trails", "does not hike mountain trails"),
    ("tends beehives", "tend beehives", "does not tend beehives"),
    ("carves cedar", "carve cedar", "does not carve cedar"),
    ("sings in a choir", "sing in a choir", "does not sing in a choir"),
    ("plays violin", "play violin", "does not play violin"),
    ("roasts coffee", "roast coffee", "does not roast coffee"),
    ("builds model ships", "build model ships", "does not build model ships"),
    ("reads history books", "read history books", "does not read history books"),
    ("teaches geometry", "teach geometry", "does not teach geometry"),
    ("rows on the lake", "row on the lake", "does not row on the lake"),
    ("collects fossils", "collect fossils", "does not collect fossils"),
    ("writes poetry", "write poetry", "does not write poetry"),
    ("knits sweaters", "knit sweaters", "does not knit sweaters"),
    ("sails in summer", "sail in summer", "does not sail in summer"),
    ("plays tennis", "play tennis", "does not play tennis"),
    ("tunes pianos", "tune pianos", "does not tune pianos"),
    ("brews herbal tea", "brew herbal tea", "does not brew herbal tea"),
    ("studies botany", "study botany", "does not study botany"),
    ("skates on ice", "skate on ice", "does not skate on ice"),
    ("speaks Spanish", "speak Spanish", "does not speak Spanish"),
    ("watches birds", "watch birds", "does not watch birds"),
    ("runs marathons", "run marathons", "does not run marathons"),
    ("crafts pottery", "craft pottery", "does not craft pottery"),
    ("restores old books", "restore old books", "does not restore old books"),
    ("plays badminton", "play badminton", "does not play badminton"),
    ("draws botanical sketches", "draw botanical sketches", "does not draw botanical sketches"),
    ("attends evening lectures", "attend evening lectures", "does not attend evening lectures"),
    ("volunteers at the library", "volunteer at the library", "does not volunteer at the library"),
    ("collects rare coins", "collect rare coins", "does not collect rare coins"),
    ("studies weather patterns", "study weather patterns", "does not study weather patterns"),
    ("makes wooden flutes", "make wooden flutes", "does not make wooden flutes"),
    ("grows orchids", "grow orchids", "does not grow orchids"),
    ("speaks Italian", "speak Italian", "does not speak Italian"),
    ("plays bridge", "play bridge", "does not play bridge"),
)

STEMS = (
    "Based on the premises above, is the following conclusion True, False, or Uncertain?",
    "Given these premises, is the conclusion True, False, or Uncertain?",
    "Determine whether the conclusion is True, False, or Uncertain based only on the premises.",
    "Using only the premises above, classify the conclusion as True, False, or Uncertain.",
    "Based strictly on the given statements, is the conclusion True, False, or Uncertain?",
    "Decide if the following claim is True, False, or Uncertain from the facts above.",
    "From the premises alone, does the conclusion follow (True), contradict them (False), or remain undetermined (Uncertain)?",
    "Assuming the premises are true, judge whether the conclusion is True, False, or Uncertain.",
    "Evaluate the conclusion below as True, False, or Uncertain using only the stated rules and facts.",
    "Is the conclusion below True, False, or Uncertain given nothing beyond these premises?",
    "Read the premises carefully. Is the conclusion True, False, or Uncertain?",
    "Under open-world reasoning from the premises above, is the conclusion True, False, or Uncertain?",
)


# ---------------------------------------------------------------------------
# Exhaustive finite-model semantic verifier (guarantees 100% logical soundness)
# ---------------------------------------------------------------------------

def verify_individual_sat(n_preds: int, prop_constraints, conclusion_fn) -> str:
    """Exhaustively check all 2^n_preds boolean assignments for the target individual.
    `prop_constraints`: list of callables `fn(bits) -> bool` that must hold for the individual.
    `conclusion_fn`: callable `fn(bits) -> bool` for the conclusion.
    Returns 'True', 'False', 'Uncertain', or 'UNSAT'."""
    saw_t = False
    saw_f = False
    for bits in itertools.product((False, True), repeat=n_preds):
        if all(fn(bits) for fn in prop_constraints):
            if conclusion_fn(bits):
                saw_t = True
            else:
                saw_f = True
            if saw_t and saw_f:
                return "Uncertain"
    if not (saw_t or saw_f):
        return "UNSAT"
    return "True" if saw_t else "False"


def verify_syllogism_sat(n_preds: int, univ_constraints, exist_constraints, concl_kind: str, concl_fn) -> str:
    """Verify quantified syllogisms over nonempty subset-presence models (Venn-region power set).
    A Venn diagram over `n_preds` predicates has `R = 2^n_preds` regions. Each region is either
    empty or non-empty. Universal constraints forbid specific regions; existential constraints
    require at least one region in a set to be non-empty.
    - `concl_kind == 'all'`: conclusion holds iff every allowed region satisfies `concl_fn(bits)`.
    - `concl_kind == 'some'`: conclusion holds iff some non-empty region satisfies `concl_fn(bits)`.
    - `concl_kind == 'no'`: conclusion holds iff no non-empty region satisfies `concl_fn(bits)`.
    Exact over ALL finite and infinite models (monadic FOL decidability)!"""
    allowed = [
        bits for bits in itertools.product((False, True), repeat=n_preds)
        if all(fn(bits) for fn in univ_constraints)
    ]
    if not allowed:
        return "UNSAT"
    # Enumerate all subsets of `allowed` regions that satisfy every existential constraint (non-empty domain)
    # For n_preds <= 3, len(allowed) <= 8 -> at most 255 non-empty Venn configurations (instant!)
    saw_t = False
    saw_f = False
    R = len(allowed)
    for mask in range(1, 1 << R):
        present = [allowed[i] for i in range(R) if (mask >> i) & 1]
        if not all(any(ef(b) for b in present) for ef in exist_constraints):
            continue
        if concl_kind == "all":
            val = all(concl_fn(b) for b in present)
        elif concl_kind == "some":
            val = any(concl_fn(b) for b in present)
        elif concl_kind == "no":
            val = not any(concl_fn(b) for b in present)
        else:
            raise ValueError(concl_kind)
        if val:
            saw_t = True
        else:
            saw_f = True
        if saw_t and saw_f:
            return "Uncertain"
    if not (saw_t or saw_f):
        return "UNSAT"
    return "True" if saw_t else "False"


# ---------------------------------------------------------------------------
# Predicate wording helper
# ---------------------------------------------------------------------------

def _pred_pool(r: random.Random, k: int):
    """Pick `k` distinct predicate specs, mixing group nouns and verb phrases."""
    n_g = min(k, r.randint(max(1, k - 1), k))
    n_v = k - n_g
    gs = r.sample(GROUPS, n_g)
    vs = r.sample(VERBS, n_v) if n_v > 0 else []
    out = []
    for sg, pl, art in gs:
        out.append(("g", sg, pl, art))
    for vsg, vpl, vneg in vs:
        out.append(("v", vsg, vpl, vneg))
    r.shuffle(out)
    return out


def _is_pos(name: str, p) -> str:
    if p[0] == "g":
        return f"{name} is {p[3]}"
    return f"{name} {p[1]}"


def _is_neg(name: str, p) -> str:
    if p[0] == "g":
        return f"{name} is not {p[3]}"
    return f"{name} {p[3]}"


def _all_imp(r: random.Random, p1, p2) -> str:
    if p1[0] == "g" and p2[0] == "g":
        return r.choice((
            f"All {p1[2]} are {p2[2]}.",
            f"Every {p1[1]} is {p2[3]}.",
            f"Anyone who is {p1[3]} is also {p2[3]}.",
        ))
    if p1[0] == "g" and p2[0] == "v":
        return r.choice((
            f"All {p1[2]} {p2[2]}.",
            f"Every {p1[1]} {p2[1]}.",
            f"Anyone who is {p1[3]} {p2[1]}.",
        ))
    if p1[0] == "v" and p2[0] == "g":
        return r.choice((
            f"Anyone who {p1[1]} is {p2[3]}.",
            f"Everyone who {p1[1]} is {p2[3]}.",
        ))
    return r.choice((
        f"Anyone who {p1[1]} also {p2[1]}.",
        f"Everyone who {p1[1]} {p2[1]}.",
    ))


def _no_imp(r: random.Random, p1, p2) -> str:
    if p1[0] == "g" and p2[0] == "g":
        return r.choice((
            f"No {p1[1]} is {p2[3]}.",
            f"None of the {p1[2]} are {p2[2]}.",
            f"No one who is {p1[3]} is {p2[3]}.",
        ))
    if p1[0] == "g" and p2[0] == "v":
        return r.choice((
            f"No {p1[1]} {p2[1]}.",
            f"None of the {p1[2]} {p2[2]}.",
        ))
    if p1[0] == "v" and p2[0] == "g":
        return f"No one who {p1[1]} is {p2[3]}."
    return f"No one who {p1[1]} {p2[1]}."


def _short_lbl(p) -> str:
    return p[3] if p[0] == "g" else f"someone who {p[1]}"


def _format_prompt(r: random.Random, premises: list[str], conclusion: str) -> str:
    if r.random() < 0.70:
        prem_s = "\n".join(premises)
        return f"Premises:\n{prem_s}\n\n{r.choice(STEMS)}\nConclusion: {conclusion}"
    prem_s = " ".join(premises)
    return f"{prem_s}\n\n{r.choice(STEMS)}\nConclusion: {conclusion}"


# ---------------------------------------------------------------------------
# 8 Logic Family Generators (each returns `(prompt, think, label, family)`)
# ---------------------------------------------------------------------------

def _fam_universal_chain(r: random.Random, want: str):
    """Family 1: 2-3 hop universal chain + converse fallacy."""
    name = r.choice(NAMES)
    hops = r.choice((2, 3))
    ps = _pred_pool(r, hops + 1)
    if want == "True":
        prems = [_all_imp(r, ps[i], ps[i + 1]) for i in range(hops)]
        prems.append(f"{_is_pos(name, ps[0])}.")
        r.shuffle(prems)
        concl = f"{_is_pos(name, ps[hops])}."
        cs = [lambda b, i=i: (not b[i]) or b[i + 1] for i in range(hops)] + [lambda b: b[0]]
        assert verify_individual_sat(hops + 1, cs, lambda b: b[hops]) == "True"
        chain_s = "; ".join(
            f"since {_is_pos(name, ps[i])}, {_is_pos(name, ps[i + 1])}" for i in range(hops)
        )
        think = f"We know {_is_pos(name, ps[0])}. Applying the universal rules in order: {chain_s}. Therefore the conclusion is True."
        return _format_prompt(r, prems, concl), think, "True", "univ_chain"

    if want == "False":
        # Chain ps[0] -> ... -> ps[hops-1], and NO ps[hops-1] is ps[hops]
        prems = [_all_imp(r, ps[i], ps[i + 1]) for i in range(hops - 1)]
        prems.append(_no_imp(r, ps[hops - 1], ps[hops]))
        prems.append(f"{_is_pos(name, ps[0])}.")
        r.shuffle(prems)
        concl = f"{_is_pos(name, ps[hops])}."
        cs = (
            [lambda b, i=i: (not b[i]) or b[i + 1] for i in range(hops - 1)]
            + [lambda b: not (b[hops - 1] and b[hops]), lambda b: b[0]]
        )
        assert verify_individual_sat(hops + 1, cs, lambda b: b[hops]) == "False"
        chain_s = "; ".join(
            f"from {_is_pos(name, ps[i])}, {_is_pos(name, ps[i + 1])}" for i in range(hops - 1)
        )
        think = (
            f"We know {_is_pos(name, ps[0])}. Following the rules: {chain_s}. "
            f"Since no {_short_lbl(ps[hops - 1])} can be {_short_lbl(ps[hops])}, {_is_neg(name, ps[hops])}. "
            f"That directly contradicts the conclusion, so False."
        )
        return _format_prompt(r, prems, concl), think, "False", "univ_chain"

    # Uncertain: Converse fallacy (All A are B; All B are C; X is C -> X is A?)
    prems = [_all_imp(r, ps[i], ps[i + 1]) for i in range(hops)]
    prems.append(f"{_is_pos(name, ps[hops])}.")
    r.shuffle(prems)
    concl = f"{_is_pos(name, ps[0])}."
    cs = [lambda b, i=i: (not b[i]) or b[i + 1] for i in range(hops)] + [lambda b: b[hops]]
    assert verify_individual_sat(hops + 1, cs, lambda b: b[0]) == "Uncertain"
    think = (
        f"We know {_is_pos(name, ps[hops])}, and the rules only go forward from {_short_lbl(ps[0])} to {_short_lbl(ps[hops])}. "
        f"Reversing a universal rule is a converse fallacy: {name} could be {_short_lbl(ps[hops])} without being {_short_lbl(ps[0])}, "
        f"or could also be {_short_lbl(ps[0])}. Both cases fit the premises, so Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "univ_chain"


def _fam_contrapositive(r: random.Random, want: str):
    """Family 2: Contraposition (True/False) & Inverse fallacy / denying the antecedent (Uncertain)."""
    name = r.choice(NAMES)
    hops = r.choice((1, 2))
    ps = _pred_pool(r, hops + 1)
    prems = [_all_imp(r, ps[i], ps[i + 1]) for i in range(hops)]
    cs = [lambda b, i=i: (not b[i]) or b[i + 1] for i in range(hops)]

    if want == "True":
        prems.append(f"{_is_neg(name, ps[hops])}.")
        r.shuffle(prems)
        concl = f"{_is_neg(name, ps[0])}."
        cs.append(lambda b: not b[hops])
        assert verify_individual_sat(hops + 1, cs, lambda b: not b[0]) == "True"
        if hops == 1:
            think = (
                f"Every {_short_lbl(ps[0])} is {_short_lbl(ps[1])}, so by contraposition anyone who is not {_short_lbl(ps[1])} cannot be {_short_lbl(ps[0])}. "
                f"Since {_is_neg(name, ps[1])}, it follows that {_is_neg(name, ps[0])}. So True."
            )
        else:
            think = (
                f"Starting from {_is_neg(name, ps[2])}: by contraposition, {_is_neg(name, ps[1])}, "
                f"and applying contraposition again gives {_is_neg(name, ps[0])}. The conclusion holds, so True."
            )
        return _format_prompt(r, prems, concl), think, "True", "contrapositive"

    if want == "False":
        prems.append(f"{_is_neg(name, ps[hops])}.")
        r.shuffle(prems)
        concl = f"{_is_pos(name, ps[0])}."
        cs.append(lambda b: not b[hops])
        assert verify_individual_sat(hops + 1, cs, lambda b: b[0]) == "False"
        think = (
            f"If {_is_pos(name, ps[0])}, then following the rules would force {_is_pos(name, ps[hops])}. "
            f"We are told {_is_neg(name, ps[hops])}, so by contraposition {_is_neg(name, ps[0])}. "
            f"This contradicts the conclusion, so False."
        )
        return _format_prompt(r, prems, concl), think, "False", "contrapositive"

    # Uncertain: Denying the antecedent / inverse fallacy (All A are B; X is not A -> X is not B?)
    prems.append(f"{_is_neg(name, ps[0])}.")
    r.shuffle(prems)
    ask_neg = r.random() < 0.65
    concl = f"{_is_neg(name, ps[hops])}." if ask_neg else f"{_is_pos(name, ps[hops])}."
    cs.append(lambda b: not b[0])
    assert verify_individual_sat(hops + 1, cs, (lambda b: not b[hops]) if ask_neg else (lambda b: b[hops])) == "Uncertain"
    think = (
        f"We only know {_is_neg(name, ps[0])}. The rules tell us what happens when someone is {_short_lbl(ps[0])}, "
        f"not when they are not (denying the antecedent is invalid). {name} could still be {_short_lbl(ps[hops])} or not. "
        f"Both models satisfy the premises, so Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "contrapositive"


def _fam_disjunction(r: random.Random, want: str):
    """Family 3: Disjunctive syllogism & inclusive-OR counterexample."""
    name = r.choice(NAMES)
    pA, pB, pC = _pred_pool(r, 3)
    # Rule: Everyone who is A is either B or C (inclusive OR: B or C or both)
    if pA[0] == "g":
        rule = f"Every {pA[1]} is either {_short_lbl(pB)} or {_short_lbl(pC)}."
    else:
        rule = f"Anyone who {pA[1]} is either {_short_lbl(pB)} or {_short_lbl(pC)}."
    cs = [lambda b: (not b[0]) or b[1] or b[2], lambda b: b[0]]

    if want == "True":
        prems = [rule, f"{_is_pos(name, pA)}.", f"{_is_neg(name, pB)}."]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pC)}."
        cs.append(lambda b: not b[1])
        assert verify_individual_sat(3, cs, lambda b: b[2]) == "True"
        think = (
            f"Since {_is_pos(name, pA)}, {name} must be at least one of {_short_lbl(pB)} or {_short_lbl(pC)}. "
            f"We are told {_is_neg(name, pB)}, which eliminates the first option, forcing {_is_pos(name, pC)}. So True."
        )
        return _format_prompt(r, prems, concl), think, "True", "disjunction"

    if want == "False":
        prems = [rule, f"{_is_pos(name, pA)}.", f"{_is_neg(name, pB)}."]
        r.shuffle(prems)
        concl = f"{_is_neg(name, pC)}."
        cs.append(lambda b: not b[1])
        assert verify_individual_sat(3, cs, lambda b: not b[2]) == "False"
        think = (
            f"Because {_is_pos(name, pA)}, {name} must satisfy the disjunction ({_short_lbl(pB)} or {_short_lbl(pC)}). "
            f"Since {_is_neg(name, pB)}, {name} must be {_short_lbl(pC)}, which contradicts {_is_neg(name, pC)}. So False."
        )
        return _format_prompt(r, prems, concl), think, "False", "disjunction"

    # Uncertain: Inclusive OR (X is A and X is B -> X is not C? Could be BOTH B and C!)
    prems = [rule, f"{_is_pos(name, pA)}.", f"{_is_pos(name, pB)}."]
    r.shuffle(prems)
    ask_neg = r.random() < 0.65
    concl = f"{_is_neg(name, pC)}." if ask_neg else f"{_is_pos(name, pC)}."
    cs.append(lambda b: b[1])
    assert verify_individual_sat(3, cs, (lambda b: not b[2]) if ask_neg else (lambda b: b[2])) == "Uncertain"
    think = (
        f"Because {_is_pos(name, pA)} and {_is_pos(name, pB)}, the disjunction is already satisfied. "
        f"Nothing rules out {name} also being {_short_lbl(pC)}, and nothing requires it either. "
        f"Since both cases are possible, Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "disjunction"


def _fam_conjunction_demorgan(r: random.Random, want: str):
    """Family 4: Conjunctive rules (`A and B -> C`), missing-premise Uncertain, & De Morgan contraposition."""
    name = r.choice(NAMES)
    pA, pB, pC = _pred_pool(r, 3)
    a_cond = f"is {pA[3]}" if pA[0] == "g" else pA[1]
    b_cond = f"is {pB[3]}" if pB[0] == "g" else pB[1]
    c_pos = f"is {pC[3]}" if pC[0] == "g" else pC[1]
    c_neg = f"is not {pC[3]}" if pC[0] == "g" else pC[3]

    if want == "True":
        if r.random() < 0.55:
            rule = f"Anyone who {a_cond} and {b_cond} also {c_pos}."
            prems = [rule, f"{_is_pos(name, pA)}.", f"{_is_pos(name, pB)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pC)}."
            cs = [lambda b: (not (b[0] and b[1])) or b[2], lambda b: b[0], lambda b: b[1]]
            assert verify_individual_sat(3, cs, lambda b: b[2]) == "True"
            think = (
                f"Both conditions of the rule hold for {name}: {_is_pos(name, pA)} and {_is_pos(name, pB)}. "
                f"Therefore the rule fires and {_is_pos(name, pC)}. So True."
            )
        else:
            # De Morgan contrapositive: All A are both B and C; X is not B -> X is not A!
            rule = f"Anyone who {a_cond} both {b_cond} and {c_pos}."
            prems = [rule, f"{_is_neg(name, pB)}."]
            r.shuffle(prems)
            concl = f"{_is_neg(name, pA)}."
            cs = [lambda b: (not b[0]) or (b[1] and b[2]), lambda b: not b[1]]
            assert verify_individual_sat(3, cs, lambda b: not b[0]) == "True"
            think = (
                f"Being {_short_lbl(pA)} requires both {_short_lbl(pB)} and {_short_lbl(pC)}. "
                f"Since {_is_neg(name, pB)}, {name} fails one required condition, so {_is_neg(name, pA)}. So True."
            )
        return _format_prompt(r, prems, concl), think, "True", "conjunction"

    if want == "False":
        if r.random() < 0.55:
            rule = f"No one who {a_cond} and {b_cond} {c_pos}."
            prems = [rule, f"{_is_pos(name, pA)}.", f"{_is_pos(name, pB)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pC)}."
            cs = [lambda b: not (b[0] and b[1] and b[2]), lambda b: b[0], lambda b: b[1]]
            assert verify_individual_sat(3, cs, lambda b: b[2]) == "False"
            think = (
                f"We know {_is_pos(name, pA)} and {_is_pos(name, pB)}, so both premises of the prohibition hold. "
                f"That forces {_is_neg(name, pC)}, which contradicts the conclusion. So False."
            )
        else:
            # If A and B then C; X is A and X is not C -> X is B is False!
            rule = f"Anyone who {a_cond} and {b_cond} {c_pos}."
            prems = [rule, f"{_is_pos(name, pA)}.", f"{_is_neg(name, pC)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pB)}."
            cs = [lambda b: (not (b[0] and b[1])) or b[2], lambda b: b[0], lambda b: not b[2]]
            assert verify_individual_sat(3, cs, lambda b: b[1]) == "False"
            think = (
                f"If {_is_pos(name, pB)} were also true alongside {_is_pos(name, pA)}, the rule would force {_is_pos(name, pC)}. "
                f"Since {_is_neg(name, pC)}, {name} cannot be {_short_lbl(pB)}. So False."
            )
        return _format_prompt(r, prems, concl), think, "False", "conjunction"

    # Uncertain: Missing second premise of conjunctive rule (`A and B -> C`, only know `X is A`)
    rule = f"Anyone who {a_cond} and {b_cond} {c_pos}."
    prems = [rule, f"{_is_pos(name, pA)}."]
    r.shuffle(prems)
    concl = f"{_is_pos(name, pC)}."
    cs = [lambda b: (not (b[0] and b[1])) or b[2], lambda b: b[0]]
    assert verify_individual_sat(3, cs, lambda b: b[2]) == "Uncertain"
    think = (
        f"The rule requires both {_short_lbl(pA)} and {_short_lbl(pB)}. We know {_is_pos(name, pA)}, "
        f"but we have no information about whether {name} {b_cond}. "
        f"So {name} might or might not {c_pos}, which makes the conclusion Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "conjunction"


def _fam_syllogism(r: random.Random, want: str):
    """Family 5: Quantified existential + universal syllogisms & undistributed middle (Venn-verified!)."""
    gA, gB, gC = r.sample(GROUPS, 3)
    if want == "True":
        if r.random() < 0.55:
            # Darii: Some A are B. All B are C. -> Some A are C.
            prems = [f"Some {gA[1]} are {gB[1]}.", f"All {gB[1]} are {gC[1]}."]
            r.shuffle(prems)
            concl = f"Some {gA[1]} are {gC[1]}."
            assert verify_syllogism_sat(
                3, [lambda b: (not b[1]) or b[2]], [lambda b: b[0] and b[1]], "some", lambda b: b[0] and b[2]
            ) == "True"
            think = (
                f"There exists at least one person who is both {gA[2]} and {gB[2]}. "
                f"Because every {gB[0]} is also {gC[2]}, that same person is both {gA[2]} and {gC[2]}. "
                f"Thus some {gA[1]} are {gC[1]}, so True."
            )
        else:
            # Celarent: All A are B. No B is C. -> No A is C.
            prems = [f"All {gA[1]} are {gB[1]}.", f"No {gB[0]} is {gC[2]}."]
            r.shuffle(prems)
            concl = f"No {gA[0]} is {gC[2]}."
            assert verify_syllogism_sat(
                3,
                [lambda b: (not b[0]) or b[1], lambda b: not (b[1] and b[2])],
                [],
                "no",
                lambda b: b[0] and b[2],
            ) == "True"
            think = (
                f"Every {gA[0]} belongs to the {gB[1]}, and no {gB[0]} can be {gC[2]}. "
                f"Therefore no {gA[0]} can be {gC[2]}. So True."
            )
        return _format_prompt(r, prems, concl), think, "True", "syllogism"

    if want == "False":
        # Some A are B. No B is C. -> All A are C [False, because the witness A-and-B cannot be C!]
        prems = [f"Some {gA[1]} are {gB[1]}.", f"No {gB[0]} is {gC[2]}."]
        r.shuffle(prems)
        concl = f"All {gA[1]} are {gC[1]}."
        assert verify_syllogism_sat(
            3,
            [lambda b: not (b[1] and b[2])],
            [lambda b: b[0] and b[1]],
            "all",
            lambda b: (not b[0]) or b[2],
        ) == "False"
        think = (
            f"At least one {gA[0]} is {gB[2]}. Because no {gB[0]} is {gC[2]}, that {gA[0]} is not {gC[2]}. "
            f"That provides a direct counterexample to 'All {gA[1]} are {gC[1]}', so False."
        )
        return _format_prompt(r, prems, concl), think, "False", "syllogism"

    # Uncertain: Undistributed middle (`All A are B; All C are B -> Some A are C?`) OR double-some (`Some A are B; Some B are C -> Some A are C?`)
    if r.random() < 0.55:
        prems = [f"All {gA[1]} are {gB[1]}.", f"All {gC[1]} are {gB[1]}."]
        r.shuffle(prems)
        concl = f"Some {gA[1]} are {gC[1]}."
        assert verify_syllogism_sat(
            3,
            [lambda b: (not b[0]) or b[1], lambda b: (not b[2]) or b[1]],
            [],
            "some",
            lambda b: b[0] and b[2],
        ) == "Uncertain"
        think = (
            f"Both {gA[1]} and {gC[1]} are subsets of {gB[1]}, but two subsets of the same group might overlap or be completely disjoint "
            f"(undistributed middle). Neither overlap nor disjointness is forced, so Uncertain."
        )
    else:
        prems = [f"Some {gA[1]} are {gB[1]}.", f"Some {gB[1]} are {gC[1]}."]
        r.shuffle(prems)
        concl = f"Some {gA[1]} are {gC[1]}."
        assert verify_syllogism_sat(
            3,
            [],
            [lambda b: b[0] and b[1], lambda b: b[1] and b[2]],
            "some",
            lambda b: b[0] and b[2],
        ) == "Uncertain"
        think = (
            f"The {gB[1]} who are {gA[1]} might be completely different individuals from the {gB[1]} who are {gC[1]}, "
            f"or they could be the same individuals. Both models satisfy the premises, so Uncertain."
        )
    return _format_prompt(r, prems, concl), think, "Uncertain", "syllogism"


def _fam_biconditional(r: random.Random, want: str):
    """Family 6: Biconditional (`if and only if`) + chained negation."""
    name = r.choice(NAMES)
    pA, pB, pC = _pred_pool(r, 3)
    a_c = f"is {pA[3]}" if pA[0] == "g" else pA[1]
    b_c = f"is {pB[3]}" if pB[0] == "g" else pB[1]
    iff_rule = f"Someone {a_c} if and only if they {b_c}."
    cs = [lambda b: b[0] == b[1]]

    if want == "True":
        if r.random() < 0.50:
            # X is not B -> X is not A (valid because of iff!)
            prems = [iff_rule, _all_imp(r, pB, pC), f"{_is_neg(name, pB)}."]
            r.shuffle(prems)
            concl = f"{_is_neg(name, pA)}."
            cs += [lambda b: (not b[1]) or b[2], lambda b: not b[1]]
            assert verify_individual_sat(3, cs, lambda b: not b[0]) == "True"
            think = (
                f"The biconditional means {_short_lbl(pA)} and {_short_lbl(pB)} always have the same truth value. "
                f"Since {_is_neg(name, pB)}, it follows that {_is_neg(name, pA)}. So True."
            )
        else:
            # X is B -> X is A (valid because of iff!)
            prems = [iff_rule, _all_imp(r, pA, pC), f"{_is_pos(name, pB)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pC)}."
            cs += [lambda b: (not b[0]) or b[2], lambda b: b[1]]
            assert verify_individual_sat(3, cs, lambda b: b[2]) == "True"
            think = (
                f"Since {_is_pos(name, pB)}, the 'if and only if' rule gives {_is_pos(name, pA)}. "
                f"Then the second rule implies {_is_pos(name, pC)}. So True."
            )
        return _format_prompt(r, prems, concl), think, "True", "biconditional"

    if want == "False":
        # A iff B; No B is C; X is C -> X is A [False!]
        prems = [iff_rule, _no_imp(r, pB, pC), f"{_is_pos(name, pC)}."]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pA)}."
        cs += [lambda b: not (b[1] and b[2]), lambda b: b[2]]
        assert verify_individual_sat(3, cs, lambda b: b[0]) == "False"
        think = (
            f"We know {_is_pos(name, pC)}, and no {_short_lbl(pB)} can be {_short_lbl(pC)}, so {_is_neg(name, pB)}. "
            f"Because {_short_lbl(pA)} holds if and only if {_short_lbl(pB)} holds, {_is_neg(name, pA)}. "
            f"That contradicts the conclusion, so False."
        )
        return _format_prompt(r, prems, concl), think, "False", "biconditional"

    # Uncertain: A iff B; All B are C; X is C -> X is A? (Still converse on B -> C!)
    prems = [iff_rule, _all_imp(r, pB, pC), f"{_is_pos(name, pC)}."]
    r.shuffle(prems)
    concl = f"{_is_pos(name, pA)}."
    cs += [lambda b: (not b[1]) or b[2], lambda b: b[2]]
    assert verify_individual_sat(3, cs, lambda b: b[0]) == "Uncertain"
    think = (
        f"We know {_is_pos(name, pC)}, and every {_short_lbl(pB)} is {_short_lbl(pC)}, "
        f"but being {_short_lbl(pC)} does not guarantee being {_short_lbl(pB)}. "
        f"So {name} could be neither {_short_lbl(pB)} nor {_short_lbl(pA)}, or could be both. Thus Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "biconditional"


def _fam_multi_entity(r: random.Random, want: str):
    """Family 7: Multi-entity club/membership theory with distractor person `other`."""
    name, other = r.sample(NAMES, 2)
    pA, pB, pC, pD = _pred_pool(r, 4)

    if want == "True":
        prems = [
            _all_imp(r, pA, pB),
            _all_imp(r, pB, pC),
            _no_imp(r, pD, pC),
            f"{_is_pos(name, pA)}.",
            f"{_is_pos(other, pD)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pC)}."
        cs = [
            lambda b: (not b[0]) or b[1],
            lambda b: (not b[1]) or b[2],
            lambda b: not (b[3] and b[2]),
            lambda b: b[0],
        ]
        assert verify_individual_sat(4, cs, lambda b: b[2]) == "True"
        think = (
            f"Focusing on {name} (not {other}): {_is_pos(name, pA)}, which implies {_is_pos(name, pB)}, "
            f"and that implies {_is_pos(name, pC)}. So True."
        )
        return _format_prompt(r, prems, concl), think, "True", "multi_entity"

    if want == "False":
        prems = [
            _all_imp(r, pA, pB),
            _no_imp(r, pB, pC),
            f"{_is_pos(name, pA)}.",
            f"{_is_pos(other, pC)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pC)}."
        cs = [
            lambda b: (not b[0]) or b[1],
            lambda b: not (b[1] and b[2]),
            lambda b: b[0],
        ]
        assert verify_individual_sat(3, cs, lambda b: b[2]) == "False"
        think = (
            f"Careful not to confuse {name} with {other}. For {name}, {_is_pos(name, pA)}, so {_is_pos(name, pB)}. "
            f"Since no {_short_lbl(pB)} is {_short_lbl(pC)}, {_is_neg(name, pC)}, contradicting the conclusion. So False."
        )
        return _format_prompt(r, prems, concl), think, "False", "multi_entity"

    # Uncertain: Fact belongs to `other`, NOT `name`!
    prems = [
        _all_imp(r, pA, pB),
        _all_imp(r, pB, pC),
        f"{_is_pos(other, pA)}.",
        f"{_is_pos(name, pD)}.",
    ]
    r.shuffle(prems)
    concl = f"{_is_pos(name, pC)}."
    cs = [
        lambda b: (not b[0]) or b[1],
        lambda b: (not b[1]) or b[2],
        lambda b: b[3],
    ]
    assert verify_individual_sat(4, cs, lambda b: b[2]) == "Uncertain"
    think = (
        f"The premises tell us {_is_pos(other, pA)} (making {other} {_short_lbl(pC)}), "
        f"whereas for {name} we only know {_is_pos(name, pD)}. "
        f"No rule links {_short_lbl(pD)} to {_short_lbl(pC)}, so {name} could be {_short_lbl(pC)} or not. Thus Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "multi_entity"


def _fam_quantifier_neg(r: random.Random, want: str):
    """Family 8: Quantifier negation (`Not all A are B`, `No A is B`)."""
    gA, gB, gC = r.sample(GROUPS, 3)
    name = r.choice(NAMES)

    if want == "True":
        # No A is B. X is A. -> X is not B.
        prems = [f"No {gA[0]} is {gB[2]}.", f"All {gC[1]} are {gA[1]}.", f"{name} is {gC[2]}."]
        r.shuffle(prems)
        concl = f"{name} is not {gB[2]}."
        cs = [lambda b: not (b[0] and b[1]), lambda b: (not b[2]) or b[0], lambda b: b[2]]
        assert verify_individual_sat(3, cs, lambda b: not b[1]) == "True"
        think = (
            f"Since {name} is {gC[2]} and all {gC[1]} are {gA[1]}, {name} is {gA[2]}. "
            f"Because no {gA[0]} is {gB[2]}, {name} cannot be {gB[2]}. So True."
        )
        return _format_prompt(r, prems, concl), think, "True", "quant_neg"

    if want == "False":
        # Not all A are B. All C are B. -> All A are C [False: the A that is not B cannot be C!]
        prems = [f"Not all {gA[1]} are {gB[1]}.", f"All {gC[1]} are {gB[1]}."]
        r.shuffle(prems)
        concl = f"All {gA[1]} are {gC[1]}."
        assert verify_syllogism_sat(
            3,
            [lambda b: (not b[2]) or b[1]],
            [lambda b: b[0] and (not b[1])],
            "all",
            lambda b: (not b[0]) or b[2],
        ) == "False"
        think = (
            f"'Not all {gA[1]} are {gB[1]}' means at least one {gA[0]} is not {gB[2]}. "
            f"Since every {gC[0]} must be {gB[2]}, that {gA[0]} cannot be {gC[2]}. "
            f"Therefore it is False that all {gA[1]} are {gC[1]}."
        )
        return _format_prompt(r, prems, concl), think, "False", "quant_neg"

    # Uncertain: Not all A are B. X is A. -> X is B? (X could be one of the A's that is B or one that isn't!)
    prems = [f"Not all {gA[1]} are {gB[1]}.", f"{name} is {gA[2]}."]
    r.shuffle(prems)
    ask_neg = r.random() < 0.50
    concl = f"{name} is not {gB[2]}." if ask_neg else f"{name} is {gB[2]}."
    cs = [lambda b: b[0]]
    assert verify_individual_sat(2, cs, (lambda b: not b[1]) if ask_neg else (lambda b: b[1])) == "Uncertain"
    think = (
        f"'Not all {gA[1]} are {gB[1]}' tells us at least one {gA[0]} is not {gB[2]}, "
        f"but some {gA[1]} may still be {gB[1]}. Knowing {name} is {gA[2]} does not tell us which kind {name} is, "
        f"so Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "quant_neg"


def _fam_xor_implication(r: random.Random, want: str):
    """Family 9 (mix24 M24-09): FOLIO-aligned exclusive-OR (`either A or B, not both`) + implication chain."""
    pA, pB, pC, pD = _pred_pool(r, 4)
    name = r.choice(NAMES)
    other = r.choice([n for n in NAMES if n != name])

    if want == "True":
        # Either A or B (not both). All C are A. All B are D. Name is C. -> Name is not B [True]
        prems = [
            f"Everyone who is {_short_lbl(pA)} is not {_short_lbl(pB)}, and everyone is either {_short_lbl(pA)} or {_short_lbl(pB)} (not both).",
            _all_imp(r, pC, pA),
            _all_imp(r, pB, pD),
            f"{_is_pos(name, pC)}.",
            f"{_is_pos(other, pD)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_neg(name, pB)}."
        cs = [
            lambda b: b[0] != b[1],
            lambda b: (not b[2]) or b[0],
            lambda b: (not b[1]) or b[3],
            lambda b: b[2],
        ]
        assert verify_individual_sat(4, cs, lambda b: not b[1]) == "True"
        think = (
            f"Since {_is_pos(name, pC)} and {_short_lbl(pC)} implies {_short_lbl(pA)}, {_is_pos(name, pA)}. "
            f"Because {_short_lbl(pA)} and {_short_lbl(pB)} are mutually exclusive, {_is_neg(name, pB)}. So True."
        )
        return _format_prompt(r, prems, concl), think, "True", "xor_imp"

    if want == "False":
        # Either A or B (not both). All C are A. Name is C. -> Name is both A and B [False] or Name is B [False]
        prems = [
            f"For every member, either they are {_short_lbl(pA)} or {_short_lbl(pB)}, but not both.",
            _all_imp(r, pC, pA),
            _all_imp(r, pB, pD),
            f"{_is_pos(name, pC)}.",
            f"{_is_pos(other, pB)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pB)}."
        cs = [
            lambda b: b[0] != b[1],
            lambda b: (not b[2]) or b[0],
            lambda b: (not b[1]) or b[3],
            lambda b: b[2],
        ]
        assert verify_individual_sat(4, cs, lambda b: b[1]) == "False"
        think = (
            f"From {_is_pos(name, pC)}, {_is_pos(name, pA)}. "
            f"Because no one can be both {_short_lbl(pA)} and {_short_lbl(pB)}, {_is_pos(name, pB)} is False."
        )
        return _format_prompt(r, prems, concl), think, "False", "xor_imp"

    # Uncertain: Either A or B (not both). All B are D. Name is D. -> Name is A [Uncertain: A could also be D!]
    prems = [
        f"Every person in the group is either {_short_lbl(pA)} or {_short_lbl(pB)}, but not both.",
        _all_imp(r, pB, pD),
        _all_imp(r, pC, pA),
        f"{_is_pos(name, pD)}.",
        f"{_is_pos(other, pC)}.",
    ]
    r.shuffle(prems)
    concl = f"{_is_pos(name, pB)}."
    cs = [
        lambda b: b[0] != b[1],
        lambda b: (not b[1]) or b[3],
        lambda b: (not b[2]) or b[0],
        lambda b: b[3],
    ]
    assert verify_individual_sat(4, cs, lambda b: b[1]) == "Uncertain"
    think = (
        f"Knowing {_is_pos(name, pD)} does not force {_is_pos(name, pB)} (converse of {_short_lbl(pB)} implies {_short_lbl(pD)}); "
        f"{name} could be {_short_lbl(pA)} and still be {_short_lbl(pD)}. So Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "xor_imp"


def _fam_club_multiclause(r: random.Random, want: str):
    """Family 10 (mix24 M24-09): FOLIO-aligned 5-6 premise club/membership theory with biconditional + negation."""
    pA, pB, pC, pD = _pred_pool(r, 4)
    name = r.choice(NAMES)
    other = r.choice([n for n in NAMES if n != name])

    if want == "True":
        # A iff B. All B are C. No C is D. Name is not D? Wait: Name is A -> Name is not D [True]
        prems = [
            f"Someone is {_short_lbl(pA)} if and only if they are {_short_lbl(pB)}.",
            _all_imp(r, pB, pC),
            _no_imp(r, pC, pD),
            f"{_is_pos(name, pA)}.",
            f"{_is_pos(other, pD)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_neg(name, pD)}."
        cs = [
            lambda b: b[0] == b[1],
            lambda b: (not b[1]) or b[2],
            lambda b: not (b[2] and b[3]),
            lambda b: b[0],
        ]
        assert verify_individual_sat(4, cs, lambda b: not b[3]) == "True"
        think = (
            f"Since {_is_pos(name, pA)} and {_short_lbl(pA)} iff {_short_lbl(pB)}, {_is_pos(name, pB)}, "
            f"so {_is_pos(name, pC)}. Since no {_short_lbl(pC)} is {_short_lbl(pD)}, {_is_neg(name, pD)}. True."
        )
        return _format_prompt(r, prems, concl), think, "True", "club_multi"

    if want == "False":
        # A iff B. All B are C. No C is D. Name is D. -> Name is A [False via contrapositive!]
        prems = [
            f"Someone is {_short_lbl(pA)} if and only if they are {_short_lbl(pB)}.",
            _all_imp(r, pB, pC),
            _no_imp(r, pC, pD),
            f"{_is_pos(name, pD)}.",
            f"{_is_pos(other, pA)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pA)}."
        cs = [
            lambda b: b[0] == b[1],
            lambda b: (not b[1]) or b[2],
            lambda b: not (b[2] and b[3]),
            lambda b: b[3],
        ]
        assert verify_individual_sat(4, cs, lambda b: b[0]) == "False"
        think = (
            f"Since {_is_pos(name, pD)} and no {_short_lbl(pC)} is {_short_lbl(pD)}, {_is_neg(name, pC)}. "
            f"By contrapositive, {_is_neg(name, pB)}, and by biconditional {_is_neg(name, pA)}. So False."
        )
        return _format_prompt(r, prems, concl), think, "False", "club_multi"

    # Uncertain: A iff B. All B are C. No C is D. Name is not D. -> Name is A [Uncertain!]
    prems = [
        f"Someone is {_short_lbl(pA)} if and only if they are {_short_lbl(pB)}.",
        _all_imp(r, pB, pC),
        _no_imp(r, pC, pD),
        f"{_is_neg(name, pD)}.",
        f"{_is_pos(other, pB)}.",
    ]
    r.shuffle(prems)
    concl = f"{_is_pos(name, pA)}."
    cs = [
        lambda b: b[0] == b[1],
        lambda b: (not b[1]) or b[2],
        lambda b: not (b[2] and b[3]),
        lambda b: not b[3],
    ]
    assert verify_individual_sat(4, cs, lambda b: b[0]) == "Uncertain"
    think = (
        f"Knowing {_is_neg(name, pD)} leaves open whether {_is_pos(name, pC)} or not, "
        f"and even being {_short_lbl(pC)} would not force {_short_lbl(pB)} or {_short_lbl(pA)}. So Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "club_multi"


def _fam_prose_compound(r: random.Random, want: str):
    """Family 11 (mix25 M25-02): FOLIO-style compound connectives (`unless`, `only if`, `neither ... nor`), SAT-verified."""
    pA, pB, pC, pD = _pred_pool(r, 4)
    name = r.choice(NAMES)
    other = r.choice([n for n in NAMES if n != name])
    mode = r.choice(("unless", "only_if", "neither_nor"))

    if mode == "unless":
        # "Unless someone is A, they are B" === (not A) -> B === A or B
        rule1 = f"Unless someone is {_short_lbl(pA)}, they are {_short_lbl(pB)}."
        rule2 = _all_imp(r, pB, pC)
        if want == "True":
            prems = [rule1, rule2, f"{_is_neg(name, pA)}.", f"{_is_pos(other, pA)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pC)}."
            cs = [lambda b: b[0] or b[1], lambda b: (not b[1]) or b[2], lambda b: not b[0]]
            assert verify_individual_sat(3, cs, lambda b: b[2]) == "True"
            think = (
                f"Focus on {name}. 'Unless {_short_lbl(pA)}, {_short_lbl(pB)}' means not {_short_lbl(pA)} forces {_short_lbl(pB)}. "
                f"Since {_is_neg(name, pA)}, {_is_pos(name, pB)}, and the second rule yields {_is_pos(name, pC)}. Verified True."
            )
        elif want == "False":
            prems = [rule1, _no_imp(r, pB, pC), f"{_is_neg(name, pA)}.", f"{_is_pos(other, pC)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pC)}."
            cs = [lambda b: b[0] or b[1], lambda b: not (b[1] and b[2]), lambda b: not b[0]]
            assert verify_individual_sat(3, cs, lambda b: b[2]) == "False"
            think = (
                f"For {name}, {_is_neg(name, pA)}, so the 'unless' rule forces {_is_pos(name, pB)}. "
                f"Because no {_short_lbl(pB)} is {_short_lbl(pC)}, {_is_neg(name, pC)}, contradicting the conclusion. False."
            )
        else:
            # Knowing X is A satisfies 'unless A, B', leaving B (and C) completely open!
            prems = [rule1, rule2, f"{_is_pos(name, pA)}.", f"{_is_neg(other, pA)}."]
            r.shuffle(prems)
            concl = f"{_is_neg(name, pB)}." if r.random() < 0.5 else f"{_is_pos(name, pB)}."
            cs = [lambda b: b[0] or b[1], lambda b: (not b[1]) or b[2], lambda b: b[0]]
            fn_c = (lambda b: not b[1]) if concl.startswith(_is_neg(name, pB)) else (lambda b: b[1])
            assert verify_individual_sat(3, cs, fn_c) == "Uncertain"
            think = (
                f"For {name}, {_is_pos(name, pA)} already satisfies 'unless {_short_lbl(pA)}, {_short_lbl(pB)}'. "
                f"That neither requires nor forbids {_is_pos(name, pB)}; both models satisfy the premises, so Uncertain."
            )
        return _format_prompt(r, prems, concl), think, want, "prose_compound"

    if mode == "only_if":
        # "Someone is A only if they are B" === A -> B (direction matters: B does NOT imply A!)
        rule1 = f"Someone is {_short_lbl(pA)} only if they are {_short_lbl(pB)}."
        rule2 = _all_imp(r, pB, pC)
        if want == "True":
            prems = [rule1, rule2, f"{_is_neg(name, pC)}.", f"{_is_pos(other, pA)}."]
            r.shuffle(prems)
            concl = f"{_is_neg(name, pA)}."
            cs = [lambda b: (not b[0]) or b[1], lambda b: (not b[1]) or b[2], lambda b: not b[2]]
            assert verify_individual_sat(3, cs, lambda b: not b[0]) == "True"
            think = (
                f"'{_short_lbl(pA)} only if {_short_lbl(pB)}' means {_short_lbl(pA)} requires {_short_lbl(pB)}, which requires {_short_lbl(pC)}. "
                f"Since {_is_neg(name, pC)}, by contraposition {_is_neg(name, pB)} and therefore {_is_neg(name, pA)}. True."
            )
        elif want == "False":
            prems = [rule1, rule2, f"{_is_neg(name, pB)}.", f"{_is_pos(other, pB)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pA)}."
            cs = [lambda b: (not b[0]) or b[1], lambda b: (not b[1]) or b[2], lambda b: not b[1]]
            assert verify_individual_sat(3, cs, lambda b: b[0]) == "False"
            think = (
                f"Being {_short_lbl(pA)} is possible only if one is {_short_lbl(pB)}. "
                f"Because {_is_neg(name, pB)}, {name} cannot be {_short_lbl(pA)}. That is a contradiction, so False."
            )
        else:
            # Classic 'only if' converse trap: X is B does NOT prove X is A!
            prems = [rule1, rule2, f"{_is_pos(name, pB)}.", f"{_is_pos(other, pA)}."]
            r.shuffle(prems)
            concl = f"{_is_pos(name, pA)}."
            cs = [lambda b: (not b[0]) or b[1], lambda b: (not b[1]) or b[2], lambda b: b[1]]
            assert verify_individual_sat(3, cs, lambda b: b[0]) == "Uncertain"
            think = (
                f"Careful with 'only if': {_short_lbl(pA)} requires {_short_lbl(pB)}, NOT the reverse. "
                f"Knowing {_is_pos(name, pB)} allows {name} to be {_short_lbl(pA)} or not; both fit, so Uncertain."
            )
        return _format_prompt(r, prems, concl), think, want, "prose_compound"

    # mode == "neither_nor": "Anyone who is A is neither B nor C" === A -> (not B and not C)
    rule1 = f"Anyone who is {_short_lbl(pA)} is neither {_short_lbl(pB)} nor {_short_lbl(pC)}."
    rule2 = _all_imp(r, pD, pA)
    if want == "True":
        prems = [rule1, rule2, f"{_is_pos(name, pD)}.", f"{_is_pos(other, pB)}."]
        r.shuffle(prems)
        concl = f"{_is_neg(name, pC)}."
        cs = [lambda b: (not b[0]) or ((not b[1]) and (not b[2])), lambda b: (not b[3]) or b[0], lambda b: b[3]]
        assert verify_individual_sat(4, cs, lambda b: not b[2]) == "True"
        think = (
            f"For {name}, {_is_pos(name, pD)} gives {_is_pos(name, pA)}. "
            f"By 'neither {_short_lbl(pB)} nor {_short_lbl(pC)}', both are ruled out, so {_is_neg(name, pC)}. True."
        )
    elif want == "False":
        prems = [rule1, rule2, f"{_is_pos(name, pB)}.", f"{_is_pos(other, pD)}."]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pD)}."
        cs = [lambda b: (not b[0]) or ((not b[1]) and (not b[2])), lambda b: (not b[3]) or b[0], lambda b: b[1]]
        assert verify_individual_sat(4, cs, lambda b: b[3]) == "False"
        think = (
            f"If {_is_pos(name, pD)} held, then {_is_pos(name, pA)} would forbid {_short_lbl(pB)}. "
            f"Since {_is_pos(name, pB)}, {name} cannot be {_short_lbl(pA)} or {_short_lbl(pD)}. So False."
        )
    else:
        prems = [rule1, rule2, f"{_is_neg(name, pB)}.", f"{_is_neg(name, pC)}.", f"{_is_pos(other, pA)}."]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pA)}."
        cs = [lambda b: (not b[0]) or ((not b[1]) and (not b[2])), lambda b: (not b[3]) or b[0], lambda b: not b[1], lambda b: not b[2]]
        assert verify_individual_sat(4, cs, lambda b: b[0]) == "Uncertain"
        think = (
            f"Knowing {_is_neg(name, pB)} and {_is_neg(name, pC)} matches the consequence of {_short_lbl(pA)}, "
            f"but does not prove {_is_pos(name, pA)} (converse does not follow). Thus Uncertain."
        )
    return _format_prompt(r, prems, concl), think, want, "prose_compound"


def _fam_owa_derived_set(r: random.Random, want: str):
    """Family 12 (mix25 M25-02): ProofWriter-style 3-entity / 5-rule open-world theory with explicit derived-set
    membership check (kills both cross-entity bleed and rubber-stamp 'that matches, so yes' on unknown!)."""
    pA, pB, pC, pD, pE = _pred_pool(r, 5)
    name, other1, other2 = r.sample(NAMES, 3)

    if want == "True":
        prems = [
            _all_imp(r, pA, pB),
            _all_imp(r, pB, pC),
            _all_imp(r, pD, pE),
            f"{_is_pos(name, pA)}.",
            f"{_is_pos(other1, pD)}.",
            f"{_is_pos(other2, pE)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pC)}."
        cs = [
            lambda b: (not b[0]) or b[1],
            lambda b: (not b[1]) or b[2],
            lambda b: (not b[3]) or b[4],
            lambda b: b[0],
        ]
        assert verify_individual_sat(5, cs, lambda b: b[2]) == "True"
        think = (
            f"Check facts strictly for {name} (ignore {other1} and {other2}). "
            f"Starting facts for {name}: {_short_lbl(pA)}. Firing applicable rules: {_short_lbl(pA)} gives {_short_lbl(pB)}; "
            f"{_short_lbl(pB)} gives {_short_lbl(pC)}. Derived set for {name}: {{{_short_lbl(pA)}, {_short_lbl(pB)}, {_short_lbl(pC)}}}. "
            f"Target ({_short_lbl(pC)}) is in the derived set, so True."
        )
        return _format_prompt(r, prems, concl), think, "True", "owa_derived_set"

    if want == "False":
        prems = [
            _all_imp(r, pA, pB),
            _no_imp(r, pB, pC),
            _all_imp(r, pD, pC),
            f"{_is_pos(name, pA)}.",
            f"{_is_pos(other1, pD)}.",
            f"{_is_pos(other2, pC)}.",
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pC)}."
        cs = [
            lambda b: (not b[0]) or b[1],
            lambda b: not (b[1] and b[2]),
            lambda b: (not b[3]) or b[2],
            lambda b: b[0],
        ]
        assert verify_individual_sat(4, cs, lambda b: b[2]) == "False"
        think = (
            f"Track only {name} (do not transfer facts from {other1} or {other2}). "
            f"Known for {name}: {_short_lbl(pA)}. Rules give {_short_lbl(pB)}, and no {_short_lbl(pB)} can be {_short_lbl(pC)}, "
            f"so derived for {name}: {{{_short_lbl(pA)}, {_short_lbl(pB)}, not {_short_lbl(pC)}}}. "
            f"Target ({_short_lbl(pC)}) is directly contradicted, so False."
        )
        return _format_prompt(r, prems, concl), think, "False", "owa_derived_set"

    # Uncertain: Rich derived set for `name` + `other1` HAS the target predicate `pE`, while `name` does NOT!
    prems = [
        _all_imp(r, pA, pB),
        _all_imp(r, pB, pC),
        _all_imp(r, pD, pE),
        f"{_is_pos(name, pA)}.",
        f"{_is_pos(other1, pD)}.",
        f"{_is_pos(other2, pE)}.",
    ]
    r.shuffle(prems)
    concl = f"{_is_pos(name, pE)}."
    cs = [
        lambda b: (not b[0]) or b[1],
        lambda b: (not b[1]) or b[2],
        lambda b: (not b[3]) or b[4],
        lambda b: b[0],
    ]
    assert verify_individual_sat(5, cs, lambda b: b[4]) == "Uncertain"
    think = (
        f"Check facts strictly for {name} (ignore {other1} and {other2}, who are {_short_lbl(pE)}). "
        f"Known for {name}: {_short_lbl(pA)}. Firing rules for {name} yields {_short_lbl(pB)} and {_short_lbl(pC)}. "
        f"Derived set for {name}: {{{_short_lbl(pA)}, {_short_lbl(pB)}, {_short_lbl(pC)}}}. "
        f"Target ({_short_lbl(pE)}) is NOT in {name}'s derived set and is not contradicted, so under open-world logic it is Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "owa_derived_set"


def _fam_verb_animal_pw(r: random.Random, want: str):
    """Family 13 (mix26 M26-04): ProofWriter-style relational verb/animal theories with explicit premise-by-premise
    antecedent checks (eliminates fake rule-chain hallucinations on verb/animal & unknown)."""
    animals = ("the bear", "the lion", "the rabbit", "the squirrel", "the tiger", "the cow", "the bald eagle", "the cat", "the dog", "the mouse")
    a1, a2, a3 = r.sample(animals, 3)
    v1, v2 = r.sample(("visits", "chases", "sees", "needs", "likes", "eats"), 2)
    adjs = ("green", "kind", "quiet", "cold", "round", "young", "big", "smart", "rough", "nice", "red", "white", "blue")
    j1, j2, j3 = r.sample(adjs, 3)

    # Boolean vars for a1: b0 = (a1 v1 a2), b1 = (a1 is j1), b2 = (a1 v2 a3), b3 = (a1 is j2), b4 = (a1 is j3)
    rule_conj = f"If someone {v1} {a2} and they are {j1} then they {v2} {a3}."
    rule_cons = f"If someone {v2} {a3} then they are {j2}."
    rule_neg = f"If someone is {j3} then they are not {j2}."

    if want == "True":
        prems = [
            rule_conj, rule_cons, rule_neg,
            f"{a1.capitalize()} {v1} {a2}.",
            f"{a1.capitalize()} is {j1}.",
            f"{a2.capitalize()} is {j3}.",
        ]
        r.shuffle(prems)
        concl = f"{a1.capitalize()} is {j2}."
        cs = [
            lambda b: (not (b[0] and b[1])) or b[2],
            lambda b: (not b[2]) or b[3],
            lambda b: (not b[4]) or (not b[3]),
            lambda b: b[0],
            lambda b: b[1],
        ]
        assert verify_individual_sat(5, cs, lambda b: b[3]) == "True"
        think = (
            f"Check {a1} only (ignore {a2}). Known for {a1}: {a1} {v1} {a2}, and {a1} is {j1}. "
            f"Both conditions of the first rule hold, so {a1} {v2} {a3}. "
            f"Then the second rule fires, giving {a1} is {j2}. Verified True."
        )
        return _format_prompt(r, prems, concl), think, "True", "verb_animal_pw"

    if want == "False":
        prems = [
            rule_conj, rule_cons, rule_neg,
            f"{a1.capitalize()} is {j3}.",
            f"{a2.capitalize()} {v1} {a2}.",
            f"{a2.capitalize()} is {j1}.",
        ]
        r.shuffle(prems)
        concl = f"{a1.capitalize()} is {j2}."
        cs = [
            lambda b: (not (b[0] and b[1])) or b[2],
            lambda b: (not b[2]) or b[3],
            lambda b: (not b[4]) or (not b[3]),
            lambda b: b[4],
        ]
        assert verify_individual_sat(5, cs, lambda b: b[3]) == "False"
        think = (
            f"Check {a1} strictly (do not mix up {a2}'s facts with {a1}). "
            f"We know {a1} is {j3}. The rule says anyone who is {j3} is not {j2}, so {a1} is not {j2}. "
            f"That contradicts the conclusion, so False."
        )
        return _format_prompt(r, prems, concl), think, "False", "verb_animal_pw"

    # Uncertain: ONLY ONE half of the 2-premise conjunction holds for a1 (the other half holds for a2!) -> rule CANNOT fire!
    prems = [
        rule_conj, rule_cons, rule_neg,
        f"{a1.capitalize()} {v1} {a2}.",
        f"{a2.capitalize()} is {j1}.",
        f"{a3.capitalize()} is {j2}.",
    ]
    r.shuffle(prems)
    concl = f"{a1.capitalize()} is {j2}."
    cs = [
        lambda b: (not (b[0] and b[1])) or b[2],
        lambda b: (not b[2]) or b[3],
        lambda b: (not b[4]) or (not b[3]),
        lambda b: b[0],
    ]
    assert verify_individual_sat(5, cs, lambda b: b[3]) == "Uncertain"
    think = (
        f"Check every condition for {a1} carefully (do not copy '{j1}' from {a2}). "
        f"We know {a1} {v1} {a2}, but we do NOT know whether {a1} is {j1}. "
        f"Because the second premise is missing, the rule cannot fire, so {a1} being {j2} is neither proved nor disproved. Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "verb_animal_pw"


def _fam_converse_inverse_traps(r: random.Random, want: str):
    """Family 14 (mix26 M26-04): Affirming-the-consequent, denying-the-antecedent, and one-way vs iff fallacy traps."""
    pA, pB, pC = _pred_pool(r, 3)
    name, other = r.sample(NAMES, 2)
    r1 = _all_imp(r, pA, pB)
    r2 = _all_imp(r, pB, pC)

    if want == "True":
        # Valid modus tollens (contrast against denying-the-antecedent!)
        prems = [r1, r2, f"{_is_neg(name, pC)}.", f"{_is_pos(other, pC)}."]
        r.shuffle(prems)
        concl = f"{_is_neg(name, pA)}."
        cs = [lambda b: (not b[0]) or b[1], lambda b: (not b[1]) or b[2], lambda b: not b[2]]
        assert verify_individual_sat(3, cs, lambda b: not b[0]) == "True"
        think = (
            f"Since {_short_lbl(pA)} implies {_short_lbl(pB)} and {_short_lbl(pB)} implies {_short_lbl(pC)}, "
            f"having {_is_neg(name, pC)} rules out {_short_lbl(pB)} and therefore rules out {_short_lbl(pA)} (valid modus tollens). True."
        )
        return _format_prompt(r, prems, concl), think, "True", "converse_inverse_traps"

    if want == "False":
        # Valid contradiction from A -> B -> C + not C while conclusion claims A
        prems = [r1, r2, f"{_is_neg(name, pC)}.", f"{_is_pos(other, pA)}."]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pA)}."
        cs = [lambda b: (not b[0]) or b[1], lambda b: (not b[1]) or b[2], lambda b: not b[2]]
        assert verify_individual_sat(3, cs, lambda b: b[0]) == "False"
        think = (
            f"If {_is_pos(name, pA)}, then {_is_pos(name, pB)} and {_is_pos(name, pC)}. "
            f"We are explicitly given {_is_neg(name, pC)}, which contradicts {_is_pos(name, pA)}. False."
        )
        return _format_prompt(r, prems, concl), think, "False", "converse_inverse_traps"

    # Uncertain: 50% affirming the consequent (C holds, ask A?), 50% denying the antecedent (not A holds, ask not C?)
    if r.random() < 0.5:
        prems = [r1, r2, f"{_is_pos(name, pC)}.", f"{_is_pos(other, pA)}."]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pA)}."
        cs = [lambda b: (not b[0]) or b[1], lambda b: (not b[1]) or b[2], lambda b: b[2]]
        assert verify_individual_sat(3, cs, lambda b: b[0]) == "Uncertain"
        think = (
            f"Beware affirming the consequent: {_short_lbl(pA)} implies {_short_lbl(pC)}, NOT the reverse. "
            f"Knowing {_is_pos(name, pC)} still allows {name} to be {_short_lbl(pA)} or not {_short_lbl(pA)}. Uncertain."
        )
    else:
        prems = [r1, r2, f"{_is_neg(name, pA)}.", f"{_is_pos(other, pB)}."]
        r.shuffle(prems)
        concl = f"{_is_neg(name, pC)}."
        cs = [lambda b: (not b[0]) or b[1], lambda b: (not b[1]) or b[2], lambda b: not b[0]]
        assert verify_individual_sat(3, cs, lambda b: not b[2]) == "Uncertain"
        think = (
            f"Beware denying the antecedent: {_is_neg(name, pA)} does NOT prevent {name} from being {_short_lbl(pC)} for another reason. "
            f"Both {_is_pos(name, pC)} and {_is_neg(name, pC)} are consistent with the premises. Uncertain."
        )
    return _format_prompt(r, prems, concl), think, "Uncertain", "converse_inverse_traps"


def _fam_long_folio_chain(r: random.Random, want: str):
    """Family 15 (mix26 M26-04): Longer 6-8 premise FOLIO-style natural-language paragraphs with distractors."""
    pA, pB, pC, pD, pE, pF = _pred_pool(r, 6)
    name, other1, other2 = r.sample(NAMES, 3)
    dist1 = f"Some {_short_lbl(pE)} people are also {_short_lbl(pF)}."
    dist2 = f"{_is_pos(other1, pE)}."
    dist3 = f"{_is_neg(other2, pF)}."

    if want == "True":
        prems = [
            f"Everyone who is {_short_lbl(pA)} is either {_short_lbl(pB)} or {_short_lbl(pC)}.",
            _all_imp(r, pC, pD),
            f"{_is_pos(name, pA)}.",
            f"{_is_neg(name, pB)}.",
            dist1, dist2, dist3,
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pD)}."
        cs = [
            lambda b: (not b[0]) or b[1] or b[2],
            lambda b: (not b[2]) or b[3],
            lambda b: b[0],
            lambda b: not b[1],
        ]
        assert verify_individual_sat(4, cs, lambda b: b[3]) == "True"
        think = (
            f"Filter to premises about {name}: {_is_pos(name, pA)}, so {name} is either {_short_lbl(pB)} or {_short_lbl(pC)}. "
            f"Since {_is_neg(name, pB)}, {name} must be {_short_lbl(pC)}, which implies {_is_pos(name, pD)}. True."
        )
        return _format_prompt(r, prems, concl), think, "True", "long_folio_chain"

    if want == "False":
        prems = [
            f"Everyone who is {_short_lbl(pA)} is either {_short_lbl(pB)} or {_short_lbl(pC)}.",
            _no_imp(r, pC, pD),
            f"{_is_pos(name, pA)}.",
            f"{_is_neg(name, pB)}.",
            dist1, dist2, dist3,
        ]
        r.shuffle(prems)
        concl = f"{_is_pos(name, pD)}."
        cs = [
            lambda b: (not b[0]) or b[1] or b[2],
            lambda b: not (b[2] and b[3]),
            lambda b: b[0],
            lambda b: not b[1],
        ]
        assert verify_individual_sat(4, cs, lambda b: b[3]) == "False"
        think = (
            f"Filter to {name}: {_is_pos(name, pA)} and {_is_neg(name, pB)} force {_is_pos(name, pC)}. "
            f"Because no {_short_lbl(pC)} is {_short_lbl(pD)}, {_is_neg(name, pD)}, contradicting the conclusion. False."
        )
        return _format_prompt(r, prems, concl), think, "False", "long_folio_chain"

    # Uncertain: disjunction holds (B or C), B is unknown (could be B and not D, or C and D) -> Uncertain!
    prems = [
        f"Everyone who is {_short_lbl(pA)} is either {_short_lbl(pB)} or {_short_lbl(pC)}.",
        _all_imp(r, pC, pD),
        f"{_is_pos(name, pA)}.",
        dist1, dist2, dist3,
    ]
    r.shuffle(prems)
    concl = f"{_is_pos(name, pD)}."
    cs = [
        lambda b: (not b[0]) or b[1] or b[2],
        lambda b: (not b[2]) or b[3],
        lambda b: b[0],
    ]
    assert verify_individual_sat(4, cs, lambda b: b[3]) == "Uncertain"
    think = (
        f"For {name}, {_is_pos(name, pA)} implies {_short_lbl(pB)} or {_short_lbl(pC)}. "
        f"However, we do not know whether {_is_neg(name, pB)}: {name} might be {_short_lbl(pB)} without being {_short_lbl(pC)} or {_short_lbl(pD)}. "
        f"Since both truth values of {_short_lbl(pD)} remain possible, Uncertain."
    )
    return _format_prompt(r, prems, concl), think, "Uncertain", "long_folio_chain"


FAMILIES = (
    _fam_universal_chain,
    _fam_contrapositive,
    _fam_disjunction,
    _fam_conjunction_demorgan,
    _fam_syllogism,
    _fam_biconditional,
    _fam_multi_entity,
    _fam_quantifier_neg,
    _fam_xor_implication,
    _fam_club_multiclause,
    _fam_prose_compound,
    _fam_owa_derived_set,
    _fam_verb_animal_pw,
    _fam_converse_inverse_traps,
    _fam_long_folio_chain,
)


def _load_bench_8grams(bench_dir: Path) -> set[str]:
    grams: set[str] = set()
    if not bench_dir.exists():
        return grams
    files = list(bench_dir.glob("*/items.jsonl"))
    for extra in (
        bench_dir / "quality/validation.jsonl",
        bench_dir / "folio_v2/validation.jsonl",
        bench_dir / "folio_v2/items.jsonl",
    ):
        if extra.exists():
            files.append(extra)
    if (bench_dir / "musr").exists():
        files.extend((bench_dir / "musr").glob("*.jsonl"))
    if (bench_dir / "folio_v2").exists():
        files.extend((bench_dir / "folio_v2").glob("*.jsonl"))
    seen_p = set()
    for p in files:
        rp = p.resolve()
        if rp in seen_p:
            continue
        seen_p.add(rp)
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                blob = " ".join(str(obj.get(k, "")) for k in ("prompt", "premises", "conclusion", "narrative", "article", "question"))
                ws = blob.lower().split()
                for i in range(max(0, len(ws) - 7)):
                    grams.add(" ".join(ws[i:i + 8]))
    return grams


def _has_8gram_hit(text: str, ban_8: set[str]) -> bool:
    if not ban_8:
        return False
    ws = text.lower().split()
    for i in range(max(0, len(ws) - 7)):
        if " ".join(ws[i:i + 8]) in ban_8:
            return True
    return False


def format_marked(prompt: str, think: str, answer: str) -> str:
    body = f"<|think|>{think.strip()}<|/think|>{answer.strip()}" if think.strip() else answer.strip()
    return f"{prompt.strip()}\n<|reply|>\n{body}\n<|endoftext|>\n"


def generate_fol_dataset(
    n_docs: int = 35000,
    seed: int = 202624,
    bench_dir: Path | None = None,
    direct_rate: float = 0.22,
) -> tuple[list[str], dict]:
    r = random.Random(seed)
    ban_8 = _load_bench_8grams(bench_dir) if bench_dir else set()
    labels = ("True", "False", "Uncertain")
    docs: list[str] = []
    seen_prompts: set[str] = set()
    lbl_counts: Counter = Counter()
    fam_counts: Counter = Counter()
    rejected_8g = 0
    n_direct = 0

    for idx in range(n_docs):
        want = labels[idx % 3]
        for _ in range(64):
            fam_fn = FAMILIES[(idx // 3 + r.randrange(len(FAMILIES))) % len(FAMILIES)]
            prompt, think, ans, fam_name = fam_fn(r, want)
            assert ans == want
            assert "->" not in think and "=>" not in think and "Q:" not in think and "Goal:" not in think
            if prompt in seen_prompts:
                continue
            if _has_8gram_hit(prompt + " " + think, ban_8):
                rejected_8g += 1
                continue
            seen_prompts.add(prompt)
            use_direct = r.random() < direct_rate
            if use_direct:
                n_direct += 1
            docs.append(format_marked(prompt, "" if use_direct else think, ans))
            lbl_counts[ans] += 1
            fam_counts[fam_name] += 1
            break
        else:
            raise RuntimeError(f"Failed to sample unique clean FOL doc at idx={idx}")

    r.shuffle(docs)
    return docs, {
        "n_docs": len(docs),
        "labels": dict(lbl_counts),
        "families": dict(fam_counts),
        "rejected_8gram": rejected_8g,
        "direct_docs": n_direct,
    }


def main():
    ap = argparse.ArgumentParser(description="Generate verified FOL & syllogism CoT corpus for mix23.")
    ap.add_argument("--out", required=True, help="Output marked .txt corpus path")
    ap.add_argument("--n", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=202623)
    ap.add_argument("--bench-dir", default="data/bench")
    args = ap.parse_args()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    docs, stats = generate_fol_dataset(n_docs=args.n, seed=args.seed, bench_dir=Path(args.bench_dir))
    out_p.write_text("".join(docs), encoding="utf-8")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build strictly additive mix25 training corpora and balanced manifests (M25-01..M25-12).

Never deletes or overwrites anything in `data/mix22/`, `data/mix23/`, `data/mix24/`, or prior manifests.
Writes new upgraded corpora exclusively into `data/mix25/train/` and writes:
  - `data/mix/mix25-train.json`
  - `data/mix/mix25-anneal.json`
  - `data/mix/mix25-longctx-anneal.json`

Upgrades in mix25 (`M25-01..M25-05`):
  1. `fractions_cot_v4-train.txt` (65k): explicit place-value subtraction checks on `compare`, prime-factor coprime
     verification on already-reduced fractions (`81/70`, `2/45`), 2x domain variety, 100% `<think>` on `mixed`.
  2. `spelling_cot_v5-train.txt` (100k): broader `<think>` & prompt variety, Title-Case lowercase unpacking, 100% train Unigram.
  3. `fol_syllogism_cot_v3-train.txt` (42k): 12 SAT-verified families incl. `prose_compound` (`unless`, `only if`, `neither/nor`)
     and `owa_derived_set` (3-entity ProofWriter-style derived-set OWA verification), 54 verbs, 12 stems, exact 1/3 balance.
  4. `wiki_fact_loads_v2-train.txt` (36k): 6 families incl. 11-pattern multi-fact Wikipedia extraction, same-article multi-fact
     disambiguation, 2-entity & possessive `'s` slug disambiguation, domain-suffix retries, 90 everyday QAs, 8+ CoT styles.
  5. `reasoning_variety_v3-train.txt` (~19k, D105-clean, 0-load contrast):
     - Programmatic 2/3/4-hop CLUTRR kinship-graph story generator (20 relations incl. in-laws/nieces/nephews/granddaughters,
       1-2 distractor characters, shuffled sentences, bidirectional inverse-verified composition, 10+ varied `<think>` styles,
       ZERO robotic "All facts are in the story; no load needed." bleed!).
     - Paraphrase-aware 4-choice reading comprehension (`paraphrase_mc`, 4,000 docs) fixing MCTest `-15.3pt` CoT rejection!
     - Upgraded nested-container relocation (3/4-level nesting + decoy non-moving items + container swaps).
     - Upgraded conversational sorting (integers, negatives, decimals, alphabetical words) & 1/2/3-step + word algebra.
     - Expanded everyday general-knowledge & novel-word honesty dialogues.

Usage:
  .venv/bin/python tools/build_mix25.py
"""
from __future__ import annotations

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
from tools import build_mix23, build_mix24, gen_fol_cot, gen_fractions, gen_spelling, gen_wiki_loads

DATA_DIR = ROOT / "data"
MIX_DIR = DATA_DIR / "mix"
OUT_DIR = DATA_DIR / "mix25" / "train"
BENCH_DIR = DATA_DIR / "bench"
HELD_DIR = DATA_DIR / "mix22" / "held"
UNI_VOCAB_PATH = build_mix23.UNI_VOCAB_PATH


# ---------------------------------------------------------------------------
# A. Programmatic 2/3/4-Hop Kinship-Graph Story Generator (M25-05)
# ---------------------------------------------------------------------------

_KIN_NAMES_M = (
    "Arthur", "Bram", "Caleb", "Damon", "Elias", "Felix", "Gavin", "Henry",
    "Isaac", "Jonas", "Kieran", "Lucas", "Marcus", "Nolan", "Oscar", "Peter",
    "Roman", "Simon", "Theo", "Victor", "Owen", "Miles", "Grant", "Colin",
    "Silas", "Hugo", "Emil", "Tobias", "Devon", "Mateo", "Julian", "Gideon",
    "Cedric", "Rowan", "Hector", "Albert", "Martin", "Walter", "Philip", "Adrian",
)
_KIN_NAMES_F = (
    "Alice", "Audrey", "Chloe", "Clara", "Cora", "Daria", "Diana", "Elena",
    "Eliza", "Freya", "Grace", "Hannah", "Hazel", "Iris", "Leila", "Lydia",
    "Maren", "Maya", "Miriam", "Nadia", "Naomi", "Nora", "Petra", "Priya",
    "Rhea", "Sonia", "Stella", "Talia", "Tessa", "Vera", "Yara", "Zora",
    "Amina", "Anya", "Linnea", "Sora", "Ruby", "Martha", "Helen", "Claire",
)
_KIN_PLACES = (
    "bakery", "park", "library", "harbor", "market", "museum", "botanical garden",
    "lakefront", "recital hall", "bowling alley", "bookshop", "orchard", "cafe",
    "ice rink", "aquarium", "train station", "farmers market", "community theater",
)

# Target gender of each relation (v is u's rel -> gender(v))
_REL_GENDER = {
    "father": "M", "mother": "F",
    "son": "M", "daughter": "F",
    "brother": "M", "sister": "F",
    "husband": "M", "wife": "F",
    "grandfather": "M", "grandmother": "F",
    "grandson": "M", "granddaughter": "F",
    "uncle": "M", "aunt": "F",
    "nephew": "M", "niece": "F",
    "father-in-law": "M", "mother-in-law": "F",
    "son-in-law": "M", "daughter-in-law": "F",
    "brother-in-law": "M", "sister-in-law": "F",
}


def _inv_rel(rel: str, src_gender: str) -> str:
    """Given `v is u's rel`, return `u`'s relation to `v` using `gender(u) == src_gender`."""
    m = src_gender == "M"
    if rel in ("father", "mother"):
        return "son" if m else "daughter"
    if rel in ("son", "daughter"):
        return "father" if m else "mother"
    if rel in ("brother", "sister"):
        return "brother" if m else "sister"
    if rel == "husband":
        return "wife"
    if rel == "wife":
        return "husband"
    if rel in ("grandfather", "grandmother"):
        return "grandson" if m else "granddaughter"
    if rel in ("grandson", "granddaughter"):
        return "grandfather" if m else "grandmother"
    if rel in ("uncle", "aunt"):
        return "nephew" if m else "niece"
    if rel in ("nephew", "niece"):
        return "uncle" if m else "aunt"
    if rel in ("father-in-law", "mother-in-law"):
        return "son-in-law" if m else "daughter-in-law"
    if rel in ("son-in-law", "daughter-in-law"):
        return "father-in-law" if m else "mother-in-law"
    if rel in ("brother-in-law", "sister-in-law"):
        return "brother-in-law" if m else "sister-in-law"
    raise ValueError(rel)


# Exact verified composition table: `(u -> v: r1, v -> w: r2) -> (u -> w)` for DISTINCT people u, v, w
_KIN_COMP: dict[tuple[str, str], str] = {
    # Parent + Spouse = Other Parent
    ("father", "wife"): "mother",
    ("mother", "husband"): "father",
    # Spouse + Child = Child
    ("husband", "son"): "son",
    ("husband", "daughter"): "daughter",
    ("wife", "son"): "son",
    ("wife", "daughter"): "daughter",
    # Parent + Parent = Grandparent
    ("father", "father"): "grandfather",
    ("father", "mother"): "grandmother",
    ("mother", "father"): "grandfather",
    ("mother", "mother"): "grandmother",
    # Child + Child = Grandchild
    ("son", "son"): "grandson",
    ("son", "daughter"): "granddaughter",
    ("daughter", "son"): "grandson",
    ("daughter", "daughter"): "granddaughter",
    # Sibling + Sibling (distinct people) = Sibling
    ("brother", "brother"): "brother",
    ("brother", "sister"): "sister",
    ("sister", "brother"): "brother",
    ("sister", "sister"): "sister",
    # Sibling + Parent = Parent
    ("brother", "father"): "father",
    ("brother", "mother"): "mother",
    ("sister", "father"): "father",
    ("sister", "mother"): "mother",
    # Parent + Child (distinct people) = Sibling
    ("father", "son"): "brother",
    ("father", "daughter"): "sister",
    ("mother", "son"): "brother",
    ("mother", "daughter"): "sister",
    # Child + Sibling = Child
    ("son", "brother"): "son",
    ("son", "sister"): "daughter",
    ("daughter", "brother"): "son",
    ("daughter", "sister"): "daughter",
    # Parent + Sibling = Uncle / Aunt
    ("father", "brother"): "uncle",
    ("father", "sister"): "aunt",
    ("mother", "brother"): "uncle",
    ("mother", "sister"): "aunt",
    # Sibling + Child = Nephew / Niece
    ("brother", "son"): "nephew",
    ("brother", "daughter"): "niece",
    ("sister", "son"): "nephew",
    ("sister", "daughter"): "niece",
    # Grandparent + Spouse = Grandparent
    ("grandfather", "wife"): "grandmother",
    ("grandmother", "husband"): "grandfather",
    # Spouse + Grandchild = Grandchild
    ("husband", "grandson"): "grandson",
    ("husband", "granddaughter"): "granddaughter",
    ("wife", "grandson"): "grandson",
    ("wife", "granddaughter"): "granddaughter",
    # Grandchild + Sibling = Grandchild
    ("grandson", "brother"): "grandson",
    ("grandson", "sister"): "granddaughter",
    ("granddaughter", "brother"): "grandson",
    ("granddaughter", "sister"): "granddaughter",
    # Sibling + Grandparent = Grandparent
    ("brother", "grandfather"): "grandfather",
    ("brother", "grandmother"): "grandmother",
    ("sister", "grandfather"): "grandfather",
    ("sister", "grandmother"): "grandmother",
    # Uncle/Aunt + Spouse = Aunt/Uncle
    ("uncle", "wife"): "aunt",
    ("aunt", "husband"): "uncle",
    # Spouse + Nephew/Niece = Nephew/Niece
    ("husband", "nephew"): "nephew",
    ("husband", "niece"): "niece",
    ("wife", "nephew"): "nephew",
    ("wife", "niece"): "niece",
    # Nephew/Niece + Sibling = Nephew/Niece
    ("nephew", "brother"): "nephew",
    ("nephew", "sister"): "niece",
    ("niece", "brother"): "nephew",
    ("niece", "sister"): "niece",
    # Sibling + Uncle/Aunt = Uncle/Aunt
    ("brother", "uncle"): "uncle",
    ("brother", "aunt"): "aunt",
    ("sister", "uncle"): "uncle",
    ("sister", "aunt"): "aunt",
    # In-laws
    ("husband", "father"): "father-in-law",
    ("husband", "mother"): "mother-in-law",
    ("wife", "father"): "father-in-law",
    ("wife", "mother"): "mother-in-law",
    ("son", "wife"): "daughter-in-law",
    ("daughter", "husband"): "son-in-law",
    ("father-in-law", "wife"): "mother-in-law",
    ("mother-in-law", "husband"): "father-in-law",
    ("husband", "brother"): "brother-in-law",
    ("husband", "sister"): "sister-in-law",
    ("wife", "brother"): "brother-in-law",
    ("wife", "sister"): "sister-in-law",
    ("brother", "wife"): "sister-in-law",
    ("sister", "husband"): "brother-in-law",
}

_ATOMIC_EDGES = ("father", "mother", "son", "daughter", "brother", "sister", "husband", "wife")


def _compose_chain(rels: list[str]) -> str | None:
    cur = rels[0]
    for nxt in rels[1:]:
        cur = _KIN_COMP.get((cur, nxt))
        if cur is None:
            return None
    return cur


def _render_kin_edge(r: random.Random, u: str, gu: str, v: str, gv: str, rel: str) -> str:
    """Render directed edge `v is u's rel` into diverse natural narrative prose (including implicit CLUTRR cues)."""
    pl = r.choice(_KIN_PLACES)
    poss_u = "his" if gu == "M" else "her"
    poss_v = "his" if gv == "M" else "her"

    # Implicit CLUTRR event patterns on selected relations
    if rel == "daughter" and gu == "M" and r.random() < 0.35:
        return r.choice((
            f"{v} and {u} practiced all week for the father-daughter dance at the {pl}.",
            f"At the community recital, {u} and {v} won the father-daughter contest.",
            f"{u} took {poss_u} daughter {v} out for lunch near the {pl}.",
        ))
    if rel == "father" and gu == "F" and r.random() < 0.35:
        return r.choice((
            f"{u} and {v} went to the father-daughter banquet near the {pl}.",
            f"{u} walked with {poss_u} father {v} along the {pl}.",
        ))
    if rel == "son" and gu == "F" and r.random() < 0.35:
        return r.choice((
            f"{v} and {u} attended the mother-son picnic beside the {pl}.",
            f"{u} cycled to the {pl} with {poss_u} son {v}.",
        ))
    if rel == "mother" and gu == "M" and r.random() < 0.35:
        return r.choice((
            f"{u} joined {v} for the mother-son hike near the {pl}.",
            f"{u} helped {poss_u} mother {v} carry groceries from the {pl}.",
        ))
    if rel in ("wife", "husband") and r.random() < 0.45:
        return r.choice((
            f"{u} and {poss_u} {rel} {v} met for coffee at the {pl}.",
            f"{v} is married to {u}, and they visited the {pl} on Sunday.",
            f"{u} bought a birthday gift for {poss_u} {rel} {v} at the {pl}.",
        ))
    if rel in ("brother", "sister") and r.random() < 0.45:
        return r.choice((
            f"{u} and {poss_u} {rel} {v} traded books after visiting the {pl}.",
            f"{u} went skating with {poss_u} {rel} {v} near the {pl}.",
            f"{v}, who is {u}'s {rel}, lives two blocks from the {pl}.",
        ))
    if rel in ("grandfather", "grandmother", "grandson", "granddaughter") and r.random() < 0.45:
        return r.choice((
            f"{u} spent the afternoon at the {pl} with {poss_u} {rel} {v}.",
            f"{v} is {u}'s proud {rel} and loves walking by the {pl}.",
        ))

    return r.choice((
        f"{v} is {u}'s {rel}.",
        f"{u} visited the {pl} with {poss_u} {rel} {v}.",
        f"{v} is the {rel} of {u}, and stopped by the {pl} earlier.",
        f"Earlier today, {u} called {poss_u} {rel} {v} from the {pl}.",
        f"Everyone at the {pl} knows {v} as {u}'s {rel}.",
        f"{v} brought homemade bread to {poss_v} relative {u}; {v} is {u}'s {rel}.",
    ))


def _gen_kinship_story(r: random.Random) -> tuple[str, str, str] | None:
    """Sample one bidirectionally verified 2/3/4-hop kinship-graph story with optional distractors & rich CoT."""
    n_hops = r.choices((2, 3, 4), weights=(42, 40, 18), k=1)[0]
    g0 = r.choice(("M", "F"))
    # Build a valid non-backtracking path where BOTH forward & inverse compositions resolve uniquely!
    for _ in range(32):
        genders = [g0]
        rels: list[str] = []
        ok = True
        for step_i in range(n_hops):
            cur_g = genders[-1]
            cands = list(_ATOMIC_EDGES)
            if step_i == 0 and n_hops == 2:
                cands += ["grandfather", "grandmother", "grandson", "granddaughter"]
            r.shuffle(cands)
            picked = None
            for cand in cands:
                # Enforce valid spouse gender pairing (M<->F)
                if cand == "wife" and cur_g != "M":
                    continue
                if cand == "husband" and cur_g != "F":
                    continue
                # Avoid immediate semantic backtracks (parent->child->parent etc. or duplicate spouse edges)
                if rels:
                    prev = rels[-1]
                    if cand in ("husband", "wife") and prev in ("husband", "wife"):
                        continue
                    if prev in ("father", "mother") and cand in ("son", "daughter"):
                        # Allow only occasionally (creates sibling), skip if prev-prev was also sibling
                        if len(rels) >= 2 and rels[-2] in ("brother", "sister"):
                            continue
                    if prev in ("son", "daughter") and cand in ("father", "mother"):
                        continue
                test_rels = rels + [cand]
                if _compose_chain(test_rels) is None:
                    continue
                picked = cand
                break
            if picked is None:
                ok = False
                break
            rels.append(picked)
            genders.append(_REL_GENDER[picked])
        if not ok:
            continue
        fwd_rel = _compose_chain(rels)
        inv_rels = [_inv_rel(rels[i], genders[i]) for i in range(n_hops - 1, -1, -1)]
        rev_rel = _compose_chain(inv_rels)
        if not fwd_rel or not rev_rel or rev_rel != _inv_rel(fwd_rel, genders[0]):
            continue
        # Assign unique distinct names respecting gender
        n_m = sum(1 for g in genders if g == "M")
        n_f = sum(1 for g in genders if g == "F")
        extra_d = r.choices((0, 1, 2), weights=(30, 50, 20), k=1)[0]
        pool_m = list(r.sample(_KIN_NAMES_M, n_m + extra_d))
        pool_f = list(r.sample(_KIN_NAMES_F, n_f + extra_d))
        nodes = []
        for g in genders:
            nodes.append(pool_m.pop() if g == "M" else pool_f.pop())

        # Render each edge (50% presented in reverse orientation so model practices edge inversion!)
        sents: list[str] = []
        edge_flipped: list[bool] = []
        for i in range(n_hops):
            u, gu = nodes[i], genders[i]
            v, gv = nodes[i + 1], genders[i + 1]
            rel_uv = rels[i]
            if r.random() < 0.45:
                rel_vu = _inv_rel(rel_uv, gu)
                sents.append(_render_kin_edge(r, v, gv, u, gu, rel_vu))
                edge_flipped.append(True)
            else:
                sents.append(_render_kin_edge(r, u, gu, v, gv, rel_uv))
                edge_flipped.append(False)

        # Add 0-2 distractor decoy sentences (never contradicting the path!)
        for d_i in range(extra_d):
            dec = pool_m.pop() if (d_i % 2 == 0 and pool_m) else pool_f.pop()
            anchor = r.choice(nodes)
            pl = r.choice(_KIN_PLACES)
            sents.append(r.choice((
                f"Later, {dec} waved to {anchor} outside the {pl}.",
                f"{dec}, a neighbor from down the street, met {anchor} at the {pl}.",
                f"Meanwhile, {dec} read a newspaper near the {pl} while waiting for a friend.",
            )))

        if r.random() < 0.65:
            r.shuffle(sents)
        story = " ".join(sents)

        # Query either forward (`who is nodes[-1] to nodes[0]?` -> fwd_rel) or reverse (`who is nodes[0] to nodes[-1]?` -> rev_rel)
        ask_rev = r.random() < 0.48
        if not ask_rev:
            src_n, dst_n, ans = nodes[0], nodes[-1], fwd_rel
            trace_nodes = nodes
            trace_rels = rels
        else:
            src_n, dst_n, ans = nodes[-1], nodes[0], rev_rel
            trace_nodes = list(reversed(nodes))
            trace_rels = inv_rels

        glued_q = r.random() < 0.50
        if glued_q:
            q = r.choice((f"who is {dst_n} to {src_n}?", f"how is {dst_n} related to {src_n}?"))
            prompt = f"{story} {q}"
        else:
            q = r.choice((
                f"Who is {dst_n} to {src_n}?",
                f"How is {dst_n} related to {src_n}?",
                f"What is {dst_n}'s relationship to {src_n}?",
            ))
            prompt = f"{story}\n{q}"

        # Diverse natural <think> openings (ZERO robotic "All facts are in the story; no load needed." repetition!)
        lead = r.choice((
            f"Trace the family path from {src_n} to {dst_n}:",
            f"Follow the relationships in the story from {src_n} to {dst_n}:",
            f"Work step by step from {src_n} to {dst_n}:",
            f"Find {dst_n} relative to {src_n} using the story links:",
            f"Chain the relatives from {src_n} toward {dst_n}:",
            f"Read each family link starting at {src_n} and ending at {dst_n}:",
            f"Start at {src_n} and step through each relation to {dst_n}:",
            f"Connect {src_n} to {dst_n} through the stated family edges:",
            f"Track the kinship chain from {src_n} to {dst_n}:",
            f"Map out the path from {src_n} to {dst_n}:",
        ))
        steps_s = []
        acc = trace_rels[0]
        steps_s.append(f"{trace_nodes[1]} is {trace_nodes[0]}'s {acc}")
        for j in range(1, len(trace_rels)):
            nxt_r = trace_rels[j]
            new_acc = _KIN_COMP[(acc, nxt_r)]
            steps_s.append(f"{trace_nodes[j + 1]} is {trace_nodes[j]}'s {nxt_r} ({acc}'s {nxt_r} = {new_acc})")
            acc = new_acc
        assert acc == ans
        tail = r.choice((
            f"So {dst_n} is {src_n}'s {ans}.",
            f"Therefore, {dst_n} is {ans} to {src_n}.",
            f"Result: {ans}.",
        ))
        think = f"{lead} {'; '.join(steps_s)}. {tail}"
        return prompt, think, ans
    return None


# ---------------------------------------------------------------------------
# B. Paraphrase-Aware 4-Choice Reading Comprehension (M25-05: fixes MCTest!)
# ---------------------------------------------------------------------------

_MC_SETTINGS = (
    ("coastal lighthouse", "the tall stone tower overlooking the bay"),
    ("mountain cabin", "a timber lodge tucked among high pines"),
    ("neighborhood bakery", "the warm corner pastry shop"),
    ("school science fair", "the gymnasium packed with student display tables"),
    ("autumn orchard", "rows of heavy apple trees along the ridge"),
    ("quiet library", "the sunlit reading room lined with tall shelves"),
    ("harbor dock", "the wooden pier where fishing boats tied up"),
    ("botanical garden", "the glass greenhouse filled with rare ferns"),
    ("community theater", "the small backstage room behind the red curtain"),
    ("river campground", "the gravel clearing beside the rushing creek"),
    ("pottery studio", "the airy workshop smelling of wet clay"),
    ("village market", "the cobblestone square lined with striped stalls"),
    ("train depot", "the brick platform beside the iron rails"),
    ("astronomy club", "the hilltop dome open to the night sky"),
)

# Each tuple: (passage_text, gold_paraphrase, wrong1, wrong2, wrong3)
_MC_PROBLEMS = (
    (
        "the iron gate latch had rusted tight after three nights of heavy rain",
        "wet weather had corroded the metal clasp so the gate would not budge",
        "someone had locked the gate with a brand-new brass padlock",
        "the wooden fence posts had snapped in the wind",
        "the gate had been removed for painting the week before",
    ),
    (
        "the spare lantern ran out of oil just as dusk settled over the valley",
        "the backup light went dark right as evening arrived",
        "the lantern glass shattered when it fell onto the rocks",
        "both lanterns burned brightly until midnight",
        "they forgot to pack any matches before leaving home",
    ),
    (
        "a fallen birch branch blocked the narrow footpath leading back to town",
        "a downed tree limb obstructed the slim trail toward the village",
        "high floodwaters washed away the stone footbridge",
        "thick fog hid the trail markers at the crossroads",
        "construction workers had closed the main paved road",
    ),
    (
        "the cardboard display board tore down the middle when a gust blew through the doorway",
        "a sudden breeze ripped the presentation panel in half near the entrance",
        "spilled paint ruined the chart right before judging",
        "the display stand collapsed under the weight of the books",
        "the poster was accidentally left behind on the school bus",
    ),
    (
        "the delivery truck arrived an hour late because of icy curves along the highway",
        "slippery road conditions delayed the supply van by sixty minutes",
        "the truck broke down with a flat tire outside the warehouse",
        "the driver delivered the crates to the wrong street address",
        "the shipment arrived early before anyone unlocked the shop",
    ),
    (
        "two pages of handwritten sheet music slipped out of the folder and drifted under the risers",
        "some loose musical notes fell from the binder and slid beneath the stage platforms",
        "the piano bench broke during the final rehearsal",
        "the conductor canceled the concert because of a sore throat",
        "a burst pipe soaked the entire orchestra folder",
    ),
    (
        "the small rowboat drifted loose because the bow rope had not been knotted tightly",
        "a poorly secured line allowed the skiff to float away from shore",
        "a sudden wave overturned the sailboat near the reef",
        "the wooden oars snapped in half while crossing the cove",
        "someone borrowed the rowboat without leaving a note",
    ),
    (
        "the ceramic kiln cooled too slowly after a fuse tripped in the back hallway",
        "an electrical trip interrupted the oven so it lost heat ahead of schedule",
        "the clay bowls cracked because the studio ran out of glaze",
        "the pottery wheel jammed during the morning class",
        "the thermostat overheated the kiln above its limit",
    ),
    (
        "the brass telescope lens fogged up as chilly night mist rolled across the meadow",
        "cold evening dampness clouded the glass optic of the viewing scope",
        "the tripod leg bent when set up on uneven gravel",
        "bright city streetlights hid every faint constellation",
        "a dead battery stopped the motorized mount from turning",
    ),
    (
        "the wooden crate of ripe peaches tipped over when a loose wheel caught a cobblestone",
        "a jammed cart wheel caused the box of fresh fruit to spill onto the square",
        "birds pecked through the canvas tarp covering the baskets",
        "heavy hail bruised the peaches before they were picked",
        "the market stall ran out of paper bags at noon",
    ),
    (
        "the oldest wall clock stopped chiming because its mainspring had completely unwound",
        "the antique timepiece fell silent once its coiled spring lost tension",
        "a cracked gear jammed the minute hand at three o'clock",
        "the pendulum came loose when the shelf was dusted",
        "the clock was unplugged while the floor was swept",
    ),
    (
        "a stray terrier darted across the yard and scattered the neatly stacked lumber",
        "a wandering dog ran through and knocked down the tidy pile of boards",
        "gusty winds blew the tarpaulin off the roof beams",
        "the carpenter mismeasured the planks by two inches",
        "wet mud made the wheelbarrow sink up to its axle",
    ),
)

_MC_ACTIONS = (
    (
        "borrowed a pocket wrench and oiled the hinge until it swung smoothly",
        "used a small hand tool and lubricant to free the stuck mechanism",
        "pried the frame open using a heavy crowbar",
        "left the entrance shut and climbed over the side wall",
        "waited until the next morning for a repair crew to arrive",
    ),
    (
        "folded a sturdy strip of cloth tape along the back seam to brace the crease",
        "reinforced the damaged fold from behind with strong adhesive strips",
        "glued two wooden rulers across the front picture",
        "trimmed off the torn half and redrew the diagram smaller",
        "borrowed an unused foam board from a neighboring table",
    ),
    (
        "followed the gravel service lane around the east ridge to bypass the blockage",
        "took an alternate stony path around the eastern slope to get past the obstacle",
        "sawed through the thick timber using a borrowed hand saw",
        "turned back to camp and slept there until sunrise",
        "waded across the shallow creek to reach the highway",
    ),
    (
        "wiped the glass gently with a dry linen cloth and sheltered it behind a canvas screen",
        "cleaned the moisture off with soft fabric and blocked the damp breeze",
        "warmed the lens directly over a camping stove",
        "swapped in a spare eyepiece from the storage locker",
        "packed the equipment away and went indoors early",
    ),
    (
        "sorted the unbruised fruit into clean wicker trays and set aside the soft ones for jam",
        "separated the intact produce for display while saving damaged pieces to cook later",
        "threw away the entire crate and closed the stand early",
        "washed every piece in cold water and stacked them back in the broken box",
        "gave all the peaches away to passing shoppers for free",
    ),
    (
        "retrieved a thin bamboo pole to slide the stray sheets back within reach",
        "used a slender stick to pull the missing papers out from underneath",
        "lifted the heavy wooden risers alone from the far corner",
        "wrote out the entire melody again from memory",
        "asked the stage manager to print fresh copies upstairs",
    ),
    (
        "reset the breaker switch in the utility closet and checked every gauge twice",
        "restored electrical power at the panel and verified the meters carefully",
        "replaced the heating coils with spare wire from the drawer",
        "moved the unfinished bowls into a neighbor's gas oven",
        "left the studio dark and postponed firing until Friday",
    ),
    (
        "cast a weighted throwing line across the water to hook the bow ring and pull it back",
        "tossed a rope from shore to snag the front loop and haul the craft in",
        "swam out into the freezing harbor to push the boat sideways",
        "signaled a passing ferry to tow the boat into the marina",
        "walked along the breakwater waiting for the tide to bring it in",
    ),
)

_MC_OUTCOMES = (
    (
        "finished ten minutes before the judges walked down the aisle, feeling relieved",
        "completed the setup shortly ahead of inspection with a sense of calm",
        "missed the deadline by half an hour and forfeited the prize",
        "decided to withdraw from the event despite fixing the problem",
        "argued loudly with the organizers about the schedule",
    ),
    (
        "earned warm applause from the neighbors and promised to return next weekend",
        "received enthusiastic praise from locals and planned another visit soon",
        "quietly slipped out the back door before anyone noticed",
        "vowed never to volunteer at the hall again",
        "packed up early because the crowd grew impatient",
    ),
    (
        "shared hot spiced cider around the wooden table while laughing about the detour",
        "relaxed together over warm drinks and joked about the unexpected delay",
        "ate cold sandwiches in silence because everyone felt exhausted",
        "hurried straight home without saying goodbye",
        "immediately set off on a second hike before sunset",
    ),
    (
        "kept the notebook open on the workbench so the exact fix would not be forgotten",
        "left written notes out in plain view to remember how to handle it next time",
        "threw the instruction manual away once the repair succeeded",
        "sold the repaired gear to a collector that afternoon",
        "locked the workshop and mailed the key to the landlord",
    ),
)

_MC_FILLERS = (
    "Cool autumn air drifted through the open windows as sparrows chattered outside.",
    "A brass kettle sat beside a stack of folded maps on the corner bench.",
    "Earlier that morning, both of them had checked the sky for dark clouds.",
    "The wooden floorboards creaked softly whenever someone crossed to the counter.",
    "Across the road, a church bell struck the half hour in slow, steady tones.",
    "Bright sunlight slanted over the shelves and warmed the painted chairs.",
)


def _gen_paraphrase_mc_doc(r: random.Random) -> tuple[str, str, str]:
    """Generate a 5-6 sentence story + 4-choice paraphrased MC question with semantic-matching CoT."""
    p1, p2 = r.sample(_KIN_NAMES_M + _KIN_NAMES_F, 2)
    setting_short, setting_desc = r.choice(_MC_SETTINGS)
    prob_s, prob_gold, prob_w1, prob_w2, prob_w3 = r.choice(_MC_PROBLEMS)
    act_s, act_gold, act_w1, act_w2, act_w3 = r.choice(_MC_ACTIONS)
    out_s, out_gold, out_w1, out_w2, out_w3 = r.choice(_MC_OUTCOMES)
    filler1, filler2 = r.sample(_MC_FILLERS, 2)

    story = (
        f"On Saturday morning, {p1} and {p2} met at the {setting_short}, {setting_desc}. "
        f"{filler1} "
        f"Halfway through their preparations, they discovered that {prob_s}. "
        f"{filler2} "
        f"Thinking quickly, {p1} {act_s}. "
        f"In the end, {p1} and {p2} {out_s}."
    )

    q_facet = r.randrange(3)
    if q_facet == 0:
        q = r.choice((
            f"What unexpected problem did {p1} and {p2} run into?",
            f"Why were {p1} and {p2}'s preparations interrupted?",
            f"What went wrong during {p1} and {p2}'s visit to the {setting_short}?",
        ))
        ev_sent = f"Halfway through their preparations, they discovered that {prob_s}."
        gold_opt = prob_gold[0].upper() + prob_gold[1:]
        dists = [w[0].upper() + w[1:] for w in (prob_w1, prob_w2, prob_w3)]
    elif q_facet == 1:
        q = r.choice((
            f"How did {p1} handle the problem?",
            f"What did {p1} do to fix the situation?",
            f"Which step did {p1} take after noticing the trouble?",
        ))
        ev_sent = f"Thinking quickly, {p1} {act_s}."
        gold_opt = act_gold[0].upper() + act_gold[1:]
        dists = [w[0].upper() + w[1:] for w in (act_w1, act_w2, act_w3)]
    else:
        q = r.choice((
            f"How did things turn out for {p1} and {p2} at the end?",
            f"What happened after {p1} resolved the issue?",
            f"Which statement best describes the ending of the story?",
        ))
        ev_sent = f"In the end, {p1} and {p2} {out_s}."
        gold_opt = out_gold[0].upper() + out_gold[1:]
        dists = [w[0].upper() + w[1:] for w in (out_w1, out_w2, out_w3)]

    opts = [gold_opt] + dists
    r.shuffle(opts)
    gold_i = opts.index(gold_opt)
    letters = ("A", "B", "C", "D")
    gold_let = letters[gold_i]

    # Alternate between letter-answer format (`A/B/C/D`) and full-text option format (matches BOTH MCTest & RACE!)
    text_reply_mode = r.random() < 0.50
    if text_reply_mode:
        opt_lines = "\n".join(f"- {o}" for o in opts)
        prompt = f"{story}\n\nQuestion: {q}\nOptions:\n{opt_lines}\nPick the best matching option."
        chk = "; ".join(
            f"'{o}' paraphrases the passage evidence and fits best"
            if i == gold_i else f"'{o}' does not match the passage"
            for i, o in enumerate(opts)
        )
        think = (
            f'Relevant sentence in the story: "{ev_sent}" '
            f"Compare each option by meaning (paraphrases count as matches): {chk}. "
            f"Best semantic match: {gold_opt}."
        )
        ans = gold_opt
    else:
        opt_lines = "\n".join(f"{lt}. {o}" for lt, o in zip(letters, opts))
        prompt = f"{story}\n\nQuestion: {q}\n{opt_lines}\nReply with the letter A, B, C, or D."
        chk = "; ".join(
            f"{lt} paraphrases the evidence and matches best"
            if i == gold_i else f"{lt} contradicts or is unsupported by the story"
            for i, lt in enumerate(letters)
        )
        think = (
            f'Story evidence: "{ev_sent}" '
            f"Compare options A-D by meaning (do not require exact wording): {chk}. "
            f"Closest match is {gold_let}."
        )
        ans = gold_let
    return prompt, think, ans


# ---------------------------------------------------------------------------
# C. Unified reasoning_variety_v3-train.txt Builder (~19,200 unique docs)
# ---------------------------------------------------------------------------

def build_reasoning_variety_v3(out_path: Path, seed: int = 2026254) -> dict:
    r = random.Random(seed)
    ban_8 = gen_fol_cot._load_bench_8grams(BENCH_DIR)
    docs: list[str] = []
    counts = {
        "clutrr_graph": 0,
        "paraphrase_mc": 0,
        "nested_container": 0,
        "conv_sort": 0,
        "conv_alg": 0,
        "general": 0,
        "novel_unknown": 0,
    }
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

    # 1. 6,500 programmatic 2/3/4-hop kinship-graph stories (20 relations, distractors, zero boilerplate bleed!)
    target_kin = 6500
    tries = 0
    while counts["clutrr_graph"] < target_kin and tries < target_kin * 8:
        tries += 1
        got = _gen_kinship_story(r)
        if got is None:
            continue
        prompt, think, ans = got
        reply = f"<|think|>{think}<|/think|>{ans}" if r.random() < 0.80 else ans
        _emit([(prompt, reply)], "clutrr_graph")

    # 2. 4,000 paraphrase-aware 4-choice reading comprehension docs (fixes MCTest!)
    target_mc = 4000
    tries = 0
    while counts["paraphrase_mc"] < target_mc and tries < target_mc * 8:
        tries += 1
        prompt, think, ans = _gen_paraphrase_mc_doc(r)
        reply = f"<|think|>{think}<|/think|>{ans}" if r.random() < 0.80 else ans
        _emit([(prompt, reply)], "paraphrase_mc")

    # 3. 4,500 nested-container relocation dialogues (3-level & 4-level nesting + decoy non-moving item + swaps!)
    target_nested = 4500
    tries = 0
    while counts["nested_container"] < target_nested and tries < target_nested * 10:
        tries += 1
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
        elif move_mode == 1:
            u3 = f"I took the {it_full} out of the {in_full} and placed it straight into a {out2_full}. Where is the {it_full} now?"
            a3 = (
                f"<|think|>The {it_full} was removed from the {in_full} and put directly inside the {out2_full}.<|/think|>"
                f"The {it_full} is now directly inside the {out2_full}."
            )
            turns = [(u1, a1), (u2, a2), (u3, a3)]
        elif move_mode == 2:
            # 4-level relocation chain
            room_dst = r.choice(("hallway closet", "kitchen shelf", "study desk", "attic trunk", "garage bench"))
            u3 = f"I moved the {in_full} from the {out1_full} into a {out2_full}, and set the {out2_full} on the {room_dst}. Where is the {it_full}?"
            a3 = (
                f"<|think|>Follow all 4 levels: {it_full} -> {in_full} -> {out2_full} -> {room_dst}.<|/think|>"
                f"The {it_full} is in the {in_full}, inside the {out2_full} on the {room_dst}."
            )
            turns = [(u1, a1), (u2, a2), (u3, a3)]
        else:
            # Container swap: empty inner box moved after taking item out!
            u3 = f"First I took the {it_full} out of the {in_full} and left it in the {out1_full}. Then I moved the empty {in_full} into a {out2_full}. Where is the {it_full}?"
            a3 = (
                f"<|think|>Order matters: {it_full} was taken out of {in_full} and left in {out1_full} BEFORE {in_full} moved. "
                f"So {it_full} stayed in the {out1_full}.<|/think|>"
                f"The {it_full} stayed in the {out1_full}; only the empty {in_full} moved to the {out2_full}."
            )
            turns = [(u1, a1), (u2, a2), (u3, a3)]
        _emit(turns, "nested_container")

    # 4. 1,800 upgraded conversational sorting QAs (integers, negatives, decimals, words!)
    target_sort = 1800
    _SORT_WORDS = (
        "apple", "apricot", "almond", "amber", "anchor", "arrow", "breeze", "bridge", "brook", "bucket",
        "candle", "canyon", "cedar", "cherry", "clover", "cobalt", "compass", "copper", "coral", "crane",
        "daisy", "delta", "desert", "dolphin", "ember", "emerald", "falcon", "feather", "fern", "flute",
        "forest", "fossil", "garden", "glacier", "granite", "harbor", "hazel", "heron", "hollow", "indigo",
        "island", "ivory", "jasper", "juniper", "kestrel", "kettle", "lantern", "larch", "laurel", "lemon",
        "linden", "maple", "marble", "meadow", "melon", "mint", "mirror", "moss", "nectar", "nutmeg",
    )
    tries = 0
    while counts["conv_sort"] < target_sort and tries < target_sort * 8:
        tries += 1
        kind_s = r.choices(("int", "neg", "dec", "word"), weights=(40, 22, 20, 18), k=1)[0]
        k_n = r.randint(3, 6)
        asc = r.random() < 0.65
        if kind_s == "word":
            ws = r.sample(_SORT_WORDS, k_n)
            ordered = sorted(ws, reverse=not asc)
            raw_s, ans_s = ", ".join(ws), ", ".join(ordered)
            if asc:
                u = r.choice((
                    f"Sort these words in alphabetical order: {raw_s}.",
                    f"Put these words in order from A to Z: {raw_s}.",
                ))
                th = f"Compare initial letters of {raw_s} alphabetically: {' < '.join(ordered)}. Order: {ans_s}."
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
                u = r.choice((
                    f"Order these numbers from smallest to largest: {raw_s}.",
                    f"Sort these numbers in ascending order: {raw_s}.",
                    f"Put {raw_s} in order from least to greatest.",
                    f"List {raw_s} from lowest to highest.",
                ))
                th = f"Compare all {k_n} values ({raw_s}) ascending: {' < '.join(fmt(x) for x in ordered)}. Order: {ans_s}."
            else:
                u = r.choice((
                    f"Order these numbers from largest to smallest: {raw_s}.",
                    f"Sort these numbers in descending order: {raw_s}.",
                    f"Put {raw_s} in order from greatest to least.",
                ))
                th = f"Compare all {k_n} values ({raw_s}) descending: {' > '.join(fmt(x) for x in ordered)}. Order: {ans_s}."
        reply = f"<|think|>{th}<|/think|>{ans_s}" if r.random() < 0.85 else ans_s
        _emit([(u, reply)], "conv_sort")

    # 5. 1,800 upgraded conversational algebra QAs (1-step, 2-step, 3-step & word-framed substitution!)
    target_alg = 1800
    alg_vars = (("x", "y", "z"), ("a", "b", "c"), ("m", "n", "k"), ("p", "q", "r"), ("u", "v", "w"))
    tries = 0
    while counts["conv_alg"] < target_alg and tries < target_alg * 8:
        tries += 1
        v1, v2, v3 = r.choice(alg_vars)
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
                f"Suppose {v1} equals {val1}. Find the value of {coef}*{v1} {op} {c_add}.",
            ))
            th = (
                f"Substitute {v1} = {val1}: first compute {coef}*{val1} = {coef * val1}, "
                f"then {coef * val1} {op} {c_add} = {ans_v}."
            )
            ans_s = str(ans_v)
        elif mode_a == "one":
            op1 = r.choice(("+", "-", "*"))
            c1 = r.randint(2, 9) if op1 == "*" else (r.randint(1, max(1, val1 - 1)) if op1 == "-" else r.randint(2, 25))
            val2 = val1 * c1 if op1 == "*" else (val1 - c1 if op1 == "-" else val1 + c1)
            u = r.choice((
                f"If {v1} = {val1} and {v2} = {v1} {op1} {c1}, what is {v2}?",
                f"Suppose {v1} = {val1} and {v2} = {v1} {op1} {c1}. Find {v2}.",
                f"Given {v1} = {val1}, compute {v2} = {v1} {op1} {c1}.",
            ))
            th = f"Substitute {v1} = {val1} once into {v2} = {v1} {op1} {c1}: {v2} = {val1} {op1} {c1} = {val2}."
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
            u = r.choice((
                f"If {v1} = {val1}, {v2} = {v1} {op1} {c1}, and {v3} = {v2} {op2} {c2}, what is {v3}?",
                f"Suppose {v1} = {val1}, {v2} = {v1} {op1} {c1}, and {v3} = {v2} {op2} {c2}. Find {v3}.",
            ))
            th = (
                f"Step 1: substitute {v1} = {val1} into {v2} = {v1} {op1} {c1} -> {val2}. "
                f"Step 2: substitute {v2} = {val2} into {v3} = {v2} {op2} {c2} -> {val3}."
            )
            ans_s = str(val3)
        reply = f"<|think|>{th}<|/think|>{ans_s}" if r.random() < 0.80 else ans_s
        _emit([(u, reply)], "conv_alg")

    # 6. Expanded unique everyday general-knowledge QAs (0 loads) + novel-word honesty dialogues
    all_gen = list(build_mix23._NC_GENERAL_QAS) + list(gen_wiki_loads._EVERYDAY_CONCISE_QAS)
    g_wrappers = ("", "Quick question: ", "Can you explain simply: ", "Hey, ", "I'm curious: ", "Briefly, ")
    for _ in range(360 * 6):
        if counts["general"] >= 360:
            break
        q0, a0 = r.choice(all_gen)
        w0 = r.choice(g_wrappers)
        u = f"{w0}{q0[0].lower() + q0[1:] if w0 else q0}"
        _emit([(u, a0)], "general")

    tries = 0
    while counts["novel_unknown"] < 240 and tries < 240 * 8:
        tries += 1
        nw = r.choice(build_mix23._NC_NOVEL_WORDS)
        nd = r.choice(build_mix23._NC_NOVEL_DEFS)
        u1 = r.choice((f"What is a {nw}?", f"Can you define {nw}?", f"What does {nw} mean?", f"Do you know what a {nw} is?"))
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
    print(f"[mix25] Loaded Unigram vocab ({len(tok)} tokens)")

    # 1. Generate 5 upgraded mix25 corpora in data/mix25/train/ (strictly additive)
    print("[mix25] 1/5 Generating fractions_cot_v4-train.txt (65,000 docs, compare sign-check + coprime prime-test + 2x variety)...")
    frac_path = OUT_DIR / "fractions_cot_v4-train.txt"
    frac_recs = gen_fractions.generate_dataset(65000, seed=2026251, split="train", stage=2, multi_turn_rate=0.15)
    with frac_path.open("w", encoding="utf-8") as f:
        for rec in frac_recs:
            f.write(rec["marked"])
    held_frac_p = HELD_DIR / "fractions_cot-held.jsonl"
    if held_frac_p.exists():
        held_keys = {json.loads(ln)["key"] for ln in held_frac_p.read_text().splitlines() if ln.strip()}
        train_keys = {rec["key"] for rec in frac_recs}
        assert train_keys.isdisjoint(held_keys), f"Fractions held overlap: {len(train_keys & held_keys)}"
    frac_st = build_mix23.measure_corpus_stats(frac_path, tok)
    print(f"  -> fractions_cot_v4: {frac_st['end']} docs, {frac_st['tok_per_text']} tok/doc, {frac_st['tokens_M']}M tok")

    print("[mix25] 2/5 Generating spelling_cot_v5-train.txt (100,000 docs, broader CoT variety + Title-Case + 100% train Unigram)...")
    spell_path = OUT_DIR / "spelling_cot_v5-train.txt"
    spell_recs = gen_spelling.generate_dataset(
        100000, seed=2026252, split="train", multi_turn_rate=0.12, cover_all_train=True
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
        print(f"  -> spelling_cot_v5 unique train words covered: {len(train_words)} (0 held overlap)")
    spell_st = build_mix23.measure_corpus_stats(spell_path, tok)
    print(f"  -> spelling_cot_v5: {spell_st['end']} docs, {spell_st['tok_per_text']} tok/doc, {spell_st['tokens_M']}M tok")

    print("[mix25] 3/5 Generating fol_syllogism_cot_v3-train.txt (42,000 docs, 12 SAT-verified families incl. prose_compound & owa_derived_set)...")
    fol_path = OUT_DIR / "fol_syllogism_cot_v3-train.txt"
    fol_docs, fol_gen_st = gen_fol_cot.generate_fol_dataset(
        n_docs=42000, seed=2026253, bench_dir=BENCH_DIR, direct_rate=0.22
    )
    fol_path.write_text("".join(fol_docs), encoding="utf-8")
    fol_st = build_mix23.measure_corpus_stats(fol_path, tok)
    print(f"  -> fol_syllogism_cot_v3: {fol_st['end']} docs ({fol_gen_st['labels']}, direct={fol_gen_st['direct_docs']}), {fol_st['tokens_M']}M tok")

    print("[mix25] 4/5 Generating reasoning_variety_v3-train.txt (~19k unique docs: CLUTRR graph + paraphrase_mc + nested4 + sort/alg)...")
    rv_path = OUT_DIR / "reasoning_variety_v3-train.txt"
    rv_gen_st = build_reasoning_variety_v3(rv_path, seed=2026254)
    rv_st = build_mix23.measure_corpus_stats(rv_path, tok)
    print(f"  -> reasoning_variety_v3: {rv_st['end']} docs ({rv_gen_st['counts']}), {rv_st['tokens_M']}M tok")

    print("[mix25] 5/5 Generating wiki_fact_loads_v2-train.txt (36,000 docs, 6 families: multi-fact + 2-entity possessive + domain retries)...")
    wfl_path = OUT_DIR / "wiki_fact_loads_v2-train.txt"
    wfl_docs, wfl_gen_st = gen_wiki_loads.generate_wiki_load_dataset(
        n_docs=36000,
        seed=2026255,
        squad_train_path=DATA_DIR / "mix22/train/squad_v2-train.txt",
        squad_held_path=HELD_DIR / "squad_v2.txt",
        bench_dir=BENCH_DIR,
    )
    wfl_path.write_text("".join(wfl_docs), encoding="utf-8")
    wfl_idx_p = Path(str(wfl_path) + ".idx.npy")
    if wfl_idx_p.exists():
        wfl_idx_p.unlink()
    wfl_st = build_mix23.measure_corpus_stats(wfl_path, tok)
    print(f"  -> wiki_fact_loads_v2: {wfl_st['end']} docs ({wfl_gen_st['counts']}), {wfl_st['tokens_M']}M tok")

    def _build_mix25_manifest(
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
            "fractions_cot_v3-train.txt": (
                "Procedural Fractions CoT v4 (65k, compare sign-check, coprime prime-test, 2x domain variety)",
                "../mix25/train/fractions_cot_v4-train.txt",
                "slm/tools/gen_fractions.py:mix25-v4",
                frac_st,
                shares_new["frac"],
            ),
            "spelling_cot_v4-train.txt": (
                "Procedural Spelling CoT v5 (100k, broader CoT variety, Title-Case unpacking, 100% train Unigram)",
                "../mix25/train/spelling_cot_v5-train.txt",
                "slm/tools/gen_spelling.py:mix25-v5",
                spell_st,
                shares_new["spell"],
            ),
            "fol_syllogism_cot_v2-train.txt": (
                "Procedural FOL & Syllogism CoT v3 (42k, 12 SAT-verified families incl. prose_compound & owa_derived_set)",
                "../mix25/train/fol_syllogism_cot_v3-train.txt",
                "slm/tools/gen_fol_cot.py:mix25-v3",
                fol_st,
                shares_new["fol"],
            ),
            "nested_container_and_noload_v2-train.txt": (
                "Reasoning Variety v3: 2/3/4-Hop Kinship Graph + Paraphrase-MC + 4-Level Containers + Sort/Alg (19k, D105-clean)",
                "../mix25/train/reasoning_variety_v3-train.txt",
                "slm/tools/build_mix25.py:reasoning-variety-v3",
                rv_st,
                shares_new["rv"],
            ),
            "wiki_fact_loads_v1-train.txt": (
                "Grounded Real-World Wikipedia <load> v2 (36k, 11-pattern multi-fact + 2-entity possessive + domain retries)",
                "../mix25/train/wiki_fact_loads_v2-train.txt",
                "slm/tools/gen_wiki_loads.py:mix25-v2",
                wfl_st,
                shares_new["wfl"],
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
            out_base = Path(p2["file"]).name
            if out_base not in ("user_exemplars-train.txt", "star_winners_clean-train.txt"):
                tm = max(float(p2.get("tokens_M", 0.01)), 0.01)
                max_share = (rep_cap * tm / story_budget_M) * 100.0
                if float(p2["share"]) > max_share:
                    old_s = float(p2["share"])
                    p2["share"] = round(max(0.0100, max_share), 4)
                    capped_log.append((out_base, old_s, p2["share"]))
            parts_out.append(p2)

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

    m_train = _build_mix25_manifest(
        MIX_DIR / "mix24-train.json",
        MIX_DIR / "mix25-train.json",
        format_desc="mix25 Stage-1/2a raw-UTF-8 corpus: M25-01..12 Fractions-v4 (65k), Spelling-v5 (100k), FOL-v3 (42k/12fam), Reasoning-Variety-v3 (19k: CLUTRR graph + Paraphrase-MC + 4-lvl containers), Wiki-Fact-Loads-v2 (36k), <=14.5x cap",
        shares_new={"frac": 1.65, "spell": 2.20, "fol": 1.65, "rv": 1.50, "wfl": 2.65},
        rep_cap=14.5,
    )
    m_anneal = _build_mix25_manifest(
        MIX_DIR / "mix24-anneal.json",
        MIX_DIR / "mix25-anneal.json",
        format_desc="mix25 Stage-2c anneal raw-UTF-8 corpus: M25-01..12 Fractions-v4, Spelling-v5, FOL-v3, Reasoning-Variety-v3, Wiki-Fact-Loads-v2, <=15x cap",
        shares_new={"frac": 1.80, "spell": 2.40, "fol": 1.85, "rv": 1.70, "wfl": 2.90},
        rep_cap=15.0,
    )
    m_long = _build_mix25_manifest(
        MIX_DIR / "mix24-longctx-anneal.json",
        MIX_DIR / "mix25-longctx-anneal.json",
        format_desc="mix25 32k-context extension anneal corpus: 28% long-ctx PDFs/code/math + M25-01..12 upgraded synthetic corpora, <=15x cap",
        shares_new={"frac": 1.45, "spell": 1.90, "fol": 1.50, "rv": 1.35, "wfl": 2.25},
        rep_cap=15.0,
    )

    print("[mix25] Verifying Corpus(...) loading across all 3 manifests...")
    for mp in (MIX_DIR / "mix25-train.json", MIX_DIR / "mix25-anneal.json", MIX_DIR / "mix25-longctx-anneal.json"):
        c = Corpus(str(mp))
        assert len(c) > 100000
        rng = random.Random(25)
        for _ in range(30):
            s = c[rng.randrange(len(c))]
            assert isinstance(s, str) and len(s) > 0
        print(f"  OK {mp.name}: len={len(c):,} docs, sum=100.0000%")

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "manifests": [m_train, m_anneal, m_long],
        "new_corpora": {
            "fractions_cot_v4": frac_st,
            "spelling_cot_v5": spell_st,
            "fol_syllogism_cot_v3": {**fol_st, **fol_gen_st},
            "reasoning_variety_v3": {**rv_st, **rv_gen_st},
            "wiki_fact_loads_v2": {**wfl_st, **wfl_gen_st},
        },
    }
    (OUT_DIR / "mix25_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[mix25] DONE in {summary['elapsed_s']}s! Summary -> {OUT_DIR / 'mix25_build_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

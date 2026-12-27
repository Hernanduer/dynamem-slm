#!/usr/bin/env python3
"""Deterministic procedural multi-hop world-state, object-carry, before-room, spatial, and transfer-role CoT generator (M26-02).

Directly targets every observed E334 failure mode on bAbI qa1..qa6 / qa10 / world_track without leaking any eval items:
  - W1 (qa1 / qa6): 1-hop latest-location & yes/no over 6-28 sentence multi-person stories (35% crisp no-think on short stories).
  - W2 (qa2): 2-hop object-carry tracking (`object -> holder -> holder's latest room`) across silent carry moves (0 false 'unknown').
  - W3 (qa3): 3-hop chronological `before`-room tracking across 30+ diverse rooms (eliminates infinite room-list hallucination).
  - W4 (qa4): 2-arg directional spatial direct + inverse (`What is north of X?` vs `What is X south of?`, subject vs anchor check).
  - W5 (qa5): 3-arg transfer-role disambiguation (`Who gave`, `Who received`, `What did X give to Y`) across re-transfers.

Strict zero-leak & Data Studio lint guarantees:
  - Filters out any 8-gram hitting `data/bench/`.
  - Pure plain-English `<|think|>` with ZERO `->`, `=>`, `Q:`, or `Goal:` notation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import build_mix23, gen_fol_cot

_PEOPLE = (
    "Arthur", "Bram", "Clara", "Diana", "Elena", "Felix", "Grace", "Henry",
    "Iris", "Jonas", "Kieran", "Lydia", "Marcus", "Nadia", "Oscar", "Petra",
    "Roman", "Sonia", "Theo", "Vera", "Owen", "Maya", "Simon", "Nora",
    "Caleb", "Tessa", "Miles", "Hazel", "Julian", "Maren", "Victor", "Ruby",
)

_ROOMS = (
    "kitchen", "garden", "office", "hallway", "bedroom", "bathroom",
    "library", "studio", "garage", "attic", "cellar", "lobby",
    "balcony", "terrace", "workshop", "courtyard", "sunroom", "parlor",
    "study", "foyer", "loft", "veranda", "conservatory", "dining room",
    "living room", "greenhouse", "gallery", "laundry", "den", "arcade",
)

_OBJECTS = (
    "lantern", "kettle", "compass", "notebook", "umbrella", "teacup",
    "wrench", "scarf", "parcel", "violin", "satchel", "keychain",
    "canteen", "trophy", "pillow", "bucket", "scroll", "radio",
    "apple", "football", "milk", "camera", "helmet", "clock",
)

_MOVE_VERBS = (
    "{p} went to the {r}.",
    "{p} moved to the {r}.",
    "{p} traveled to the {r}.",
    "{p} journeyed to the {r}.",
    "{p} walked back to the {r}.",
    "{p} headed into the {r}.",
)

_PICK_VERBS = (
    "{p} picked up the {o} there.",
    "{p} grabbed the {o} there.",
    "{p} got the {o} there.",
    "{p} took the {o} there.",
)

_DROP_VERBS = (
    "{p} dropped the {o} there.",
    "{p} put down the {o}.",
    "{p} left the {o} there.",
    "{p} discarded the {o}.",
)

_DIRS = ("north", "south", "east", "west")
_OPP = {"north": "south", "south": "north", "east": "west", "west": "east"}


def _gen_w1_latest_loc(r: random.Random) -> tuple[str, str, str]:
    """W1: 1-hop latest-location & yes/no tracking over 6-28 sentence multi-person stories."""
    n_people = r.randint(3, 5)
    people = r.sample(_PEOPLE, n_people)
    rooms = r.sample(_ROOMS, r.randint(5, 8))
    n_sents = r.randint(6, 26)
    loc: dict[str, str] = {}
    hist: dict[str, list[str]] = {p: [] for p in people}
    sents: list[str] = []

    for _ in range(n_sents):
        p = r.choice(people)
        cur = loc.get(p)
        nxt = r.choice([rm for rm in rooms if rm != cur])
        loc[p] = nxt
        hist[p].append(nxt)
        sents.append(r.choice(_MOVE_VERBS).format(p=p, r=nxt))

    moved = [p for p in people if hist[p]]
    tgt = r.choice(moved)
    final_rm = loc[tgt]
    story = " ".join(sents)

    if r.random() < 0.42:
        # Yes/No location query (targets bAbI qa6!)
        ask_yes = r.random() < 0.50
        q_rm = final_rm if ask_yes else r.choice([rm for rm in rooms if rm != final_rm])
        q = r.choice((f"Is {tgt} in the {q_rm}?", f"Is {tgt} currently in the {q_rm}?"))
        ans = "yes" if ask_yes else "no"
        if n_sents <= 9 and r.random() < 0.35:
            think = ""
        else:
            chain = ", then ".join(hist[tgt][-4:])
            if ask_yes:
                think = f"Track {tgt} only (ignore other people). Moves for {tgt}: {chain}. Latest place is the {final_rm}, which matches the {q_rm}. So yes."
            else:
                think = f"Track {tgt} only (ignore other people). Moves for {tgt}: {chain}. Latest place is the {final_rm}, not the {q_rm}. So no."
    else:
        q = r.choice((f"Where is {tgt}?", f"Where is {tgt} now?"))
        ans = final_rm
        if n_sents <= 9 and r.random() < 0.35:
            think = ""
        else:
            chain = ", then ".join(hist[tgt][-4:])
            think = f"Track {tgt} only (ignore other people). Moves for {tgt}: {chain}. Latest location for {tgt} is {final_rm}."

    prompt = f"{story}\n{q}" if r.random() < 0.5 else f"{story} {q}"
    return prompt, think, ans


def _gen_w2_object_carry(r: random.Random) -> tuple[str, str, str]:
    """W2: 2-hop object carry tracking (`object -> holder -> holder's latest room`) across silent carry steps."""
    people = r.sample(_PEOPLE, r.randint(3, 5))
    rooms = r.sample(_ROOMS, r.randint(5, 8))
    objs = r.sample(_OBJECTS, r.randint(2, 4))

    p_loc: dict[str, str] = {}
    o_loc: dict[str, str] = {}
    o_holder: dict[str, str | None] = {o: None for o in objs}
    o_trace: dict[str, list[str]] = {o: [] for o in objs}
    sents: list[str] = []

    # Initial placement of people
    for p in people:
        rm = r.choice(rooms)
        p_loc[p] = rm
        sents.append(r.choice(_MOVE_VERBS).format(p=p, r=rm))

    # Place objects via pickup by someone already in a room
    for o in objs:
        p = r.choice(people)
        o_holder[o] = p
        o_loc[o] = p_loc[p]
        o_trace[o].append(f"{p} picked up the {o} in the {p_loc[p]}")
        sents.append(r.choice(_PICK_VERBS).format(p=p, o=o))

    n_steps = r.randint(7, 22)
    for _ in range(n_steps):
        roll = r.random()
        if roll < 0.65:
            p = r.choice(people)
            nxt = r.choice([rm for rm in rooms if rm != p_loc[p]])
            p_loc[p] = nxt
            sents.append(r.choice(_MOVE_VERBS).format(p=p, r=nxt))
            for o in objs:
                if o_holder[o] == p:
                    o_loc[o] = nxt
                    o_trace[o].append(f"{p} carried it to the {nxt}")
        elif roll < 0.85:
            held = [o for o in objs if o_holder[o] is not None]
            if held:
                o = r.choice(held)
                p = o_holder[o]
                o_holder[o] = None
                o_loc[o] = p_loc[p]
                o_trace[o].append(f"{p} left it in the {p_loc[p]}")
                sents.append(r.choice(_DROP_VERBS).format(p=p, o=o))
        else:
            free = [o for o in objs if o_holder[o] is None]
            if free:
                o = r.choice(free)
                # Move a person to o's room if nobody is there
                here = [p for p in people if p_loc[p] == o_loc[o]]
                if not here:
                    p = r.choice(people)
                    p_loc[p] = o_loc[o]
                    sents.append(r.choice(_MOVE_VERBS).format(p=p, r=o_loc[o]))
                    for o2 in objs:
                        if o_holder[o2] == p:
                            o_loc[o2] = o_loc[o]
                            o_trace[o2].append(f"{p} carried it to the {o_loc[o]}")
                else:
                    p = r.choice(here)
                o_holder[o] = p
                o_trace[o].append(f"{p} picked it up in the {o_loc[o]}")
                sents.append(r.choice(_PICK_VERBS).format(p=p, o=o))

    tgt = r.choice(objs)
    ans = o_loc[tgt]
    story = " ".join(sents)
    q = r.choice((f"Where is the {tgt}?", f"Where is the {tgt} now?"))
    holder_note = (
        f"Still carried by {o_holder[tgt]}, whose latest room is the {ans}."
        if o_holder[tgt] is not None
        else f"It was left in the {ans} and not moved afterward."
    )
    steps_s = "; ".join(o_trace[tgt][-5:])
    think = (
        f"Track the {tgt} only (ignore other objects; a carried object moves silently with its holder). "
        f"Trace: {steps_s}. {holder_note} Answer: {ans}."
    )
    prompt = f"{story}\n{q}" if r.random() < 0.5 else f"{story} {q}"
    return prompt, think, ans


def _gen_w3_before_room(r: random.Random) -> tuple[str, str, str]:
    """W3: 3-hop chronological `before`-room tracking across 30+ rooms (fixes bAbI qa3!)."""
    people = r.sample(_PEOPLE, r.randint(3, 4))
    rooms = r.sample(_ROOMS, r.randint(6, 9))
    objs = r.sample(_OBJECTS, r.randint(2, 3))
    tgt = objs[0]

    p_loc: dict[str, str] = {}
    o_holder: dict[str, str | None] = {o: None for o in objs}
    o_loc: dict[str, str] = {}
    tgt_rooms: list[str] = []
    tgt_events: list[str] = []
    sents: list[str] = []

    for p in people:
        rm = r.choice(rooms)
        p_loc[p] = rm
        sents.append(r.choice(_MOVE_VERBS).format(p=p, r=rm))

    # Pick up target object in initial room
    carrier = people[0]
    o_holder[tgt] = carrier
    o_loc[tgt] = p_loc[carrier]
    tgt_rooms.append(p_loc[carrier])
    tgt_events.append(f"{carrier} picked up the {tgt} in the {p_loc[carrier]}")
    sents.append(r.choice(_PICK_VERBS).format(p=carrier, o=tgt))

    # Give decoy object to another person
    for dec_o in objs[1:]:
        dp = r.choice(people[1:])
        o_holder[dec_o] = dp
        o_loc[dec_o] = p_loc[dp]
        sents.append(r.choice(_PICK_VERBS).format(p=dp, o=dec_o))

    # Guarantee 2-4 distinct room transitions for tgt, interleaved with distractor moves & handoffs
    n_hops = r.randint(2, 4)
    for hop in range(n_hops):
        # 1-3 distractor moves by other people
        for _ in range(r.randint(1, 3)):
            op = r.choice([p for p in people if p != o_holder[tgt]])
            nrm = r.choice([rm for rm in rooms if rm != p_loc[op]])
            p_loc[op] = nrm
            sents.append(r.choice(_MOVE_VERBS).format(p=op, r=nrm))
            for dec_o in objs[1:]:
                if o_holder[dec_o] == op:
                    o_loc[dec_o] = nrm
        # Optional handoff (drop + new person walks in + picks up)
        if hop > 0 and r.random() < 0.45:
            old_c = o_holder[tgt]
            cur_rm = p_loc[old_c]
            o_holder[tgt] = None
            sents.append(r.choice(_DROP_VERBS).format(p=old_c, o=tgt))
            tgt_events.append(f"{old_c} dropped it in the {cur_rm}")
            new_c = r.choice([p for p in people if p != old_c])
            if p_loc[new_c] != cur_rm:
                p_loc[new_c] = cur_rm
                sents.append(r.choice(_MOVE_VERBS).format(p=new_c, r=cur_rm))
            o_holder[tgt] = new_c
            sents.append(r.choice(_PICK_VERBS).format(p=new_c, o=tgt))
            tgt_events.append(f"{new_c} picked it up in the {cur_rm}")
        # Carry tgt to a fresh distinct room (never equal to previous room)
        c_p = o_holder[tgt]
        avail = [rm for rm in rooms if rm != tgt_rooms[-1]]
        # Prefer a room not yet in tgt_rooms so "before the X" is 100% unambiguous!
        fresh = [rm for rm in avail if rm not in tgt_rooms]
        nxt_rm = r.choice(fresh if fresh else avail)
        p_loc[c_p] = nxt_rm
        o_loc[tgt] = nxt_rm
        tgt_rooms.append(nxt_rm)
        tgt_events.append(f"{c_p} carried it to the {nxt_rm}")
        sents.append(r.choice(_MOVE_VERBS).format(p=c_p, r=nxt_rm))

    # Optional trailing drop & distractor moves
    if r.random() < 0.5:
        c_p = o_holder[tgt]
        o_holder[tgt] = None
        sents.append(r.choice(_DROP_VERBS).format(p=c_p, o=tgt))
        tgt_events.append(f"{c_p} left it in the {tgt_rooms[-1]}")
    for _ in range(r.randint(0, 2)):
        op = r.choice(people)
        if op != o_holder[tgt]:
            nrm = r.choice([rm for rm in rooms if rm != p_loc[op]])
            p_loc[op] = nrm
            sents.append(r.choice(_MOVE_VERBS).format(p=op, r=nrm))

    # Query a room that appeared strictly once at index >= 1 (usually the final room, sometimes an earlier one)
    uniq_idxs = [i for i in range(1, len(tgt_rooms)) if tgt_rooms.count(tgt_rooms[i]) == 1]
    q_idx = uniq_idxs[-1] if (uniq_idxs and r.random() < 0.75) else r.choice(uniq_idxs)
    ref_rm = tgt_rooms[q_idx]
    ans = tgt_rooms[q_idx - 1]
    story = " ".join(sents)
    q = f"Where was the {tgt} before the {ref_rm}?"
    ev_s = "; ".join(tgt_events)
    seq_s = ", ".join(tgt_rooms)
    think = (
        f"Trace only the {tgt} chronologically (ignore other objects): {ev_s}. "
        f"Room sequence for the {tgt}: {seq_s}. "
        f"Immediately before the {ref_rm}, the {tgt} was in the {ans}."
    )
    prompt = f"{story}\n{q}" if r.random() < 0.5 else f"{story} {q}"
    return prompt, think, ans


def _gen_w4_spatial_rel(r: random.Random) -> tuple[str, str, str]:
    """W4: 2-arg directional spatial direct + inverse (`What is north of X?` vs `What is X south of?`)."""
    n_rooms = r.randint(3, 4)
    rms = r.sample(_ROOMS, n_rooms)
    # Build a small tree of 2 or 3 distinct directional edges (each pair has a unique direct/inverse answer)
    # Use distinct directions on the anchor so "What is DIR of X?" is 100% unique!
    d1, d2 = r.sample(_DIRS, 2)
    a, b, c = rms[0], rms[1], rms[2]
    edges = [(a, d1, b), (b, d2, c)]
    if n_rooms == 4:
        d3 = r.choice([d for d in _DIRS if d != _OPP[d2]])
        edges.append((c, d3, rms[3]))

    # Render each edge either forward ("A is north of B") or inverse ("B is south of A")
    sents = []
    facts_desc = []
    for u, d_uv, v in edges:
        if r.random() < 0.5:
            sents.append(f"The {u} is {d_uv} of the {v}.")
            facts_desc.append((u, d_uv, v, False))
        else:
            sents.append(f"The {v} is {_OPP[d_uv]} of the {u}.")
            facts_desc.append((u, d_uv, v, True))
    r.shuffle(sents)
    story = " ".join(sents)

    # Pick one edge to query in one of 4 forms (both direct and inverse, both "What is DIR of X?" and "What is X DIR of?")
    # Ensure uniqueness across all edges!
    cand_qs = []
    for u, d_uv, v, _ in facts_desc:
        opp = _OPP[d_uv]
        # 1) "What is d_uv of the v?" -> u  (unique if no other edge has (x, d_uv, v) or (v, opp, x))
        if sum(1 for x, dx, y, _ in facts_desc if (dx == d_uv and y == v) or (dx == opp and x == v)) == 1:
            cand_qs.append((f"What is {d_uv} of the {v}?", u, f"The {u} is {d_uv} of the {v} (equivalently, the {v} is {opp} of the {u}). Asked what sits {d_uv} of the {v}: that is the {u}."))
            cand_qs.append((f"What is the {u} {d_uv} of?", v, f"The {u} is {d_uv} of the {v}. Asked what the {u} is {d_uv} of (the anchor): that is the {v}."))
        if sum(1 for x, dx, y, _ in facts_desc if (dx == opp and y == u) or (dx == d_uv and x == u)) == 1:
            cand_qs.append((f"What is {opp} of the {u}?", v, f"The {u} is {d_uv} of the {v}, which means the {v} is {opp} of the {u}. Asked what sits {opp} of the {u}: that is the {v}."))
            cand_qs.append((f"What is the {v} {opp} of?", u, f"The {v} is {opp} of the {u}. Asked what the {v} is {opp} of (the anchor): that is the {u}."))

    q, ans, think = r.choice(cand_qs)
    if r.random() < 0.20:
        think = ""
    prompt = f"{story}\n{q}" if r.random() < 0.5 else f"{story} {q}"
    return prompt, think, ans


def _gen_w5_transfer_roles(r: random.Random) -> tuple[str, str, str]:
    """W5: 3-arg transfer-role disambiguation (`Who gave`, `Who received`, `What did X give to Y`)."""
    people = r.sample(_PEOPLE, r.randint(3, 5))
    rooms = r.sample(_ROOMS, r.randint(4, 6))
    objs = r.sample(_OBJECTS, r.randint(2, 3))

    sents = []
    # Mix movement and object pickups with 2-4 transfer events
    for p in people[:3]:
        sents.append(r.choice(_MOVE_VERBS).format(p=p, r=r.choice(rooms)))

    transfers = []  # (giver, obj, recip)
    n_tr = r.randint(2, 4)
    used_pairs = set()
    for t_i in range(n_tr):
        o = objs[t_i % len(objs)]
        if t_i > 0 and r.random() < 0.45:
            # Chain transfer: previous recipient passes the same object onward!
            g = transfers[-1][2]
            o = transfers[-1][1]
            rec = r.choice([p for p in people if p != g])
        else:
            g, rec = r.sample(people, 2)
        transfers.append((g, o, rec))
        used_pairs.add((g, rec))
        verb_t = r.choice((
            f"{g} gave the {o} to {rec}.",
            f"{g} handed the {o} to {rec}.",
            f"{g} passed the {o} to {rec}.",
        ))
        sents.append(verb_t)
        if r.random() < 0.55:
            sents.append(r.choice(_MOVE_VERBS).format(p=r.choice(people), r=r.choice(rooms)))

    # Pick the LAST transfer for a chosen object (so "Who gave the X?" / "Who received the X?" is unambiguous!)
    tgt_o = r.choice([tr[1] for tr in transfers])
    o_trs = [tr for tr in transfers if tr[1] == tgt_o]
    g, o, rec = o_trs[-1]

    role_modes = [
        ("giver_to", f"Who gave the {o} to {rec}?", g, f"Asked for the giver (who gave the {o} to {rec}). Latest transfer of the {o}: {g} gave the {o} to {rec}. Giver is {g}."),
        ("recip_from", f"Who received the {o} from {g}?", rec, f"Asked for the recipient (who got the {o} from {g}). Transfer: {g} gave the {o} to {rec}. Recipient is {rec}."),
        ("giver_plain", f"Who gave the {o}?", g, f"Asked for the giver of the {o}. Latest transfer: {g} gave the {o} to {rec}. Giver is {g}."),
        ("recip_plain", f"Who received the {o}?", rec, f"Asked for the recipient of the {o}. Latest transfer: {g} gave the {o} to {rec}. Recipient is {rec}."),
    ]
    # Add "What did g give to rec?" whenever (g, rec) only transferred one object!
    pair_objs = {tr[1] for tr in transfers if tr[0] == g and tr[2] == rec}
    if len(pair_objs) == 1:
        role_modes.append((
            "what_obj",
            f"What did {g} give to {rec}?",
            o,
            f"Asked for the object (WHAT {g} gave to {rec}, not a person). Transfer: {g} gave the {o} to {rec}. Object is {o}.",
        ))
        role_modes.append((
            "what_obj2",
            f"What did {g} pass to {rec}?",
            o,
            f"Asked for the object (WHAT {g} passed to {rec}, not a person). Transfer: {g} gave the {o} to {rec}. Object is {o}.",
        ))

    _, q, ans, think = r.choice(role_modes)
    story = " ".join(sents)
    prompt = f"{story}\n{q}" if r.random() < 0.5 else f"{story} {q}"
    return prompt, think, ans


def generate_world_state_dataset(
    n_docs: int = 32000,
    seed: int = 2026262,
    bench_dir: Path | None = None,
) -> tuple[list[str], dict]:
    r = random.Random(seed)
    ban_8 = gen_fol_cot._load_bench_8grams(bench_dir) if (bench_dir and bench_dir.exists()) else set()
    plan = (
        ("w1_latest_loc", int(n_docs * 0.235), _gen_w1_latest_loc),
        ("w2_object_carry", int(n_docs * 0.235), _gen_w2_object_carry),
        ("w3_before_room", int(n_docs * 0.205), _gen_w3_before_room),
        ("w4_spatial_rel", int(n_docs * 0.170), _gen_w4_spatial_rel),
        ("w5_transfer_role", n_docs - int(n_docs * 0.235) * 2 - int(n_docs * 0.205) - int(n_docs * 0.170), _gen_w5_transfer_roles),
    )

    docs: list[str] = []
    seen: set[str] = set()
    counts: Counter = Counter()
    rejected = 0

    for name, target, fn in plan:
        tries = 0
        while counts[name] < target and tries < target * 6:
            tries += 1
            pr, th, ans = fn(r)
            assert "->" not in th and "=>" not in th and "Q:" not in th and "Goal:" not in th
            if pr in seen:
                continue
            if ban_8 and gen_fol_cot._has_8gram_hit(pr + " " + th, ban_8):
                rejected += 1
                continue
            seen.add(pr)
            rep = f"<|think|>{th}<|/think|>{ans}" if th else ans
            docs.append(build_mix23._format_turns_doc([(pr, rep)]))
            counts[name] += 1

    r.shuffle(docs)
    return docs, {"n_docs": len(docs), "counts": dict(counts), "rejected_8gram": rejected}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/mix26/train/world_state_cot_v1-train.txt"))
    ap.add_argument("--n", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=2026262)
    a = ap.parse_args()
    docs, st = generate_world_state_dataset(n_docs=a.n, seed=a.seed, bench_dir=ROOT / "data/bench")
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(docs), encoding="utf-8")
    print(json.dumps(st, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

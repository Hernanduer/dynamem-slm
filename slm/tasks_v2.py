"""Tasks v2: Five procedural Chain-of-Thought (CoT) & RLVR-verifiable task generators.

Backed by the shared affordance-typed semantic lexicon (`slm.lexicon`):
  1. `igsm`         — iGSM / GSM-Infinite dependency-DAG arithmetic over named branches/warehouses
                      and reviewed countable merchandise (rejecting trivial `B-A` cancellation,
                      with singular/plural agreement, prompt-order topological tie-breaking,
                      training-only Part-2.2 retries, and domain-matched liquid transfers).
  2. `clrs_algo`    — CLRS-Text algorithmic traces (binary search, distance-controlled BFS,
                      1D DP max-non-adjacent / min-stair cost, infix & nested-tree RPN eval),
                      strictly hash-partitioned (fail-closed) across train and held splits.
  3. `pddl_plan`    — reasoning-core PDDL symbolic planning solved by exact BFS (coherent
                      building-typed robot courier with natural display labels, inventory-state
                      workshop crafting with pre-stocked intermediates & alternative paths, and
                      non-isomorphic 3/4-item ferry crossings with varied capacities/start banks).
  4. `causal_graph` — rlcausal Structural Causal Models (abstract linear equations, fictional
                      positive-index named models, abstract Boolean circuits, and strictly
                      monotone named event chains; obs, do(X=v), and 3-step counterfactuals).
  5. `logic_puzzle` — Enigmata / reasoning-gym verified SAT & constraint puzzles (Knights &
                      Knaves with full unambiguous names & deductive elimination counts, 1D
                      Mini-Zebra ordering excluding every single-clue-determined query, and
                      residue-stratified modular calendar/clock & Caesar shift).

Design invariants:
  - Disjoint v2 entity pools (`slm.lexicon`) and fail-closed hash-partitioned numeric/modular
    splits between `SPLIT == "train"` and `SPLIT == "held"`.
  - Zero D105 benchmark leakage across all 8 benchmark families (Boxes, ProofWriter, CLUTRR,
    StepGame, bAbI, MCTest, MuSR, QuALITY).
  - Compact structured reasoning traces with zero RLVR `_DSL_LEAK_RE` hits and 100% pass rate
    on `slm.rlvr_think.audit_think_quality()`. Evaluation traces (`not training`) are
    deterministic from the visible prompt.
  - Standalone importable (`import slm.tasks_v2`) with strict protocol-aware exact verifiers
    (`verify_v2`) and tokenizer-budget-enforced RLVR sampler (`sample_v2_problem`).
"""
from collections import deque
from fractions import Fraction
import heapq
import itertools
import math
import re
import zlib

from . import lexicon as L
from .tok import END, THINK

_DAYS = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _tasks():
    """Lazy import of `slm.tasks` so `import slm.tasks_v2` works standalone without circular import."""
    from . import tasks
    return tasks


def _is_held():
    return _tasks().SPLIT == "held"


def _is_stage2():
    T = _tasks()
    return T.REACH > T.STEPS


def _split_matches(key, held, mod=5):
    """Deterministic 80/20 train/held partition by canonical problem key (fail-closed)."""
    is_h = (zlib.crc32(key.encode("utf-8")) % mod) == 0
    return is_h == bool(held)


def _fmt_rhs(val):
    """Parenthesize negative right-hand operands so subtraction never prints `5--7`."""
    return f"({val})" if val < 0 else str(val)


def _fits_budget_text(prompt, plan, answer, tok=None):
    """Enforce total, thought, and generated-reply token budgets for both training and RLVR."""
    if tok is not None:
        p_t = len(tok.enc(prompt))
        th_t = len(tok.enc(plan))
        a_t = len(tok.enc(answer))
        if len(tok):
            return (p_t + th_t + a_t + 6) <= 440 and th_t <= 360 and (th_t + a_t + 4) <= 420
        # Byte vocabulary: keep thought strictly below the harness's 512-byte max_think cap
        return (p_t + th_t + a_t + 6) <= 1100 and th_t <= 460 and (th_t + a_t + 4) <= 520
    return (len(prompt) + len(plan) + len(answer)) <= 1050 and len(plan) <= 450


def _fits_budget(w, prompt, plan, answer):
    """Ensure the generated turn stays compact (never rejects on small `w.left`)."""
    return _fits_budget_text(prompt, plan, answer, tok=w.tok)


def _make_think_policy(w, prompt, plan, answer, cues=(), meta=None):
    """Emit `<think>plan<end>` + optional 1-step `<asst>` cue routing pointer + `answer`."""
    T = _tasks()
    if meta is not None:
        w.meta = meta
    cue_hit = None
    if len(w.tok) and cues:
        is_u = getattr(w.tok, "is_unigram", False)
        low = prompt.lower()
        for cand in cues:
            pos = low.find(cand.lower())
            if pos < 0:
                continue
            raw = prompt[pos:pos + len(cand)]
            if is_u:
                sp = T._spot_word(w, prompt, pos, raw, strip_cap=False)
                cue_w = raw.split()[0].strip(".,?!:-")
            else:
                sp = T._spot_word(w, prompt, pos, raw, strip_cap=(len(raw) > 1 and raw[0].isupper()))
                cue_w = cand.lower().split()[0].strip(".,?!:-")
            if sp and cue_w and 1 <= len(w.tok.enc(cue_w)) <= T.SLOTS:
                cue_hit = (cue_w, sp)
                break

    def policy(env):
        if env is None:
            return answer
        t_start, _ = env.emit_think(plan)
        if cue_hit is not None:
            cw, (ci, cj) = cue_hit
            env.think_at_turn(t_start - 1, [cw], [(1 + ci, 1 + cj)])
        return answer

    return policy


# ---------------------------------------------------------------------------
# 1. t_igsm — Dependency-DAG multi-step arithmetic + domain-matched transfers
# ---------------------------------------------------------------------------

def _gen_igsm(r, stage2, held, training):
    places_all = L.WAREHOUSES_HE if held else L.WAREHOUSES_TR
    merch_all = L.MERCHANDISE_HE if held else L.MERCHANDISE_TR

    item_sg, item_pl = r.choice(merch_all)
    item_stems = L.stem_variants(item_sg) | L.stem_variants(item_pl)
    places = [p for p in places_all if L.stem_variants(p).isdisjoint(item_stems)]

    n_core = r.randint(4, 6) if stage2 else r.randint(3, 4)
    n_dist = r.randint(1, 3) if stage2 else r.randint(0, 1)
    n_total = min(len(places), n_core + n_dist)
    chosen_places = r.sample(places, n_total)
    site_sg, site_pl = r.choice((("warehouse", "warehouses"), ("branch", "branches")))

    vals = {}
    exprs = {}  # idx -> (kind, args, text)
    parents = {}

    def _item_noun(k):
        return item_sg if k == 1 else item_pl

    n_roots = 2 if n_core >= 4 else 1
    for i in range(n_core):
        p = chosen_places[i]
        if i < n_roots:
            v = r.randint(2, 18 if stage2 else 12)
            vals[i] = v
            parents[i] = ()
            exprs[i] = ("const", (v,), f"The {p} {site_sg} has {v} {item_pl}.")
        else:
            op_choices = ("add_k", "sub_k", "mul_k", "add_two", "diff_two") if i >= 2 else ("add_k", "sub_k", "mul_k")
            op = r.choice(op_choices)
            p1 = i - 1 if (i == n_core - 1 or r.random() < 0.7) else r.randrange(i)
            v1 = vals[p1]
            n1 = chosen_places[p1]
            if op == "mul_k" and v1 <= 40:
                m = r.randint(2, 4 if stage2 else 3)
                v = v1 * m
                vals[i] = v
                parents[i] = (p1,)
                mult_s = "twice" if m == 2 else f"{m} times"
                exprs[i] = ("mul_k", (p1, m), f"The {p} {site_sg} has {mult_s} as many {item_pl} as the {n1} {site_sg}.")
            elif op == "add_two" and i >= 2:
                p2 = r.choice([j for j in range(i) if j != p1])
                n2 = chosen_places[p2]
                v = v1 + vals[p2]
                vals[i] = v
                parents[i] = (p1, p2)
                exprs[i] = ("add_two", (p1, p2), f"The {p} {site_sg} has as many {item_pl} as the {n1} and {n2} {site_pl} combined.")
            elif op == "diff_two" and i >= 2:
                # Reject pairs where one node is a direct add_k/sub_k child of the other (avoids trivial B-A = k cancellation!)
                def _trivial_diff(a_i, b_i):
                    ka, aa, _ = exprs[a_i]
                    kb, ab, _ = exprs[b_i]
                    if ka in ("add_k", "sub_k") and aa[0] == b_i:
                        return True
                    if kb in ("add_k", "sub_k") and ab[0] == a_i:
                        return True
                    return False

                others = [j for j in range(i) if j != p1 and abs(vals[j] - v1) >= 1 and not _trivial_diff(p1, j)]
                if others:
                    p2 = r.choice(others)
                    hi, lo = (p1, p2) if v1 > vals[p2] else (p2, p1)
                    v = vals[hi] - vals[lo]
                    vals[i] = v
                    parents[i] = (hi, lo)
                    exprs[i] = (
                        "diff_two",
                        (hi, lo),
                        f"The {p} {site_sg} has a {item_sg} count equal to the difference between the counts at the {chosen_places[hi]} and {chosen_places[lo]} {site_pl}.",
                    )
                else:
                    k = r.randint(2, 12)
                    vals[i] = v1 + k
                    parents[i] = (p1,)
                    exprs[i] = ("add_k", (p1, k), f"The {p} {site_sg} has {k} more {_item_noun(k)} than the {n1} {site_sg}.")
            elif op == "sub_k" and v1 >= 4:
                k = r.randint(1, min(12, v1 - 1))
                vals[i] = v1 - k
                parents[i] = (p1,)
                exprs[i] = ("sub_k", (p1, k), f"The {p} {site_sg} has {k} fewer {_item_noun(k)} than the {n1} {site_sg}.")
            else:
                k = r.randint(2, 15)
                vals[i] = v1 + k
                parents[i] = (p1,)
                exprs[i] = ("add_k", (p1, k), f"The {p} {site_sg} has {k} more {_item_noun(k)} than the {n1} {site_sg}.")

    for i in range(n_core, n_total):
        p = chosen_places[i]
        if r.random() < 0.5:
            v = r.randint(3, 25)
            vals[i] = v
            parents[i] = ()
            exprs[i] = ("const", (v,), f"The {p} {site_sg} has {v} {item_pl}.")
        else:
            p1 = r.randrange(i)
            k = r.randint(2, 9)
            vals[i] = vals[p1] + k
            parents[i] = (p1,)
            exprs[i] = ("add_k", (p1, k), f"The {p} {site_sg} has {k} more {_item_noun(k)} than the {chosen_places[p1]} {site_sg}.")

    target = n_core - 1
    order = list(range(n_total))
    r.shuffle(order)
    prompt_rank = {node_i: pos_i for pos_i, node_i in enumerate(order)}
    stmts = " ".join(exprs[i][2] for i in order)
    prompt = f"{stmts} How many {item_pl} does the {chosen_places[target]} {site_sg} have?"

    anc = set()
    stack = [target]
    while stack:
        u = stack.pop()
        if u in anc:
            continue
        anc.add(u)
        for par in parents[u]:
            stack.append(par)

    indeg = {u: len(set(parents[u]) & anc) for u in anc}
    children = {u: [] for u in anc}
    for u in anc:
        for par in set(parents[u]) & anc:
            children[par].append(u)
    heap = [(prompt_rank[u], u) for u in anc if indeg[u] == 0]
    heapq.heapify(heap)
    topo = []
    while heap:
        _, u = heapq.heappop(heap)
        topo.append(u)
        for ch in children[u]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heapq.heappush(heap, (prompt_rank[ch], ch))

    retry_idx = -1
    computed = [u for u in topo if exprs[u][0] != "const"]
    if training and len(computed) >= 2 and r.random() < 0.15:
        retry_idx = r.choice(computed)

    lead = r.choice((
        f"User wants to know {item_pl} in the {chosen_places[target]} {site_sg}.",
        f"Find how many {item_pl} the {chosen_places[target]} {site_sg} has.",
        f"Need {chosen_places[target]} ({item_pl}).",
    ))
    steps = [lead]
    first_root = True
    for u in topo:
        kind, args, _ = exprs[u]
        nm = chosen_places[u]
        v = vals[u]
        if kind == "const":
            if first_root:
                steps.append(f"Initially {nm} = {v}.")
                first_root = False
            else:
                steps.append(f"{nm} = {v}.")
        elif kind == "add_k":
            p1, k = args
            eq = f"{vals[p1]} + {k}"
            if u == retry_idx:
                wrong = v + r.choice((-1, 1, 2))
                steps.append(r.choice((
                    f"{nm} has {k} more than {chosen_places[p1]}, so {eq} = {wrong}. Maybe? Wait, no, {eq} = {v}, not {wrong}. {nm} = {v}.",
                    f"{nm} = {eq} = {wrong}. Wait, {eq} is {v}, not {wrong}. {nm} = {v}.",
                )))
            else:
                steps.append(f"{nm} has {k} more than {chosen_places[p1]}: {eq} = {v}.")
        elif kind == "sub_k":
            p1, k = args
            eq = f"{vals[p1]} - {k}"
            if u == retry_idx:
                wrong = max(0, v + r.choice((-1, 1)))
                if wrong == v:
                    wrong = v + 2
                steps.append(r.choice((
                    f"{nm} has {k} fewer than {chosen_places[p1]}, so {eq} = {wrong}. Maybe? Wait, no, {eq} = {v}, not {wrong}. {nm} = {v}.",
                    f"{nm} = {eq} = {wrong}. Wait, {eq} is {v}, not {wrong}. {nm} = {v}.",
                )))
            else:
                steps.append(f"{nm} has {k} fewer than {chosen_places[p1]}: {eq} = {v}.")
        elif kind == "mul_k":
            p1, m = args
            eq = f"{vals[p1]} * {m}"
            if u == retry_idx:
                wrong = v + vals[p1]
                steps.append(r.choice((
                    f"{nm} has {m} times {chosen_places[p1]}, so {eq} = {wrong}. Maybe? Wait, no, {eq} = {v}, not {wrong}. {nm} = {v}.",
                    f"{nm} = {eq} = {wrong}. Wait, {eq} is {v}, not {wrong}. {nm} = {v}.",
                )))
            else:
                steps.append(f"{nm} has {m} times {chosen_places[p1]}: {eq} = {v}.")
        elif kind == "add_two":
            p1, p2 = args
            eq = f"{vals[p1]} + {vals[p2]}"
            if u == retry_idx:
                wrong = v + r.choice((-2, 2))
                steps.append(r.choice((
                    f"{nm} combines {chosen_places[p1]} and {chosen_places[p2]}, so {eq} = {wrong}. Maybe? Wait, no, {eq} = {v}, not {wrong}. {nm} = {v}.",
                    f"{nm} = {eq} = {wrong}. Wait, {eq} is {v}, not {wrong}. {nm} = {v}.",
                )))
            else:
                steps.append(f"{nm} combines {chosen_places[p1]} and {chosen_places[p2]}: {eq} = {v}.")
        else:  # diff_two
            p1, p2 = args
            eq = f"{vals[p1]} - {vals[p2]}"
            if u == retry_idx:
                wrong = max(0, v + r.choice((-1, 2)))
                if wrong == v:
                    wrong = v + 1
                steps.append(r.choice((
                    f"{nm} is the difference of {chosen_places[p1]} and {chosen_places[p2]}, so {eq} = {wrong}. Maybe? Wait, no, {eq} = {v}, not {wrong}. {nm} = {v}.",
                    f"{nm} = {eq} = {wrong}. Wait, {eq} is {v}, not {wrong}. {nm} = {v}.",
                )))
            else:
                steps.append(f"{nm} is the difference of {chosen_places[p1]} and {chosen_places[p2]}: {eq} = {v}.")

    steps.append(f"Answer: {vals[target]}.")
    plan = " ".join(steps)
    ans = str(vals[target])
    meta = {
        "type": "int",
        "sub": "int",
        "target": chosen_places[target],
        "item": item_pl,
        "n_anc": len(topo),
        "n_dist": n_total - len(topo),
    }
    return prompt, plan, ans, ("How", "many", item_pl), meta


def _fmt_frac(f):
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _fmt_frac_factor(f):
    s = _fmt_frac(f)
    return f"({s})" if "/" in s else s


def _join_and(items):
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _fmt_term_dec(f, max_places=4):
    """Exact terminating decimal string for `Fraction`, or None if non-terminating / >max_places."""
    d = f.denominator
    a = b = 0
    while d % 2 == 0:
        d //= 2
        a += 1
    while d % 5 == 0:
        d //= 5
        b += 1
    if d != 1:
        return None
    k = max(a, b)
    if k > max_places:
        return None
    if k == 0:
        return str(f.numerator)
    scale = 10 ** k
    val = f.numerator * (scale // f.denominator)
    whole, frac = divmod(val, scale)
    s = f"{whole}.{frac:0{k}d}".rstrip("0").rstrip(".")
    return s


def _gen_transfer(r, stage2, held):
    """Domain-matched equal-capacity fractional liquid-transfer state tracking."""
    dom = r.choice(L.LIQUID_DOMAINS_HE if held else L.LIQUID_DOMAINS_TR)
    vessel_kind = r.choice(dom["vessels"])
    liq = r.choice(dom["liquids"])
    n_v = 4 if stage2 and r.random() < 0.45 else 3
    colors = list(r.sample(dom["colors"], n_v))
    vessels = [f"{c} {vessel_kind}" for c in colors]
    short = {v: c for v, c in zip(vessels, colors)}

    state = {v: Fraction(0) for v in vessels}
    state[vessels[0]] = Fraction(1)
    n_ops = r.randint(2, 3) if stage2 else 2
    frac_opts = ((Fraction(1, 2), "half"), (Fraction(1, 4), "a quarter")) if stage2 else ((Fraction(1, 2), "half"),)
    if stage2 and r.random() < 0.35:
        frac_opts = frac_opts + ((Fraction(1, 3), "a third"),)

    all_s = _join_and([f"the {v}" for v in vessels])
    others_s = _join_and([f"the {v}" for v in vessels[1:]])
    stmts = [
        f"There are {n_v} equal-sized {vessel_kind}s ({all_s}), each large enough to hold 1 full unit of {liq}. "
        f"Initially, the {vessels[0]} holds 1 unit of {liq}, while {others_s} are empty."
    ]
    ops_log = []
    for _ in range(n_ops):
        nonempty = [v for v in vessels if state[v] > 0]
        src = nonempty[-1] if (len(ops_log) > 0 and len(nonempty) >= 2 and r.random() < 0.70) else r.choice(nonempty)
        dst = r.choice([v for v in vessels if v != src])
        fr, fr_w = r.choice(frac_opts)
        before_src = state[src]
        before_dst = state[dst]
        amt = before_src * fr
        state[src] -= amt
        state[dst] += amt
        stmts.append(f"Pour {fr_w} of the {liq} in the {src} into the {dst}.")
        ops_log.append((short[src], short[dst], fr, before_src, before_dst, amt, state[src], state[dst]))

    tgt = vessels[0] if r.random() < 0.40 else r.choice(vessels)
    ans = _fmt_frac(state[tgt])
    prompt = " ".join(stmts) + f" What fraction of the original {liq} is in the {tgt} now? (Reply as a reduced fraction like 1/2, or 0.)"

    # Use decimal-bridge trace when every intermediate quantity terminates cleanly (<=4 decimal places),
    # otherwise fall back to exact fractions (e.g., whenever thirds appear).
    all_term = all(
        _fmt_term_dec(x) is not None
        for _, _, fr, bs, bd, amt, asrc, adst in ops_log
        for x in (fr, bs, bd, amt, asrc, adst)
    ) and _fmt_term_dec(state[tgt]) is not None
    use_dec = all_term and r.random() < 0.60

    empty_s = _join_and(colors[1:])
    if use_dec:
        steps = [
            f"User is asking about {liq} in the {tgt}. Initially {colors[0]} is 1 and {empty_s} are 0."
        ]
        for idx, (sc, dc, fr, bs, bd, amt, asrc, adst) in enumerate(ops_log, 1):
            d_fr, d_bs, d_amt = _fmt_term_dec(fr), _fmt_term_dec(bs), _fmt_term_dec(amt)
            d_src, d_dst = _fmt_term_dec(asrc), _fmt_term_dec(adst)
            if idx == 1 and bs == 1:
                steps.append(f"Step {idx}: pour {d_fr} of {sc} into {dc}, leaving {sc}={d_src} and {dc}={d_dst}.")
            else:
                steps.append(f"Step {idx}: pour {d_fr}*{d_bs}={d_amt} from {sc} into {dc} ({sc}={d_src}, {dc}={d_dst}).")
            if idx == len(ops_log) and bd > 0 and r.random() < 0.30:
                steps.append(f"Check: {_fmt_term_dec(bd)}+{d_amt}={d_dst}.")
        d_tgt = _fmt_term_dec(state[tgt])
        if state[tgt].denominator > 1:
            steps.append(f"Reduced fraction for {short[tgt]}: {d_tgt} = {ans}.")
        else:
            steps.append(f"Result for {short[tgt]}: {ans}.")
        plan = " ".join(steps)
    else:
        steps = [
            f"User is asking about {liq} in the {tgt}. Start: {colors[0]}=1, "
            + ", ".join(f"{c}=0" for c in colors[1:]) + "."
        ]
        for idx, (sc, dc, fr, bs, _bd, amt, asrc, adst) in enumerate(ops_log, 1):
            steps.append(
                f"Step {idx}: pour {_fmt_frac_factor(fr)}*{_fmt_frac_factor(bs)}={_fmt_frac(amt)} "
                f"from {sc} to {dc} ({sc}={_fmt_frac(asrc)}, {dc}={_fmt_frac(adst)})."
            )
        steps.append(f"Target {short[tgt]} = {ans}.")
        plan = " ".join(steps)
    meta = {"type": "frac", "sub": "transfer", "domain": dom["name"]}
    return prompt, plan, ans, ("Pour", "fraction"), meta


def t_igsm(w):
    """iGSM / GSM-Infinite dependency-DAG word math + domain-matched liquid transfers."""
    for _ in range(16):
        if w.r.random() < 0.20:
            prompt, plan, ans, cues, meta = _gen_transfer(w.r, _is_stage2(), _is_held())
        else:
            prompt, plan, ans, cues, meta = _gen_igsm(w.r, _is_stage2(), _is_held(), w.training)
        if _fits_budget(w, prompt, plan, ans):
            return prompt, _make_think_policy(w, prompt, plan, ans, cues, meta=meta)
    return None


# ---------------------------------------------------------------------------
# 2. t_clrs_algo — CLRS-Text algorithmic traces (fail-closed hash-partitioned)
# ---------------------------------------------------------------------------

def _gen_bsearch(r, stage2, held):
    n = r.randint(6, 11) if stage2 else r.randint(5, 7)
    for _ in range(96):
        arr = sorted(r.sample(range(1, 95), n))
        if r.random() < 0.75:
            tgt = r.choice(arr)
        else:
            absent = [x for x in range(max(0, arr[0] - 3), arr[-1] + 4) if x not in arr]
            tgt = r.choice(absent) if absent else arr[-1] + 5
        if _split_matches(f"bsearch:{arr}:{tgt}", held):
            break
    else:
        return None

    lo, hi = 0, n - 1
    trace = [f"User wants the index of {tgt} in this sorted list of {n} items (or -1)."]
    found = -1
    step_k = 0
    while lo <= hi:
        step_k += 1
        mid = (lo + hi) // 2
        val = arr[mid]
        if val == tgt:
            trace.append(f"Step {step_k}: lo={lo}, hi={hi}, mid={mid}, a[{mid}]={val} matches {tgt}, return {mid}.")
            found = mid
            break
        if val < tgt:
            trace.append(f"Step {step_k}: lo={lo}, hi={hi}, mid={mid}, a[{mid}]={val} < {tgt}, set lo={mid + 1}.")
            lo = mid + 1
        else:
            trace.append(f"Step {step_k}: lo={lo}, hi={hi}, mid={mid}, a[{mid}]={val} > {tgt}, set hi={mid - 1}.")
            hi = mid - 1
    if found == -1:
        trace.append(f"Now lo={lo} > hi={hi}, so {tgt} is absent; return -1.")

    arr_s = "[" + ", ".join(map(str, arr)) + "]"
    prompt = f"Binary search (0-indexed, mid=(lo+hi)//2) for {tgt} in {arr_s}. Give the index or -1."
    plan = " ".join(trace)
    return prompt, plan, str(found), ("Binary", "search"), {"type": "int", "sub": "bsearch"}


def _bfs_dist(adj, src, dst):
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            return dist[u]
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return -1


def _gen_bfs(r, stage2, held):
    pool = L.GRAPH_NODES_HE if held else L.GRAPH_NODES_TR
    n = r.randint(6, 8) if stage2 else r.randint(5, 6)
    nodes = list(r.sample(pool, n))
    src, dst = nodes[0], nodes[-1]

    adj = {u: set() for u in nodes}
    edges = []
    want_reach = r.random() < 0.85
    if want_reach:
        # Balanced target shortest distances (Stage 1: 1/2/3; Stage 2: 1..min(n-1, 5))
        max_d = min(n - 1, 5 if stage2 else 3)
        want_d = r.randint(1, max_d)
        mids = r.sample(nodes[1:-1], want_d - 1) if want_d > 1 else []
        path = [src] + mids + [dst]
        for u, v in zip(path, path[1:]):
            adj[u].add(v)
            adj[v].add(u)
            edges.append((u, v))
        # Only add extra edges that preserve the exact target shortest distance `want_d`!
        extra_n = r.randint(2, n)
        for _ in range(extra_n * 3):
            if len(edges) >= want_d + extra_n:
                break
            u, v = r.sample(nodes, 2)
            if v in adj[u]:
                continue
            adj[u].add(v)
            adj[v].add(u)
            if _bfs_dist(adj, src, dst) == want_d:
                edges.append((u, v))
            else:
                adj[u].remove(v)
                adj[v].remove(u)
    else:
        split = r.randint(2, n - 2)
        c1, c2 = nodes[:split], nodes[split:]
        for comp in (c1, c2):
            for i in range(len(comp) - 1):
                u, v = comp[i], comp[i + 1]
                adj[u].add(v)
                adj[v].add(u)
                edges.append((u, v))
            if len(comp) >= 3:
                u, v = comp[0], comp[-1]
                if v not in adj[u]:
                    adj[u].add(v)
                    adj[v].add(u)
                    edges.append((u, v))

    r.shuffle(edges)
    dist = {src: 0}
    frontier = [src]
    levels = [f"Find shortest BFS distance from {src} to {dst}. L0: {src}"]
    step = 0
    while frontier and dst not in dist:
        step += 1
        nxt = sorted({v for u in frontier for v in adj[u] if v not in dist})
        if not nxt:
            break
        for v in nxt:
            dist[v] = step
        levels.append(f"L{step}: {', '.join(nxt)}")
        frontier = nxt

    ans_val = dist.get(dst, -1)
    if ans_val >= 0:
        levels.append(f"dist({dst})={ans_val}")
    else:
        levels.append(f"{dst} unreachable, answer -1")

    edge_s = ", ".join(f"{u}-{v}" for u, v in edges)
    prompt = f"Undirected graph edges: {edge_s}. What is the shortest BFS distance from {src} to {dst}? Give -1 if unreachable."
    plan = "; ".join(levels) + "."
    return prompt, plan, str(ans_val), ("BFS", "shortest", "graph"), {"type": "int", "sub": "bfs"}


def _gen_dp(r, stage2, held):
    n = r.randint(5, 7) if stage2 else r.randint(4, 5)
    kind = "dp_max" if r.random() < 0.5 else "dp_stair"
    # Hash canonical array independently of dp_max/dp_stair so zero arrays leak across sub-modes either!
    for _ in range(96):
        arr = [r.randint(1, 16) for _ in range(n)]
        if _split_matches(f"dp_arr:{arr}", held):
            break
    else:
        return None
    arr_s = "[" + ", ".join(map(str, arr)) + "]"
    if kind == "dp_max":
        dp = [0] * n
        dp[0] = arr[0]
        dp[1] = max(arr[0], arr[1])
        steps = [f"User wants the max non-adjacent sum in {arr_s}. best[0]={dp[0]}", f"best[1]=max({arr[0]},{arr[1]})={dp[1]}"]
        for i in range(2, n):
            take = dp[i - 2] + arr[i]
            dp[i] = max(dp[i - 1], take)
            steps.append(f"best[{i}]=max({dp[i - 1]},{dp[i - 2]}+{arr[i]})={dp[i]}")
        steps.append(f"answer {dp[-1]}")
        prompt = f"Find the maximum sum of non-adjacent elements in {arr_s}."
        return prompt, "; ".join(steps) + ".", str(dp[-1]), ("maximum", "non-adjacent"), {"type": "int", "sub": "dp_max"}

    dp = [0] * n
    dp[0], dp[1] = arr[0], arr[1]
    steps = [
        f"User wants the cheapest path past {n} stairs (last index {n - 1}). cost={arr_s}",
        f"best[0]={dp[0]}",
        f"best[1]={dp[1]}",
    ]
    for i in range(2, n):
        m = min(dp[i - 1], dp[i - 2])
        dp[i] = arr[i] + m
        steps.append(f"best[{i}]={arr[i]}+min({dp[i - 1]},{dp[i - 2]})={dp[i]}")
    ans = min(dp[-1], dp[-2])
    steps.append(f"past step {n - 1}: min(best[{n - 2}]={dp[-2]}, best[{n - 1}]={dp[-1]}) = {ans}")
    prompt = (
        f"Stair step costs (0-indexed) are {arr_s}. Starting before step 0, you may step onto step 0 or step 1, "
        f"then climb 1 or 2 steps at a time, paying the cost of each step you land on. "
        f"What is the minimum total cost to reach past the last step?"
    )
    return prompt, "; ".join(steps) + ".", str(ans), ("Stair", "minimum"), {"type": "int", "sub": "dp_stair"}


def _eval_op(x, op, y):
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    return x * y


def _tree_to_rpn(node):
    if isinstance(node, int):
        return [str(node)]
    op, lft, rgt = node
    return _tree_to_rpn(lft) + _tree_to_rpn(rgt) + [op]


def _tree_canon(node):
    if isinstance(node, int):
        return str(node)
    op, lft, rgt = node
    return f"({_tree_canon(lft)}{op}{_tree_canon(rgt)})"


def _gen_stack_eval(r, stage2, held):
    use_infix = r.random() < 0.55
    ops_lin = ("+", "-")
    ops_all = ("+", "-", "*")

    for _ in range(96):
        if use_infix:
            if stage2 and r.random() < 0.6:
                a, b, c, d = (r.randint(2, 14) for _ in range(4))
                op1, op2 = r.choice(ops_lin), r.choice(ops_lin)
                op3 = r.choice(ops_all)
                v1 = _eval_op(a, op1, b)
                v2 = _eval_op(c, op2, d)
                if op3 == "*" and abs(v1) * abs(v2) > 400:
                    op3 = r.choice(ops_lin)
                res = _eval_op(v1, op3, v2)
                tree = (op3, (op1, a, b), (op2, c, d))
                expr = f"({a} {op1} {b}) {op3} ({c} {op2} {d})"
                # Explicit left/right labels prevent repetition flag even on symmetric `(3 - 13) + (3 - 13)`!
                plan = f"left: {a}{op1}{b}={v1}; right: {c}{op2}{d}={v2}; total: {v1}{op3}{_fmt_rhs(v2)}={res}."
            else:
                a, b, c = (r.randint(2, 14) for _ in range(3))
                op1 = r.choice(ops_lin)
                op2 = r.choice(ops_all)
                v1 = _eval_op(a, op1, b)
                if op2 == "*":
                    c = r.randint(2, 6)
                res = _eval_op(v1, op2, c)
                tree = (op2, (op1, a, b), c)
                expr = f"({a} {op1} {b}) {op2} {c}"
                plan = f"inner: {a}{op1}{b}={v1}; total: {v1}{op2}{_fmt_rhs(c)}={res}."
            # Hash canonical expression tree independently of infix vs RPN presentation!
            if _split_matches(f"expr_tree:{_tree_canon(tree)}", held):
                prompt = f"Evaluate the expression: {expr}"
                return prompt, plan, str(res), ("Evaluate", "expression"), {"type": "int", "sub": "infix"}
        else:
            # Generate BOTH nested expression trees (stack depth 3!) and left-associated chains
            shape = r.choice(("nested_pair", "right_nest", "chain")) if stage2 else r.choice(("nested_pair", "chain"))
            if shape == "nested_pair":
                # (a op1 b) op3 (c op2 d) -> RPN: a b op1 c d op2 op3 (max stack depth 3!)
                a, b, c, d = (r.randint(2, 14) for _ in range(4))
                op1, op2 = r.choice(ops_lin), r.choice(ops_lin)
                op3 = r.choice(ops_all)
                v1, v2 = _eval_op(a, op1, b), _eval_op(c, op2, d)
                if op3 == "*" and abs(v1) * abs(v2) > 400:
                    op3 = r.choice(ops_lin)
                tree = (op3, (op1, a, b), (op2, c, d))
            elif shape == "right_nest":
                # a op2 (b op1 c) -> RPN: a b c op1 op2 (stack depth 3!)
                a, b, c = (r.randint(2, 14) for _ in range(3))
                op1 = r.choice(ops_all)
                if op1 == "*":
                    c = r.randint(2, 6)
                v1 = _eval_op(b, op1, c)
                op2 = r.choice(ops_all)
                if op2 == "*" and abs(a * v1) > 350:
                    op2 = r.choice(ops_lin)
                tree = (op2, a, (op1, b, c))
                if stage2 and r.random() < 0.5:
                    d = r.randint(2, 10)
                    op3 = r.choice(ops_lin)
                    tree = (op3, tree, d)
            else:
                n_ops = r.randint(3, 4) if stage2 else 2
                a, b = r.randint(2, 14), r.randint(2, 14)
                op0 = r.choice(ops_all)
                if op0 == "*":
                    b = r.randint(2, 6)
                tree = (op0, a, b)
                cur_v = _eval_op(a, op0, b)
                for _ in range(n_ops - 1):
                    nxt = r.randint(2, 9)
                    opk = r.choice(ops_all)
                    if opk == "*" and abs(cur_v * nxt) > 300:
                        opk = r.choice(ops_lin)
                    tree = (opk, tree, nxt)
                    cur_v = _eval_op(cur_v, opk, nxt)

            if not _split_matches(f"expr_tree:{_tree_canon(tree)}", held):
                continue

            tokens = _tree_to_rpn(tree)
            stack = []
            steps = []
            s_idx = 1
            for tok_s in tokens:
                if tok_s in ("+", "-", "*"):
                    y = stack.pop()
                    x = stack.pop()
                    v = _eval_op(x, tok_s, y)
                    stack.append(v)
                    steps.append(f"s{s_idx} {tok_s}: {x}{tok_s}{_fmt_rhs(y)}={v} [{','.join(map(str, stack))}]")
                else:
                    stack.append(int(tok_s))
                    steps.append(f"s{s_idx} push {tok_s} [{','.join(map(str, stack))}]")
                s_idx += 1
            rpn = " ".join(tokens)
            prompt = f"Evaluate this postfix (RPN) expression: {rpn}"
            plan = "; ".join(steps) + "."
            return prompt, plan, str(stack[0]), ("postfix", "RPN"), {"type": "int", "sub": "rpn"}
    return None


def t_clrs_algo(w):
    """CLRS-Text algorithmic execution traces (bsearch, BFS, 1D DP, stack eval)."""
    gens = (_gen_bsearch, _gen_bfs, _gen_dp, _gen_stack_eval)
    for _ in range(24):
        fn = w.r.choice(gens)
        out = fn(w.r, _is_stage2(), _is_held())
        if out is None:
            continue
        prompt, plan, ans, cues, meta = out
        if _fits_budget(w, prompt, plan, ans):
            return prompt, _make_think_policy(w, prompt, plan, ans, cues, meta=meta)
    return None


# ---------------------------------------------------------------------------
# 3. t_pddl_plan — reasoning-core PDDL symbolic planning with exact BFS solver
# ---------------------------------------------------------------------------

def _gen_courier_pddl(r, stage2, held):
    btype, rooms_pool = r.choice(L.BUILDINGS_ROOMS_HE if held else L.BUILDINGS_ROOMS_TR)
    key_id, key_lbl = r.choice(L.ACCESS_KEYS_HE if held else L.ACCESS_KEYS_TR)
    cargo = r.choice(L.CARGO_ITEMS_HE if held else L.CARGO_ITEMS_TR)

    # Allow 2..4 rooms in Stage 1 (so optimal lengths span 2..7!) and 4..5 in Stage 2
    n_rooms = r.randint(4, 5) if stage2 else r.choice((2, 3, 3, 4))
    chosen = list(r.sample(rooms_pool, n_rooms))
    rooms = [rid for rid, _ in chosen]
    lbl_of = {rid: rlbl for rid, rlbl in chosen}
    adj = {u: set() for u in rooms}
    edges = []

    use_branch = n_rooms >= 4 and r.random() < 0.35
    if use_branch:
        backbone = rooms[:-1]
        side_r = rooms[-1]
        for u, v in zip(backbone, backbone[1:]):
            adj[u].add(v)
            adj[v].add(u)
            edges.append((u, v))
        anchor = backbone[1] if len(backbone) >= 3 else backbone[0]
        adj[anchor].add(side_r)
        adj[side_r].add(anchor)
        edges.append((anchor, side_r))
        start_r = backbone[0]
        goal_r = backbone[-1]
        non_goal = [rm for rm in rooms if rm != goal_r]
    else:
        for u, v in zip(rooms, rooms[1:]):
            adj[u].add(v)
            adj[v].add(u)
            edges.append((u, v))
        if n_rooms >= 4 and r.random() < 0.45:
            adj[rooms[0]].add(rooms[2])
            adj[rooms[2]].add(rooms[0])
            edges.append((rooms[0], rooms[2]))
        start_r = rooms[0]
        goal_r = rooms[-1]
        non_goal = rooms[:-1]

    locked = (r.random() < 0.85) if stage2 else (r.random() < 0.65 if n_rooms >= 3 else r.random() < 0.40)
    key_r = r.choice(non_goal) if locked else None
    use_cargo = (r.random() < 0.65) if stage2 else ((not locked) or r.random() < 0.35)
    cargo_r = r.choice(non_goal) if use_cargo else None
    max_batt = r.randint(5, 7) if stage2 else r.randint(4, 6)
    charger_r = rooms[1] if (stage2 and n_rooms >= 3 and r.random() < 0.35) else None
    init_batt = 3 if charger_r else max_batt

    init = (start_r, not locked, not locked, not use_cargo, init_batt)
    q = deque([(init, [])])
    seen = {init}
    best = None
    while q:
        st, path = q.popleft()
        loc, hk, unl, hc, batt = st
        if loc == goal_r and hc:
            best = path
            break
        if len(path) >= 10:
            continue
        cand_actions = []
        if locked and not hk and loc == key_r:
            cand_actions.append((f"take({key_id})", (loc, True, unl, hc, batt)))
        if use_cargo and not hc and loc == cargo_r:
            cand_actions.append((f"take({cargo})", (loc, hk, unl, True, batt)))
        if locked and hk and not unl and goal_r in adj[loc]:
            cand_actions.append((f"unlock({goal_r})", (loc, hk, True, hc, batt)))
        if charger_r and loc == charger_r and batt < max_batt:
            cand_actions.append(("charge", (loc, hk, unl, hc, max_batt)))
        if batt > 0:
            for nb in sorted(adj[loc]):
                if nb == goal_r and not unl:
                    continue
                cand_actions.append((f"move({loc},{nb})", (nb, hk, unl, hc, batt - 1)))
        for act, nxt in cand_actions:
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, path + [act]))

    if not best or len(best) < 2:
        return None

    loc_map = ", ".join(f"{rid} ({lbl_of[rid]})" for rid in rooms)
    edge_s = ", ".join(f"{u}-{v}" for u, v in edges)
    facts = [
        f"In the {btype}, locations are {loc_map}. Connected paths: {edge_s}.",
        f"A courier robot starts in {lbl_of[start_r]} ({start_r}) with battery {init_batt} (each move costs 1).",
    ]
    if locked:
        facts.append(f"The door to {lbl_of[goal_r]} ({goal_r}) is locked; {key_lbl} ({key_id}) is in {lbl_of[key_r]} ({key_r}) (unlock from an adjacent location).")
    if use_cargo:
        facts.append(f"Pick up the {cargo} in {lbl_of[cargo_r]} ({cargo_r}) before finishing in {lbl_of[goal_r]} ({goal_r}).")
    if charger_r:
        facts.append(f"A charger in {lbl_of[charger_r]} ({charger_r}) restores battery to {max_batt}.")

    act_list = ["move(u,v)", "take(x)"] + (["unlock(r)"] if locked else []) + (["charge"] if charger_r else [])
    act_words = ["move", "take"] + (["unlock"] if locked else []) + (["charge"] if charger_r else [])
    ask_plan = r.random() < 0.40
    if ask_plan:
        q_str = f"Give a shortest action sequence (comma-separated: {', '.join(act_list)}) to finish at {goal_r}."
        ans = ", ".join(best)
        meta = {
            "type": "courier_plan", "edges": edges, "start": start_r, "goal": goal_r,
            "locked": locked, "key_name": key_id if locked else None, "key_r": key_r,
            "cargo": cargo if use_cargo else None, "cargo_r": cargo_r,
            "charger_r": charger_r, "init_batt": init_batt, "max_batt": max_batt,
            "opt_len": len(best),
        }
    else:
        q_str = f"What is the minimum number of actions ({', '.join(act_words)}) to finish at {goal_r}?"
        ans = str(len(best))
        meta = {"type": "int", "sub": "courier_len", "opt_len": len(best)}

    prompt = " ".join(facts) + " " + q_str
    step_s = "; ".join(f"{i}: {a}" for i, a in enumerate(best, 1))
    plan = f"Plan: {step_s}. Total={len(best)}."
    return prompt, plan, ans, ("courier", "battery", "minimum"), meta


def _solve_craft_bfs(init_inv, recipes, target, max_steps=6):
    """Exact BFS over inventory-count states to find the true minimum crafting step sequence."""
    if init_inv.get(target, 0) > 0:
        return []
    # Prune recipes whose output cannot reach `target` (exact — unused outputs can never help make `target`)
    needed = {target}
    changed = True
    while changed:
        changed = False
        for a, b, o in recipes:
            if o in needed:
                if a not in needed:
                    needed.add(a)
                    changed = True
                if b not in needed:
                    needed.add(b)
                    changed = True
    rel_recipes = [(a, b, o) for a, b, o in recipes if o in needed]
    if not rel_recipes:
        return None
    all_items = sorted(needed)
    idx = {it: i for i, it in enumerate(all_items)}
    t_i = idx[target]
    rec_i = [(idx[a], idx[b], idx[o], a, b, o) for a, b, o in rel_recipes]
    start = tuple(init_inv.get(it, 0) for it in all_items)
    q = deque([(start, [])])
    seen = {start}
    while q:
        st, path = q.popleft()
        if len(path) >= max_steps:
            continue
        for ai, bi, oi, a, b, o in rec_i:
            if ai == bi:
                if st[ai] < 2:
                    continue
            elif st[ai] < 1 or st[bi] < 1:
                continue
            nxt = list(st)
            nxt[ai] -= 1
            nxt[bi] -= 1
            nxt[oi] += 1
            if nxt[t_i] > 0:
                return path + [(a, b, o)]
            nt = tuple(nxt)
            if nt not in seen:
                seen.add(nt)
                q.append((nt, path + [(a, b, o)]))
    return None


def _gen_craft_pddl(r, stage2, held):
    """Inventory-state BFS crafting with pre-stocked intermediates & alternative paths
    (breaks target-name memorization shortcuts!)."""
    domain_name, base_items, all_recipes = r.choice(L.CRAFT_DOMAINS_HE if held else L.CRAFT_DOMAINS_TR)
    base_set = set(base_items)
    recs_by_out = {}
    for a, b, o in all_recipes:
        recs_by_out.setdefault(o, []).append((a, b, o))

    # Pick target from non-base outputs (prefer multi-step outputs in Stage 2)
    outputs = list(recs_by_out.keys())
    tier1 = [o for o in outputs if all(a in base_set and b in base_set for a, b, _ in recs_by_out[o])]
    deeper = [o for o in outputs if o not in tier1]
    target = r.choice(deeper if (stage2 and deeper) else outputs)

    # Expand one concrete recipe path to `target` so we can stock base/intermediate items
    def _expand(item, depth=0):
        if item in base_set or item not in recs_by_out or depth > 6:
            return {item: 1}, []
        a, b, o = r.choice(recs_by_out[item])
        na, sa = _expand(a, depth + 1)
        nb, sb = _expand(b, depth + 1)
        tot = dict(na)
        for k, v in nb.items():
            tot[k] = tot.get(k, 0) + v
        return tot, sa + sb + [(a, b, o)]

    req_base, chosen_seq = _expand(target)
    # Build starting inventory: 55% of time pre-stock 1 already-crafted intermediate (varies step count per target!)
    inv = dict(req_base)
    if len(chosen_seq) >= 2 and r.random() < 0.55:
        inter_idx = r.randrange(len(chosen_seq) - 1)
        inter_a, inter_b, inter_o = chosen_seq[inter_idx]
        # Replace one sub-expansion of `inter_o` with 1 pre-stocked `inter_o`
        sub_req, _ = _expand(inter_o)
        if all(inv.get(k, 0) >= v for k, v in sub_req.items()):
            for k, v in sub_req.items():
                inv[k] -= v
                if inv[k] <= 0:
                    del inv[k]
            inv[inter_o] = inv.get(inter_o, 0) + 1

    # Add 1-2 extra distractor inventory items
    extras = [x for x in base_items if x not in inv]
    for ex in r.sample(extras, min(len(extras), r.randint(1, 2))):
        inv[ex] = r.randint(1, 2)

    # Optionally make impossible (~18%) by removing a needed item
    want_impossible = r.random() < 0.18
    if want_impossible and inv:
        drop_k = r.choice(sorted(inv))
        inv[drop_k] -= 1
        if inv[drop_k] <= 0:
            del inv[drop_k]

    # Show ALL recipes on the chosen path + optional alternative recipes + random distractors
    path_recs = list(dict.fromkeys(chosen_seq))
    other_recs = [rec for rec in all_recipes if rec not in path_recs]
    n_extra = r.randint(2, min(5, len(other_recs))) if stage2 else r.randint(1, min(4, len(other_recs)))
    shown = path_recs + r.sample(other_recs, n_extra)
    r.shuffle(shown)

    # Solve exact unbounded shortest plan over the VISIBLE `inv` and VISIBLE `shown` recipes!
    # Every step reduces total inventory by 1, so `sum(inv)` is a mathematically exact upper bound
    # (never mislabels a longer solvable plan as "impossible"!).
    best = _solve_craft_bfs(inv, shown, target, max_steps=max(1, sum(inv.values())))
    if best is not None and (len(best) == 0 or len(best) > (6 if stage2 else 5)):
        return None

    inv_s = ", ".join(f"{k}={v}" for k, v in sorted(inv.items()))
    rec_s = "; ".join(f"{a} + {b} makes {o}" for a, b, o in shown)
    prompt = (
        f"Workshop ({domain_name}) inventory: {inv_s}. "
        f"Assembly rules (each step consumes 1 of each input): {rec_s}. "
        f"What is the minimum number of steps to make {target}? Say impossible if you cannot."
    )

    if best is None:
        plan = f"Check all valid assembly chains for {target} from inventory ({inv_s}): no sequence can produce {target}."
        return prompt, plan, "impossible", ("Assembly", "steps"), {"type": "str", "sub": "craft"}

    step_lines = [f"{idx}: {a} + {b} makes {o}" for idx, (a, b, o) in enumerate(best, 1)]
    plan = f"Steps: {'; '.join(step_lines)}. Total={len(best)}."
    return prompt, plan, str(len(best)), ("Assembly", "steps"), {"type": "int", "sub": "craft"}


def _gen_ferry_pddl(r, stage2, held):
    """Exact BFS ferry puzzle balanced over non-isomorphic 3- & 4-item conflict topologies,
    varied boat capacity (1 or 2), varied initial bank placements, and impossible cases
    (breaks surface-count lookup shortcuts so solving requires reading the actual conflict graph!)."""
    safe_pool = L.FERRY_SAFE_CARGO_HE if held else L.FERRY_SAFE_CARGO_TR
    conf3_pool = L.FERRY_CONFLICTS_HE if held else L.FERRY_CONFLICTS_TR
    conf4_pool = L.FERRY_4ITEM_HE if held else L.FERRY_4ITEM_TR

    disj4 = [x for x in conf4_pool if len(x[1]) == 2]
    star4 = [x for x in conf4_pool if len(x[1]) == 3 and all(i == 0 for i, _, _ in x[1])]
    path4 = [x for x in conf4_pool if len(x[1]) == 3 and not all(i == 0 for i, _, _ in x[1])]

    init_mask = 0
    if r.random() < 0.82:
        fam = r.choice(("a_2211", "b_2212", "c_2312", "d_3211", "e_4210", "f_4320"))
        if fam == "a_2211":
            # (n_left=2, n_conf=2, cap=1, n_right=1): middle on right -> 3 vs endpoint on right -> 5
            sub_items, conflicts = r.choice(conf3_pool)
            cap = 1
            init_mask = (1 << 1) if r.random() < 0.5 else (1 << r.choice((0, 2)))
        elif fam == "b_2212":
            # (n_left=2, n_conf=2, cap=1, n_right=2): 3 vs 5 vs impossible
            br = r.randrange(3)
            cap = 1
            if br < 2:
                items3, full_c = r.choice(conf3_pool)
                extra = r.choice(r.choice(safe_pool))
                sub_items, conflicts = items3 + (extra,), full_c
                init_mask = ((1 << 1) | (1 << 3)) if br == 0 else ((1 << r.choice((0, 2))) | (1 << 3))
            else:
                sub_items, conflicts = r.choice(disj4)
                init_mask = (1 << r.choice((0, 1))) | (1 << r.choice((2, 3)))
        elif fam == "c_2312":
            # (n_left=2, n_conf=3, cap=1, n_right=2): star (2 leaves on right) -> 3 vs path -> impossible
            cap = 1
            if r.random() < 0.5:
                sub_items, conflicts = r.choice(star4)
                a, b = r.sample((1, 2, 3), 2)
                init_mask = (1 << a) | (1 << b)
            else:
                sub_items, conflicts = r.choice(path4)
                a, b = r.choice(((0, 2), (0, 3), (1, 3)))
                init_mask = (1 << a) | (1 << b)
        elif fam == "d_3211":
            # (n_left=3, n_conf=2, cap=1, n_right=1): end on right -> 5 vs safe on right -> 7 vs disj4 -> impossible
            br = r.randrange(3)
            cap = 1
            if br < 2:
                items3, full_c = r.choice(conf3_pool)
                extra = r.choice(r.choice(safe_pool))
                sub_items, conflicts = items3 + (extra,), full_c
                init_mask = (1 << r.choice((0, 2))) if br == 0 else (1 << 3)
            else:
                sub_items, conflicts = r.choice(disj4)
                init_mask = 1 << r.randrange(4)
        elif fam == "e_4210":
            # (n_left=4, n_conf=2, cap=1, n_right=0): path+safe -> 9 vs disjoint pairs -> impossible
            cap = 1
            if r.random() < 0.5:
                items3, full_c = r.choice(conf3_pool)
                extra = r.choice(r.choice(safe_pool))
                sub_items, conflicts = items3 + (extra,), full_c
            else:
                sub_items, conflicts = r.choice(disj4)
            init_mask = 0
        else:  # f_4320
            # (n_left=4, n_conf=3, cap=2, n_right=0): 3-edge path -> 3 vs 3-edge star -> 5
            cap = 2
            sub_items, conflicts = r.choice(path4) if r.random() < 0.5 else r.choice(star4)
            init_mask = 0
    else:
        # Sanity-check puzzles: safe cargo (0 conflicts), classic 3-item chain (7), or 1-conflict (5)
        u = r.random()
        if u < 0.45:
            cargo_grp = list(r.choice(safe_pool))
            n_items = r.choice((3, 4)) if stage2 else r.choice((2, 3, 4))
            sub_items, conflicts = tuple(cargo_grp[:n_items]), ()
            cap = r.choice((1, 2)) if n_items >= 3 else 1
        elif u < 0.75:
            sub_items, conflicts = r.choice(conf3_pool)
            cap = 1
        else:
            items3, full_c = r.choice(conf3_pool)
            extra = r.choice(r.choice(safe_pool))
            sub_items, conflicts, cap = (items3[0], items3[1], extra), (full_c[0],), 1

    n = len(sub_items)
    conf_pairs = [(i, j) for i, j, _ in conflicts]
    goal_mask = (1 << n) - 1

    def _safe(boat_side, mask):
        unatt = 1 - boat_side
        for i, j in conf_pairs:
            if ((mask >> i) & 1) == unatt and ((mask >> j) & 1) == unatt:
                return False
        return True

    if not _safe(0, init_mask):
        return None

    init = (0, init_mask)
    q = deque([(init, [])])
    seen = {init}
    best = None
    while q:
        (side, mask), path = q.popleft()
        if side == 1 and mask == goal_mask:
            best = path
            break
        nxt_side = 1 - side
        dir_s = "L to R" if side == 0 else "R to L"
        on_side = [i for i in range(n) if ((mask >> i) & 1) == side]
        if _safe(nxt_side, mask) and (nxt_side, mask) not in seen:
            seen.add((nxt_side, mask))
            q.append(((nxt_side, mask), path + [f"empty ({dir_s})"]))
        for k in range(1, min(cap, len(on_side)) + 1):
            for comb in itertools.combinations(on_side, k):
                nmask = mask
                for idx in comb:
                    nmask ^= (1 << idx)
                if _safe(nxt_side, nmask) and (nxt_side, nmask) not in seen:
                    seen.add((nxt_side, nmask))
                    carried = " + ".join(sub_items[idx] for idx in comb)
                    q.append(((nxt_side, nmask), path + [f"{carried} ({dir_s})"]))

    left_items = [sub_items[i] for i in range(n) if not ((init_mask >> i) & 1)]
    right_items = [sub_items[i] for i in range(n) if ((init_mask >> i) & 1)]
    r.shuffle(left_items)
    r.shuffle(right_items)
    item_word = "item" if cap == 1 else "items"
    if right_items:
        start_s = (
            f"A ferryman starts on the left bank with {_join_and(left_items)}, while {_join_and(right_items)} "
            f"{'is' if len(right_items) == 1 else 'are'} already on the right bank. "
            f"All items (including those initially on the right bank) must finish safely on the right bank."
        )
    else:
        start_s = f"A ferryman must move {_join_and(left_items)} from the left bank to the right bank."
    boat_s = f"The boat holds the ferryman plus at most {cap} {item_word}."
    if not conflicts:
        conf_s = "All items can safely be left together unattended."
    else:
        reasons_list = [reason for _, _, reason in conflicts]
        r.shuffle(reasons_list)
        conf_s = f"Without the ferryman, {_join_and(reasons_list)}."

    prompt = (
        f"{start_s} {boat_s} {conf_s} "
        f"What is the minimum number of river crossings? Say impossible if it cannot be done safely."
    )
    if best is None:
        plan = "Check all safe crossings from the start state: every sequence leaves a conflicting pair unattended, so impossible."
        return prompt, plan, "impossible", ("ferryman", "crossings"), {"type": "str", "sub": "ferry"}
    plan = "; ".join(f"{i}: {s}" for i, s in enumerate(best, 1)) + f". Crossings={len(best)}."
    return prompt, plan, str(len(best)), ("ferryman", "crossings"), {"type": "int", "sub": "ferry"}


def t_pddl_plan(w):
    """reasoning-core PDDL symbolic planning with exact BFS shortest-plan solver."""
    gens = (_gen_courier_pddl, _gen_craft_pddl, _gen_ferry_pddl)
    for _ in range(24):
        fn = w.r.choice(gens)
        out = fn(w.r, _is_stage2(), _is_held())
        if out is None:
            continue
        prompt, plan, ans, cues, meta = out
        if _fits_budget(w, prompt, plan, ans):
            return prompt, _make_think_policy(w, prompt, plan, ans, cues, meta=meta)
    return None


# ---------------------------------------------------------------------------
# 4. t_causal_graph — rlcausal SCM (abstract, positive-index, monotone Boolean)
# ---------------------------------------------------------------------------

def _gen_causal(r, stage2, held):
    u = r.random()
    mode = "obs" if u < 0.25 else ("do" if u < 0.75 else "cf")

    if mode == "cf":
        if r.random() < 0.60:
            vnames = r.sample(L.GRAPH_NODES_HE if held else L.GRAPH_NODES_TR, 3)
            hdr = "Causal model (U is a fixed hidden noise term)"
        else:
            dom = r.choice(L.CAUSAL_MONOTONIC_HE if held else L.CAUSAL_MONOTONIC_TR)
            idxs = sorted(r.sample(range(len(dom)), 3))
            vnames = [dom[i] for i in idxs]
            hdr = "Fictional positive-index model (U is a fixed positive hidden baseline)"
        x_nm, y_nm, z_nm = vnames
        a = r.randint(1, 3)
        b = r.randint(2, 4)
        c = r.randint(1, 7)
        x_obs = r.randint(1, 6)
        u_true = r.randint(1, 8)
        y_obs = a * x_obs + u_true
        x_new = r.choice([k for k in range(1, 8) if k != x_obs])
        y_cf = a * x_new + u_true
        z_cf = b * y_cf + c

        eq_y = f"{y_nm} = {a}*{x_nm} + U" if a > 1 else f"{y_nm} = {x_nm} + U"
        eq_z = f"{z_nm} = {b}*{y_nm} + {c}"
        prompt = (
            f"{hdr}: {eq_y}; {eq_z}. "
            f"We observe {x_nm}={x_obs} and {y_nm}={y_obs}. "
            f"Counterfactual: what would {z_nm} have been if we had set do({x_nm}={x_new})?"
        )
        ab_term = f"{a}*{x_obs}" if a > 1 else f"{x_obs}"
        cf_term = f"{a}*{x_new}" if a > 1 else f"{x_new}"
        plan = (
            f"Abduce U: {y_obs}={ab_term}+U gives U={u_true}. "
            f"Intervene do({x_nm}={x_new}): {y_nm}'={cf_term}+{u_true}={y_cf}; "
            f"{z_nm}'={b}*{y_cf}+{c}={z_cf}."
        )
        return prompt, plan, str(z_cf), ("Causal", "Counterfactual", "model"), {"type": "int", "sub": "cf"}

    n = r.randint(4, 5) if stage2 else r.randint(3, 4)
    use_bool = r.random() < 0.40
    eq_desc = []
    eq_fn = []  # list of (parents_tuple, eval_callable, fmt_fn)

    if use_bool:
        # 50% abstract logic circuit (full AND/OR/XOR/NOT), 50% named monotone event chain (AND/OR ONLY!)
        use_named_bool = r.random() < 0.50
        if use_named_bool:
            dom = r.choice(L.CAUSAL_BOOL_HE if held else L.CAUSAL_BOOL_TR)
            idxs = sorted(r.sample(range(len(dom)), n))
            vnames = [dom[i] for i in idxs]
            hdr = "Monotone operational event chain (1=active, 0=inactive)"
            gates_pool = ("AND", "OR")
        else:
            vnames = r.sample(L.GRAPH_NODES_HE if held else L.GRAPH_NODES_TR, n)
            hdr = "Boolean logic circuit (1=ON, 0=OFF)"
            gates_pool = ("AND", "OR", "XOR", "NOT")
        n_roots = 2
        exo = {vnames[i]: r.randint(0, 1) for i in range(n_roots)}
        for i in range(n_roots):
            eq_desc.append(f"{vnames[i]}={exo[vnames[i]]}")
            eq_fn.append(((), lambda env, val=exo[vnames[i]]: val, lambda env, nm=vnames[i], val=exo[vnames[i]]: f"{nm}={val}"))
        for i in range(n_roots, n):
            nm = vnames[i]
            gate = r.choice(gates_pool)
            if gate == "NOT":
                p1 = vnames[i - 1]
                eq_desc.append(f"{nm}=NOT({p1})")
                eq_fn.append(((p1,), lambda env, a=p1: 1 - env[a], lambda env, nm=nm, a=p1: f"{nm}=NOT({env[a]})={1 - env[a]}"))
            else:
                p1 = vnames[i - 1]
                p2 = r.choice(vnames[:i - 1])
                eq_desc.append(f"{nm}={p1} {gate} {p2}")
                if gate == "AND":
                    fn = lambda env, a=p1, b=p2: env[a] & env[b]
                    ff = lambda env, nm=nm, a=p1, b=p2: f"{nm}={env[a]} AND {env[b]}={env[a] & env[b]}"
                elif gate == "OR":
                    fn = lambda env, a=p1, b=p2: env[a] | env[b]
                    ff = lambda env, nm=nm, a=p1, b=p2: f"{nm}={env[a]} OR {env[b]}={env[a] | env[b]}"
                else:
                    fn = lambda env, a=p1, b=p2: env[a] ^ env[b]
                    ff = lambda env, nm=nm, a=p1, b=p2: f"{nm}={env[a]} XOR {env[b]}={env[a] ^ env[b]}"
                eq_fn.append(((p1, p2), fn, ff))
    else:
        use_named = r.random() < 0.40
        if use_named:
            dom = r.choice(L.CAUSAL_MONOTONIC_HE if held else L.CAUSAL_MONOTONIC_TR)
            idxs = sorted(r.sample(range(len(dom)), n))
            vnames = [dom[i] for i in idxs]
            hdr = "Fictional positive-index model"
        else:
            vnames = r.sample(L.GRAPH_NODES_HE if held else L.GRAPH_NODES_TR, n)
            hdr = "Causal equations"
        n_roots = 2 if n >= 4 else 1
        exo = {vnames[i]: r.randint(1, 6) for i in range(n_roots)}
        for i in range(n_roots):
            eq_desc.append(f"{vnames[i]}={exo[vnames[i]]}")
            eq_fn.append(((), lambda env, val=exo[vnames[i]]: val, lambda env, nm=vnames[i], val=exo[vnames[i]]: f"{nm}={val}"))
        for i in range(n_roots, n):
            nm = vnames[i]
            p1 = vnames[i - 1]
            if i >= 2 and r.random() < 0.65:
                p2 = r.choice(vnames[:i - 1])
                op = "+" if use_named else r.choice(("+", "-"))
                eq_desc.append(f"{nm}={p1}{op}{p2}")
                if op == "+":
                    eq_fn.append((
                        (p1, p2),
                        lambda env, a=p1, b=p2: env[a] + env[b],
                        lambda env, nm=nm, a=p1, b=p2: f"{nm}={env[a]}+{_fmt_rhs(env[b])}={env[a] + env[b]}",
                    ))
                else:
                    eq_fn.append((
                        (p1, p2),
                        lambda env, a=p1, b=p2: env[a] - env[b],
                        lambda env, nm=nm, a=p1, b=p2: f"{nm}={env[a]}-{_fmt_rhs(env[b])}={env[a] - env[b]}",
                    ))
            else:
                m = r.randint(2, 3)
                k = r.randint(1, 5)
                eq_desc.append(f"{nm}={m}*{p1}+{k}")
                eq_fn.append((
                    (p1,),
                    lambda env, a=p1, m=m, k=k: m * env[a] + k,
                    lambda env, nm=nm, a=p1, m=m, k=k: f"{nm}={m}*{_fmt_rhs(env[a])}+{k}={m * env[a] + k}",
                ))

    nat = {}
    for nm, (_, fn, _) in zip(vnames, eq_fn):
        nat[nm] = fn(nat)

    if mode == "obs":
        target = vnames[-1]
        env = {}
        steps = []
        for nm, (_, fn, ff) in zip(vnames, eq_fn):
            env[nm] = fn(env)
            steps.append(ff(env))
        prompt = f"{hdr}: {'; '.join(eq_desc)}. What is the value of {target}?"
        plan = "; ".join(steps) + "."
        return prompt, plan, str(env[target]), ("Causal", "equations", "model", "circuit", "chain"), {"type": "int", "sub": "obs"}

    # Prefer querying a computed non-root variable even on unaffected-variable interventions!
    if n >= 4 and r.random() < 0.22:
        do_idx = n - 1
        tgt_idx = r.randint(n_roots, n - 2) if n - 2 >= n_roots else r.randrange(n - 1)
    else:
        do_idx = r.randint(0, n - 2)
        tgt_idx = n - 1
    do_nm = vnames[do_idx]
    target = vnames[tgt_idx]
    if use_bool:
        do_val = 1 - nat[do_nm]
    else:
        do_val = nat[do_nm] + r.choice((-2, -1, 1, 2, 3))
        if do_val < 1:
            do_val = nat[do_nm] + 2

    desc = {do_nm}
    for nm, (pars, _, _) in zip(vnames, eq_fn):
        if any(p in desc for p in pars):
            desc.add(nm)

    env = {}
    steps = [f"Sever parents of {do_nm}, set {do_nm}={do_val}"]
    for i, (nm, (_, fn, ff)) in enumerate(zip(vnames, eq_fn)):
        if i == do_idx:
            env[nm] = do_val
            steps.append(f"{nm}={do_val} (do)")
        else:
            env[nm] = fn(env)
            steps.append(ff(env))
        if i == tgt_idx and target not in desc:
            steps.append(f"{target} is unaffected by do({do_nm}={do_val}), stays {env[target]}")
            break

    prompt = f"{hdr}: {'; '.join(eq_desc)}. If we intervene with do({do_nm}={do_val}), what is {target}?"
    plan = "; ".join(steps) + "."
    return prompt, plan, str(env[target]), ("intervene", "Causal", "model", "circuit", "chain"), {"type": "int", "sub": "do"}


def t_causal_graph(w):
    """rlcausal Structural Causal Model reasoning (observational, do(X=v), counterfactual)."""
    for _ in range(16):
        prompt, plan, ans, cues, meta = _gen_causal(w.r, _is_stage2(), _is_held())
        if _fits_budget(w, prompt, plan, ans):
            return prompt, _make_think_policy(w, prompt, plan, ans, cues, meta=meta)
    return None


# ---------------------------------------------------------------------------
# 5. t_logic_puzzle — Enigmata / reasoning-gym verified SAT, ordering, modular
# ---------------------------------------------------------------------------

def _gen_knights(r, stage2, held):
    pool = L.PEOPLE_HE if held else L.PEOPLE_TR
    n = r.randint(3, 4) if stage2 else r.randint(2, 3)
    people = list(r.sample(pool, n))

    def _rand_claim(speaker_i):
        others = [j for j in range(n) if j != speaker_i]
        kind = r.randrange(5 if n >= 3 else 4)
        if kind == 0:
            j = r.choice(others)
            want = r.choice((True, False))
            role = "knight" if want else "knave"
            return f"{people[j]} is a {role}", (lambda a, j=j, want=want: a[j] == want)
        if kind == 1:
            j = r.choice(others)
            same = r.choice((True, False))
            txt = f"{people[speaker_i]} and {people[j]} are the same type" if same else f"{people[speaker_i]} and {people[j]} are different types"
            return txt, (lambda a, i=speaker_i, j=j, same=same: (a[i] == a[j]) == same)
        if kind == 2:
            if len(others) >= 2:
                j, k = r.sample(others, 2)
            else:
                j, k = speaker_i, others[0]
            want = r.choice((True, False))
            role = "knight" if want else "knave"
            return f"at least one of {people[j]} and {people[k]} is a {role}", (lambda a, j=j, k=k, want=want: (a[j] == want) or (a[k] == want))
        if kind == 3:
            if len(others) >= 2:
                j, k = r.sample(others, 2)
            else:
                j, k = speaker_i, others[0]
            w1, w2 = r.choice((True, False)), r.choice((True, False))
            r1, r2 = ("knight" if w1 else "knave"), ("knight" if w2 else "knave")
            return f"if {people[j]} is a {r1}, then {people[k]} is a {r2}", (lambda a, j=j, k=k, w1=w1, w2=w2: (a[j] != w1) or (a[k] == w2))
        cnt = r.randint(1, n - 1)
        word = "knight" if cnt == 1 else "knights"
        return f"exactly {cnt} of us {'is a' if cnt == 1 else 'are'} {word}", (lambda a, cnt=cnt: sum(a) == cnt)

    for _ in range(40):
        claims = [_rand_claim(i) for i in range(n)]
        all_asg = list(itertools.product((True, False), repeat=n))
        sols = [asg for asg in all_asg if all(asg[i] == claims[i][1](asg) for i in range(n))]
        if len(sols) == 1:
            sol = sols[0]
            stmts = " ".join(f'{people[i]} says: "{L.cap_first(claims[i][0])}."' for i in range(n))
            sol_s = ", ".join(f"{people[i]} is a {'knight' if sol[i] else 'knave'}" for i in range(n))
            if n == 4:
                # Real sequential statement-filtering deduction (compact & byte-budget safe!)
                surv = list(all_asg)
                elim = [f"Start with 16 assignments for ({', '.join(people)})"]
                for i in range(n):
                    surv = [a for a in surv if a[i] == claims[i][1](a)]
                    elim.append(f"after {people[i]}'s statement {len(surv)} left")
                elim.append(f"Only one assignment satisfies all statements: {sol_s}")
                checks = elim
            else:
                checks = [f"K=knight, V=knave; order=({', '.join(people)})"]
                for idx_a, asg in enumerate(all_asg, 1):
                    bits = "".join("K" if v else "V" for v in asg)
                    bad_i = next((i for i in range(n) if asg[i] != claims[i][1](asg)), None)
                    if bad_i is None:
                        checks.append(f"Case {idx_a} ({bits}): ok")
                    else:
                        checks.append(f"Case {idx_a} ({bits}): fails {people[bad_i]}")
                checks.append(f"Only one assignment satisfies all statements: {sol_s}")

            if r.random() < 0.75:
                qi = r.randrange(n)
                ans = "knight" if sol[qi] else "knave"
                prompt = f"Knights always tell the truth; knaves always lie. {stmts} Is {people[qi]} a knight or a knave?"
                meta = {"type": "str", "sub": "knights"}
            else:
                ans = str(sum(sol))
                prompt = f"Knights always tell the truth; knaves always lie. {stmts} How many knights are there?"
                meta = {"type": "int", "sub": "knights"}
            plan = "; ".join(checks) + "."
            return prompt, plan, ans, ("Knights", "knaves"), meta
    return None


def _gen_ordering(r, stage2, held):
    pool = L.PEOPLE_HE if held else L.PEOPLE_TR
    n = 4 if stage2 else 3
    people = list(r.sample(pool, n))
    true_ord = list(people)
    r.shuffle(true_ord)
    pos_of = {p: i for i, p in enumerate(true_ord)}

    all_clues = []
    for i in range(n - 1):
        u, v = true_ord[i], true_ord[i + 1]
        all_clues.append((f"{u} is immediately left of {v}.", lambda p, u=u, v=v: p.index(u) + 1 == p.index(v)))
    for i in range(n):
        for j in range(i + 2, n):
            u, v = true_ord[i], true_ord[j]
            all_clues.append((f"{u} is somewhere left of {v}.", lambda p, u=u, v=v: p.index(u) < p.index(v)))
    for i, u in enumerate(true_ord):
        all_clues.append((f"{u} is in slot {i + 1}.", lambda p, u=u, i=i: p[i] == u))
        if i not in (0, n - 1):
            all_clues.append((f"{u} is not at either end.", lambda p, u=u: p[0] != u and p[-1] != u))
        else:
            wrong_s = r.choice([k for k in range(n) if k != i])
            all_clues.append((f"{u} is not in slot {wrong_s + 1}.", lambda p, u=u, ws=wrong_s: p[ws] != u))

    r.shuffle(all_clues)
    all_perms = list(itertools.permutations(people))
    cands = list(all_perms)
    chosen = []
    for item in all_clues:
        txt, pred = item
        nxt = [p for p in cands if pred(p)]
        if 1 <= len(nxt) < len(cands):
            chosen.append(item)
            cands = nxt
            if len(cands) == 1:
                break
    if len(cands) != 1 or len(chosen) < 2:
        return None

    i = 0
    while i < len(chosen):
        if len(chosen) <= 2:
            break
        trial = chosen[:i] + chosen[i + 1:]
        rem = [p for p in all_perms if all(fn(p) for _, fn in trial)]
        if len(rem) == 1:
            chosen = trial
        else:
            i += 1

    final_sols = [p for p in all_perms if all(fn(p) for _, fn in chosen)]
    if len(final_sols) != 1 or list(final_sols[0]) != true_ord:
        return None

    # Exclude ANY query target whose answer is already uniquely determined by a single clue alone!
    clue_sets = [[perm for perm in all_perms if fn(perm)] for _, fn in chosen]
    inferred_who = [
        p for p in people
        if all(len({perm.index(p) for perm in cs}) > 1 for cs in clue_sets)
    ]
    inferred_slots = [
        k for k in range(n)
        if all(len({perm[k] for perm in cs}) > 1 for cs in clue_sets)
    ]
    if not inferred_who and not inferred_slots:
        return None

    cur = list(all_perms)
    steps = [f"Slots 1..{n} ({', '.join(sorted(people))}): {len(cur)} orders"]
    for idx, (txt, pred) in enumerate(chosen, 1):
        cur = [p for p in cur if pred(p)]
        steps.append(f"C{idx} ({txt[:-1]}) leaves {len(cur)}")
    sol_s = ", ".join(f"{i + 1}:{p}" for i, p in enumerate(true_ord))
    steps.append(f"Order: {sol_s}")

    clue_s = " ".join(txt for txt, _ in chosen)
    ask_slot_owner = (bool(inferred_slots) and (not inferred_who or r.random() < 0.55))
    if ask_slot_owner:
        q_pos = r.choice(inferred_slots)
        ans = true_ord[q_pos]
        q_str = f"Who is in slot {q_pos + 1}?"
        meta = {"type": "str", "sub": "ordering"}
    else:
        q_who = r.choice(inferred_who)
        ans = str(pos_of[q_who] + 1)
        q_str = f"Which slot number (1 to {n}) is {q_who} in?"
        meta = {"type": "int", "sub": "ordering"}
    prompt = f"{n} people ({', '.join(sorted(people))}) sit in slots 1 to {n} from left to right. {clue_s} {q_str}"
    plan = "; ".join(steps) + "."
    return prompt, plan, ans, ("slots", "left"), meta


def _stratified_delta(r, period, start, target_res, back, lo_d, hi_d, held, tag):
    """Pick delta in [lo_d, hi_d] giving exact `target_res`, partitioned disjointly by
    hash per `(start, back, target_res)` so EVERY answer residue is uniform on BOTH splits!"""
    rem = (start - target_res) % period if back else (target_res - start) % period
    valid = [d for d in range(lo_d, hi_d + 1) if d % period == rem]
    if not valid:
        return None
    # Hash-sort valid deltas deterministically; assign 1 delta in every 4..5 (>=1) to held, rest to train
    scored = sorted(valid, key=lambda d: zlib.crc32(f"{tag}:{start}:{int(back)}:{target_res}:{d}".encode()))
    n_he = max(1, len(scored) // 5)
    pool = scored[:n_he] if held else scored[n_he:]
    return r.choice(pool) if pool else None


def _gen_modular(r, stage2, held):
    kind = r.randrange(3)
    if kind == 0:
        # Day-of-week modular arithmetic, residue-stratified -> EXACT uniform 1/7 per day on BOTH splits!
        lo_d, hi_d = (15, 105) if stage2 else (8, 56)
        d0 = r.randrange(7)
        d1 = r.randrange(7)
        back = stage2 and r.random() < 0.40
        delta = _stratified_delta(r, 7, d0, d1, back, lo_d, hi_d, held, "cal")
        if delta is None:
            return None
        rem = delta % 7
        if back:
            prompt = f"Today is {_DAYS[d0]}. What day of the week was it {delta} days ago?"
            plan = f"{delta} mod 7 = {rem}. ({d0} - {rem}) mod 7 = {d1}, so {_DAYS[d1]}."
        else:
            prompt = f"Today is {_DAYS[d0]}. What day of the week will it be in {delta} days?"
            plan = f"{delta} mod 7 = {rem}. ({d0} + {rem}) mod 7 = {d1}, so {_DAYS[d1]}."
        return prompt, plan, _DAYS[d1], ("Today", "week"), {"type": "str", "sub": "calendar"}

    if kind == 1:
        # 12-hour clock wraparound, residue-stratified -> EXACT uniform 1/12 per hour & 50/50 parity on BOTH splits!
        lo_d, hi_d = (15, 110) if stage2 else (7, 66)
        h0 = r.randint(1, 12)
        h1 = r.randint(1, 12)
        back = stage2 and r.random() < 0.40
        delta = _stratified_delta(r, 12, (h0 - 1), (h1 - 1), back, lo_d, hi_d, held, "clk")
        if delta is None:
            return None
        rem = delta % 12
        if back:
            prompt = f"A 12-hour clock shows {h0}. What hour did it show {delta} hours ago?"
            plan = f"{delta} mod 12 = {rem}. ({h0} - {rem}) on 12h clock gives {h1}."
        else:
            prompt = f"A 12-hour clock shows {h0}. What hour will it show in {delta} hours?"
            plan = f"{delta} mod 12 = {rem}. ({h0} + {rem}) on 12h clock gives {h1}."
        return prompt, plan, str(h1), ("clock", "hour"), {"type": "int", "sub": "clock"}

    L_len = 4 if stage2 else 3
    letters_pool = _ALPHA[13:] if held else _ALPHA[:13]
    code = "".join(r.choice(letters_pool if i == 0 else _ALPHA) for i in range(L_len))
    while len(set(code)) < 2:
        code = "".join(r.choice(letters_pool if i == 0 else _ALPHA) for i in range(L_len))
    shift = r.randint(2, 9 if stage2 else 6)
    back = stage2 and r.random() < 0.35
    out_chars = []
    steps = []
    for pos_i, ch in enumerate(code, 1):
        idx = ord(ch) - 65
        ni = (idx - shift) % 26 if back else (idx + shift) % 26
        nch = _ALPHA[ni]
        out_chars.append(nch)
        sign = "-" if back else "+"
        steps.append(f"pos {pos_i} {ch}({idx}): ({idx}{sign}{shift}) mod 26 = {ni}({nch})")
    ans = "".join(out_chars)
    dir_w = "backward" if back else "forward"
    prompt = f"Shift each letter of {code} {dir_w} by {shift} in the alphabet (wrapping A-Z)."
    plan = "; ".join(steps) + f", giving {ans}."
    return prompt, plan, ans, ("Shift", "alphabet"), {"type": "str", "sub": "caesar"}


def t_logic_puzzle(w):
    """Enigmata / reasoning-gym verified SAT, ordering, and modular puzzles."""
    gens = (_gen_knights, _gen_ordering, _gen_modular)
    for _ in range(24):
        fn = w.r.choice(gens)
        out = fn(w.r, _is_stage2(), _is_held())
        if out is None:
            continue
        prompt, plan, ans, cues, meta = out
        if _fits_budget(w, prompt, plan, ans):
            return prompt, _make_think_policy(w, prompt, plan, ans, cues, meta=meta)
    return None


# ---------------------------------------------------------------------------
# Public registry, strict protocol-aware verifiers, and RLVR sampler
# ---------------------------------------------------------------------------

V2_TASKS = [
    ("igsm", t_igsm),
    ("clrs_algo", t_clrs_algo),
    ("pddl_plan", t_pddl_plan),
    ("causal_graph", t_causal_graph),
    ("logic_puzzle", t_logic_puzzle),
]
V2_NAMES = tuple(name for name, _ in V2_TASKS)

# Strict horizontal-space courier grammar (rejects embedded newlines; permits optional spaces inside parens)
_COURIER_ACT_RE = r"(?:(?:move\([ ]*[a-z]+[ ]*,[ ]*[a-z]+[ ]*\))|(?:take\([ ]*[a-z]+[ ]*\))|(?:unlock\([ ]*[a-z]+[ ]*\))|charge)"
_COURIER_FULL_RE = re.compile(rf"^{_COURIER_ACT_RE}(?:[ ]*,[ ]*{_COURIER_ACT_RE})*$", re.ASCII)
_COURIER_ITEM_RE = re.compile(_COURIER_ACT_RE, re.ASCII)
_WRAP_PREFIX_RE = re.compile(r"^(?:the[ ]+answer[ ]+is|answer[ ]*:|result[ ]*:|it[ ]+is)[ ]+", re.IGNORECASE | re.ASCII)
_THINK_BLOCK_RE = re.compile(r"^<think>(.*?)<end>(.*)$", re.DOTALL)
_PROTO_TAGS = (
    "<think>", "</think>", "<end>", "</end>", "<eot>",
    "<user>", "<asst>", "<read>", "<write>", "<append>", "<ls>", "<res>", "<load>",
)
_CANON_INT_RE = re.compile(r"0|-?[1-9][0-9]{0,11}", re.ASCII)
_CANON_FRAC_RE = re.compile(r"^(?:(0|-?[1-9][0-9]{0,5})|(-?[1-9][0-9]{0,5})[ ]*/[ ]*([1-9][0-9]{0,5}))$", re.ASCII)


def _strip_think(text):
    """Strictly parse optional leading `<think>...</end>` -> strictly `<think>...<end>` and trailing `<eot>`.
    Returns None on malformed/empty/unmatched/injected protocol tags."""
    if text is None:
        return ""
    s = str(text).strip()
    if not s:
        return ""
    if s.startswith("<think>"):
        m = _THINK_BLOCK_RE.fullmatch(s)
        if m is None:
            return None
        thought, rest = m.group(1), m.group(2).strip()
        if not thought.strip() or any(tag in thought for tag in _PROTO_TAGS):
            return None
        s = rest
    if "<eot>" in s:
        before, after = s.split("<eot>", 1)
        if after.strip():
            return None
        s = before.strip()
    if any(tag in s for tag in _PROTO_TAGS):
        return None
    return s


def _clean_core(text):
    """Strip strict `<think>...<end>`, optional single polite lead-in wrapper, and single trailing period."""
    s = _strip_think(text)
    if s is None:
        return None
    s = s.strip()
    s = _WRAP_PREFIX_RE.sub("", s, count=1).strip()
    if s.endswith("."):
        s = s[:-1].strip()
    return s


def _verify_courier_plan_core(core, meta):
    """Validate already-cleaned comma-separated courier plan and simulate optimal PDDL execution."""
    if not core or "\n" in core or "\r" in core or not _COURIER_FULL_RE.fullmatch(core):
        return False
    acts = [m.group(0).strip() for m in _COURIER_ITEM_RE.finditer(core)]
    if len(acts) != meta["opt_len"]:
        return False
    adj = {}
    for u, v in meta["edges"]:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    locked = meta.get("locked", True)
    loc = meta["start"]
    hk = not locked
    unl = not locked
    hc = meta["cargo"] is None
    batt = meta["init_batt"]
    for act in acts:
        if act == "charge":
            if loc != meta["charger_r"]:
                return False
            batt = meta["max_batt"]
        elif act.startswith("take(") and act.endswith(")"):
            obj = act[5:-1].strip()
            if locked and obj == meta["key_name"] and loc == meta["key_r"] and not hk:
                hk = True
            elif meta["cargo"] and obj == meta["cargo"] and loc == meta["cargo_r"] and not hc:
                hc = True
            else:
                return False
        elif act.startswith("unlock(") and act.endswith(")"):
            rm = act[7:-1].strip()
            if locked and rm == meta["goal"] and hk and not unl and rm in adj.get(loc, ()):
                unl = True
            else:
                return False
        elif act.startswith("move(") and act.endswith(")"):
            parts = [p.strip() for p in act[5:-1].split(",")]
            if len(parts) != 2 or parts[0] != loc or parts[1] not in adj.get(loc, ()) or batt <= 0:
                return False
            if parts[1] == meta["goal"] and not unl:
                return False
            loc = parts[1]
            batt -= 1
        else:
            return False
    return loc == meta["goal"] and hc


def _verify_courier_plan(pred_s, meta):
    """Single-normalization entrypoint for standalone courier verification."""
    return _verify_courier_plan_core(_clean_core(pred_s), meta)


def verify_v2(task_name, pred, gold, meta=None):
    """Strict programmatic verifier for any tasks_v2 problem (RLVR & closed-loop safe:
    enforces strict protocol framing, single normalization, canonical ASCII integer/reduced-fraction
    parsing [rejects `-0`, `00`, `0/1`, Unicode digits], and exact PDDL plan simulation)."""
    core = _clean_core(pred)
    g = ("" if gold is None else str(gold)).strip().rstrip(".")
    if not core:
        return False
    if meta and meta.get("type") == "courier_plan":
        return _verify_courier_plan_core(core, meta)
    if meta and meta.get("type") == "frac":
        m = _CANON_FRAC_RE.fullmatch(core)
        if m is None:
            return False
        try:
            if m.group(1) is not None:
                return Fraction(int(m.group(1)), 1) == Fraction(g)
            num, den = int(m.group(2)), int(m.group(3))
            if den <= 1 or math.gcd(abs(num), den) != 1:
                return False
            return Fraction(num, den) == Fraction(g)
        except (ValueError, ZeroDivisionError):
            return False
    if (meta and meta.get("type") == "int") or (meta is None and _CANON_INT_RE.fullmatch(g)):
        return _CANON_INT_RE.fullmatch(core) is not None and int(core) == int(g)
    return core.lower() == g.lower()


def sample_v2_problem(r, task_name=None, stage2=True, held=False, training=False, tok=None):
    """Generate a standalone verifiable problem dict for RLVR or closed-loop evaluation,
    enforcing the same total/thought/answer token budgets as training turns.
    -> {'kind', 'prompt', 'trace', 'answer', 'meta'}"""
    name = task_name or r.choice(V2_NAMES)
    for _ in range(96):
        if name == "igsm":
            out = _gen_transfer(r, stage2, held) if r.random() < 0.20 else _gen_igsm(r, stage2, held, training)
        elif name == "clrs_algo":
            out = r.choice((_gen_bsearch, _gen_bfs, _gen_dp, _gen_stack_eval))(r, stage2, held)
        elif name == "pddl_plan":
            out = r.choice((_gen_courier_pddl, _gen_craft_pddl, _gen_ferry_pddl))(r, stage2, held)
        elif name == "causal_graph":
            out = _gen_causal(r, stage2, held)
        elif name == "logic_puzzle":
            out = r.choice((_gen_knights, _gen_ordering, _gen_modular))(r, stage2, held)
        else:
            raise ValueError(f"unknown tasks_v2 task: {name}")
        if out is None:
            continue
        prompt, plan, ans, _, meta = out
        if _fits_budget_text(prompt, plan, ans, tok=tok):
            return dict(kind=name, prompt=prompt, trace=plan, answer=ans, meta=meta)
    raise RuntimeError(f"failed to generate {name}")

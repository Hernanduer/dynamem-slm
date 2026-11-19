"""The shortcuts the review of 17 November measured, on the generator of the folder this runs in (PYTHONPATH=.)."""
import random, re, collections, sys
import slm.tasks as T
from slm.tasks import World, both, bigger, chain, deref, var_if, t_apart, t_passage, laid
from slm.tok import Vocab
tok = Vocab(open("/home/lucas/agents/slm/slm/words.txt").read().split())
w = World(random.Random("verify"), 0, tok)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
for multi, alike, name in ((False, False, "deref"), (True, False, "deref_multi"), (False, True, "deref_alike")):
    hit = first = 0
    for _ in range(N):
        prompt, val, kind, path, q = deref(w, multi, alike) if "alike" in deref.__code__.co_varnames else deref(w)
        stmts = prompt.rsplit(". ", 1)[0].split(". ")
        last, nums = None, []
        for st in stmts:
            k, v = st.split("=")
            if v.isdigit(): nums.append(v)
        for st in stmts:
            k, v = st.split("=")
            if v.isdigit(): last = v
            if k == q: break
        hit += last == val; first += nums[0] == val
    print(f"{name}: the number stated last at or before the asked variable is the answer {hit / N:.1%}; the first number is {first / N:.1%}")
first = near = maj = one = 0
for _ in range(N):
    prompt, answer, kind, steps = var_if(w)
    body, q = prompt.rsplit(". ", 1)
    nums = [int(v) for st in body.split(". ") for k, v in [st.split("=")] if v.isdigit()]
    a, op, b = re.search(r"(\w+) ([<>]) (\w+)", q).groups()
    n = int(a) if a.isdigit() else int(b); left = not a.isdigit()
    def holds(v): return (v < n if op == "<" else v > n) if left else (n < v if op == "<" else n > v)
    truth = holds(int(steps[-1]))
    med = sorted(nums)[len(nums) // 2]
    first += holds(nums[0]) == truth; near += holds(min(nums, key=lambda x: abs(x - n))) == truth; maj += truth; one += len(nums) == 1
print(f"var_if: the first number decides {first / N:.1%}; the number nearest to n {near / N:.1%}; the comparison holds {maj / N:.1%}; one number only {one / N:.1%}")
hit = yes = rev = no = fwd = 0
for _ in range(N):
    prompt, answer, kind, path = bigger(w)
    body, q = prompt.rsplit(". ", 1)
    a, b = q[3:-1].split(" > ")
    back, there = f"{b} > {a}" in body.split(". "), f"{a} > {b}" in body.split(". ")
    hit += back == (answer == "no"); yes += answer == "yes"; rev += back and answer == "no"; no += answer == "no"; fwd += there and answer == "yes"
print(f"bigger: 'no' exactly when 'b > a' is stated {hit / N:.1%}; yes {yes / N:.1%}; 'b > a' stated in {rev / no:.1%} of the no, 'a > b' in {fwd / yes:.1%} of the yes")
def facts(prompt):
    *stmts, asked = prompt.rstrip("?").split(". ")
    b = asked.split()[1]
    said = [st.split()[0] for st in stmts if st.endswith(" is true")]
    rules = [(st[3:].split(" then ")[0].split(" and "), st.split(" then ")[1]) for st in stmts if st.startswith("if ")]
    base = set(said)
    while True:
        more = {y for need, y in rules if len(need) == 1 and need[0] in base and y not in base}
        if not more: break
        base |= more
    return rules, base, b
def shortcut(prompt, a, check):
    rules, base, b = facts(prompt)
    ok = lambda x: (x[4:] not in base) if x.startswith("not ") else (x in base)
    seen, grow = {a}, True
    while grow:
        grow = False
        for need, y in rules:
            if y not in seen and any(x.replace("not ", "") in seen for x in need):
                seen.add(y); grow = True
    if b not in seen: return "no"
    return "yes" if not check or all(all(ok(x) or x in seen for x in need) for need, y in rules if y == b) else "no"
for nots in (0.0, 0.5):
    hit = links = no = empty = 0; length = collections.Counter()
    for _ in range(N):
        prompt, answer, kind, path, met = both(w, nots=nots)
        a = prompt.rstrip("?").split(". ")[-2].split()[0]
        hit += shortcut(prompt, a, True) == answer; links += shortcut(prompt, a, False) == answer; no += answer == "no"
        steps = laid(w, prompt, path, met)[0]
        empty += not steps; length[len(steps), answer] += 1
    best = sum(max(length[k, "yes"], length[k, "no"]) for k in {k for k, _ in length})
    print(f"both(nots={nots}): links alone {links / N:.1%}; links, then the rule into b alone {hit / N:.1%}; always no {no / N:.1%}; the chain's length tells {best / N:.1%}; no chain at all {empty / N:.1%}")
for multi in (False, True):
    start = end = no = 0; length = collections.Counter()
    for _ in range(N):
        prompt, answer, kind, path, a = chain(w, multi)
        *stmts, said, asked = prompt.rstrip("?").split(". ")
        b = asked[3:-5]
        nxt = dict(st[3:].split(" then ") for st in stmts)
        start += (a not in nxt.values()) == (answer == "yes"); end += (b not in nxt) == (answer == "yes"); no += answer == "no"
        length[len(path), answer] += 1
    best = sum(max(length[k, "yes"], length[k, "no"]) for k in {k for k, _ in length})
    print(f"chain(multi={multi}): 'nothing leads to a' -> yes {start / N:.1%}; 'b leads nowhere' -> yes {end / N:.1%}; always no {no / N:.1%}; the chain's length tells {best / N:.1%}")
for kind in ("who", "color", "where", "passage"):
    f = t_passage if kind == "passage" else t_apart(kind); hit = lost = absent = wh = 0; yn = collections.Counter()
    for _ in range(N):
        w.trace, w.spots = {}, {}
        prompt, pol = f(w); a = pol(None)
        body, q = prompt[:prompt.rindex(". ") + 1], prompt[prompt.rindex(". ") + 2:]
        if not q.lower().startswith(("who has", "who owns", "who likes", "who loves", "what color", "which color", "what is the color", "where")):
            if not q.lower().startswith("what does"):
                x = q.rstrip("?").split()[-1]
                yn[bool(re.search(rf"\b{re.escape(x)}\b", body)) == (a == "yes")] += 1; yn[a] += 1
            continue
        x = q.rstrip("?").split()[-1]; wh += 1
        gone = not re.search(rf"\b{re.escape(x)}\b", body)
        hit += gone == (a == "it does not say"); lost += a == "it does not say"; absent += gone and a == "it does not say"
    print(f"{kind}: 'it does not say' exactly when the asked thing is not in the passage {hit / wh:.1%}; not said {lost / wh:.1%}, of which the thing is absent {absent / max(lost, 1):.1%}"
          + (f"; yes / no / not said {yn['yes']} / {yn['no']} / {yn['it does not say']}, 'the last word of the question stands in the passage' -> yes {yn[True] / max(yn[True] + yn[False], 1):.1%}" if yn else ""))

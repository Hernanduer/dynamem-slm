"""How distinct are token vectors? Norms and pairwise cosines of table rows, by group of tokens."""
import sys
import torch, torch.nn.functional as F
from slm.model import load
from slm.tasks import WORDS, NAMES, ATTRS

def stats(name, rows):
    rows = rows.float()
    n = F.normalize(rows, dim=-1)
    cos = n @ n.T
    off = cos[~torch.eye(len(rows), dtype=torch.bool)]
    mean = rows.mean(0)
    resid = rows - mean
    sv = torch.linalg.svdvals(resid)
    eff = (sv.sum() ** 2 / (sv ** 2).sum()).item()
    print(f"  {name:28s} n {len(rows):4d}  norm {rows.norm(dim=-1).mean():6.3f}  cos mean {off.mean():6.3f} max {off.max():6.3f}"
          f"  common part {mean.norm():6.3f}  own part {resid.norm(dim=-1).mean():6.3f}  eff. dims of own part {eff:5.1f}")

for path in sys.argv[1:]:
    m = load(path, "cpu")
    tok = m.tok
    with torch.no_grad():
        table = m.table()
    print(path)
    stats("letters a-z (bytes)", table[[ord(c) for c in "abcdefghijklmnopqrstuvwxyz"]])
    stats("digits (bytes)", table[[ord(c) for c in "0123456789"]])
    if len(tok):
        one = lambda ws: [tok.enc(w)[0] for w in ws if len(tok.enc(w)) == 1]
        stats("chain atoms (words)", table[one(WORDS)])
        stats("names (words)", table[one(NAMES)])
        stats("single letters (words)", table[one("abcdefghijklmnopqrstuvwxyz")])
        stats("attributes (words)", table[one(ATTRS)])
        stats("chain atoms, raw 64-d vectors", m.vocab[[i - 272 for i in one(WORDS)]])
        used = one(WORDS) + one(NAMES) + one(ATTRS)
        rest = [i for i in range(272, 272 + len(tok)) if i not in set(used)][200:1200]
        stats("1,000 other words", table[rest])

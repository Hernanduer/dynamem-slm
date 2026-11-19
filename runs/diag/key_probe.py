"""How spread out are the memory's keys? (18 November, evening: a review's claim that the queries have collapsed to an
effective rank of about 30 of 168 and that one unit of the expanded key space is on for half the tokens.)

    cd runs/diag/CODE && PYTHONPATH=. python -B ../key_probe.py CONVERSATIONS CKPT [CKPT ...]

Conversations of the tasks as the test set draws them (512 tokens each), run as they are scored. The query of every
real token on its first pass (the one its write key is taken from) is read off `Overlay.q`. Printed:

    effective rank    exp of the entropy of the normalised squared singular values of the unit queries (168 = spread evenly)
    mean cosine       between two tokens' queries (0 = no common direction)
    units             of the 4,096 expanded key units: how many tokens the busiest, the second and the median unit are on
                      for, and the share of the "on" slots the busiest 32 units take (even use: 32 / 4,096 = 0.8%)
    overlap           the share of pairs of tokens whose key codes have a dot product above 0.2, and the mean number of
                      shared units a pair (random keys: 32 * 32 / 4,096 = 0.25)
    write gate        its mean over the tokens, and the share above 0.1 and 0.3

GPU under 4 GB."""
import random
import sys

import torch
import torch.nn.functional as F

import evaluate as E
import slm.tasks as T
from slm.model import load
from slm.tok import PAD


def main():
    n, ckpts = int(sys.argv[1]), sys.argv[2:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c, mem = model.tok, model.c, model.mem
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        qs, gates = [], []
        for s in range(0, len(conv), 16):
            idx = conv[s:s + 16, 0].to(dev).long()
            seen, gseen = [], []
            hq = mem.q.register_forward_hook(lambda m, i, o: seen.append(o.detach()))
            hg = mem.gate.register_forward_hook(lambda m, i, o: gseen.append(o.detach()))
            with torch.no_grad():
                model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long(), 1), load_at=load_at[s:s + 16].to(dev).long())
            hq.remove(), hg.remove()
            first = next(t for t in seen if t.numel() == idx.numel() * c.dk)  # the first pass: every token of the batch
            real = (idx != PAD).flatten()
            qs.append(F.normalize(first.reshape(-1, c.dk).float(), dim=-1)[real])
            g = next((t for t in gseen if t.numel() == idx.numel()), None)
            if g is not None:
                gates.append(torch.sigmoid(g.reshape(-1).float())[real])
        q = torch.cat(qs)
        N = len(q)
        sv = torch.linalg.svdvals(q.double().cpu())
        p = sv ** 2 / (sv ** 2).sum()
        erank = torch.exp(-(p * torch.log(p.clamp(min=1e-30))).sum()).item()
        cos = ((q.sum(0) ** 2).sum().item() - N) / (N * (N - 1))
        idx_, val = mem.code(q)
        hits = torch.bincount(idx_.flatten(), minlength=len(mem.R)).sort(descending=True).values
        take = torch.randperm(N, generator=torch.Generator().manual_seed(0))[:2000].to(dev)
        z = mem.dense((idx_[take], val[take]))
        dots, share = z @ z.T, (z > 0).float() @ (z > 0).float().T
        off = ~torch.eye(len(take), dtype=torch.bool, device=dev)
        line = (f"   {N} tokens | effective rank {erank:.1f} of {c.dk} | mean cosine {cos:+.3f} | units: busiest on for {100 * hits[0].item() / N:.1f}% of the tokens, "
                f"second {100 * hits[1].item() / N:.1f}%, median {100 * hits[len(hits) // 2].item() / N:.2f}%; the busiest 32 take {100 * hits[:32].sum().item() / hits.sum().item():.1f}% of the slots"
                f" | overlap: pairs above 0.2: {100 * (dots[off] > 0.2).float().mean().item():.1f}%, shared units a pair {share[off].mean().item():.2f}")
        if gates:
            g = torch.cat(gates)
            line += f" | write gate: mean {g.mean().item():.3f}, above 0.1: {100 * (g > 0.1).float().mean().item():.1f}%, above 0.3: {100 * (g > 0.3).float().mean().item():.1f}%"
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,})\n{line}")
        # the same measures for keys drawn at random, as the yardstick
        r = F.normalize(torch.randn(N, c.dk, generator=torch.Generator().manual_seed(1)).to(dev), dim=-1)
        ri, rv = mem.code(r)
        rh = torch.bincount(ri.flatten(), minlength=len(mem.R)).sort(descending=True).values
        rz = mem.dense((ri[take], rv[take]))
        print(f"   random keys, the same number: units: busiest {100 * rh[0].item() / N:.1f}%, median {100 * rh[len(rh) // 2].item() / N:.2f}%; pairs above 0.2: "
              f"{100 * ((rz @ rz.T)[off] > 0.2).float().mean().item():.1f}%, shared units a pair {((rz > 0).float() @ (rz > 0).float().T)[off].mean().item():.2f}")


if __name__ == "__main__":
    main()

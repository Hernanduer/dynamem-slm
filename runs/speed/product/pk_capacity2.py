"""As pk_capacity.py, for ways of weighting the 6 x 6 pairs, and with a third test: keys read back a little off
(each read key is the written one plus noise of 0.3 its length), as a key at read time never quite equals the one written."""
import torch, torch.nn.functional as F
from slm.model import Config, Overlay

class Cross(Overlay):
    m, how = 6, "added"
    def code(self, q):
        a, b = q.chunk(2, -1)
        (t1, i1), (t2, i2) = (a @ self.R1.T).topk(self.m + 1), (b @ self.R2.T).topk(self.m + 1)
        h1, h2 = (t1[..., :-1] - t1[..., -1:])[..., :, None], (t2[..., :-1] - t2[..., -1:])[..., None, :]
        on = {"added": lambda: h1 + h2, "multiplied": lambda: h1 * h2, "the smaller": lambda: torch.minimum(h1, h2).expand(*h1.shape[:-1], self.m),
              "root of the product": lambda: (h1 * h2).sqrt()}[self.how]().flatten(-2)
        return (i1[..., :-1, None] * len(self.R1) + i2[..., None, :-1]).flatten(-2), F.normalize(on, dim=-1)

def cross(how, m=6):
    mem = Cross(Config(expand=4096, product=True))
    mem.how, mem.m = how, m
    return mem

torch.manual_seed(0)
ways = {"flat (as now)": Overlay(Config(expand=4096)), "product, exact": Overlay(Config(expand=4096, product=True))}
ways.update({f"6 x 6 pairs, heights {how}": cross(how) for how in ("added", "multiplied", "the smaller", "root of the product")})
sizes = (400, 1600, 6400)
with torch.no_grad():
    for test in ("random keys", "look-alike keys", "random keys, read 0.3 off"):
        print(f"{test:44s}" + "".join(f"{n:>9d}" for n in sizes))
        for name, mem in ways.items():
            row = []
            for n in sizes:
                g = torch.Generator().manual_seed(n)
                if test == "look-alike keys":
                    centre = torch.randn(n // 8 + 1, 256, generator=g).repeat_interleave(8, 0)[:n]
                    q = F.normalize(F.normalize(centre, dim=-1) + 0.5 * F.normalize(torch.randn(n, 256, generator=g), dim=-1), dim=-1)
                else:
                    q = F.normalize(torch.randn(n, 256, generator=g), dim=-1)
                v = torch.randn(n, 64, generator=g)
                dM = torch.zeros(1, 4096, 64)
                for s in range(0, n, 128):
                    part = q[None, s:s + 128]
                    dM = mem.consolidate(dM, part, mem.code(part), v[None, s:s + 128], torch.ones(1, part.shape[1], 1))
                ask = F.normalize(q + 0.3 * F.normalize(torch.randn(n, 256, generator=g), dim=-1), dim=-1) if test.endswith("off") else q
                got = mem.recall(mem.code(ask[None]), dM)[0]
                row.append(((F.normalize(got, dim=-1) @ F.normalize(v, dim=-1).T).argmax(-1) == torch.arange(n)).float().mean().item())
            print(f"  {name:42s}" + "".join(f"{x:9.1%}" for x in row))

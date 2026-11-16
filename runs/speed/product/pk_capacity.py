"""What each way of coding keys lets one overlay hold, apart from any trained model: N random keys (256 numbers) bound to
random values (64 numbers) with the overlay's own delta rule, a chunk of 128 at a time, then every key read back.
A read is right when the stored value it is closest to is its own. Also with keys that come in groups of look-alikes,
as a model's keys do (a group shares a centre; `spread` is how far its members stand from it)."""
import torch, torch.nn.functional as F
from slm.model import Config, Overlay

class Cross(Overlay):  # the m strongest directions of each half, all their pairs: m * m units, no second top-k
    m, times = 6, False
    def code(self, q):
        a, b = q.chunk(2, -1)
        (t1, i1), (t2, i2) = (a @ self.R1.T).topk(self.m + 1), (b @ self.R2.T).topk(self.m + 1)
        h1, h2 = (t1[..., :-1] - t1[..., -1:])[..., :, None], (t2[..., :-1] - t2[..., -1:])[..., None, :]
        on = (h1 * h2 if self.times else h1 + h2).flatten(-2)
        return (i1[..., :-1, None] * len(self.R1) + i2[..., None, :-1]).flatten(-2), F.normalize(on, dim=-1)

def cross(m, times):
    mem = Cross(Config(expand=4096, product=True))
    mem.m, mem.times = m, times
    return mem

torch.manual_seed(0)
ways = {"flat (as now)": Overlay(Config(expand=4096)), "product, exact": Overlay(Config(expand=4096, product=True))}
for m in (4, 6, 8):
    for times in (False, True):
        ways[f"{m} x {m} pairs, heights {'multiplied' if times else 'added'}"] = cross(m, times)
print(f"{'keys':28s}" + "".join(f"{n:>9d}" for n in (100, 400, 1600, 6400)) + "   (share of reads that return their own value)")
with torch.no_grad():
    for spread in (None, 0.5):
        for name, mem in ways.items():
            row = []
            for n in (100, 400, 1600, 6400):
                g = torch.Generator().manual_seed(n)
                if spread is None:
                    q = F.normalize(torch.randn(n, 256, generator=g), dim=-1)
                else:  # groups of 8 keys around a shared centre
                    centre = torch.randn(n // 8 + 1, 256, generator=g).repeat_interleave(8, 0)[:n]
                    q = F.normalize(F.normalize(centre, dim=-1) + spread * F.normalize(torch.randn(n, 256, generator=g), dim=-1), dim=-1)
                v = torch.randn(n, 64, generator=g)
                dM = torch.zeros(1, 4096, 64)
                for s in range(0, n, 128):
                    part = q[None, s:s + 128]
                    dM = mem.consolidate(dM, part, mem.code(part), v[None, s:s + 128], torch.ones(1, part.shape[1], 1))
                got = mem.recall(mem.code(q[None]), dM)[0]
                row.append(((F.normalize(got, dim=-1) @ F.normalize(v, dim=-1).T).argmax(-1) == torch.arange(n)).float().mean().item())
            print(f"{name + ('' if spread is None else ' | look-alike keys')}".ljust(52) + "".join(f"{x:9.1%}" for x in row))

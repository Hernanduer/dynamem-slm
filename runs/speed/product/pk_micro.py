"""Times ways of coding keys on the GPU: N keys of 256 numbers -> 32 units of 4,096, forward and backward, in 16 bits as training runs it."""
import time, torch, torch.nn.functional as F
from slm.model import Config, Overlay, _Top
dev = "cuda"
torch.manual_seed(0)
flat, prod = Overlay(Config(expand=4096)).to(dev), Overlay(Config(expand=4096, product=True)).to(dev)
N, k = 196608, 33

def norm(top, idx):
    on = top[..., :-1] - top[..., -1:]
    return idx[..., :-1], F.normalize(on.float(), dim=-1)

def grid(q):          # the whole 64 x 64 grid of sums, then one top-k
    a, b = q.chunk(2, -1)
    s = ((a @ prod.R1.T)[..., :, None] + (b @ prod.R2.T)[..., None, :]).flatten(-2)
    return norm(*s.topk(k))

def cross(q, m=6):    # no second top-k: the m strongest of each half, all their pairs (m * m units)
    a, b = q.chunk(2, -1)
    (t1, i1), (t2, i2) = (a @ prod.R1.T).topk(m + 1), (b @ prod.R2.T).topk(m + 1)
    on = ((t1[..., :-1] - t1[..., -1:])[..., :, None] + (t2[..., :-1] - t2[..., -1:])[..., None, :]).flatten(-2)
    return (i1[..., :-1, None] * 64 + i2[..., None, :-1]).flatten(-2), F.normalize(on.float(), dim=-1)

ways = {"flat (as now)": flat.code, "product, exact (as written)": prod.code, "product, whole grid then top-k": grid, "product, 6 x 6 pairs, no second top-k": cross}
for rep in range(3):
    for name, f in ways.items():
        q = F.normalize(torch.randn(N, 256, device=dev), dim=-1).requires_grad_()
        w = torch.randn(N, 36 if "6 x 6" in name else 32, device=dev)
        for timed in (False, True):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(5):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    idx, val = f(q)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                (val * w).sum().backward()
            torch.cuda.synchronize()
        print(f"{name:40s} {(time.perf_counter() - t0) / 5 * 1e3:6.1f} ms forward + backward for {N:,} keys", flush=True)

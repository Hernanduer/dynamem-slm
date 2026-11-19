"""How long the token-a-call path (`SLM.step`) takes for one stream on the CPU: a trained model reads the start of the
held-out text a token a call, as a chat does. For comparing frozen copies (18 November: the scoring rewrites).

    cd runs/diag/code-X && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -B ../step_time.py MODEL [TOKENS=512] [LAPS=3]

Prints ms a token for each lap, the passes a token, and a sum of the outputs (to see that two copies computed the same)."""
import sys
import time

import torch

from slm.model import load

torch.set_num_threads(4)
model = load(sys.argv[1], "cpu").eval()
n, laps = int(sys.argv[2]) if len(sys.argv) > 2 else 512, int(sys.argv[3]) if len(sys.argv) > 3 else 3
text = open("/home/lucas/agents/slm/data/mix/mix1-valid.txt", encoding="utf-8").read(20000)
from slm.tok import ASST, BOS, USER
ids = torch.tensor(([BOS, USER] + model.tok.enc("tell a story") + [ASST] + model.tok.enc(text))[:n])
assert len(ids) == n
for lap in range(laps):
    st, total = model.init_state(1, "cpu"), 0.0
    t = time.perf_counter()
    with torch.no_grad():
        for tok in ids:
            total += float(model.step(tok[None], st).double().abs().sum())
    dt = time.perf_counter() - t
    print(f"lap {lap}: {1000 * dt / n:.3f} ms a token, {float(st['passes']) / n:.2f} passes a token, outputs sum {total:.6f}", flush=True)

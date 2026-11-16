"""Writes a copy of a checkpoint whose overlay codes its keys as a product (no training): argv = checkpoint, folder."""
import os, shutil, sys
from dataclasses import replace
from slm.model import SLM, load, save
old = load(sys.argv[1])
new = SLM(replace(old.c, product=6))
new.tok = old.tok
print(new.load_state_dict(old.state_dict(), strict=False))
os.makedirs(sys.argv[2], exist_ok=True)
save(new, sys.argv[2])
print("saved", sys.argv[2], new.n_params(), "base weights")

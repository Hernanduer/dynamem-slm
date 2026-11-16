"""hops.py with the chain generator set as in only.py (MAXN, ATOMS)."""
import os
os.environ.setdefault("ONLY", "chain")
import only  # patches slm.tasks
import hops
hops.main()

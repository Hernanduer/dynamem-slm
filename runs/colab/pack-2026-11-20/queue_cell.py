# QUEUE CELL of the pack of 20 November 2026 (README.md there): takes the "# " off the lines of chain10.list on the runtime
# whose job names are in RUN (in the list's order), copies the list to Drive, and starts chain10.sh if it is not running
# (chain10.sh itself waits for chain9.sh and any train.py to end before each job: one training at a time).
# Fill RUN, paste into the scratch cell, run once, empty the cell. At most 12 short lines.
import os, subprocess, time
RUN = []  # for example ["exp-mxc-cot2", "exp-mxc-cot3e"]
R = os.environ.get("PACK_R", "/content/slmx")
OUT = os.environ.get("PACK_D", "/content/drive/MyDrive/Colab Notebooks/data") + "/e2e_out/slm"
P = R + "/pack-2026-11-20"
L = f"{P}/chain10.list"
lines = open(L).read().split("\n")
for i, l in enumerate(lines):
    if l.startswith("# ") and len(l.split()) > 2 and l.split()[1] in ("n", "lap", "wait") and l.split()[2] in RUN:
        lines[i] = l[2:]
open(L + ".new", "w").write("\n".join(lines))
os.replace(L + ".new", L)
os.makedirs(f"{OUT}/pack-2026-11-20", exist_ok=True)
subprocess.run(f'cp {L} "{OUT}/pack-2026-11-20/"', shell=True)
active = [l.split()[1] for l in lines if l.strip() and not l.startswith("#")]
print("active lines:", active, "| asked:", RUN, "| not found:", [n for n in RUN if n not in active])
pid = open(f"{P}/chain10.pid").read().strip() if os.path.exists(f"{P}/chain10.pid") else ""
running = pid and os.path.exists(f"/proc/{pid}") and "chain10" in open(f"/proc/{pid}/cmdline").read()
if running:
    print("chain10 runs already (it reads the list before every job)")
elif active:
    subprocess.Popen(f"cd {P} && setsid nohup sh chain10.sh >> chain10.out 2>&1 < /dev/null &", shell=True, start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(10)
    print("chain10 started:", subprocess.run(f"tail -n 2 {P}/chain10.out | cut -c1-160", shell=True, capture_output=True, text=True).stdout.strip())

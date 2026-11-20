# UNPACK CELL of the pack of 20 November 2026 (runs/colab/pack-2026-11-20/README.md). Paste into the scratch cell after
# the restore cell, run once, empty the cell. It checks the archives on Drive "Colab Notebooks/data/" by md5, unpacks them
# into /content/slmx/pack-2026-11-20, checks every file against the archive's own list, checks the mixed text on Drive,
# and starts chain10.sh ONLY when nothing else runs (no chain*.sh, colab_w*.sh, train.py) and chain10.list has a line to
# run. It never touches chain9 or its files. At most 25 short lines. A delta: add its line to ARCHIVES.
import hashlib, os, re, shutil, subprocess, time
D = os.environ.get("PACK_D", "/content/drive/MyDrive/Colab Notebooks/data")  # PACK_*: only for the dry run at home
R = os.environ.get("PACK_R", "/content/slmx")
OUT, P = D + "/e2e_out/slm", R + "/pack-2026-11-20"
ARCHIVES = {"slm_pack_2026-11-20.tar.gz": ("MANIFEST.md5", "0cdfca554a6d24cc6aed6e87045cbf35")}
MIX_GZ = ("text/mix1-train.txt.gz", "c2d13256fbd1f3ed888825484c3e274b")  # the home file data/mix/mix1-train.txt.gz
START = True
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    return h.hexdigest()
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()
def busy():
    out = []
    for p in os.listdir("/proc"):
        try:
            c = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace") if p.isdigit() else ""
        except OSError:
            continue
        if re.search(os.environ.get("PACK_BUSY", r"chain[0-9]+\.sh|colab_w[0-9]\.sh|train\.py"), c):
            out.append(c.strip()[:80])
    return out
ok = os.path.isdir(R) and os.path.isdir(OUT)
if not ok:
    print("MISSING:", R if not os.path.isdir(R) else OUT, "(run the restore cell first)")
for name, (man, want) in ARCHIVES.items():
    if not ok:
        break
    if os.path.exists(f"{P}/{man}") and sh(f"cd {P} && md5sum -c --quiet {man}")[0] == 0:
        print(name, "already unpacked and right")
        continue
    a = f"{D}/{name}"
    if not os.path.exists(a):
        print("NOT ON DRIVE:", name); ok = False; break
    got = md5(a)
    if got != want:
        print(name, "md5 DIFFERS:", got, "not", want); ok = False; break
    rc, err = sh(f'tar -xzf "{a}" -C {R}')
    rc2, bad = sh(f"cd {P} && md5sum -c --quiet {man}")
    n = sum(1 for _ in open(f"{P}/{man}")) if os.path.exists(f"{P}/{man}") else 0
    print(name, os.path.getsize(a), "bytes, md5 ok; unpacked:", "every file right," if rc == 0 and rc2 == 0 else "WRONG FILES", n, "files", (err + bad)[-200:])
    ok &= rc == 0 and rc2 == 0
if ok and not os.path.exists(f"{P}/chain10.list"):
    kept = f"{OUT}/pack-2026-11-20/chain10.list"  # the list as the queue last copied it to Drive (a runtime that ended)
    shutil.copy(kept if os.path.exists(kept) else f"{P}/chain10.list.orig", f"{P}/chain10.list")
    print("chain10.list from", "Drive (the queue's last copy)" if os.path.exists(kept) else "the pack (every line commented out)")
if ok:
    g = f"{OUT}/{MIX_GZ[0]}"
    if not os.path.exists(f"{P}/.mixgz-ok"):
        got = md5(g) if os.path.exists(g) else "missing"
        print("mixed text on Drive:", "the home file" if got == MIX_GZ[1] else f"NOT the home file ({got}): chain10 will refuse to train")
        if got == MIX_GZ[1]:
            open(f"{P}/.mixgz-ok", "w").write(got)
    print("folders:", " ".join(sorted(f for f in os.listdir(P) if f.startswith("code-")))[:300])
    lines = [l.split()[:2] for l in open(f"{P}/chain10.list") if l.strip() and not l.startswith("#")]
    done = lambda k, n: any(os.path.exists(f"{b}/{n}" + ("-g0/.scored" if k == "n" else "/.lapped" if k == "lap" else ".waited")) for b in (R + "/runs", OUT))
    todo = [n for k, n in lines if not done(k, n)]
    b = busy()
    print("queue lines to run:", todo or "none", "| running:", b[:3] or "nothing")
    if START and todo and not b:
        subprocess.Popen(f"cd {P} && setsid nohup sh chain10.sh > chain10.out 2>&1 < /dev/null &", shell=True, start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(15)
        print("chain10 started:", sh(f"tail -n 3 {P}/chain10.out | cut -c1-160")[1])
    else:
        print("chain10 NOT started:", "something runs" if b else "no line to run" if not todo else "START is False")

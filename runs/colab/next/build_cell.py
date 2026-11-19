"""Make runs/colab/next/resume_cell.py from runs/colab/next/pack/ (run from the project folder: python3 runs/colab/next/build_cell.py).
The cell is pasted by a subagent after the restore cell (README.md); it is never printed or read in the main session (R019).
pack/ holds chain9.sh and chain9.list; colab_w3.sh, diag/reach.py, diag/unseen.py and words.txt are copied into it here from
runs/colab/colab_w3.sh, runs/diag/reach.py, runs/diag/unseen.py and runs/diag/code-next2/slm/words.txt."""
import base64, hashlib, io, os, shutil, tarfile
P = "runs/colab/next/pack"
os.makedirs(f"{P}/diag", exist_ok=True)
for src, dst in (("runs/colab/colab_w3.sh", "colab_w3.sh"), ("runs/diag/reach.py", "diag/reach.py"), ("runs/diag/unseen.py", "diag/unseen.py"), ("runs/diag/code-next2/slm/words.txt", "words.txt")):
    shutil.copyfile(src, f"{P}/{dst}")
NAMES = ("chain9.sh", "chain9.list", "colab_w3.sh", "diag/reach.py", "diag/unseen.py", "words.txt")
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as t:
    for f in NAMES:
        info = t.gettarinfo(f"{P}/{f}", arcname=f)
        info.uid = info.gid = 0; info.uname = info.gname = ""; info.mtime = 1795000000
        t.addfile(info, open(f"{P}/{f}", "rb"))
raw = buf.getvalue()
files = {f: hashlib.md5(open(f"{P}/{f}", "rb").read()).hexdigest() for f in NAMES}
text = base64.b64encode(raw).decode()
lines = "\n".join(text[i:i + 96] for i in range(0, len(text), 96))
# The code archives on Drive (e2e_out/slm/NAME.tar.gz), as fetched and compared with runs/diag/code-c2 and code-m2 on 19 November 2026:
tars = {"codec2": "76c76ee6dae6bcfaf1511fa6916fbc6b", "codec2-rec1": "c290f2acb10fbd71ef79a2748fbf6583", "codem2": "c37cfdc03feae92198407ba8534379c0", "codem2-rec1": "0d7c8d333ae77bb94bd0f5dc970500d6"}
cell = f'''# RESUME CELL (made by runs/colab/next/build_cell.py, see runs/colab/next/README.md): after the restore cell has run on a
# fresh GPU runtime, this puts back what the three cut-off runs need and starts their queue (chain9.sh).
# It prints at most 25 short lines. Paste it into the scratch cell, run it once, then empty the cell.
import base64, hashlib, io, os, subprocess, tarfile
R, OUT = "/content/slmx", "/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
TARS = {tars!r}
FILES = {files!r}
PACK_MD5 = "{hashlib.md5(raw).hexdigest()}"
PACK = """
{lines}
"""
md5 = lambda b: hashlib.md5(b).hexdigest()
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()[-300:]
ok = True
for what, path in (("the runtime's folder (restore cell)", R), ("Drive", OUT), ("the stories (restore cell)", "/content/slm/data/tinystories"), ("the mixed text on Drive", OUT + "/text/mix1-train.txt.gz")):
    if not os.path.exists(path):
        ok = False
        print("MISSING:", what, path)
print("GPU:", sh("nvidia-smi --query-gpu=name,memory.used --format=csv,noheader") or "NONE")
raw = base64.b64decode("".join(PACK.split()))
if md5(raw) != PACK_MD5:
    ok = False
    print("the cell's own pack is damaged: paste it again")
if ok:
    tarfile.open(fileobj=io.BytesIO(raw)).extractall(R)
    bad = [f for f, want in FILES.items() if md5(open(f"{{R}}/{{f}}", "rb").read()) != want]
    print("files written:", len(FILES) - len(bad), "of", len(FILES), "| wrong:", bad)
    ok = not bad
    for name, want in TARS.items():
        if os.path.isdir(f"{{R}}/{{name}}"):
            print(name, "is there")
            continue
        p = f"{{OUT}}/{{name}}.tar.gz"
        b = open(p, "rb").read() if os.path.exists(p) else b""
        if md5(b) != want:
            ok = False
            print(name, "NOT unpacked: its archive on Drive is missing or not the one checked on 19 November")
            continue
        tarfile.open(fileobj=io.BytesIO(b)).extractall(R)
        print(name, "unpacked:", len(os.listdir(f"{{R}}/{{name}}")), "entries")
busy = sh("pgrep -af 'chain[0-9]+.sh|train.py' | grep -v pgrep | cut -c1-100")
if busy:
    print("NOT started, something is running:", busy)
elif ok:
    subprocess.Popen("cd /content/slmx && setsid nohup sh chain9.sh > chain9.out 2>&1 < /dev/null &", shell=True, start_new_session=True)
    import time; time.sleep(20)
    print("chain9 started:", sh("tail -n 3 /content/slmx/chain9.out | cut -c1-200"))
else:
    print("NOT started: see the lines above")
'''
compile(cell, "resume_cell.py", "exec")
open("runs/colab/next/resume_cell.py", "w").write(cell)
print("resume_cell.py:", len(cell), "bytes, md5", hashlib.md5(cell.encode()).hexdigest(), "| pack", len(raw), "bytes | compiles")

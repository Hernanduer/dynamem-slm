# UNPACK (the pack of 20 November 2026; runs/colab/pack-2026-11-20/README.md at home). After the restore cell: checks each
# archive on Drive "Colab Notebooks/data/" by md5, unpacks it once into /content/slmx (in this order: a delta after the
# base), then runs the pack's own unpack.sh (every file against the check lists, the queue list, the mixed text, and
# chain10.sh started only when a line is to run and nothing else runs). A new delta: one more line in ARCHIVES.
import hashlib, os, subprocess
D, R = "/content/drive/MyDrive/Colab Notebooks/data", "/content/slmx"
P = R + "/pack-2026-11-20"
ARCHIVES = [("slm_pack_2026-11-20.tar.gz", "0cdfca554a6d24cc6aed6e87045cbf35"),
            ("slm_delta1_2026-11-20.tar.gz", "c1b94f80cdb7b7d515cfb41c2f33175d")]
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    return h.hexdigest()
ok = os.path.isdir(R) and os.path.isdir(D)
print("" if ok else "NO /content/slmx or Drive: run the restore cell first")
for name, want in ARCHIVES:
    if not ok or os.path.exists(f"{P}/.unpacked-{want}"):
        continue
    got = md5(f"{D}/{name}") if os.path.exists(f"{D}/{name}") else "missing"
    if got != want:
        print(name, "NOT unpacked: md5", got, "is not", want); ok = False; break
    r = subprocess.run(["tar", "-xzf", f"{D}/{name}", "-C", R], capture_output=True, text=True)
    ok = r.returncode == 0
    print(name, "unpacked" if ok else "FAILED: " + r.stderr[-200:])
    if ok:
        open(f"{P}/.unpacked-{want}", "w").close()
if ok:
    r = subprocess.run(["sh", f"{P}/unpack.sh"], capture_output=True, text=True)
    print((r.stdout + r.stderr)[-1800:])

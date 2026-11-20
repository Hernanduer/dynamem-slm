# Restore: mount Drive, check the two bundles by md5, unpack them (only on a GPU runtime), check the code's manifest.
# 18 November: the code bundle is slm_long2_bundle.tar.gz (codes = the data of 18 November with the mix fix, codes1 = the old mix
# rule, codes-rec1, codew / codew-rec1 = the base's data, diag, the run scripts, exp-long1-ref-g0 for the scoring check).
import hashlib, os, shutil, subprocess, torch
from google.colab import drive
if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")
D = "/content/drive/MyDrive/Colab Notebooks/data"
WANT = {"slm_stories1_bundle.tar.zst": "62dbcf677aa884897178efa475a6244d", "slm_long2_bundle.tar.gz": "98e7db72fd9e51d84c9d2486227e08a2"}
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    return h.hexdigest()
ok = True
for name, want in WANT.items():
    p = f"{D}/{name}"
    if not os.path.exists(p):
        print("MISSING on Drive:", name); ok = False; continue
    got = md5(p)
    print(name, os.path.getsize(p), "bytes, md5", "ok" if got == want else f"DIFFERS ({got})")
    ok &= got == want
if ok and torch.cuda.is_available():
    if not shutil.which("zstd"):
        subprocess.run("apt-get install -y -qq zstd > /dev/null 2>&1", shell=True)
    if not os.path.exists("/content/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt"):
        os.makedirs("/content/slm", exist_ok=True)
        print(subprocess.run(f'tar --zstd -xf "{D}/slm_stories1_bundle.tar.zst" -C /content/slm', shell=True, capture_output=True, text=True).stderr[-300:] or "stories unpacked")
    if not os.path.isdir("/content/slmx"):
        print(subprocess.run(f'tar -xzf "{D}/slm_long2_bundle.tar.gz" -C /content', shell=True, capture_output=True, text=True).stderr[-300:] or "code unpacked")
    r = subprocess.run("cd /content/slmx && md5sum -c --quiet MANIFEST.txt && echo manifest ok: $(wc -l < MANIFEST.txt) files", shell=True, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-400:])
    print(subprocess.run("ls -la /content/slm/data/tinystories | awk '{print $5, $9}'; ls /content/slmx | tr '\\n' ' '; echo; "
                         "ls '/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm' 2>/dev/null | grep -E 'exp-mxb|exp-mxs-nq|codec2|codem2' | tr '\\n' ' '", shell=True, capture_output=True, text=True).stdout)
else:
    print("not unpacked:", "a bundle is missing or differs" if not ok else "this runtime has no GPU")
import os, subprocess, shutil, torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
      "|", round(torch.cuda.get_device_properties(0).total_memory / 2**30) if torch.cuda.is_available() else 0, "GB")
print("cpus", os.cpu_count(), "| disk free GB", shutil.disk_usage("/content").free // 2**30)
print("drive mounted:", os.path.isdir("/content/drive/MyDrive"))
for p in ("/content/slm/data/tinystories", "/content/slmx"):
    print(p, "exists" if os.path.isdir(p) else "missing")
print(subprocess.run("pgrep -af '[t]rain.py|[c]olab_|[c]hain' | cut -c1-110 | head -5", shell=True, capture_output=True, text=True).stdout or "no run in progress")
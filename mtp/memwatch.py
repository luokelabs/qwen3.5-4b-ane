"""Run a command and sample whole-machine wired memory (vm_stat) every 0.2 s: prints baseline, peak and peak delta (GB)."""
import json, re, subprocess, sys, time
def wired():
    s = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    ps = int(re.search(r"page size of (\d+)", s).group(1))
    return int(re.search(r"Pages wired down:\s+(\d+)", s).group(1)) * ps / 1e9
base = min(wired() for _ in range(5))
p = subprocess.Popen(sys.argv[1:]); peak = base
while p.poll() is None:
    peak = max(peak, wired()); time.sleep(0.2)
print(json.dumps({"cmd": " ".join(sys.argv[1:])[-80:], "wired_base_gb": round(base, 2), "wired_peak_gb": round(peak, 2),
                  "delta_gb": round(peak - base, 2), "rc": p.returncode}), flush=True)

"""Average Power Profiler battery drain (%/h, SystemPowerLevel) over each window of results/power_*_pw_*.json.
W = %/h x 17 Wh / 100 (iPhone 17 Pro Max ~19 Wh). Net J per sentence = (P_translate - P_idle) x secs / count,
P_idle = idle1 of the same run (idle0 follows model loading)."""
import json, re, subprocess, sys, glob, datetime as dt
trace = sys.argv[1]; WH = float(sys.argv[2]) if len(sys.argv) > 2 else 17.0; D = sys.argv[3] if len(sys.argv) > 3 else "results"
toc = subprocess.run(["xcrun", "xctrace", "export", "--input", trace, "--toc"], capture_output=True, text=True).stdout
t0 = dt.datetime.fromisoformat(re.search(r"<start-date>([^<]+)</start-date>", toc).group(1).replace("Z", "+00:00"))
x = subprocess.run(["xcrun", "xctrace", "export", "--input", trace, "--xpath", '/trace-toc/run[@number="1"]/data/table[@schema="SystemPowerLevel"]'], capture_output=True, text=True).stdout
vals, S = {}, []
for r in re.findall(r"<row>(.*?)</row>", x, re.S):
    st = int(re.search(r"<start-time[^>]*>(\d+)", r).group(1)) / 1e9
    dm = re.search(r"<duration[^>]*>(\d+)", r); du = int(dm.group(1)) / 1e9 if dm else 1
    m = re.search(r'<percent-per-hour id="(\d+)"[^>]*>([\d.]+)', r)
    if m: vals[m.group(1)] = float(m.group(2)); v = float(m.group(2))
    else: v = vals[re.search(r'<percent-per-hour ref="(\d+)"', r).group(1)]
    S.append((st, du, v))
def avg(a, b):
    a = (a - t0).total_seconds(); b = (b - t0).total_seconds(); num = den = 0
    for st, du, v in S:
        lo, hi = max(st, a + 3), min(st + du, b)
        if hi > lo: num += v * (hi - lo); den += hi - lo
    return num / den * WH / 100 if den else None
print(f"trace start {t0}, {len(S)} samples")
out = {}
for f in sorted(glob.glob(D + "/power_*_pw_*.json")):
    r = json.load(open(f)); tag = f.split("_pw_")[1][:-5]; rows = []
    for w in r["windows"]:
        a = dt.datetime.fromisoformat(w["start"].replace("Z", "+00:00")); b = dt.datetime.fromisoformat(w["end"].replace("Z", "+00:00"))
        rows.append({**w, "watts": avg(a, b)})
    pi = [w["watts"] for w in rows if w["name"] == "idle1"][0]
    for w in rows:
        if w["count"]:
            w["net_w"] = w["watts"] - pi; w["net_j_per_item"] = w["net_w"] * w["secs"] / w["count"]; w["net_mj_per_tok"] = w["net_w"] * w["secs"] / w["tokens"] * 1000
    out[tag] = {"idle_w": pi, "windows": rows}
    print(tag, " ".join(f"{w['name']} {w['watts']:.2f}W" for w in rows), "|", " ".join(f"net {w['net_w']:.2f}W n={w['count']} tok={w['tokens']} {w['net_j_per_item']:.2f} J/条 {w['net_mj_per_tok']:.0f} mJ/tok thermal={w['thermal']}" for w in rows if w["count"]))
json.dump(out, open(D + "/power_summary.json", "w"), indent=1, default=str)

#!/bin/bash
# power.sh: waits until the 17 Pro Max is unplugged and unlocked, then records one Power Profiler trace over ANE, GPU, ANE, GPU.
U=${U:?set U=<device UDID> (xcrun devicectl list devices)}; B=dev.luoke.q35-4b; cd "$(dirname "$0")"
for i in $(seq 1 360); do
  w=$(xcrun devicectl device info details --device $U 2>/dev/null | grep "Transport Type"); l=$(xcrun devicectl device info lockState --device $U 2>/dev/null | grep passcodeRequired)
  [[ -n "$w" && "$w" != *wired* && "$l" == *false* ]] && break; sleep 10
done
[ $i = 360 ] && { echo "TIMEOUT waiting: $w $l"; exit 1; }
echo "ready $(date) $w $l"
rm -rf results/power_mtp.trace
xcrun xctrace record --instrument "Power Profiler" --device $U --all-processes --time-limit 1800s --output results/power_mtp.trace > results/xctrace_mtp.log 2>&1 & X=$!
sleep 10
r=0; for e in plain mtp plain mtp; do r=$((r+1)); g=pw_${e}_$r; x=""; [ $e = mtp ] && x="--mtp tree3-2-1"
  xcrun devicectl device process launch --device $U --terminate-existing --console $B -- --test power --compute ane $x --power --win 90 --idlewin 45 --tag $g > results/console_$g.log 2>&1 & p=$!
  for n in $(seq 1 600); do sleep 1; grep -q '"stage":"done"' results/console_$g.log && break; kill -0 $p 2>/dev/null || break; done
  grep -E '"stage":"(done|error|loaded|window)"|rror|Locked' results/console_$g.log | cut -c1-300; echo "$g after ${n}s"
  kill $p 2>/dev/null
  xcrun devicectl device copy from --device $U --domain-type appDataContainer --domain-identifier $B --source Documents/power_ane_$g.json --destination results/power_ane_$g.json >/dev/null 2>&1 && echo copied
done
kill -INT $X; wait $X; tail -3 results/xctrace_mtp.log; echo "end $(date)"

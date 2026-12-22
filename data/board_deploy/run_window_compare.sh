#!/bin/bash
# Balanced native-window comparison on one Ascend board.
# ROUNDS=5 bash run_window_compare.sh
set -e
set -o pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ulimit -s 8192

base=/home/HwHiAiUser/seaskip/window_compare
root=/home/HwHiAiUser/seaskip
bin="$base/bin/seaskip_eval"
gate="$root/gate_tiny_v4.om"
rounds="${ROUNDS:-5}"
mkdir -p "$base/audit" "$base/640/runs" "$base/320/runs"

sha256sum "$bin" "$base/bin/seaskip_eval.cpp" "$gate" "$root/det_hrsid.om" \
  "$base/320/det_hrsid_320.om" "$base/640/patch_stream_hrsid_test.json" \
  "$base/320/patch_stream_hrsid_test.json" > "$base/audit/artifact_sha256.txt"
sha256sum "$0" > "$base/audit/run_script_sha256.txt"
{
  date -Iseconds
  uname -a
  cat /etc/os-release
  npu-smi info
} > "$base/audit/system_info.txt" 2>&1

snapshot() {
  local label="$1"
  {
    date -Iseconds
    uptime
    cat /proc/loadavg
    npu-smi info
    ps -eo pid,user,comm,args
  } > "$base/audit/${label}.log" 2>&1
}

run_one() {
  local size="$1" mode="$2" round="$3"
  local det="$root/det_hrsid.om" patches="$root/patches/hrsid_test"
  local expected=7848
  if [ "$size" = 320 ]; then
    det="$base/320/det_hrsid_320.om"
    patches="$base/320/patches/hrsid_test"
    expected=17658
  fi
  local stem="$base/$size/runs/${mode}_r${round}"
  if [ -e "${stem}.csv" ] || [ -e "${stem}.csv.json" ]; then
    echo "refusing to overwrite ${stem}" >&2
    return 2
  fi
  snapshot "${size}_${mode}_r${round}_before"
  local start end rc
  start=$(date +%s%3N)
  set +e
  "$bin" "$gate" "$det" "$patches" "${stem}.csv" "$mode" "$size" -1 \
    > "${stem}.log" 2>&1
  rc=$?
  set -e
  end=$(date +%s%3N)
  snapshot "${size}_${mode}_r${round}_after"
  python3 - "${stem}.csv" "$expected" "$mode" "$size" "$start" "$end" "$rc" <<'PY'
import csv
import json
import sys
from pathlib import Path
csv_path = Path(sys.argv[1])
expected, mode, patch = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
start, end, rc = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
audit_path = Path(str(csv_path) + '.run_audit.json')
audit = {'external_start_ms': start, 'external_end_ms': end,
         'external_wall_ms': end - start, 'return_code': rc}
audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
if rc != 0:
    raise SystemExit(f'command failed rc={rc}; see {csv_path}.log')
with csv_path.open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == expected, (len(rows), expected)
assert [int(r['idx']) for r in rows] == list(range(expected))
sidecar = json.loads(Path(str(csv_path) + '.json').read_text(encoding='utf-8'))
assert sidecar['mode'] == mode, sidecar
assert sidecar['patch_size'] == patch, sidecar
assert sidecar['n_patches'] == expected, sidecar
if mode in ('detonly', 'full'):
    assert sidecar['n_detector_executed'] == expected, sidecar
print(f"validated {csv_path}: n={expected} wall={sidecar['stream_wall_ms'] / 1000:.3f}s")
PY
  sleep 5
}

# Warm the complete input streams; warm-up timings are excluded from the campaign.
snapshot campaign_start
for size in 640 320; do
  if [ ! -f "$base/$size/runs/full_warmup.csv.json" ]; then
    run_one "$size" full warmup
  fi
done

for round in $(seq 1 "$rounds"); do
  if [ $((round % 2)) -eq 1 ]; then
    sizes="640 320"
  else
    sizes="320 640"
  fi
  case $((round % 3)) in
    1) modes="detonly full skip" ;;
    2) modes="full skip detonly" ;;
    0) modes="skip detonly full" ;;
  esac
  for size in $sizes; do
    for mode in $modes; do
      run_one "$size" "$mode" "$round"
    done
  done
done
snapshot campaign_complete
printf 'WINDOW_COMPARE_COMPLETE rounds=%s\n' "$rounds"

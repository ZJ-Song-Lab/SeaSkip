#!/bin/bash
# Five paired direct-wall-clock rounds at HRSID-val-frozen thresholds.
set -e
set -o pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ulimit -s 8192

: "${TAU_320:?set TAU_320 from frozen_workpoints.json}"
: "${TAU_640:?set TAU_640 from frozen_workpoints.json}"
rounds="${ROUNDS:-5}"
root=/home/HwHiAiUser/seaskip
dataset="${DATASET:-hrsid}"
base="${BASE:-$root/tau_test}"
bin="$root/tau_calib/bin/seaskip_eval"
gate="$root/gate_tiny_v4.om"
patches_320="${PATCHES_320:-$root/window_compare/320/patches/hrsid_test}"
patches_640="${PATCHES_640:-$root/patches/hrsid_test}"
manifest_320="${MANIFEST_320:-$root/window_compare/320/patch_stream_hrsid_test.json}"
manifest_640="${MANIFEST_640:-$root/window_compare/640/patch_stream_hrsid_test.json}"
expected_320="${EXPECTED_320:-17658}"
expected_640="${EXPECTED_640:-7848}"
mkdir -p "$base/audit" "$base/320/runs" "$base/640/runs"

python3 - "$TAU_320" "$TAU_640" <<'PY'
import sys
for value in sys.argv[1:]:
    tau = float(value)
    assert 0.0 <= tau <= 1.0, tau
PY

sha256sum "$bin" "$root/tau_calib/bin/seaskip_eval.cpp" "$gate" \
  "$root/det_hrsid.om" "$root/window_compare/320/det_hrsid_320.om" \
  "$manifest_320" "$manifest_640" \
  > "$base/audit/artifact_sha256.txt"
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
  local det="$root/det_hrsid.om" patches="$patches_640"
  local expected="$expected_640" threshold=-1
  if [ "$size" = 320 ]; then
    det="$root/window_compare/320/det_hrsid_320.om"
    patches="$patches_320"
    expected="$expected_320"
  fi
  if [ "$mode" = skip ]; then
    if [ "$size" = 320 ]; then threshold="$TAU_320"; else threshold="$TAU_640"; fi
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
  "$bin" "$gate" "$det" "$patches" "${stem}.csv" "$mode" "$size" "$threshold" \
    > "${stem}.log" 2>&1
  rc=$?
  set -e
  end=$(date +%s%3N)
  snapshot "${size}_${mode}_r${round}_after"
  python3 - "${stem}.csv" "$expected" "$mode" "$size" "$start" "$end" "$rc" "$threshold" <<'PY'
import csv
import json
import struct
import sys
from pathlib import Path
csv_path = Path(sys.argv[1])
expected, mode, patch = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
start, end, rc = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
tau = float(sys.argv[8])
audit_path = Path(str(csv_path) + '.run_audit.json')
audit_path.write_text(json.dumps({'external_start_ms': start, 'external_end_ms': end,
    'external_wall_ms': end - start, 'return_code': rc}, indent=2), encoding='utf-8')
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
if mode == 'skip':
    f32 = lambda x: struct.unpack('f', struct.pack('f', float(x)))[0]
    assert sidecar['threshold_policy'] == 'p_empty_gt_threshold', sidecar
    assert f32(sidecar['empty_threshold']) == f32(tau), sidecar
print(f"validated {csv_path}: n={expected} wall={sidecar['stream_wall_ms'] / 1000:.3f}s")
PY
  sleep 5
}

snapshot campaign_start
for size in 640 320; do
  run_one "$size" full warmup
  run_one "$size" full 0
done

for round in $(seq 1 "$rounds"); do
  if [ $((round % 2)) -eq 1 ]; then sizes="640 320"; else sizes="320 640"; fi
  if [ $((round % 2)) -eq 1 ]; then modes="detonly skip"; else modes="skip detonly"; fi
  for size in $sizes; do
    for mode in $modes; do
      run_one "$size" "$mode" "$round"
    done
  done
done
snapshot campaign_complete
printf 'TAU_CAMPAIGN_COMPLETE dataset=%s rounds=%s tau320=%s tau640=%s\n' "$dataset" "$rounds" "$TAU_320" "$TAU_640"

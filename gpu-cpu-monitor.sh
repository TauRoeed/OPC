#!/usr/bin/env bash
# Watch total CPU and GPU use against full capacity, once a second.
#
# Rewrites a status file with the current reading and the average of the
# last 1 min, 5 min, 60 min, 180 min, and 12 hr. Optionally copies that
# file to another machine with scp, once a second.
#
#   gpu-cpu-monitor.sh
#   gpu-cpu-monitor.sh -o "$HOME/gpu-cpu-status.txt"
#   gpu-cpu-monitor.sh -o "$HOME/gpu-cpu-status.txt" \
#       --scp user@other:/tmp/gpu-cpu-status.txt
#
# CPU use is every non-idle tick (iowait counts as use) across all cores.
# Capacity is the number of online cores. 100% means every core is busy.
#
# GPU util use is the sum of per-device utilization from nvidia-smi.
# Util capacity is 100% for each device. Memory use and capacity are the
# sums across devices.
#
# One sample is taken each second. A window average uses every kept sample
# newer than that window. The sample count is written next to each average
# so a window that is not full yet is obvious. Samples are stored for 12
# hours and reused on the next start.
#
# scp runs with BatchMode, so an SSH key must already work. A password
# prompt would stall the copy. Connect once by hand if the host key is new:
#   ssh user@other
# The remote directory must already exist. The connection is reused.

set -u
export LC_ALL=C

OUTPUT=""
STATE=""
SCP_DEST=""
IDENTITY=""
PORT=""
SELF_TEST=0

usage() {
  cat <<'EOF'
Usage: gpu-cpu-monitor.sh [options]

Watch total CPU and GPU use against full capacity. Every second, rewrite
a status file with the current reading and the average over the last
1 min, 5 min, 60 min, 180 min, and 12 hr.

Options:
  -o, --output FILE     Status file rewritten every second
                        (default: <state-dir>/status.txt)
  --state-dir DIR       Sample history (default: /tmp/gpu-cpu-monitor)
  --scp DEST            Copy the status file to DEST every second.
                        DEST is an scp target: user@host:/path/to/file
  -i, --identity FILE   SSH private key for --scp
  -P, --port PORT       SSH port for --scp
  --self-test           Check the average math and exit
  -h, --help            Show this help

Examples:
  gpu-cpu-monitor.sh
  gpu-cpu-monitor.sh -o "$HOME/gpu-cpu-status.txt"
  gpu-cpu-monitor.sh -o "$HOME/gpu-cpu-status.txt" \
      --scp user@other:/tmp/gpu-cpu-status.txt

--scp uses an SSH key (it will not ask for a password). The remote
directory must already exist. The SSH connection is reused.

Stop with Ctrl-C.
EOF
}

die() {
  echo "gpu-cpu-monitor: $*" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output)
      [[ $# -ge 2 ]] || die "$1 needs a file path"
      OUTPUT=$2
      shift 2
      ;;
    --state-dir)
      [[ $# -ge 2 ]] || die "$1 needs a directory"
      STATE=$2
      shift 2
      ;;
    --scp)
      [[ $# -ge 2 ]] || die "$1 needs user@host:/path"
      SCP_DEST=$2
      shift 2
      ;;
    -i|--identity)
      [[ $# -ge 2 ]] || die "$1 needs a key file"
      IDENTITY=$2
      shift 2
      ;;
    -P|--port)
      [[ $# -ge 2 ]] || die "$1 needs a port"
      PORT=$2
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1 (try --help)"
      ;;
  esac
done

if [[ -z "$STATE" ]]; then
  STATE=/tmp/gpu-cpu-monitor
fi
if [[ -z "$OUTPUT" ]]; then
  OUTPUT=$STATE/status.txt
fi
SAMPLES=$STATE/samples.tsv

if [[ -n "$SCP_DEST" && "$SCP_DEST" != *:* ]]; then
  die "--scp destination must look like user@host:/path"
fi
if [[ -n "$PORT" && ! "$PORT" =~ ^[0-9]+$ ]]; then
  die "--port must be a number"
fi
if [[ -n "$IDENTITY" && ! -f "$IDENTITY" ]]; then
  die "identity file not found: $IDENTITY"
fi
if [[ "$OUTPUT" == "$SAMPLES" ]]; then
  die "the status file and the sample history must be different paths"
fi

# busy_ticks total_ticks cores -> millicores of total use (1000 = 1 core)
cpu_millis_from_delta() {
  local busy=$1 total=$2 cores=$3
  if (( total <= 0 || cores <= 0 || busy < 0 )); then
    echo 0
    return
  fi
  if (( busy > total )); then
    busy=$total
  fi
  echo $(( busy * cores * 1000 / total ))
}

cpu_cores() {
  local n
  n=$(nproc 2>/dev/null || true)
  if [[ ! "$n" =~ ^[0-9]+$ ]] || (( n <= 0 )); then
    n=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)
  fi
  echo "$n"
}

# First line of /proc/stat. Sets CPU_TOTAL and CPU_IDLE (idle only, not iowait).
read_cpu_times() {
  local user nice system idle iowait irq softirq steal
  read -r _ user nice system idle iowait irq softirq steal _ < /proc/stat
  iowait=${iowait:-0}
  irq=${irq:-0}
  softirq=${softirq:-0}
  steal=${steal:-0}
  CPU_TOTAL=$(( user + nice + system + idle + iowait + irq + softirq + steal ))
  CPU_IDLE=$idle
}

# nvidia-smi CSV on stdin -> "ok devices util_milli util_cap_milli mem_mib mem_cap_mib"
parse_gpu_csv() {
  awk '
    function isnum(x) { return x ~ /^[0-9]+([.][0-9]+)?$/ }
    {
      line = $0
      gsub(/\r/, "", line)
      n = split(line, a, ",")
      if (n < 3) next
      for (i = 1; i <= 3; i++) gsub(/^[ \t]+|[ \t]+$/, "", a[i])
      if (!(isnum(a[1]) || (isnum(a[2]) && isnum(a[3])))) next
      dev++
      if (isnum(a[1])) us += a[1]
      if (isnum(a[2]) && isnum(a[3])) { ms += a[2]; ts += a[3] }
    }
    END {
      if (dev == 0) {
        print "0 0 0 0 0 0"
        exit
      }
      printf "%d %d %d %d %d %d\n", 1, dev, int(us * 1000 + 0.5), dev * 100000, int(ms + 0.5), int(ts + 0.5)
    }
  '
}

read_gpu() {
  local csv
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "0 0 0 0 0 0"
    return
  fi
  csv=$(timeout 1s nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || true)
  printf '%s\n' "$csv" | parse_gpu_csv
}

# Print 13 summary lines for samples at time "now" (epoch seconds).
# 1  since latest count12
# 2  now cpu busy_milli cap_cores
# 3-7 cpu windows: n busy_sum cap_sum   (1, 5, 60, 180 min, 12 hr)
# 8  now gpu ok devices util_milli util_cap mem mem_cap
# 9-13 gpu windows: n util_sum ucap_sum mem_sum mcap_sum
summarize_samples() {
  local samples=$1 now=$2
  awk -v now="$now" '
    BEGIN {
      FS = "\t"
      for (i = 1; i <= 5; i++) {
        cn[i] = 0; cb[i] = 0; cc[i] = 0
        gn[i] = 0; gu[i] = 0; gc[i] = 0; gm[i] = 0; gt[i] = 0
      }
      w[1] = 60; w[2] = 300; w[3] = 3600; w[4] = 10800; w[5] = 43200
      latest = -1
      since = 0
      have = 0
    }
    $1 ~ /^#/ { next }
    NF < 9 { next }
    {
      ts = $1 + 0
      age = now - ts
      if (age < 0 || age >= 43200) next
      if (!have || ts < since) since = ts
      if (ts >= latest) {
        latest = ts
        nb = $2 + 0; nc = $3 + 0
        gok = $4 + 0; gd = $5 + 0; ngu = $6 + 0; ngc = $7 + 0
        ngm = $8 + 0; ngt = $9 + 0
        have = 1
      }
      for (i = 1; i <= 5; i++) {
        if (age < w[i]) {
          cn[i]++; cb[i] += $2; cc[i] += $3
          if (($4 + 0) == 1) {
            gn[i]++; gu[i] += $6; gc[i] += $7; gm[i] += $8; gt[i] += $9
          }
        }
      }
    }
    END {
      if (!have) {
        print "0 0 0"
        print "0 0"
        for (i = 1; i <= 5; i++) print "0 0 0"
        print "0 0 0 0 0 0"
        for (i = 1; i <= 5; i++) print "0 0 0 0 0"
        exit
      }
      printf "%d %d %d\n", since, latest, cn[5]
      printf "%d %d\n", nb, nc
      for (i = 1; i <= 5; i++) printf "%d %.0f %.0f\n", cn[i], cb[i], cc[i]
      printf "%d %d %.0f %.0f %.0f %.0f\n", gok, gd, ngu, ngc, ngm, ngt
      for (i = 1; i <= 5; i++) printf "%d %.0f %.0f %.0f %.0f\n", gn[i], gu[i], gc[i], gm[i], gt[i]
    }
  ' "$samples"
}

# Format "use / capacity (percent)" for CPU sums. Prints the cell, or n/a.
format_cpu_cell() {
  local busy_sum=$1 cap_sum=$2 n=$3
  awk -v bs="$busy_sum" -v cs="$cap_sum" -v n="$n" 'BEGIN {
    if (n <= 0 || cs <= 0) { printf "n/a"; exit }
    use = (bs / n) / 1000
    cap = cs / n
    pct = (bs / cs) / 10
    printf "%7.2f / %7.2f cores (%6.2f%%)", use, cap, pct
  }'
}

format_util_cell() {
  local util_sum=$1 cap_sum=$2 n=$3
  awk -v us="$util_sum" -v cs="$cap_sum" -v n="$n" 'BEGIN {
    if (n <= 0 || cs <= 0) { printf "n/a"; exit }
    use = (us / n) / 1000
    cap = (cs / n) / 1000
    if (cap <= 0) { printf "n/a"; exit }
    pct = use / cap * 100
    printf "%7.2f / %7.2f %% (%6.2f%%)", use, cap, pct
  }'
}

format_mem_cell() {
  local mem_sum=$1 cap_sum=$2 n=$3
  awk -v ms="$mem_sum" -v cs="$cap_sum" -v n="$n" 'BEGIN {
    if (n <= 0 || cs <= 0) { printf "n/a"; exit }
    use = ms / n
    cap = cs / n
    pct = use / cap * 100
    printf "%8.0f / %8.0f MiB (%6.2f%%)", use, cap, pct
  }'
}

write_report() {
  local samples=$1 now=$2 host=$3
  local -a lines=()
  local updated since_str since_ts kept
  local now_busy now_cap
  local gok gdev gutil gcap gmem gmcap
  local names wsec
  local i line n bsum csum cell samples_col
  local ubsum ucsum msum mcsum ucell mcell

  mapfile -t lines < <(summarize_samples "$samples" "$now")
  if [[ ${#lines[@]} -ne 13 ]]; then
    echo "gpu-cpu-monitor: internal summary failed" >&2
    return 1
  fi

  updated=$(date -d "@$now" '+%Y-%m-%d %H:%M:%S %Z')
  read -r since_ts _ kept <<<"${lines[0]}"
  if [[ "$since_ts" == "0" && "$kept" == "0" ]]; then
    since_str="n/a"
  else
    since_str=$(date -d "@$since_ts" '+%Y-%m-%d %H:%M:%S %Z')
  fi

  read -r now_busy now_cap <<<"${lines[1]}"
  read -r gok gdev gutil gcap gmem gmcap <<<"${lines[7]}"

  {
    echo "updated: $updated"
    echo "host: $host"
    echo "collecting since: $since_str"
    echo "samples in last 12 hr: $kept"
    echo
    echo "CPU"
    echo "  total use / full capacity. 100% means every core is busy."
    echo "  iowait counts as use. idle does not."
    printf '  %-8s  %-40s  %12s\n' "window" "use / capacity" "samples"
    names=("now" "1 min" "5 min" "60 min" "180 min" "12 hr")
    wsec=(1 60 300 3600 10800 43200)
    cell=$(format_cpu_cell "$now_busy" "$now_cap" 1)
    if [[ "$cell" == "n/a" ]]; then
      samples_col="0/1"
    else
      samples_col="1/1"
    fi
    printf '  %-8s  %-40s  %12s\n' "now" "$cell" "$samples_col"
    for i in 1 2 3 4 5; do
      read -r n bsum csum <<<"${lines[$((i + 1))]}"
      cell=$(format_cpu_cell "$bsum" "$csum" "$n")
      printf '  %-8s  %-40s  %12s\n' "${names[$((i))]}" "$cell" "$n/${wsec[$((i))]}"
    done
    echo
    echo "GPU"
    echo "  total use / full capacity across the devices nvidia-smi reports."
    echo "  util capacity is 100% per device. memory is the sum across devices."
    if [[ "$gok" == "1" ]]; then
      awk -v d="$gdev" -v c="$gcap" -v m="$gmcap" 'BEGIN {
        printf "  devices now: %d    util capacity now: %.2f%%    memory capacity now: %.0f MiB\n", d, c / 1000, m
      }'
    else
      echo "  devices now: none (no nvidia-smi sample this second)"
    fi
    printf '  %-8s  %-36s  %-38s  %12s\n' "window" "util use / capacity" "memory use / capacity" "samples"
    ucell=$(format_util_cell "$gutil" "$gcap" "$gok")
    mcell=$(format_mem_cell "$gmem" "$gmcap" "$gok")
    if [[ "$gok" == "1" ]]; then
      samples_col="1/1"
    else
      samples_col="0/1"
    fi
    printf '  %-8s  %-36s  %-38s  %12s\n' "now" "$ucell" "$mcell" "$samples_col"
    for i in 1 2 3 4 5; do
      read -r n ubsum ucsum msum mcsum <<<"${lines[$((i + 7))]}"
      ucell=$(format_util_cell "$ubsum" "$ucsum" "$n")
      mcell=$(format_mem_cell "$msum" "$mcsum" "$n")
      printf '  %-8s  %-36s  %-38s  %12s\n' "${names[$((i))]}" "$ucell" "$mcell" "$n/${wsec[$((i))]}"
    done
    echo
    echo "interval: 1s"
    echo "windows: 1 min, 5 min, 60 min, 180 min, 12 hr"
  }
}

append_sample() {
  local ts=$1 busy=$2 cores=$3 gok=$4 gdev=$5 gutil=$6 gcap=$7 gmem=$8 gmcap=$9
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$ts" "$busy" "$cores" "$gok" "$gdev" "$gutil" "$gcap" "$gmem" "$gmcap" >> "$SAMPLES"
}

compact_samples() {
  local now tmp
  now=$(date +%s)
  tmp=$(mktemp "$STATE/samples.XXXXXX")
  {
    echo "# ts cpu_busy_millicores cpu_cap_cores gpu_ok gpu_devices gpu_util_milli gpu_util_cap_milli gpu_mem_mib gpu_mem_cap_mib"
    awk -v now="$now" 'BEGIN { FS = "\t" }
      $1 ~ /^#/ { next }
      NF >= 9 && (now - $1) < 43260 && (now - $1) >= -5 { print }
    ' "$SAMPLES"
  } > "$tmp"
  mv -f "$tmp" "$SAMPLES"
}

self_test() {
  local dir now fixture report summary
  local fail=0
  dir=$(mktemp -d)
  now=1700000000
  fixture=$dir/samples.tsv
  {
    echo "# header"
    # Excluded: exactly 12h old, absurd CPU. Must not enter any average.
    printf '%s\t999999999\t4\t1\t1\t100000\t100000\t9999\t9999\n' "$((now - 43200))"
    # Oldest kept sample: only the 12 hr window.
    printf '%s\t0\t4\t1\t1\t0\t100000\t0\t4000\n' "$((now - 43199))"
    local ts
    for ((ts = now - 119; ts <= now - 60; ts++)); do
      printf '%s\t1000\t4\t1\t1\t0\t100000\t0\t4000\n' "$ts"
    done
    for ((ts = now - 59; ts <= now; ts++)); do
      printf '%s\t3000\t4\t1\t1\t100000\t100000\t2000\t4000\n' "$ts"
    done
  } > "$fixture"

  summary=$(summarize_samples "$fixture" "$now")
  local line
  line=$(printf '%s\n' "$summary" | sed -n '1p')
  [[ "$line" == "$((now - 43199)) $now 121" ]] || { echo "meta: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '2p')
  [[ "$line" == "3000 4" ]] || { echo "now cpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '3p')
  [[ "$line" == "60 180000 240" ]] || { echo "1 min cpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '4p')
  [[ "$line" == "120 240000 480" ]] || { echo "5 min cpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '5p')
  [[ "$line" == "120 240000 480" ]] || { echo "60 min cpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '6p')
  [[ "$line" == "120 240000 480" ]] || { echo "180 min cpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '7p')
  [[ "$line" == "121 240000 484" ]] || { echo "12 hr cpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '8p')
  [[ "$line" == "1 1 100000 100000 2000 4000" ]] || { echo "now gpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '9p')
  [[ "$line" == "60 6000000 6000000 120000 240000" ]] || { echo "1 min gpu: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '10p')
  [[ "$line" == "120 6000000 12000000 120000 480000" ]] || { echo "5 min gpu: $line" >&2; fail=1; }

  local milli
  milli=$(cpu_millis_from_delta 1 2 4)
  [[ "$milli" == "2000" ]] || { echo "cpu delta: $milli" >&2; fail=1; }
  milli=$(cpu_millis_from_delta 0 10 4)
  [[ "$milli" == "0" ]] || { echo "cpu idle: $milli" >&2; fail=1; }

  local parsed
  parsed=$(printf '%s\n' "25, 1000, 4000" "75, 500, 4000" | parse_gpu_csv)
  [[ "$parsed" == "1 2 100000 200000 1500 8000" ]] || { echo "gpu parse: $parsed" >&2; fail=1; }
  parsed=$(printf '%s\n' "[N/A], 10, 20" | parse_gpu_csv)
  [[ "$parsed" == "1 1 0 100000 10 20" ]] || { echo "gpu na: $parsed" >&2; fail=1; }
  parsed=$(printf '%s\n' "no devices were found" | parse_gpu_csv)
  [[ "$parsed" == "0 0 0 0 0 0" ]] || { echo "gpu empty: $parsed" >&2; fail=1; }

  report=$(write_report "$fixture" "$now" "testhost") || fail=1
  expected_updated=$(date -d "@$now" '+%Y-%m-%d %H:%M:%S %Z')
  printf '%s\n' "$report" | grep -q "updated: $expected_updated" || { echo "date line missing" >&2; fail=1; }
  printf '%s\n' "$report" | grep -q "host: testhost" || fail=1
  printf '%s\n' "$report" | grep -q "3.00 /    4.00 cores ( 75.00%)" || { echo "now cpu format" >&2; printf '%s\n' "$report" >&2; fail=1; }
  printf '%s\n' "$report" | grep -q "2.00 /    4.00 cores ( 50.00%)" || { echo "5 min cpu format" >&2; fail=1; }
  printf '%s\n' "$report" | grep -q "100.00 /  100.00 % (100.00%)" || { echo "util format" >&2; printf '%s\n' "$report" >&2; fail=1; }
  printf '%s\n' "$report" | grep -q "50.00 /  100.00 % ( 50.00%)" || { echo "5 min util format" >&2; printf '%s\n' "$report" >&2; fail=1; }
  printf '%s\n' "$report" | grep -q "1000 /     4000 MiB ( 25.00%)" || { echo "5 min mem format" >&2; printf '%s\n' "$report" >&2; fail=1; }
  printf '%s\n' "$report" | grep -Fq "1 min" || fail=1
  printf '%s\n' "$report" | grep -Fq "5 min" || fail=1
  printf '%s\n' "$report" | grep -Fq "60 min" || fail=1
  printf '%s\n' "$report" | grep -Fq "180 min" || fail=1
  printf '%s\n' "$report" | grep -Fq "12 hr" || fail=1
  printf '%s\n' "$report" | grep -Fq "samples in last 12 hr: 121" || { echo "sample count" >&2; fail=1; }

  # A failed GPU second must not dilute the surrounding GPU average.
  # Replace the newest sample so the timestamp is not counted twice.
  head -n -1 "$fixture" > "$fixture.next"
  printf '%s\t3000\t4\t0\t0\t0\t0\t0\t0\n' "$now" >> "$fixture.next"
  mv "$fixture.next" "$fixture"
  summary=$(summarize_samples "$fixture" "$now")
  line=$(printf '%s\n' "$summary" | sed -n '9p')
  [[ "$line" == "59 5900000 5900000 118000 236000" ]] || { echo "gpu gap 1 min: $line" >&2; fail=1; }
  line=$(printf '%s\n' "$summary" | sed -n '3p')
  [[ "$line" == "60 180000 240" ]] || { echo "cpu kept during gpu gap: $line" >&2; fail=1; }

  rm -rf "$dir"
  if (( fail )); then
    echo "self-test failed" >&2
    exit 1
  fi
  echo "self-test passed"
}

if (( SELF_TEST )); then
  self_test
  exit 0
fi

mkdir -p -- "$STATE" "$(dirname -- "$OUTPUT")"
if [[ ! -f "$SAMPLES" ]]; then
  echo "# ts cpu_busy_millicores cpu_cap_cores gpu_ok gpu_devices gpu_util_milli gpu_util_cap_milli gpu_mem_mib gpu_mem_cap_mib" > "$SAMPLES"
fi
compact_samples

exec 9>"$STATE/lock"
if ! flock -n 9; then
  echo "gpu-cpu-monitor: another copy is already using $STATE" >&2
  exit 1
fi

HOST=$(hostname 2>/dev/null || uname -n)
stop=0
tmp=""
SCP_PID=""
cleaned=0
scp_state=""

cleanup() {
  if [[ "$cleaned" == "1" ]]; then
    return
  fi
  cleaned=1
  if [[ -n "$tmp" && -f "$tmp" ]]; then
    rm -f -- "$tmp"
  fi
  if [[ -n "$SCP_PID" ]]; then
    kill "$SCP_PID" 2>/dev/null || true
    pkill -P "$SCP_PID" 2>/dev/null || true
    wait "$SCP_PID" 2>/dev/null || true
  fi
  if [[ -n "$SCP_DEST" ]]; then
    local remote ssh_cmd
    remote=${SCP_DEST%%:*}
    ssh_cmd=(ssh -o BatchMode=yes -o ControlPath=/tmp/gpu-cpu-ssh-%C)
    if [[ -n "$PORT" ]]; then
      ssh_cmd+=(-p "$PORT")
    fi
    if [[ -n "$IDENTITY" ]]; then
      ssh_cmd+=(-i "$IDENTITY")
    fi
    "${ssh_cmd[@]}" -O exit "$remote" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'stop=1; exit 0' INT TERM

launch_scp() {
  local rc_file
  rc_file=$STATE/scp.rc
  if [[ -n "$SCP_PID" ]] && kill -0 "$SCP_PID" 2>/dev/null; then
    return
  fi
  if [[ -n "$SCP_PID" ]]; then
    wait "$SCP_PID" 2>/dev/null || true
    SCP_PID=""
  fi
  (
    local -a cmd
    cmd=(scp -o BatchMode=yes -o ConnectTimeout=5 -o ControlMaster=auto -o ControlPersist=60 -o ControlPath=/tmp/gpu-cpu-ssh-%C)
    if [[ -n "$PORT" ]]; then
      cmd+=(-P "$PORT")
    fi
    if [[ -n "$IDENTITY" ]]; then
      cmd+=(-i "$IDENTITY")
    fi
    if timeout 8s "${cmd[@]}" "$OUTPUT" "$SCP_DEST"; then
      echo 0 > "$rc_file"
    else
      echo "$?" > "$rc_file"
    fi
  ) >>"$STATE/scp.err" 2>&1 &
  SCP_PID=$!
}

# Prints one word: pending, copying, ok, or "failed (exit N)".
scp_status_word() {
  local rc shown
  shown="pending"
  if [[ -f "$STATE/scp.rc" ]]; then
    rc=$(cat "$STATE/scp.rc" 2>/dev/null || echo "?")
    if [[ "$rc" == "0" ]]; then
      shown="ok"
    else
      shown="failed (exit $rc)"
    fi
  fi
  if [[ -n "$SCP_PID" ]] && kill -0 "$SCP_PID" 2>/dev/null; then
    shown="copying"
  fi
  printf '%s' "$shown"
}

if ! read_cpu_times; then
  echo "gpu-cpu-monitor: cannot read /proc/stat" >&2
  exit 1
fi
prev_total=$CPU_TOTAL
prev_idle=$CPU_IDLE

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "gpu-cpu-monitor: nvidia-smi not found; GPU rows stay empty until it is available." >&2
fi

echo "gpu-cpu-monitor: writing $OUTPUT every second." >&2
echo "gpu-cpu-monitor: keeping 12 hours of samples in $SAMPLES." >&2
if [[ -n "$SCP_DEST" ]]; then
  echo "gpu-cpu-monitor: copying with scp to $SCP_DEST every second." >&2
fi

next_ns=$(date +%s%N)
next_ns=$((next_ns + 1000000000))
iter=0
gpu_missing_noted=0

while true; do
  if (( stop )); then
    break
  fi
  now_ns=$(date +%s%N)
  if (( now_ns + 1000000 < next_ns )); then
    sleep "$(awk -v ns="$((next_ns - now_ns))" 'BEGIN { printf "%.6f", ns / 1000000000 }')" || true
  fi
  if (( stop )); then
    break
  fi

  if ! read_cpu_times; then
    echo "gpu-cpu-monitor: cannot read /proc/stat" >&2
    exit 1
  fi
  d_total=$((CPU_TOTAL - prev_total))
  d_idle=$((CPU_IDLE - prev_idle))
  prev_total=$CPU_TOTAL
  prev_idle=$CPU_IDLE
  if (( d_total < 0 || d_idle < 0 )); then
    d_total=0
    d_idle=0
  fi
  d_busy=$((d_total - d_idle))
  cores=$(cpu_cores)
  busy_milli=$(cpu_millis_from_delta "$d_busy" "$d_total" "$cores")

  read -r gok gdev gutil gcap gmem gmcap <<<"$(read_gpu)"
  if [[ "$gok" != "1" && "$gpu_missing_noted" == "0" ]]; then
    echo "gpu-cpu-monitor: no GPU sample this second; CPU monitoring continues." >&2
    gpu_missing_noted=1
  fi

  ts=$(date +%s)
  append_sample "$ts" "$busy_milli" "$cores" "$gok" "$gdev" "$gutil" "$gcap" "$gmem" "$gmcap"

  iter=$((iter + 1))
  if (( iter % 60 == 0 )); then
    compact_samples
  fi

  tmp=$(mktemp "$(dirname -- "$OUTPUT")/.gpu-cpu-status.XXXXXX")
  if write_report "$SAMPLES" "$ts" "$HOST" > "$tmp"; then
    mv -f "$tmp" "$OUTPUT"
    tmp=""
  else
    rm -f -- "$tmp"
    tmp=""
    echo "gpu-cpu-monitor: failed to write $OUTPUT" >&2
  fi

  # Report the previous copy before starting the next one, so a finished
  # failure is visible instead of always looking like a copy in progress.
  shown=""
  if [[ -n "$SCP_DEST" ]]; then
    shown=$(scp_status_word)
  fi
  if [[ -t 1 && -f "$OUTPUT" ]]; then
    printf '\033[H\033[2J'
    cat -- "$OUTPUT"
    echo
    echo "file: $OUTPUT"
    if [[ -n "$SCP_DEST" ]]; then
      printf 'scp: %s  (%s)\n' "$SCP_DEST" "$shown"
    fi
  fi
  if [[ -n "$SCP_DEST" && "$shown" != "$scp_state" ]]; then
    scp_state=$shown
    if [[ ! -t 1 && "$shown" == failed* ]]; then
      echo "gpu-cpu-monitor: scp to $SCP_DEST $shown (see $STATE/scp.err)" >&2
    fi
  fi

  if [[ -n "$SCP_DEST" && -f "$OUTPUT" ]]; then
    launch_scp
  fi

  next_ns=$((next_ns + 1000000000))
  now_ns=$(date +%s%N)
  if (( next_ns < now_ns )); then
    next_ns=$((now_ns + 1000000000))
  fi
done

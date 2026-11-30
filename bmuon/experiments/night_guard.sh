#!/usr/bin/env bash
# Keeps the runs of a plan alive from the PC (Git Bash), across lab reboots and over several DSI
# windows (e.g. a whole weekend, then the following nights): every 5 min, every run of the plan
# that is not DONE and has lost a rank is stopped and started again on the same hosts with
# night.sh, so it resumes from its last state.pkl. A run whose ranks are all up but whose
# log.jsonl has not moved for STALE_MIN (40) min is stuck and restarted the same way; a start
# refused because a GPU is busy swaps that host. A host unreachable for 15 min is replaced by an
# idle host of the same GPU type, or failing that of another 20-24 GB type (FALLBACK_GPUS). Pauses at the end of a window, resumes when the next one opens,
# exits when every run is DONE. WINDOW=1 uses the DSI window of window.sh.
#
#   bash bmuon/experiments/night_guard.sh [PLAN]        (log: bmuon/results/night_guard.log)
#   DRY=1 bash bmuon/experiments/night_guard.sh         one check, prints what it would do
set -u
cd "$(dirname "$0")/../.."
PLAN="${1:-bmuon/experiments/fig2_runs.yml}"
NIGHT="bash bmuon/experiments/night.sh"
CU="${CLUSTER_USER:-thomas.turkieh}"
LOG=bmuon/results/night_guard.log
mkdir -p bmuon/results
SSHO=(-n -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR)
r() { local h="$1"; shift; timeout 40 ssh "${SSHO[@]}" -l "$CU" "$h.polytechnique.fr" "$@" 2>/dev/null; }
log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a "$LOG"; }
declare -A down   # host -> consecutive checks unreachable
# hosts never used as replacements: reserved by others, given back on request (tarse..metacarpe),
# or suspected of corrupting training (anguille..loriol: the two drifting x1.5-dynB attempts)
AVOID="${AVOID:-mayenne ardennes indre manche baudroie morbihan atlas nissan saone aerides raie tarse frontal temporal cuboide metacarpe anguille barbue lieu lotte requin silure loriol}"

# deadline of the current DSI window (cluster clock); empty outside the window
get_deadline() {
  local dline mins now0
  dline=$($NIGHT deadline)   # "runs started now stop at Mon 09 Nov 06:57:00 (513 min from now)"
  mins=$(echo "$dline" | sed -n 's/.*(\([0-9]*\) min from now).*/\1/p')
  now0=$(r "${GATEWAY:-aerides}" 'date +%s')
  if [ -n "$mins" ] && [ -n "$now0" ]; then dl_s=$((now0 + 60 * mins)); deadline=$(echo "$dline" | sed -n 's/.*stop at \(.*\) (.*/\1/p')
  else dl_s=""; fi
}
get_deadline
log "guard started, plan $PLAN, current window ends ${deadline:-<outside the window>}"
# a run whose log.jsonl has not moved for STALE_MIN minutes while every rank is up is stuck (e.g.
# ranks crashing out of memory in a loop on a GPU someone else took): restart it like a lost rank.
# The clock starts at the last (re)start by this guard, or at the guard start.
declare -A started   # run -> gateway time of the last start by this guard
t0=$(r "${GATEWAY:-aerides}" 'date +%s')

runs() { python -c "import yaml
for r in yaml.safe_load(open('$PLAN', encoding='utf-8'))['runs']:
    if r.get('kind') != 'reference': print(r['name'], r['config'], r.get('set', ''))" | tr -d '\r'; }   # set: extra k=v for night.sh start

replace_host() {   # replace_host NAME OLD -> prints the new host (idle, provisioned; same GPU type preferred)
  local name="$1" old="$2" type used new
  type=$(awk -v h="$old" '$1 == h {print $2}' bmuon/experiments/machines.txt)
  used=$(r "${GATEWAY:-aerides}" "cd ~/nequix/bmuon/runs && cat $(runs | awk '{printf "%s/hosts.txt ", $1}') 2>/dev/null" | tr '\n' ' ')
  # same GPU type first, else any idle GPU of 20-24 GB (FALLBACK_GPUS; FALLBACK_GPUS= disables it)
  new=$($NIGHT free $type ${FALLBACK_GPUS-4000ada a5000 3090} \
        | awk -v t="$type" '$3 == "gpu-free" && $4 == "cpu-ok" && /ours=0/ {print ($1 == t ? 0 : 1), $2}' \
        | sort -s -k1,1n | awk '{print $2}' \
        | while read -r h; do [[ " $used $AVOID " == *" $h "* ]] || echo "$h"; done | head -1)
  [ -n "$new" ] || return 1
  $NIGHT provision "$new" >> "$LOG" 2>&1
  echo "$new"
}

check_once() {
  local now; now=$(r "${GATEWAY:-aerides}" 'date +%s')
  [ -n "$now" ] && [ $((dl_s - now)) -lt 1800 ] && { log "less than 30 min before the end of the window: guard paused until the next window"; return 2; }
  all_done=1
  while read -r name config sets; do
    st=$(r "${GATEWAY:-aerides}" "cd ~/nequix/bmuon/runs/$name 2>/dev/null || { echo NOTLAUNCHED; exit 0; }; [ -f DONE ] && echo DONE || { stat -c %Y log.jsonl 2>/dev/null || echo 0; cat hosts.txt; }")
    if [ -z "$st" ]; then                 # gateway unreachable: never count the run as DONE
      all_done=0; log "$name: gateway unreachable, cannot check (will retry)"; continue
    fi
    [ "$st" = NOTLAUNCHED ] && continue
    [ "$st" = DONE ] && continue
    all_done=0
    read -r mtime rest <<< "$(echo $st)"   # first line: log.jsonl mtime, then the hosts
    hosts=($rest); missing=(); unreach=()
    for h in "${hosts[@]}"; do
      c=$(r "$h" "pgrep -u \$USER -fc 'night_rank[.]sh $name '")
      if [ -z "$c" ]; then unreach+=("$h"); down[$h]=$(( ${down[$h]:-0} + 1 ))
      else down[$h]=0; [ "$c" -ge 1 ] || missing+=("$h"); fi
    done
    if [ ${#missing[@]} -eq 0 ] && [ ${#unreach[@]} -eq 0 ]; then
      ref=${started[$name]:-${t0:-$now}}; [ "${mtime:-0}" -gt "${ref:-0}" ] && ref=$mtime
      { [ -n "$now" ] && [ -n "$ref" ] && [ $(( now - ref )) -gt $(( 60 * ${STALE_MIN:-40} )) ]; } || continue
      log "$name: every rank is up but log.jsonl has not moved for $(( (now - ref) / 60 )) min: stuck, restart"
    fi
    if [ ${#unreach[@]} -gt 0 ]; then
      long=(); for h in "${unreach[@]}"; do [ "${down[$h]}" -ge 3 ] && long+=("$h"); done
      if [ ${#long[@]} -eq 0 ]; then log "$name: unreachable ${unreach[*]} (rebooting?), waiting"; continue; fi
      for h in "${long[@]}"; do
        if [ -n "${DRY:-}" ]; then log "$name: would replace $h"; continue 2; fi
        new=$(replace_host "$name" "$h") || { log "$name: no idle host to replace $h, waiting"; continue 2; }
        log "$name: $h unreachable for 15 min, replaced by $new"
        hosts=("${hosts[@]/$h/$new}")
      done
    fi
    log "$name: ranks missing on ${missing[*]} ${unreach[*]}: restart on ${hosts[*]} (resume from state.pkl)"
    [ -n "${DRY:-}" ] && continue
    $NIGHT stop "${hosts[*]}" >> "$LOG" 2>&1
    $NIGHT stop "$name" >> "$LOG" 2>&1
    started[$name]=$now
    sleep 5
    # the cluster deletes /tmp files older than 10 days: reinstall the env where its markers are gone
    $NIGHT provision "${hosts[*]}" >> "$LOG" 2>&1
    if ! $NIGHT start "$name" "$config" "${hosts[*]}" ${sets:+--set $sets} >> "$LOG" 2>&1; then
      # a host may have been taken by someone else: swap the busy ones and retry next check
      for h in "${hosts[@]}"; do
        q=$(r "$h" "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1" | tr -d " ")
        u=${q%%,*}; m=${q##*,}
        if [ -n "$q" ] && { [ "$m" -ge 600 ] || [ "$u" -gt 5 ]; }; then  # someone else is on it (same rule as night.sh)
          new=$(replace_host "$name" "$h") && { log "$name: $h busy (${m} MiB), replaced by $new";
            r "${GATEWAY:-aerides}" "sed -i 's/\\b$h\\b/$new/' ~/nequix/bmuon/runs/$name/hosts.txt"; }
        fi
      done
      log "$name: start refused, will retry"
    fi
  done < <(runs)
  [ "$all_done" = 1 ] && { log "every run of the plan is DONE: guard stops"; exit 0; }
  # live-figure watcher (only when WATCHFILE names its host file on the shared home)
  [ -n "${WATCHFILE:-}" ] || return 0
  w=$(r "${GATEWAY:-aerides}" "cat ~/nequix/$WATCHFILE 2>/dev/null")
  if [ -n "$w" ]; then
    c=$(r "$w" "pgrep -u \$USER -fc 'fig2_watch[.]sh'")
    if [ "${c:-0}" = 0 ] && [ -z "${DRY:-}" ]; then
      if [ -n "$c" ]; then $NIGHT watch "$w" "$PLAN" >> "$LOG" 2>&1 && log "watcher restarted on $w"
      else log "watcher host $w unreachable"; fi
    fi
  fi
}

if [ -n "${DRY:-}" ]; then [ -n "$dl_s" ] && check_once; exit 0; fi
while :; do
  if [ -z "$dl_s" ]; then           # outside the DSI window: wait for it to open (e.g. Monday 18:30)
    sleep 600; get_deadline
    [ -n "$dl_s" ] && log "window open again, ends $deadline: guard resumes"
    continue
  fi
  check_once
  if [ $? = 2 ]; then              # window closing: the ranks stop by themselves at its end
    now=$(r "${GATEWAY:-aerides}" 'date +%s'); [ -n "$now" ] && sleep $(( dl_s - now + 120 > 0 ? dl_s - now + 120 : 120 ))
    dl_s=""; continue
  fi
  sleep "${INTERVAL:-300}"         # INTERVAL=900: lighter check (fewer SSH connections)
done

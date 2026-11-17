#!/usr/bin/env bash
# Resource gate for model-loading jobs on the 8 GB machine.
#   scripts/heavy.sh cmd...              model-bound job: up to HEAVY_SLOTS (default 2) run at once, but only 1 when swap
#                                        use is above HEAVY_MAX_SWAP_MB (default 2500)
#   scripts/heavy.sh --exclusive cmd...  timing/benchmark job: waits for every slot, runs alone (use for latency numbers)
# Model-free work (frame extraction, scoring/fitting from cached observations, unit tests, docs) needs no gate.
# mkdir-based slots (no flock on macOS); a slot whose owner pid is dead is reclaimed.
D=/private/tmp/claude-501/heavy_slots
SLOTS=${HEAVY_SLOTS:-2}
MAXSWAP=${HEAVY_MAX_SWAP_MB:-2500}
mkdir -p "$D"
EXCL=0; [ "$1" = "--exclusive" ] && { EXCL=1; shift; }
ME=$$
HELD=()

alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
reclaim() {  # drop slots/flags whose owner died
  for s in "$D"/slot* "$D"/exclusive; do
    [ -d "$s" ] || continue
    p=$(cat "$s/pid" 2>/dev/null); alive "$p" || rm -rf "$s"
  done
}
swap_mb() { sysctl -n vm.swapusage 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2); sub("M","",v); print int(v)}}'; }
release() { for s in "${HELD[@]}"; do rm -rf "$s"; done; }
trap release EXIT INT TERM
take() {  # take slot dir $1
  mkdir "$1" 2>/dev/null || return 1
  echo $ME > "$1/pid"; echo "${HEAVY_OWNER:-$(basename "${PWD}")} $*" > "$1/owner"; HELD+=("$1"); return 0
}

if [ $EXCL = 1 ]; then
  while true; do
    reclaim
    if take "$D/exclusive"; then
      # wait for running model jobs to drain, then run alone
      while ls -d "$D"/slot* >/dev/null 2>&1; do reclaim; sleep 3; done
      break
    fi
    sleep 3
  done
  echo "[heavy: exclusive $(date +%T)]" >&2
else
  while true; do
    reclaim
    if [ ! -d "$D/exclusive" ] && { [ -n "$HEAVY_IGNORE_LEGACY" ] || [ ! -d /private/tmp/claude-501/heavy.lock ]; }; then
      n=$SLOTS; sw=$(swap_mb); [ "${sw:-0}" -gt "$MAXSWAP" ] && n=1
      for ((i=0;i<n;i++)); do take "$D/slot$i" && break; done
      [ ${#HELD[@]} -gt 0 ] && break
    fi
    sleep 3
  done
  echo "[heavy: slot ${HELD[0]##*/} $(date +%T), swap $(swap_mb) MB]" >&2
fi
"$@"

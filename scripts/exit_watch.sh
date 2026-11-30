# Sourced by launchers of the authors' code (their run.py cannot be edited): since the
# Nov-2026 maintenance their processes can hang at shutdown after the results are written.
#
#   exit_watch <log> <marker_regex> <grace_s> -- <command...>
#
# Runs the command in its own process group (job control) with output to <log>. Once <marker_regex>
# appears in the log, the run gets <grace_s> seconds to exit by itself and is then ended.
# Returns 0 when the marker was logged (results complete), else the command's exit code.
# An empty <marker_regex> watches for no marker.
#
# EXIT_WATCH_FATAL=<regex> (optional): once it appears in the log the run gets 120 s and is then
# ended with return code 1. A rank that dies (e.g. CUDA OOM) can leave the other ranks blocked in
# a collective for the rest of the wall time; this ends the cell instead.
exit_watch() {
  local log="$1" marker="$2" grace="$3"; shift 3
  [ "${1:-}" = "--" ] && shift
  local had_m=0; case $- in *m*) had_m=1 ;; esac
  set -m                                   # own process group: pgid == pid
  "$@" > "$log" 2>&1 &
  local pid=$! seen="" fatal="" fatal_re="${EXIT_WATCH_FATAL:-}"
  [ "$had_m" = 1 ] || set +m
  while kill -0 "$pid" 2>/dev/null; do
    if [ -n "$fatal_re" ] && [ -z "$fatal" ] && grep -qE "$fatal_re" "$log" 2>/dev/null; then
      fatal=$(date +%s); echo "[exit_watch] fatal error logged: allowing 120s to exit"
    fi
    if [ -n "$fatal" ] && [ $(( $(date +%s) - fatal )) -ge 120 ]; then
      echo "[exit_watch] still running 120s after a fatal error: ending it"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 30; kill -KILL -- "-$pid" 2>/dev/null
      wait "$pid" 2>/dev/null
      return 1
    fi
    if [ -n "$marker" ] && [ -z "$seen" ] && grep -qE "$marker" "$log" 2>/dev/null; then
      seen=$(date +%s); echo "[exit_watch] results logged; allowing ${grace}s to exit"
    fi
    if [ -n "$seen" ] && [ $(( $(date +%s) - seen )) -ge "$grace" ]; then
      echo "[exit_watch] still running ${grace}s after the results: ending it"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 30; kill -KILL -- "-$pid" 2>/dev/null
      break
    fi
    sleep 15
  done
  wait "$pid"; local rc=$?
  [ -n "$fatal" ] && [ "$rc" = 0 ] && rc=1
  [ -n "$seen" ] && [ -z "$fatal" ] && return 0
  return $rc
}

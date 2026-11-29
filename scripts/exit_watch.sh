# Sourced by launchers of the authors' code (their run.py cannot be edited): since the
# Nov-2026 maintenance their processes can hang at shutdown after the results are written.
#
#   exit_watch <log> <marker_regex> <grace_s> -- <command...>
#
# Runs the command in its own process group (job control) with output to <log>. Once <marker_regex>
# appears in the log, the run gets <grace_s> seconds to exit by itself and is then ended.
# Returns 0 when the marker was logged (results complete), else the command's exit code.
exit_watch() {
  local log="$1" marker="$2" grace="$3"; shift 3
  [ "${1:-}" = "--" ] && shift
  local had_m=0; case $- in *m*) had_m=1 ;; esac
  set -m                                   # own process group: pgid == pid
  "$@" > "$log" 2>&1 &
  local pid=$! seen=""
  [ "$had_m" = 1 ] || set +m
  while kill -0 "$pid" 2>/dev/null; do
    if [ -z "$seen" ] && grep -qE "$marker" "$log" 2>/dev/null; then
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
  [ -n "$seen" ] && return 0
  return $rc
}

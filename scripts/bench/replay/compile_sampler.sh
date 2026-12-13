#!/bin/bash
# Every second: log "epoch what" when a compiler, build tool or cargo command runs anywhere.
out=${1:?usage: compile_sampler.sh <log file>}
while true; do
  hit=$(pgrep -lx "rustc|clang|clang\+\+|cc1plus|cmake|ninja|swift-frontend|ld|ld64" | head -1)
  [ -z "$hit" ] && hit=$(pgrep -fl "cargo (build|test|bench|clippy|run|nextest)" | head -1 | cut -c1-80)
  [ -n "$hit" ] && echo "$(date +%s) $hit" >> "$out"
  sleep 1
done

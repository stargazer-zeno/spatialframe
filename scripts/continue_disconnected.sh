#!/usr/bin/env bash
# Purpose: run the authorized continuation Codex inside remote tmux after SSH loss.
# Usage: bash scripts/continue_disconnected.sh; input docs/disconnect_continue_prompt.md;
# outputs task-only handoff log, final answer and exit status outside Git.
set -u
cd /root/nas/spatialframe_tasks/integration
out=/root/nas/spatialframe_tasks/disconnect_handoff_20261016
mkdir -p "$out"
codex -a never -s danger-full-access exec --json -C "$PWD" -o "$out/final.txt" - < docs/disconnect_continue_prompt.md 2> "$out/codex.stderr" | tee "$out/codex.jsonl"
rc=${PIPESTATUS[0]}
printf '%s\n' "$rc" > "$out/exit_code.txt"
printf 'Codex finished: exit=%s; result=%s/final.txt\n' "$rc" "$out"
exec bash

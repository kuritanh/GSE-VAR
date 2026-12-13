#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -d "$ROOT/gse_var" && -d "$ROOT/../../gse_var" ]]; then
    ROOT="$(cd "$ROOT/../.." && pwd)"
fi
cd "$ROOT"
SESSION="${GSE_TMUX_SESSION:-favorita-varx}"
if ! command -v tmux >/dev/null; then
    echo 'tmux is required.' >&2; exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session already exists. Attach with: tmux attach -t $SESSION" >&2; exit 1
fi
if [[ -z "${PYTHON:-}" ]]; then
    for candidate in "$ROOT/../.venv/bin/python" "$ROOT/.venv/bin/python"; do
        if [[ -x "$candidate" ]]; then PYTHON="$candidate"; break; fi
    done
fi
if [[ -z "${PYTHON:-}" || ! -x "$PYTHON" ]]; then
    echo 'Set PYTHON to the absolute path of an existing virtual environment Python.' >&2; exit 1
fi
export PYTHONPATH="$ROOT"
"$PYTHON" -m experiments.favorita_varx.run --check-environment "$@"
"$PYTHON" -m experiments.favorita_varx.run --check-data "$@"
printf -v command '%q ' env "PYTHONPATH=$ROOT" "$PYTHON" -u -m experiments.favorita_varx.run "$@"
tmux new-session -d -s "$SESSION" -c "$ROOT" "$command; status=\$?; echo \"Exit status: \$status\"; exec bash"
echo "Started $SESSION; detach with Ctrl-b then d."
tmux attach -t "$SESSION"

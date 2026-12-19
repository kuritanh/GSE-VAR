#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -d "$ROOT/gse_var" && -d "$ROOT/../../gse_var" ]]; then
    ROOT="$(cd "$ROOT/../.." && pwd)"
fi
cd "$ROOT"
SESSION="${GSE_TMUX_SESSION:-favorita-seeds-validation}"
if ! command -v tmux >/dev/null; then
    echo 'tmux is required.' >&2
    exit 1
fi
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "Session already exists: $SESSION"
    if [[ -t 0 && -t 1 ]]; then exec tmux attach -t "=$SESSION"; fi
    echo "Attach with: tmux attach -t '$SESSION'"
    exit 0
fi
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        PYTHON="$VIRTUAL_ENV/bin/python"
    else
        for candidate in "$ROOT/.venv/bin/python" "$ROOT/../.venv/bin/python"; do
            if [[ -x "$candidate" ]]; then PYTHON="$candidate"; break; fi
        done
    fi
fi
if [[ -z "${PYTHON:-}" || ! -x "$PYTHON" ]]; then
    echo 'Set PYTHON to an existing virtual-environment interpreter, then rerun this script.' >&2
    exit 1
fi
PYTHON="$("$PYTHON" -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$ROOT"
echo "Python: $PYTHON"
"$PYTHON" -m experiments.favorita.seeds --check-environment "$@"
"$PYTHON" -m experiments.favorita.seeds --check-data "$@"
printf -v command '%q ' env "PYTHONPATH=$ROOT" "$PYTHON" -u -m experiments.favorita.seeds "$@"
tmux new-session -d -s "$SESSION" -c "$ROOT" "$command; status=\$?; echo \"Exit status: \$status\"; exec bash"
echo "Started $SESSION"
echo "Attach with: tmux attach -t '$SESSION'"
if [[ -t 0 && -t 1 ]]; then tmux attach -t "=$SESSION"; fi

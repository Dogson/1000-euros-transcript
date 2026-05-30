#!/bin/sh

cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

if [ -x ".venv/bin/python" ]; then
    .venv/bin/python -m mille_euros_transcript "$@"
else
    python3 -m mille_euros_transcript "$@"
fi

#!/bin/bash
set -euo pipefail
cd /app/program/solution
export B01_STRICT_NO_FALLBACK=1 LLM_SIMULATE=0
exec python3 src/main.py "$@"

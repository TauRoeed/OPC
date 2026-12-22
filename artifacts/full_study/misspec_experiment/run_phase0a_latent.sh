#!/usr/bin/env bash
# Phase-0a oracle grid for SoftAND* / SoftThresh (misspec-latent-alt-v1.0).
# No learners. Fill PROTOCOL_APPROVAL §9 only after gates + lex lock.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-artifacts/full_study/misspec_experiment/phase0a_latent}"
mkdir -p "$OUT" "$(dirname "$OUT")/logs"

python -m training.misspec_phase0a_latent \
  --datasets ml \
  --seeds 200 201 202 \
  --bias-configs none high \
  --gammas 0.25 0.5 1 2 \
  --out "$OUT" \
  "$@" \
  2>&1 | tee "artifacts/full_study/misspec_experiment/logs/phase0a_latent.log"

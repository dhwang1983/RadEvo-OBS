#!/usr/bin/env bash
# One entry point for the whole pipeline.
#
#   bash run.sh check     verify the dataset (no dependencies beyond Python)
#   bash run.sh train     train the recognizer and the verifier
#   bash run.sh demo      decipher the 30 undeciphered case-study glyphs of HUST-OBC: radical discovery,
#                         hypothesis generation and, if LLM_API_KEY and LLM_MODEL are set, auditing
#   bash run.sh eval      zero-shot evaluation on HUST-OBC and EVOBC
#
# Paths: HUST_OBC_ROOT, EVOBC_ROOT and RADEVO_CHECKPOINTS override datasets/ and checkpoints/ (see README).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
mkdir -p outputs

case "${1:-check}" in
  check)
    $PY dataset/tools/validate.py ;;
  train)
    $PY scripts/build_text_anchors.py
    $PY scripts/train_recognizer.py ${EXTRA_GLYPHS:+--extra-glyphs-dir "$EXTRA_GLYPHS"}
    if [ -z "${EXTRA_GLYPHS:-}" ]; then $PY scripts/export_glyphs.py --out cache/glyphs; fi
    $PY scripts/train_verifier.py --glyphs-dir "${EXTRA_GLYPHS:-cache/glyphs}" ;;
  demo)
    AUDIT=""
    if [ -n "${LLM_API_KEY:-}" ] && [ -n "${LLM_MODEL:-}" ]; then AUDIT="--audit --report outputs/reports.json"; fi
    $PY scripts/decipher.py --examples --cards outputs/cards.json --save-glyphs outputs/glyphs $AUDIT ;;
  eval)
    $PY scripts/evaluate.py --dataset hust  --output outputs/eval_hust.json
    $PY scripts/evaluate.py --dataset evobc --output outputs/eval_evobc.json ;;
  *)
    echo "usage: bash run.sh [check|train|demo|eval]"; exit 1 ;;
esac

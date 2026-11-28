set -uo pipefail
cd "$(dirname "$0")" || exit 1

FAST=0
TRAIN=0
for a in "$@"; do
  case "$a" in
    --fast)  FAST=1 ;;
    --train) TRAIN=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done


pick_python() {
  if [ -n "${PY:-}" ]; then echo "$PY"; return; fi
  if [ -x "./.venv/bin/python" ]; then echo "./.venv/bin/python"; return; fi
  # interpreter already configured in VS Code
  if [ -f ".vscode/settings.json" ]; then
    local p
    p=$(sed -n 's/.*"python.defaultInterpreterPath"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
        .vscode/settings.json | head -1)
    if [ -n "$p" ] && [ -x "$p" ]; then echo "$p"; return; fi
  fi
  local c
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 \
       && "$c" -c "import torch, torchvision, captum" >/dev/null 2>&1; then
      echo "$c"; return
    fi
  done
  echo ""
}

PY="$(pick_python)"
if [ -z "$PY" ]; then
  cat <<'EOF'
No python with torch / torchvision / captum found.
Activate the assignment venv first, or pass it explicitly:

  PY="/Users/yuan/Documents/UM S1课件/WQF7009 Explainable Artificial Intelligence XAI 可解释的人工智能技术/Assignment 2 XAI on MRI Data/.venv/bin/python" bash run_all.sh
EOF
  exit 1
fi

echo "python : $PY"
echo "cwd    : $(pwd)"


if [ ! -d "data/brain_mri/training" ] || [ ! -d "data/brain_mri/testing" ]; then
  echo "data/brain_mri/ missing. Run this from xai-work/xai-series, not from the submission folder."
  exit 1
fi

if [ "$TRAIN" -eq 0 ] && [ ! -f "outputs/vgg16_brainmri_best.pth" ]; then
  echo "outputs/vgg16_brainmri_best.pth missing. Add --train, or put the checkpoint back."
  exit 1
fi

mkdir -p outputs


STEP=0
T0=$SECONDS

run() {
  STEP=$((STEP + 1))
  local t
  t=$SECONDS
  printf '\n[%02d] %s\n' "$STEP" "$*"
  if "$PY" "$@"; then
    printf '     ok   %ds\n' $((SECONDS - t))
  else
    printf '\n[%02d] failed: %s\n' "$STEP" "$*"
    printf 'Fix this step and rerun. Earlier steps can be skipped.\n'
    exit 1
  fi
}

skip() {
  STEP=$((STEP + 1))
  printf '\n[%02d] skip %s (--fast)\n' "$STEP" "$*"
}

have() { [ -f "outputs/$1" ]; }

echo
echo "=== 1 environment and data ==="
run env_check.py
run check_loader.py
run duplicate_audit.py
run brightness_audit.py

if [ "$TRAIN" -eq 1 ]; then
  echo
  echo "=== 2 training (overwrites the checkpoint, not fully reproducible on MPS) ==="
  run train_brainmri.py
fi

echo
echo "=== 3 attributions and metrics ==="
run lrp_rules_check.py
run explain_brainmri.py
run render_case_figs.py

if [ "$FAST" -eq 1 ]; then
  skip agreement_testset.py --null
else
  run agreement_testset.py --null
fi

if have agreement_testset.json; then
  run case_metrics.py
else
  skip case_metrics.py
fi

run cam_target_check.py

if [ "$FAST" -eq 1 ]; then
  skip perturbation_testset.py
else
  run perturbation_testset.py
fi

run eval_clean_test.py

echo
echo "=== 4 figures ==="
run render_fig1.py
run render_fig2.py
if have metrics.json; then
  run render_fig3.py
else
  skip render_fig3.py
fi
if have agreement_testset.json; then
  run render_fig6.py
else
  skip render_fig6.py
fi

echo
echo "=== 5 verify ==="
run verify_outputs.py

printf '\nDone in %d min %d s.\n' $(((SECONDS - T0) / 60)) $(((SECONDS - T0) % 60))

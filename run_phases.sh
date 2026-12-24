#!/usr/bin/env bash
# Phases 1-4 in dependency order (written for a 6 GB RTX 2060). Every stage is resumable:
# finished folds are skipped, so re-running after an interruption is safe.
#   conda activate soldef && bash run_phases.sh [real|phase4|phase2|phase3|all]
set -euo pipefail
cd "$(dirname "$0")"
P2=Phase_2_Conditional_Generation/completion
RUNS=runs
step=${1:-all}

real() {    # Phase 2 condition A, also the paired baseline for Phases 3 and 4 (~1 h)
  for k in 0 1 2 3 4 5 6; do
    (cd $P2 && python experiment.py --root ../.. --output ../../$RUNS/phase2 --stage detector --condition real --fold $k)
  done
}

phase4() {  # V2<->V2.1 consistency: two conditions x 7 folds (~2 h)
  for c in sameview crossview; do
    for k in 0 1 2 3 4 5 6; do
      python Phase_4_Multiview_Consistency/src/crossview.py --stage detector --condition $c --fold $k \
        --output $RUNS/phase4 --phase2-output $RUNS/phase2
    done
  done
  python Phase_4_Multiview_Consistency/src/crossview.py --stage summarize --output $RUNS/phase4 --phase2-output $RUNS/phase2
}

phase2() {  # crops, Flow Matching generator, classical aug.
  for k in 0 1 2 3 4 5 6; do
    (cd $P2 && python experiment.py --root ../.. --output ../../$RUNS/phase2 --stage prepare --fold $k \
      && python experiment.py --root ../.. --output ../../$RUNS/phase2 --stage generate --condition flowmatching --fold $k \
      && python experiment.py --root ../.. --output ../../$RUNS/phase2 --stage detector --condition aug --fold $k \
      && python experiment.py --root ../.. --output ../../$RUNS/phase2 --stage detector --condition flowmatching --fold $k)
  done
}

phase3() {  # Stage A gates Stage B: Stage B refuses to render if Stage A failed.
  python Phase_3_AR_Layout_Model/src/stage_a.py
  for c in random_layout ar_layout; do
    for k in 0 1 2 3 4 5 6; do
      python Phase_3_AR_Layout_Model/src/stage_b.py --stage place --mode replace --condition $c --fold $k --output $RUNS/phase3
      python Phase_3_AR_Layout_Model/src/stage_b.py --stage generate --mode replace --condition $c --fold $k \
        --output $RUNS/phase3 --phase2-output $RUNS/phase2
      python Phase_3_AR_Layout_Model/src/stage_b.py --stage detector --mode replace --condition $c --fold $k --output $RUNS/phase3
    done
  done
  python Phase_3_AR_Layout_Model/src/stage_b.py --stage summarize --mode replace --output $RUNS/phase3 --phase2-output $RUNS/phase2
}

case $step in
  real) real ;; phase4) phase4 ;; phase2) phase2 ;; phase3) phase3 ;;
  all) real; phase4; phase2; phase3 ;;
  *) echo "unknown step $step"; exit 1 ;;
esac

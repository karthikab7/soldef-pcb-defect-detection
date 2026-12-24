#!/usr/bin/env bash
# CPU tests; they need the dataset (data/README.md). The suites run at the same time.
set -uo pipefail
cd "$(dirname "$0")"; R=$PWD
export CUDA_VISIBLE_DEVICES=''
[ -f Phase_1_Baseline/outputs/dataset_statistics/image_inventory.csv ] || python Phase_1_Baseline/src/audit_dataset.py || exit 1
t() { (cd "$1" && PYTHONPATH="$R:$R/Phase_2_Conditional_Generation/completion" python -W ignore -m unittest "$2"); }
t Phase_2_Conditional_Generation/completion test_pipeline & a=$!
t Phase_3_AR_Layout_Model/src test_phase3 & b=$!
t Phase_4_Multiview_Consistency/src test_phase4 & c=$!
s=0; for p in $a $b $c; do wait $p || s=1; done; exit $s

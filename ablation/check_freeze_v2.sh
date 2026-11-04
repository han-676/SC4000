#!/bin/bash
# Person 1: run on TC1 after the current candidate and canonical data have been installed.
# Runs CPU checks and ten GPU development checks; does not launch official CV training.
# Numerical A0 dump comparison is a separate requirement documented in A3_REMOVAL.md.
set -euo pipefail
cd "$(dirname "$0")"
source ~/tpu_nlp/activate_env.sh
python env_check.py
python tests/test_scope.py
bash tests/test_wrappers.sh
bash identity_all.sh
for variant in a0_full a0_seed1 a0_seed2 a1_no_cross a2_no_se
do
    bash check_variant.sh "$variant" </dev/null
done
for variant in a4_numeric a5_no_instnorm a6_no_padfix a1_no_cross_seed1 a4_numeric_seed1
do
    bash check_variant.sh "$variant" </dev/null
done
echo "V2 VARIANT CHECKS OK; A0 equivalence and release verification still required"

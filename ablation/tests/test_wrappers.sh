#!/bin/bash
# bash tests/test_wrappers.sh  -> failure-propagation tests of train_fold.sh, run_variant.sh, check_variant.sh.
# Runs copies of the wrappers against fake python / sbatch / srun / squeue / nvidia-smi in a temp dir:
# no GPU job, no training, nothing submitted. Ends with WRAPPER TESTS OK or exits non-zero.
SRC=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/home/tpu_nlp" "$T/pkg/logs"
cp "$SRC"/train_fold.sh "$SRC"/run_variant.sh "$SRC"/check_variant.sh "$T/pkg/"
touch "$T/pkg/env_check.py" "$T/pkg/tpu_nlp.py"
echo "export PATH=$T/bin:\$PATH" > "$T/home/tpu_nlp/activate_env.sh"
cat > "$T/bin/python" <<'P'
#!/bin/bash
case "$*" in
  *env_check.py*) [ "${FAKE_ENV:-ok}" = ok ] && { echo "ENV OK"; exit 0; } || { echo "ENV MISMATCH"; exit 1; } ;;
  *"--stage identity"*) [ "${FAKE_ID:-ok}" = ok ] && { echo "IDENTITY OK"; exit 0; } || { echo "REFUSED: unknown VARIANT"; exit 1; } ;;
  *"--stage prepare"*) [ "${FAKE_PREP:-ok}" = ok ] && { echo "PREPARE OK"; exit 0; } || { echo "REFUSED"; exit 1; } ;;
  *"--stage check"*) case "${FAKE_CHECK:-ok}" in ok) printf 'lines\r\n\r\nCHECK OK\r\n'; exit 0 ;;
                                               noline) echo "something else"; exit 0 ;; *) echo "Traceback"; exit 1 ;; esac ;;
  *"--stage train"*) echo "fake train"; exit "${FAKE_TRAIN:-0}" ;;
esac
exit 0
P
cat > "$T/bin/sbatch" <<'P'
#!/bin/bash
echo "$*" >> "$FAKE_LOG"
[ "${FAKE_SBATCH:-0}" = 0 ] && { echo "Submitted batch job 4242"; exit 0; } || { echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1; }
P
cat > "$T/bin/srun" <<'P'
#!/bin/bash
[ "${FAKE_SRUN:-0}" = 0 ] || { echo "srun: error: Unable to allocate resources" >&2; exit 1; }
while [ "$1" != bash ]; do shift; done; exec "$@"
P
printf '#!/bin/bash\nexit 0\n' > "$T/bin/squeue"; printf '#!/bin/bash\necho "Fake GPU, 32768 MiB"\n' > "$T/bin/nvidia-smi"
chmod +x "$T/bin/"*
export HOME=$T/home FAKE_LOG=$T/sbatch.log SLURM_SUBMIT_DIR=$T/pkg SLURM_JOB_ID=1 SLURM_JOB_NAME=ab_a0_full_f0 VARIANT=a0_full
fail=0
run() {  # run <name> <expected: 0|nonzero> <expected sbatch calls> <command...>
    local name=$1 want=$2 calls=$3; shift 3; : > "$FAKE_LOG"
    out=$("$@" 2>&1); code=$?; n=$(wc -l < "$FAKE_LOG")
    ok=1; { [ "$want" = 0 ] && [ $code -ne 0 ]; } && ok=0; { [ "$want" = nonzero ] && [ $code -eq 0 ]; } && ok=0
    [ "$n" -ne "$calls" ] && ok=0
    printf '%-62s exit %-3s sbatch calls %s  %s\n' "$name" "$code" "$n" "$([ $ok = 1 ] && echo PASS || echo FAIL)"
    [ $ok = 1 ] || { fail=1; echo "$out" | tail -n 5 | sed 's/^/      /'; }
}
cd "$T/pkg"
run "train_fold: python crash (exit 1) -> fails, no successor"     nonzero 0 env FAKE_TRAIN=1 FOLD=0 bash train_fold.sh
run "train_fold: python killed (exit 137) -> fails, no successor"  nonzero 0 env FAKE_TRAIN=137 FOLD=2 bash train_fold.sh
run "train_fold: exit 3 -> resubmits the same fold"                0       1 env FAKE_TRAIN=3 FOLD=2 bash train_fold.sh
grep -q "FOLD=2," "$FAKE_LOG" || { echo "      resubmission was not for fold 2"; fail=1; }
run "train_fold: exit 0 -> submits the next fold"                  0       1 env FAKE_TRAIN=0 FOLD=0 bash train_fold.sh
grep -q "FOLD=1," "$FAKE_LOG" || { echo "      successor was not fold 1"; fail=1; }
run "train_fold: exit 0 on the last fold -> nothing submitted"     0       0 env FAKE_TRAIN=0 FOLD=4 bash train_fold.sh
run "train_fold: exit 0 but sbatch rejected -> fails"              nonzero 1 env FAKE_TRAIN=0 FAKE_SBATCH=1 FOLD=0 bash train_fold.sh
run "train_fold: exit 3 but sbatch rejected -> fails"              nonzero 1 env FAKE_TRAIN=3 FAKE_SBATCH=1 FOLD=0 bash train_fold.sh
run "run_variant: OK -> one lane submitted"                        0       1 bash run_variant.sh a0_full
run "run_variant: sbatch rejected -> fails"                        nonzero 1 env FAKE_SBATCH=1 bash run_variant.sh a0_full
run "run_variant: prepare fails -> fails, nothing submitted"       nonzero 0 env FAKE_PREP=bad bash run_variant.sh a0_full
run "run_variant: env mismatch -> fails, nothing submitted"        nonzero 0 env FAKE_ENV=bad bash run_variant.sh a0_full
run "run_variant: LANES=3 -> rejected"                             nonzero 0 bash run_variant.sh a0_full 3
run "check_variant: OK (CRLF log ending in CHECK OK) -> 0"         0       0 bash check_variant.sh a0_full
run "check_variant: invalid variant -> fails before srun"          nonzero 0 env FAKE_ID=bad bash check_variant.sh a9_bogus
run "check_variant: env mismatch -> fails"                         nonzero 0 env FAKE_ENV=bad bash check_variant.sh a0_full
run "check_variant: srun fails -> fails"                           nonzero 0 env FAKE_SRUN=1 bash check_variant.sh a0_full
run "check_variant: python check fails -> fails"                   nonzero 0 env FAKE_CHECK=fail bash check_variant.sh a0_full
run "check_variant: exit 0 but no CHECK OK in log -> fails"        nonzero 0 env FAKE_CHECK=noline bash check_variant.sh a0_full
[ $fail = 0 ] && echo "WRAPPER TESTS OK" || { echo "WRAPPER TESTS FAILED"; exit 1; }

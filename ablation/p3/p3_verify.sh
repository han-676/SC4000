#!/bin/bash
# bash p3/p3_verify.sh  -> Person 3 development verification on TC1 (skeleton v0.2 + P3 region), ~1 h incl. queue.
# Runs ONLY p3/tpu_nlp.py; never touches ../tpu_nlp.py (Person 2's copy) or anything else outside p3/.
#  1) strip Windows CR from p3's own text files      2) link the package's shared inputs into p3/ (unmodified)
#  3) sha256 of every file used = expected_sha256.txt  4) data in ../data (DATA_DIR of p3/tpu_nlp.py): 198/20/17
#  5) ENV OK   6) identity_all.sh: IDENTITY ALL OK, published hashes, parameter counts
#  7) check_variant.sh a0_full a4_numeric a5_no_instnorm a6_no_padfix: CHECK OK, hashes, counts, LEARNS
# Ends with P3 VERIFY OK (exit 0) or P3 VERIFY FAILED (exit 1). Full output: p3/logs/p3_verify_<time>.log
set -o pipefail
P=$(cd "$(dirname "$0")" && pwd); PKG=$(dirname "$P")
cd "$P" || exit 1; mkdir -p logs
LOG="$P/logs/p3_verify_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1
echo "p3_verify.sh | $(date) | host $(hostname) | user $USER | p3 folder $P"

SRC=4f8411dc21aa9746e1e155d38c84c5bae3deee04c7e5d5a5accdc72b4ef384fe         # p3/tpu_nlp.py (v0.2 + P3 region + DATA_DIR)
DATA=74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9        # published v0.2 identities
FOLD=c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d
EVAL=e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a
VARS="a0_full a4_numeric a5_no_instnorm a6_no_padfix"
declare -A TOTAL=([a0_full]=795999 [a4_numeric]=796007 [a5_no_instnorm]=794975 [a6_no_padfix]=795999)
declare -A EFFECTIVE=([a0_full]=795998 [a4_numeric]=795978 [a5_no_instnorm]=794974 [a6_no_padfix]=795998)
SHARED="evaluation_manifest.npz fold_manifest.csv env_check.py env_lock.txt check_variant.sh identity_all.sh"
FAILS=()
fail() { echo "  FAIL: $*"; FAILS+=("$*"); }
newest_since() { find logs -maxdepth 1 -name "$1" -newer "$2" -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2; }   # only logs of THIS run
stop() { fail "$*"; echo; echo "P3 VERIFY FAILED (stopped at: $*) | log $LOG"; exit 1; }

echo; echo "[1] Windows line endings in p3's own files"
for f in tpu_nlp.py expected_sha256.txt p3_region.patch *.md; do
    [ -f "$f" ] && [ ! -L "$f" ] || continue
    if grep -qU $'\r' "$f"; then sed -i 's/\r$//' "$f"; echo "  stripped CR: $f"; fi
done
echo "  OK"

echo; echo "[2] link the package's shared inputs into p3/ (read-only use; nothing copied or changed)"
for f in $SHARED; do
    [ -e "$PKG/$f" ] || stop "$PKG/$f does not exist"
    if [ -e "$f" ] && [ ! -L "$f" ]; then stop "p3/$f is a real file/folder, not a link - move it away first"; fi
    ln -sfn "../$f" "$f" && echo "  p3/$f -> ../$f"
done
[ -L data ] && rm data && echo "  removed the old p3/data link (p3/tpu_nlp.py now reads ../data directly)"

echo; echo "[3] sha256 of every file used (expected_sha256.txt)"
sha256sum -c expected_sha256.txt | sed 's/^/  /' || stop "sha256 mismatch (re-upload p3/ in WinSCP Binary mode, or tell Person 3's AI which file)"

echo; echo "[4] data in $PKG/data (sibling of p3/)"
R=""; for r in ../data ../data/npz ../data/npz_all/npz; do [ -d "$r/layout" ] && { R=$r; break; }; done
[ -n "$R" ] || stop "no layout/ folder under ../data, ../data/npz or ../data/npz_all/npz"
n_tr=$(ls "$R/layout/nlp/default/train"/*.npz 2>/dev/null | wc -l)
n_va=$(ls "$R/layout/nlp/default/valid"/*.npz 2>/dev/null | wc -l)
n_te=$(ls "$R/layout/nlp/default/test"/*.npz 2>/dev/null | wc -l)
echo "  $R/layout/nlp/default: train $n_tr | valid $n_va | test $n_te (want 198 | 20 | 17)"
[ "$n_tr $n_va $n_te" = "198 20 17" ] || stop "wrong number of data files"

echo; echo "[5] environment"
source ~/tpu_nlp/activate_env.sh || stop "cannot activate ~/tpu_nlp/activate_env.sh (run: bash ../setup_env.sh)"
python env_check.py | sed 's/^/  /' || stop "environment differs from env_lock.txt"

echo; echo "[6] CPU identity validation of all 21 presets (identity_all.sh, run from p3/)"
touch logs/.mark_identity; sleep 1
out=$(bash identity_all.sh 2>&1); echo "$out" | sed 's/^/  /'
echo "$out" | grep -q "^IDENTITY ALL OK" || fail "identity_all.sh did not end with IDENTITY ALL OK"
ilog=$(newest_since "identity_all_*.log" logs/.mark_identity)
[ -n "$ilog" ] || stop "identity_all.sh wrote no new log"
for kv in source_hash:$SRC data_manifest_hash:$DATA fold_hash:$FOLD eval_hash:$EVAL; do
    k=${kv%%:*}; v=${kv#*:}
    got=$(grep -E "^  $k " "$ilog" | awk '{print $2}' | sort -u | tr '\n' ' ')
    [ "$got" = "$v " ] && echo "  $k ${v:0:12}...: OK in all presets" || fail "identity $k = '$got' (want $v)"
done
for v in $VARS; do
    line=$(echo "$out" | grep "^$v: OK")
    echo "$line" | grep -q "'0': ${EFFECTIVE[$v]}" && echo "  $v effective ${EFFECTIVE[$v]}: OK" \
        || fail "identity $v effective count is not ${EFFECTIVE[$v]}"
done

echo; echo "[7] GPU quick checks (check_variant.sh from p3/ -> p3/tpu_nlp.py), one after another"
declare -A RES
for v in $VARS; do
    echo; echo "  ---------- $v ----------"
    touch "logs/.mark_$v"; sleep 1
    bash check_variant.sh "$v" 2>&1 | sed 's/^/  /'; code=${PIPESTATUS[0]}
    clog=$(newest_since "check_${v}_*.log" "logs/.mark_$v"); r=OK
    if [ -z "$clog" ]; then fail "$v: check_variant.sh wrote no new log (exit $code)"; RES[$v]=FAILED; continue; fi
    [ "$code" -eq 0 ] || { fail "$v: check_variant.sh exit code $code ($clog)"; r=FAILED; }
    last=$(tr -d '\r' < "$clog" | grep -v '^[[:space:]]*$' | tail -n 1)
    [ "$last" = "CHECK OK" ] || { fail "$v: log does not end with CHECK OK ($clog)"; r=FAILED; }
    for kv in source_hash:$SRC data_manifest_hash:$DATA fold_hash:$FOLD eval_hash:$EVAL; do
        k=${kv%%:*}; h=${kv#*:}
        grep -qE "^  $k +$h" "$clog" || { fail "$v: $k differs ($clog)"; r=FAILED; }
    done
    grep -q "param_count_total {'0': ${TOTAL[$v]}" "$clog" || { fail "$v: param_count_total is not ${TOTAL[$v]}"; r=FAILED; }
    grep -q "param_count_effective {'0': ${EFFECTIVE[$v]}" "$clog" || { fail "$v: param_count_effective is not ${EFFECTIVE[$v]}"; r=FAILED; }
    grep -q -- "-> LEARNS" "$clog" || echo "  WARNING: $v learning check did not print LEARNS"
    RES[$v]="$r | $(grep -oE 'observed: .*' "$clog" | head -1) | $(basename "$clog")"
done

echo; echo "================ summary ================"
echo "p3/tpu_nlp.py ${SRC:0:12}... | data ${DATA:0:12}... | fold ${FOLD:0:12}... | eval ${EVAL:0:12}..."
for v in $VARS; do printf "  %-15s %s\n" "$v" "${RES[$v]:-not run}"; done
echo "full log: $LOG"
if [ ${#FAILS[@]} -eq 0 ]; then echo "P3 VERIFY OK"; exit 0; fi
printf "  failure: %s\n" "${FAILS[@]}"; echo "P3 VERIFY FAILED"; exit 1

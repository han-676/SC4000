#!/bin/bash
# bash package_results.sh <VARIANT>  -> ~/result_<VARIANT>.zip (handoff section 10)
# Includes experiment.json, done/history/runs/rescore files, best checkpoints (model_fold*.pt), the variant's logs,
# tpu_nlp.py, evaluation_manifest.npz, fold_manifest.csv and MANIFEST.txt (sizes + sha256).
# Excludes resume states (state_fold*.pt) and every other *.pt; they stay on the cluster.
set -e
V=${1:?usage: bash package_results.sh <VARIANT>}
cd "$(dirname "$0")"; O=out_$V
[ -f "$O/experiment.json" ] || { echo "no $O/experiment.json"; exit 1; }
n=$(ls $O/done_fold*.json 2>/dev/null | wc -l); [ "$n" -eq 5 ] || { echo "only $n/5 done_fold*.json in $O - not packaging"; exit 1; }
# the shipped source and manifests must be the bytes this variant was trained with
for pair in tpu_nlp.py:source_hash evaluation_manifest.npz:eval_hash fold_manifest.csv:fold_hash; do
    f=${pair%%:*}; k=${pair#*:}
    want=$(grep -oE "\"$k\": \"[0-9a-f]{64}\"" $O/experiment.json | grep -oE "[0-9a-f]{64}")
    have=$(sha256sum "$f" | cut -c1-64)
    [ -n "$want" ] && [ "$have" = "$want" ] || { echo "REFUSED: $f sha256 $have != experiment.json $k ${want:-missing} - not packaging"; exit 1; }
done
S=$(mktemp -d); P=$S/result_$V; mkdir -p "$P/$O/runs" "$P/$O/rescore" "$P/logs"
cp $O/experiment.json $O/done_fold*.json $O/history_fold*.csv $O/model_fold*.pt "$P/$O/"
cp $O/runs/*.json "$P/$O/runs/"
cp $O/rescore/*.json "$P/$O/rescore/" 2>/dev/null || true
cp logs/ab_${V}_f* "$P/logs/" 2>/dev/null || true
cp tpu_nlp.py evaluation_manifest.npz fold_manifest.csv "$P/"
(cd "$P" && find . -type f ! -name MANIFEST.txt | sort | while read f; do echo "$(sha256sum "$f" | cut -c1-64)  $(stat -c %s "$f")  ${f#./}"; done > MANIFEST.txt)
rm -f ~/result_$V.zip; (cd "$S" && zip -qr ~/result_$V.zip result_$V); rm -rf "$S"
echo "wrote ~/result_$V.zip ($(du -h ~/result_$V.zip | cut -f1)) | sha256 $(sha256sum ~/result_$V.zip | cut -c1-64)"
grep -E "source_hash|data_manifest_hash|fold_hash|eval_hash" $O/experiment.json

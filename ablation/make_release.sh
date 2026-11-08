#!/bin/bash
# Person 1: bash make_release.sh <name> [log ...]  -> ~/<name>.zip + the hashes to publish (refuses to overwrite).
# Ships the source, both manifests, env_lock.txt, docs, scripts and the given audit logs (release_logs/), with
# RELEASE_SHA256.txt covering every shipped file. Needs the data present (for data_manifest_hash).
set -e
N=${1:?usage: bash make_release.sh <name> [log ...]}; shift
cd "$(dirname "$0")"
[ -e ~/$N.zip ] && { echo "REFUSED: ~/$N.zip exists - published releases are never overwritten; pick a new name"; exit 1; }
for f in evaluation_manifest.npz fold_manifest.csv env_lock.txt TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
for f in "$@"; do [ -f "$f" ] || { echo "missing log $f"; exit 1; }; done
source ~/tpu_nlp/activate_env.sh
python env_check.py
S=$(mktemp -d); P=$S/tpu_ablation; mkdir -p "$P/logs" "$P/data" "$P/release_logs"
cp tpu_nlp.py evaluation_manifest.npz fold_manifest.csv env_lock.txt env_check.py README.md PROGRESS.md SOURCE_COMPARISON.md A3_REMOVAL.md \
   TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md compare_a0.py ablation_table.py *.sh "$P/"
[ -d tests ] && cp -r tests "$P/"
for f in "$@"; do cp "$f" "$P/release_logs/"; done
(cd "$P" && find . -type f ! -name RELEASE_SHA256.txt | sort | xargs sha256sum > RELEASE_SHA256.txt)
(cd "$S" && zip -qr ~/$N.zip tpu_ablation); rm -rf "$S"
echo "release:  ~/$N.zip"
echo "zip sha256: $(sha256sum ~/$N.zip | cut -c1-64)"
CUDA_VISIBLE_DEVICES= python tpu_nlp.py --stage identity --set VARIANT=a0_full | grep -E "_hash"

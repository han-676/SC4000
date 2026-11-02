#!/bin/bash
# Person 1: bash make_release.sh skeleton_v0   (later: frozen_v1)  -> ~/<name>.zip + the hashes to publish
# Needs evaluation_manifest.npz + fold_manifest.csv (sbatch manifest.sh) and the data (for data_manifest_hash).
set -e
N=${1:?usage: bash make_release.sh <skeleton_v0|frozen_v1|...>}
cd "$(dirname "$0")"
for f in evaluation_manifest.npz fold_manifest.csv TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
S=$(mktemp -d); P=$S/tpu_ablation; mkdir -p "$P/logs" "$P/data"
cp tpu_nlp.py evaluation_manifest.npz fold_manifest.csv README.md TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md \
   compare_a0.py ablation_table.py *.sh "$P/"
(cd "$P" && sha256sum $(ls | grep -v -e logs -e data) > RELEASE_SHA256.txt)
rm -f ~/$N.zip; (cd "$S" && zip -qr ~/$N.zip tpu_ablation); rm -rf "$S"
source ~/tpu_nlp/activate_env.sh
echo "release:  ~/$N.zip"
echo "zip sha256: $(sha256sum ~/$N.zip | cut -c1-64)"
CUDA_VISIBLE_DEVICES= python tpu_nlp.py --stage identity --set VARIANT=a0_full | grep -E "_hash"

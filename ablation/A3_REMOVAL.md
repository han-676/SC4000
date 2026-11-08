# Person 1: A3 removal and frozen-v2 release

Historical migration record. The v0.2 inputs and earlier logs referenced below
are available in Git history; the current approved package is frozen v2.

Status: implemented, verified on TC1 and released as `frozen_v2.zip` on 2026-11-04. Results are in `PROGRESS.md`; the procedure below is kept as the record.
This document accompanies the amended `TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`.

## What changed

- `tpu_nlp.py`: removed `USE_EDGES`, all three A3 presets and their inactive-parameter entries. Neighbour aggregation is unconditional. A1 zero-fill and the merged P3 numeric encoding remain intact.
- `identity_all.sh`: validates 18 presets.
- `ablation_table.py`: requires the eight retained variants and rejects A3 as an unknown variant. A3 is not a missing mandatory result anymore.
- `check_freeze_v2.sh`: checks the environment, scope, wrappers, 18 CPU identities and ten GPU presets. It does not submit official CV training.
- `tests/test_scope.py`: checks agreement of the preset lists and analysis labels, unchanged manifests/environment, and model AST equivalence to frozen v1 with edges enabled. It needs the original `frozen_v1.zip` beside `tpu_nlp.py`.

Candidate source SHA-256:

```text
b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3
```

Published frozen v1 is preserved, including its logs and original nine-run scope:

```text
frozen_v1.zip SHA-256: f83457e08a23981a3f60385c29bc71111dc53ece4e050066064f18747972f08f
v1 source_hash: d614b5e3d98bb65ffa460788e3950d40d480d2fbd480c433da975931409c99f0
```

Data/fold/evaluation hashes must remain:

```text
data_manifest_hash 74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9
fold_hash c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d
eval_hash e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a
```

## TC1 validation (Person 1)

Use a fresh candidate directory containing the updated package files, `tests/`, both manifests, the original skeleton ZIP and frozen-v1 ZIP. Provide canonical data under its `data/`. Do not replace files inside published ZIPs or reuse old experiment output folders.

```bash
cd /PATH/TO/CANDIDATE/ablation
bash setup_env.sh
mkdir -p logs
set -o pipefail
bash check_freeze_v2.sh 2>&1 | tee logs/freeze_v2_checks.log
```

This must exit zero. Ten GPU checks must end in `CHECK OK`: A0 seeds 42/1/2, A1, A2, A4, A5, A6, `a1_no_cross_seed1`, `a4_numeric_seed1`. All must show the candidate source hash and unchanged data/fold/evaluation hashes. A temperature-gradient threshold failure must be reported to the team; do not relax tolerances locally.

Then compare A0 against skeleton v0.2 on one GPU allocation. From the candidate package directory:

```bash
# Keep the audit on shared storage so the allocated GPU node can read it.
audit_dir=$(mktemp -d "$PWD/a0_audit_v2.XXXXXX")
unzip -q skeleton_v0_2.zip -d "$audit_dir"
# The ZIP's data directory is empty; rmdir refuses to remove it if populated.
rmdir "$audit_dir/tpu_ablation/data"
ln -s "$PWD/data" "$audit_dir/tpu_ablation/data"
set -o pipefail
srun --partition=UGGPU-TC1 --qos=normal --gres=gpu:1 \
  --cpus-per-task=8 --mem=32G --time=01:00:00 \
  bash -c 'set -e
    source ~/tpu_nlp/activate_env.sh
    python "$1/tpu_nlp.py" --stage a0dump --out "$3/a0_reference.pt"
    python "$2/tpu_nlp.py" --stage a0dump --out "$3/a0_candidate.pt"
    python "$2/compare_a0.py" "$3/a0_reference.pt" "$3/a0_candidate.pt"' \
  bash "$audit_dir/tpu_ablation" "$PWD" "$audit_dir" \
  </dev/null 2>&1 | tee logs/a0_compare_v2.log
```

Require `A0 UNCHANGED` and exit zero. Preserve the dumps in the printed temporary location (`echo "$audit_dir"`) until the audit is complete. The old v1 comparison log does not certify v2.

## Publish only after all checks pass

1. Record actual job IDs, logs, parameter counts and all four hashes in `PROGRESS.md`; mark v2 verified in README only then.
2. Run `make_release.sh frozen_v2` with the new CPU identity log, all ten candidate GPU logs, `freeze_v2_checks.log` and `a0_compare_v2.log` as its log arguments. The script refuses to overwrite an existing ZIP; if the name already exists, coordinate a new version.
3. Publish the actual ZIP and its SHA-256, not only a tag or logs. Verify its `RELEASE_SHA256.txt` from a fresh extraction and rerun environment/CPU identity/A0 preflight there using canonical data.
4. Send all three teammates the same new ZIP, checksum, source hash and approved commands. P2 order: A1 → A2. P3 order: A4 → A5 → A6. P1: A0 and its two seed runs, then rescoring.
5. Everyone passes their own frozen-v2 preflight before official training. Use fresh outputs; old-source results cannot be mixed with v2 results.

The original P2/P3 development directories, region patches and logs retain their historical scope and identities. They are audit evidence, not the current training entry points. No completed CV result is discarded by this migration; the records state official training had not started.

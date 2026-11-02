#!/usr/bin/env python
"""A-series analysis (handoff v3.2, section 12). Person 1 runs it on the returned result archives.

    python ablation_table.py ~/ablation_results/*.zip [--out ~/ablation_report]
    python ablation_table.py ~/tpu_ablation                 (folders that contain out_<VARIANT>/experiment.json)

Pre-check: refuses to compare variants unless source/data_manifest/fold/eval hashes match and settings differ from
a0_full only by the preset keys. Per variant vs a0_full (paired over held-out graphs): mean tau, mean / median delta,
family-cluster bootstrap 95% CI (primary), graph bootstrap CI (secondary), Wilcoxon signed-rank on family-averaged
deltas (secondary), better / worse / tied, the same on last-epoch tau, best epochs, parameters, runtime, configs/step.
Seed variation of A0 (seeds 42, 1, 2) is reported descriptively. The "Reading" column applies the predeclared rules;
it never selects a model. Writes report.md + per-graph CSVs to --out.
"""
import argparse, hashlib, io, json, re, sys, zipfile, tempfile
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

# must equal the presets in tpu_nlp.py (checked against every experiment.json)
ABLATIONS = {"a1_no_cross": {"CROSS_ATTN": False}, "a2_no_se": {"SELF_ATTN": False}, "a3_no_edges": {"USE_EDGES": False},
             "a4_numeric": {"CAT_ENCODING": "numeric"}, "a5_no_instnorm": {"INST_NORM": False},
             "a6_no_padfix": {"LAYOUT_PAD_FIX": False}}
LABELS = {"a0_full": ("A0", "Full (seed 42)"), "a0_seed1": ("A0′", "Full (seed 1)"), "a0_seed2": ("A0″", "Full (seed 2)"),
          "a1_no_cross": ("A1", "No cross-config attention"), "a2_no_se": ("A2", "No SE attention"),
          "a3_no_edges": ("A3", "No graph edges"), "a4_numeric": ("A4", "Numeric encoding (configs + layout)"),
          "a5_no_instnorm": ("A5", "No instance norm"), "a6_no_padfix": ("A6", "No padding fix")}
SEEDS = {"": 42, "_seed1": 1, "_seed2": 2}
A0_SEEDS = ["a0_full", "a0_seed1", "a0_seed2"]
MANDATORY = A0_SEEDS + list(ABLATIONS)
HASHES = ("source_hash", "data_manifest_hash", "fold_hash", "eval_hash")
TIE = 1e-4
N_BOOT = 10_000
BASE_OF = lambda v: re.sub(r"_seed\d+$", "", v)

def preset(v):
    """The setting change a variant must have vs a0_full (its preset in tpu_nlp.py)."""
    if v.startswith("a0_"): return {} if v == "a0_full" else {"TRAIN_SEED": int(v[len("a0_seed"):])}
    p = dict(ABLATIONS[BASE_OF(v)]); s = v[len(BASE_OF(v)):]
    if s: p["TRAIN_SEED"] = SEEDS[s]
    return p

# ------------------------------------------------------------------ loading
def sha(b): return hashlib.sha256(b).hexdigest()

def find_variant_dirs(paths, tmp):
    roots = []
    for p in map(Path, paths):
        if p.suffix == ".zip":
            d = Path(tmp) / p.stem; zipfile.ZipFile(p).extractall(d); roots.append(d)
        else: roots.append(p)
    found = {}
    for r in roots:
        for e in sorted(r.rglob("out_*/experiment.json")):
            v = json.loads(e.read_text())["variant"]
            if v in found: sys.exit(f"variant {v} found twice: {found[v]} and {e.parent}")
            found[v] = e.parent
    return found

def load_variant(d):
    exp = json.loads((d / "experiment.json").read_text())
    done = [json.loads((d / f"done_fold{k}.json").read_text()) for k in range(5) if (d / f"done_fold{k}.json").exists()]
    if len(done) != 5: sys.exit(f"{d}: {len(done)}/5 done_fold*.json - incomplete result")
    per, last = {}, {}
    for r in done:
        for g in r["per_graph"]:
            if g in per: sys.exit(f"{d}: graph {g} held out twice")
        per.update(r["per_graph"]); last.update(r["per_graph_last"])
    # manifests shipped next to the variant (result archive) or in its parent package folder
    pkg = next((p for p in (d.parent, d.parent.parent) if (p / "fold_manifest.csv").exists()), None)
    if pkg is None: sys.exit(f"{d}: no fold_manifest.csv / evaluation_manifest.npz next to it")
    for f, k in (("fold_manifest.csv", "fold_hash"), ("evaluation_manifest.npz", "eval_hash"), ("tpu_nlp.py", "source_hash")):
        if not (pkg / f).exists(): sys.exit(f"{d}: {f} missing next to the result")
        if sha((pkg / f).read_bytes()) != exp[k]: sys.exit(f"{d}: {f} sha256 differs from experiment.json {k}")
    mf = pkg / "MANIFEST.txt"                       # result archives: every listed file must match its sha256 and size
    if mf.exists():
        for line in mf.read_text().splitlines():
            h, size, rel = line.split(None, 2)
            p = pkg / rel
            if not p.exists() or p.stat().st_size != int(size) or sha(p.read_bytes()) != h:
                sys.exit(f"{d}: {rel} does not match {mf} (missing, changed or truncated)")
    fm = pd.read_csv(pkg / "fold_manifest.csv")
    return dict(dir=d, exp=exp, done=done, per=pd.Series(per), last=pd.Series(last), fm=fm)

def precheck(V):
    if "a0_full" not in V: sys.exit("REFUSED: a0_full missing - it is the reference for every comparison")
    ref = V["a0_full"]["exp"]; problems = []
    for v, d in V.items():
        e = d["exp"]
        for h in HASHES:
            if e[h] != ref[h]: problems.append(f"{v}: {h} {e[h][:12]} != a0_full {ref[h][:12]}")
        diff = {k for k in set(e["all_effective_settings"]) | set(ref["all_effective_settings"])
                if e["all_effective_settings"].get(k) != ref["all_effective_settings"].get(k)}
        want = preset(v)
        if diff != {k for k, x in want.items() if x != ref["all_effective_settings"].get(k)}:
            problems.append(f"{v}: settings differ from a0_full in {sorted(diff)}, preset is {want}")
        if any(e["all_effective_settings"].get(k) != x for k, x in want.items()):
            problems.append(f"{v}: settings do not equal its preset {want}")
        if not d["fm"].equals(V["a0_full"]["fm"]): problems.append(f"{v}: fold_manifest.csv differs from a0_full's")
        if set(d["per"].index) != set(d["fm"].graph): problems.append(f"{v}: held-out graphs != the {len(d['fm'])} graphs in fold_manifest.csv")
        if set(d["last"].index) != set(d["per"].index): problems.append(f"{v}: per_graph_last incomplete")
    if problems: sys.exit("REFUSED (pre-check):\n  " + "\n  ".join(problems))

# ------------------------------------------------------------------ statistics
def boot_ci(delta, fam, rng, cluster=True):
    """95% percentile CI of the mean delta; cluster=True resamples families (keeping all their graphs)."""
    if cluster:
        g = pd.DataFrame({"d": delta, "f": fam}).groupby("f").d.agg(["sum", "count"])
        s, c = g["sum"].to_numpy(), g["count"].to_numpy()
        idx = rng.integers(0, len(s), (N_BOOT, len(s))); means = s[idx].sum(1) / c[idx].sum(1)
    else:
        d = np.asarray(delta); means = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def family_wilcoxon(delta, fam):
    m = pd.DataFrame({"d": delta, "f": fam}).groupby("f").d.mean()
    if (m.abs() < 1e-12).all(): return float("nan"), len(m)
    return float(wilcoxon(m.to_numpy()).pvalue), len(m)

def paired(a, b, fam_of, seed=0):
    """Paired delta a - b over the shared graphs."""
    g = sorted(set(a.index) & set(b.index)); d = (a[g] - b[g]).to_numpy(); fam = [fam_of[x] for x in g]
    rng = np.random.default_rng(seed)
    p, nf = family_wilcoxon(d, fam)
    return dict(n=len(g), mean=float(d.mean()), median=float(np.median(d)), fam_ci=boot_ci(d, fam, rng, True),
                graph_ci=boot_ci(d, fam, rng, False), wilcoxon_p=p, n_families=nf,
                better=int((d > TIE).sum()), worse=int((d < -TIE).sum()), tied=int((np.abs(d) <= TIE).sum()),
                delta=pd.Series(d, index=g))

def reading(r, seed_var):
    lo, hi = r["fam_ci"]; excl = lo > 0 or hi < 0; big = abs(r["mean"]) > seed_var
    if excl and big: return "CI excludes 0 and |Δ| > seed variation: candidate clear effect"
    if not big and excl: return "inconclusive under one seed (|Δ| within seed variation): run _seed1/_seed2"
    if not big: return "no detectable effect at this sample size"
    return "CI includes 0, |Δ| > seed variation: inconclusive"

fmt = lambda x: f"{x:+.4f}"
fci = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]"

def span(d):
    v = sorted(set(d.values())); return f"{v[0]:,}" if len(v) == 1 else f"{v[0]:,}–{v[-1]:,}"

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="+"); ap.add_argument("--out", type=Path, default=Path("ablation_report"))
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:          # extracted archives must live until the C-series is read
        report(args, tmp)

def report(args, tmp):
    dirs = find_variant_dirs(args.paths, tmp)
    unknown = [v for v in dirs if BASE_OF(v) not in LABELS and v not in LABELS]
    if unknown: sys.exit(f"unknown variants: {unknown}")
    V = {v: load_variant(d) for v, d in dirs.items()}
    precheck(V)
    fam_of = dict(zip(V["a0_full"]["fm"].graph, V["a0_full"]["fm"].family))
    missing = [v for v in MANDATORY if v not in V]
    out = io.StringIO(); w = lambda s="": print(s, file=out)
    ref = V["a0_full"]["exp"]
    w("# A-series ablation: layout:nlp:default\n")
    w(f"Identity: " + " | ".join(f"{h} `{ref[h][:12]}`" for h in HASHES))
    w(f"Graphs: {len(fam_of)} held-out graphs, {len(set(fam_of.values()))} families (from fold_manifest.csv). "
      f"Bootstrap: {N_BOOT:,} resamples; tie = |Δ| < {TIE:g}.")
    w(f"Missing mandatory variants (planned, not results): {', '.join(missing) if missing else 'none'}\n")

    # ---- seed variation (descriptive)
    seeds = [v for v in A0_SEEDS if v in V]; seed_var = float("nan")
    w("## A0 seed variation (training seed only; descriptive)\n")
    if len(seeds) >= 2:
        for v in seeds: w(f"- {v} (TRAIN_SEED {V[v]['exp']['train_seed']}): mean τ {V[v]['per'].mean():.4f}")
        mt = [V[v]["per"].mean() for v in seeds]
        w(f"- mean of seeds {np.mean(mt):.4f}, range {max(mt) - min(mt):.4f}\n")
        w("| pair | mean Δ | 95% family CI | graph CI | better/worse/tied |\n|---|---:|---|---|---|")
        pairs = {}
        for a, b in combinations(seeds, 2):
            r = pairs[(a, b)] = paired(V[a]["per"], V[b]["per"], fam_of)
            w(f"| {a} − {b} | {fmt(r['mean'])} | {fci(r['fam_ci'])} | {fci(r['graph_ci'])} | {r['better']}/{r['worse']}/{r['tied']} |")
        seed_var = max(abs(r["mean"]) for r in pairs.values())
        M = pd.DataFrame({v: V[v]["per"] for v in seeds}).dropna()
        sd, rg = M.std(axis=1, ddof=1), M.max(axis=1) - M.min(axis=1)
        w(f"\nPer graph across {len(seeds)} seeds: SD median {sd.median():.4f}, p90 {sd.quantile(0.9):.4f} | "
          f"range median {rg.median():.4f}, p90 {rg.quantile(0.9):.4f}")
        w(f"**Observed seed variation** (largest |mean Δ| among pairs) = {seed_var:.4f}\n")
        top = pd.DataFrame({"family": [fam_of[g] for g in M.index], "sd": sd, "range": rg}).sort_values("range", ascending=False).head(10)
        w("Largest per-graph spread:\n\n" + top.round(4).to_string() + "\n")
        pd.DataFrame({"sd": sd, "range": rg}).join(M).to_csv(args.out / "a0_seed_spread.csv")
    else:
        w("Fewer than 2 A0 seeds available: seed variation not computed.\n")

    # ---- main table
    rows, deltas = [], {}
    w("## Main table\n")
    w("| ID | Variant | Mean τ | Paired Δ vs A0 | 95% family CI | Better / worse / tied | Last-epoch Δ | Params (total / effective) | Reading |")
    w("|---|---|---:|---:|---|---|---:|---|---|")
    for v in [x for x in MANDATORY if x in V]:
        d, e = V[v], V[v]["exp"]; vid, lab = LABELS[v]
        params = f"{span(e['param_count_total'])} / {span(e['param_count_effective'])}"
        if v == "a0_full":
            w(f"| {vid} | {lab} | {d['per'].mean():.4f} | – | – | – | – | {params} | reference |"); continue
        r = paired(d["per"], V["a0_full"]["per"], fam_of); rl = paired(d["last"], V["a0_full"]["last"], fam_of)
        deltas[v] = r["delta"]
        read = "seed variation" if v in A0_SEEDS else (reading(r, seed_var) if np.isfinite(seed_var) else "seed variation unknown")
        w(f"| {vid} | {lab} | {d['per'].mean():.4f} | {fmt(r['mean'])} | {fci(r['fam_ci'])} | {r['better']} / {r['worse']} / {r['tied']} | "
          f"{fmt(rl['mean'])} | {params} | {read} |")
        rows.append(dict(variant=v, mean_tau=d["per"].mean(), mean_delta=r["mean"], median_delta=r["median"],
                         fam_ci_lo=r["fam_ci"][0], fam_ci_hi=r["fam_ci"][1], graph_ci_lo=r["graph_ci"][0], graph_ci_hi=r["graph_ci"][1],
                         wilcoxon_family_p=r["wilcoxon_p"], n_families=r["n_families"], better=r["better"], worse=r["worse"], tied=r["tied"],
                         last_mean_delta=rl["mean"], last_fam_ci_lo=rl["fam_ci"][0], last_fam_ci_hi=rl["fam_ci"][1], reading=read))

    # ---- secondary statistics + run details
    w("\n## Secondary statistics (graph bootstrap, family-level Wilcoxon) and run details\n")
    w("| Variant | median Δ | graph CI | Wilcoxon p (family means, secondary) | last-epoch family CI | best epoch per fold | GPU-h (training) | configs/step (mean over folds) |")
    w("|---|---:|---|---|---|---|---:|---:|")
    by = {r["variant"]: r for r in rows}
    for v in [x for x in MANDATORY if x in V]:
        dn = sorted(V[v]["done"], key=lambda r: r["fold"])
        be = ",".join(str(r["best_epoch"]) for r in dn); hrs = sum(r.get("train_hours", float("nan")) for r in dn)
        cps = np.mean([r["configs_per_step"]["mean"] for r in dn if r.get("configs_per_step")])
        if v in by:
            r = by[v]
            w(f"| {v} | {fmt(r['median_delta'])} | [{r['graph_ci_lo']:+.4f}, {r['graph_ci_hi']:+.4f}] | {r['wilcoxon_family_p']:.3g} (n={r['n_families']}) | "
              f"[{r['last_fam_ci_lo']:+.4f}, {r['last_fam_ci_hi']:+.4f}] | {be} | {hrs:.2f} | {cps:.1f} |")
        else:
            w(f"| {v} | – | – | – | – | {be} | {hrs:.2f} | {cps:.1f} |")

    # ---- optional seed repeats of ablations
    reps = sorted({BASE_OF(v) for v in V if v not in A0_SEEDS and v != BASE_OF(v)})
    if reps:
        w("\n## Seed repeats of inconclusive variants\n")
        w("| Comparison | mean Δ | 95% family CI | better/worse/tied |\n|---|---:|---|---|")
        for b in reps:
            names = [b, f"{b}_seed1", f"{b}_seed2"]
            for vn, an in zip(names, A0_SEEDS):
                if vn in V and an in V:
                    r = paired(V[vn]["per"], V[an]["per"], fam_of)
                    w(f"| {vn} − {an} (same seed) | {fmt(r['mean'])} | {fci(r['fam_ci'])} | {r['better']}/{r['worse']}/{r['tied']} |")
            if all(n in V for n in names + A0_SEEDS):
                mv = pd.concat([V[n]["per"] for n in names], axis=1).mean(axis=1)
                ma = pd.concat([V[n]["per"] for n in A0_SEEDS], axis=1).mean(axis=1)
                r = paired(mv, ma, fam_of)
                w(f"| {b}: mean of 3 seeds − mean of 3 A0 seeds | {fmt(r['mean'])} | {fci(r['fam_ci'])} | {r['better']}/{r['worse']}/{r['tied']} |")

    # ---- C-series: inference sensitivity of the a0_full checkpoints
    rs = sorted((V["a0_full"]["dir"] / "rescore").glob("chunk*_tta*.json")) if (V["a0_full"]["dir"] / "rescore").is_dir() else []
    if rs:
        w("\n## C-series: inference sensitivity (a0_full best checkpoints, no retraining)\n")
        w(f"Reference: the training-time final evaluation (EVAL_CHUNK {V['a0_full']['done'][0]['eval_chunk']}, "
          f"FINAL_TTA {V['a0_full']['done'][0]['final_tta']}).\n")
        w("| Setting | mean τ | Δ vs reference | 95% family CI |\n|---|---:|---:|---|")
        for p in rs:
            j = json.loads(p.read_text())
            if any(j[h] != ref[h] for h in HASHES if h in j): sys.exit(f"REFUSED: {p} has other hashes than a0_full")
            s = pd.Series({g: t for f in j["per_graph"].values() for g, t in f.items()})
            r = paired(s, V["a0_full"]["per"], fam_of)
            w(f"| chunk {j['eval_chunk']}, TTA {j['final_tta']} | {s.mean():.4f} | {fmt(r['mean'])} | {fci(r['fam_ci'])} |")

    w("\nNotes: grouped 5-fold CV over train + valid (model families never split); absolute τ is not comparable with "
      "TGraph's folds. A1 zero-fills the cross-attention half (merge stays Linear(2H, H)); the earlier xla:default "
      "−0.138 used the old shrinking implementation. C-series rows are inference sensitivity, not component ablations.")
    text = out.getvalue(); (args.out / "report.md").write_text(text); print(text)
    pd.DataFrame(rows).to_csv(args.out / "ablation_summary.csv", index=False)
    pd.DataFrame(deltas).assign(family=lambda x: [fam_of[g] for g in x.index]).to_csv(args.out / "per_graph_delta.csv")
    print(f"wrote {args.out}/report.md, ablation_summary.csv, per_graph_delta.csv")

if __name__ == "__main__":
    main()

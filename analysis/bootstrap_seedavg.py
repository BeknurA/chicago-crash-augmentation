"""Seed-averaged paired bootstrap for differences in test PR-AUC (average precision).

In each bootstrap resample of the test set, the PR-AUC difference between two methods is
computed on the same resampled records for every seed available for both methods, and the
differences are averaged over seeds. The script reports the point estimate (mean over seeds on
the full test set) and the 95% percentile interval.

Usage:
    python analysis/bootstrap_seedavg.py --workdir work --target severe --n-boot 1000 --jobs 2
"""
import argparse
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

MODELS = ["xgb", "lgbm", "logreg"]


def result_dirs(workdir: Path, target: str):
    cap = "cap150k"
    prec = "p0.15" if target == "severe" else "p0.02"
    v3 = f"v3_{target}_2018_noposthoc_{cap}_{prec}"
    names = [v3, f"ctgan_ep300_{v3}", f"stage3_ep300_{v3}", f"tvae_ep300_{v3}", f"rob_{v3}"]
    return [workdir / "results" / n for n in names if (workdir / "results" / n).exists()]


def index_predictions(dirs):
    """{(model, method): {seed: path}} for full-training-set predictions."""
    idx = {}
    pat = re.compile(r"pred_s(\d+)_(xgb|lgbm|logreg)_(.+)\.npy$")
    for d in dirs:
        for f in sorted(d.glob("pred_s*_*.npy")):
            m = pat.match(f.name)
            if m:
                seed, model, method = int(m.group(1)), m.group(2), m.group(3)
                idx.setdefault((model, method), {}).setdefault(seed, f)
    return idx


def weighted_ap(y_sorted, w_sorted):
    """Average precision with integer sample weights (bootstrap counts), scores pre-sorted descending."""
    tp = np.cumsum(w_sorted * y_sorted)
    total = np.cumsum(w_sorted)
    pos = w_sorted * y_sorted
    m = pos > 0
    return np.sum(pos[m] * tp[m] / total[m]) / tp[-1]


_G = {}


def _init(y, weights):
    _G["y"], _G["W"] = y, weights


def _compare(job):
    model, a, b, pa, pb = job
    y, W = _G["y"], _G["W"]
    seeds = sorted(set(pa) & set(pb))
    point, diffs = [], np.zeros(len(W))
    for s in seeds:
        sa, sb = np.load(pa[s]).astype(float), np.load(pb[s]).astype(float)
        point.append(average_precision_score(y, sa) - average_precision_score(y, sb))
        oa, ob = np.argsort(-sa, kind="stable"), np.argsort(-sb, kind="stable")
        ya, yb = y[oa], y[ob]
        for i, w in enumerate(W):
            diffs[i] += weighted_ap(ya, w[oa]) - weighted_ap(yb, w[ob])
    diffs /= len(seeds)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(model=model, A=a, B=b, n_seeds=len(seeds), delta=round(float(np.mean(point)), 4),
                ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), significant=bool(lo > 0 or hi < 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="work")
    ap.add_argument("--target", choices=["severe", "fatal"], default="severe")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="comma-separated methods A to compare (default: all)")
    args = ap.parse_args()

    dirs = result_dirs(Path(args.workdir), args.target)
    y = np.load(dirs[0] / "y_test.npy").astype(float)
    idx = index_predictions(dirs)
    methods = sorted({m for _, m in idx})
    pairs = [(m, "no_aug") for m in methods if m != "no_aug"]
    pairs += [("smotenc_rus_r0.25", "rus_cap"), ("smotenc_full_r0.1_catnative", "no_aug_catnative")]
    for r in ["0.03", "0.1", "0.25"]:
        pairs += [(f"ctgan2_aug_r{r}", f"ctgan_aug_r{r}"), (f"tvae_aug_r{r}", f"ctgan_aug_r{r}"),
                  (f"ctgan2pos_aug_r{r}", f"ctgan2_aug_r{r}")]
    if args.only:
        keep = set(args.only.split(","))
        pairs = [(a, b) for a, b in pairs if a in keep]
    jobs = [(mo, a, b, idx[(mo, a)], idx[(mo, b)]) for mo in MODELS for a, b in pairs
            if (mo, a) in idx and (mo, b) in idx and set(idx[(mo, a)]) & set(idx[(mo, b)])]

    rng = np.random.default_rng(0)                        # the same resamples for every comparison
    n = len(y)
    weights = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(args.n_boot)]
    with Pool(args.jobs, initializer=_init, initargs=(y, weights)) as pool:
        rows = pool.map(_compare, jobs)
    out = Path(args.out or Path(args.workdir) / "results" / f"bootstrap_seedavg_{args.target}_{args.n_boot}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("saved", out)


if __name__ == "__main__":
    main()

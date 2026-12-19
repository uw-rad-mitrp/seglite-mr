"""Paired comparison of two result files from scripts/evaluate.py, as specified in paper/main.tex.

    python scripts/stats.py NEW.json REFERENCE.json [--margin 0.02] [--keys dice nsd nsd2]

For each metric: the mean over structures of the per-structure mean over examinations, for both
models; the difference with a bootstrap 95% CI (2000 resamples of examinations); and, on the
per-examination means over the structures present, the Hodges-Lehmann estimate with its CI and one-sided
Wilcoxon signed-rank tests of non-inferiority (difference > -margin) and of superiority (difference > 0).
"""
import argparse
import json

import numpy as np
from scipy import stats


def load(path, key):
    d = json.load(open(path))
    if "cases" not in d:                       # a bare {examination: per-structure values} file
        return {c: np.array(v, dtype=float) for c, v in d.items()}
    return {c: np.array(v[key], dtype=float) for c, v in d["cases"].items() if v.get(key) is not None}


def headline(m):
    return float(np.nanmean(np.nanmean(m, 0)))


def hodges_lehmann(d):
    i, j = np.triu_indices(len(d))
    w = np.sort((d[i] + d[j]) / 2)
    n = len(d)
    k = int(round(n * (n + 1) / 4 - 1.96 * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    return float(np.median(w)), float(w[max(k, 0)]), float(w[min(len(w) - 1 - k, len(w) - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--keys", nargs="+", default=["dice", "nsd", "nsd2"])
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for key in a.keys:
        A, B = load(a.new, key), load(a.ref, key)
        ids = sorted(set(A) & set(B))
        if not ids:
            print(f"{key}: not in both files")
            continue
        A, B = np.stack([A[c] for c in ids]), np.stack([B[c] for c in ids])
        both = ~np.isnan(A) & ~np.isnan(B)
        A, B = np.where(both, A, np.nan), np.where(both, B, np.nan)
        n = len(ids)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            diff = headline(A) - headline(B)
            boots = []
            for _ in range(a.boot):
                s = rng.integers(0, n, n)
                boots.append(headline(A[s]) - headline(B[s]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            d = np.nanmean(A, 1) - np.nanmean(B, 1)
        d = d[~np.isnan(d)]                    # an examination with none of the structures has no mean
        hl = hodges_lehmann(d)
        p_ni = stats.wilcoxon(d + a.margin, alternative="greater").pvalue
        p_sup = stats.wilcoxon(d, alternative="greater").pvalue
        print(f"{key}: n={n}  new {headline(A):.4f}  ref {headline(B):.4f}  diff {diff:+.4f} "
              f"(95% CI {lo:+.4f}, {hi:+.4f})  per-exam HL {hl[0]:+.4f} ({hl[1]:+.4f}, {hl[2]:+.4f})  "
              f"higher in {int((d > 0).sum())}/{len(d)}  P non-inferiority {p_ni:.2g}  P superiority {p_sup:.2g}")


if __name__ == "__main__":
    main()

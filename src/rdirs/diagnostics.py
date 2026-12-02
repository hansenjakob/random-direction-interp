"""Cheap per-unit diagnostics from saved traces, before any agents run.

Per column (unit), on explain-split tokens at positions >= skip:
  kurtosis, skew          shape of the activation distribution
  frac_pos                fraction of activations > 0
  {pos,neg}_tok_unique    distinct token ids among the top-k examples of each pole (1/k = one token)
  {pos,neg}_tok_entropy   entropy (bits) of token ids among the top-k
  {pos,neg}_early_frac    fraction of the top-k at window positions < 8
  corr_hnorm, corr_xnorm  Pearson correlation of |activation| with |h| and |x|
  pc{n}_frac              linear units only: share of the unit's variance from the top-n PCs
  {pos,neg}_band{40,20}   fraction of tokens at or beyond 40% / 20% of that pole's max
                          (how sparse the unit's strong range is)

Usage:
  uv run python -m rdirs.diagnostics --run runs/qwen3-0.6b --corpus-root data/corpus
Writes <run>/<source>/diagnostics_L{L}.csv and prints per-condition medians. Also prints
mean |h| and |x| by window position (to choose --skip-positions) and the token ids with
the highest mean |h| past the skipped positions (mid-context high-norm tokens).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .corpus import load_corpus
from .stats import covariance

# Linear units: column condition -> (unit tensor holding the read-in directions, space they read).
LINEAR = {"A_gate": ("Wg_A", "x"), "A_up": ("Wu_A", "x"), "B": ("U", "x"), "B_white": ("W_white", "x"),
          "B_raw": ("U", "h")}


def pole_stats(v: np.ndarray, tok: np.ndarray, inpos: np.ndarray, k: int, prefix: str) -> dict:
    top = np.argpartition(-v, k)[:k]
    ids = tok[top]
    _, counts = np.unique(ids, return_counts=True)
    p = counts / counts.sum()
    return {
        f"{prefix}_tok_unique": len(counts) / k,
        f"{prefix}_tok_entropy": float(-(p * np.log2(p)).sum()),
        f"{prefix}_early_frac": float((inpos[top] < 8).mean()),
        **{f"{prefix}_band{int(f * 100)}": float((v >= f * v.max()).mean()) if v.max() > 0 else np.nan
           for f in (0.4, 0.2)},
    }


def pc_fraction(w: torch.Tensor, evals: torch.Tensor, evecs: torch.Tensor, n_pcs: list[int]) -> dict:
    w = w.double()
    proj2 = (w @ evecs) ** 2 * evals  # variance contributed by each PC, eigh order is ascending
    proj2 = proj2.flip(-1)
    total = proj2.sum(-1)
    return {n: (proj2[..., :n].sum(-1) / total).numpy() for n in n_pcs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--k", type=int, default=100, help="top-k examples per pole")
    ap.add_argument("--skip-positions", type=int, default=4)
    ap.add_argument("--split", choices=["explain", "heldout", "all"], default="explain")
    args = ap.parse_args(argv)

    meta = json.loads((args.run / "meta.json").read_text())
    n_pcs = [1, 10, 100]
    for source, sinfo in meta["sources"].items():
        tokens, windows, _ = load_corpus(args.corpus_root / source)
        T = sinfo["n_trace_tokens"]
        win = windows[windows[:, 0] < T]
        inpos = np.zeros(T, dtype=np.int64)
        heldout = np.zeros(T, dtype=bool)
        for start, length, _, _, ho in win:
            length = min(length, T - start)
            inpos[start : start + length] = np.arange(length)
            heldout[start : start + length] = bool(ho)
        valid = inpos >= args.skip_positions
        if args.split != "all":
            valid &= heldout if args.split == "heldout" else ~heldout
        tok = np.asarray(tokens[:T])[valid]
        ip = inpos[valid]

        all_tok = np.asarray(tokens[:T])
        for L in map(int, sinfo["layers"]):
            nr = np.load(args.run / source / f"norms_L{L}.npy")
            print(f"\n== {source} L{L}: mean |h| / |x| by window position")
            print("  " + "  ".join(f"{p}:{nr[inpos == p, 0].mean():.3g}/{nr[inpos == p, 1].mean():.3g}"
                                   for p in [*range(8), 16, 64, 256] if (inpos == p).any()))
            far = inpos >= args.skip_positions
            ids, inv = np.unique(all_tok[far], return_inverse=True)
            cnt = np.bincount(inv)
            mean_h = np.bincount(inv, weights=nr[far, 0]) / cnt
            ok = cnt >= 20
            top = np.argsort(-np.where(ok, mean_h, -1))[:8]
            print(f"  median |h| past position {args.skip_positions}: {np.median(nr[far, 0]):.3g}; "
                  f"highest mean |h| token ids (n>=20): " + ", ".join(f"{ids[t]}:{mean_h[t]:.3g}" for t in top))
            units = torch.load(args.run / f"units_L{L}.pt")
            cols = units["columns"]
            traces = np.load(args.run / source / f"traces_L{L}.npy", mmap_mode="r")
            acts = np.asarray(traces[valid], dtype=np.float32)
            norms = np.load(args.run / source / f"norms_L{L}.npy")[valid]
            moments = torch.load(args.run / source / f"moments_L{L}.pt")
            eig = {}
            for space in ("x", "h"):
                _, cov = covariance(moments[space])
                eig[space] = torch.linalg.eigh(cov)
            pcs = {}
            for cond, (tname, space) in LINEAR.items():
                pcs[cond] = pc_fraction(units["tensors"][tname], *eig[space], n_pcs)

            rows = []
            for c in cols:
                v = acts[:, c["col"]]
                mu, sd = v.mean(), v.std()
                z = (v - mu) / (sd + 1e-12)
                row = {**c, "kurtosis": float((z**4).mean() - 3), "skew": float((z**3).mean()),
                       "frac_pos": float((v > 0).mean())}
                row.update(pole_stats(v, tok, ip, args.k, "pos"))
                row.update(pole_stats(-v, tok, ip, args.k, "neg"))
                a = np.abs(v)
                row["corr_hnorm"] = float(np.corrcoef(a, norms[:, 0])[0, 1])
                row["corr_xnorm"] = float(np.corrcoef(a, norms[:, 1])[0, 1])
                if c["cond"] in pcs:
                    for n in n_pcs:
                        row[f"pc{n}_frac"] = float(pcs[c["cond"]][n][c["j"]])
                rows.append(row)

            keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in cols[0], k))
            out = args.run / source / f"diagnostics_L{L}.csv"
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)

            print(f"\n== {source} L{L} ({valid.sum():,} tokens, split={args.split}) -> {out}")
            metrics = ["kurtosis", "frac_pos", "pos_tok_unique", "neg_tok_unique", "pos_early_frac",
                       "corr_hnorm", "pc10_frac", "pos_band40", "neg_band40"]
            by = defaultdict(list)
            for r in rows:
                by[r["cond"]].append(r)
            print(f"{'cond':8s} {'n':>3s} " + " ".join(f"{m:>14s}" for m in metrics))
            for cond, rs in by.items():
                vals = [np.array([r.get(m, np.nan) for r in rs], dtype=float) for m in metrics]
                med = [np.median(v[~np.isnan(v)]) if (~np.isnan(v)).any() else np.nan for v in vals]
                print(f"{cond:8s} {len(rs):3d} " + " ".join(f"{x:14.3f}" for x in med))


if __name__ == "__main__":
    main()

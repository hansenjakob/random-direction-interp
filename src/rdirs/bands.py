"""Sample contexts from activation bands (fractions of a unit's max) using the dense traces.

Shows how a unit's meaning changes from its peak down toward zero. Bands are fractions of
the pole's max over the trace prefix. The sampled token is in ⟦ ⟧ and other tokens at least
as strong in ‹ ›.

Usage:
  uv run python -m rdirs.bands --run runs/qwen3-0.6b --corpus-root data/corpus \
      --source fineweb --layer 18 --cols 3 97 --n 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .corpus import load_corpus

BANDS = [(0.7, 1.01), (0.4, 0.7), (0.2, 0.4), (0.1, 0.2), (0.03, 0.1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--source", default="fineweb")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--cols", type=int, nargs="+", required=True)
    ap.add_argument("--poles", nargs="+", default=["pos"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--before", type=int, default=30)
    ap.add_argument("--after", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    meta = json.loads((args.run / "meta.json").read_text())
    columns = meta["units"][str(args.layer)]["columns"]
    skip = meta["args"]["skip_positions"]
    tokens, windows, _ = load_corpus(args.corpus_root / args.source)
    traces = np.load(args.run / args.source / f"traces_L{args.layer}.npy", mmap_mode="r")
    T = traces.shape[0]
    w = windows[windows[:, 0] + windows[:, 1] <= T]
    inpos = np.concatenate([np.arange(n) for n in w[:, 1]])
    wid = np.repeat(np.arange(len(w)), w[:, 1])
    valid = inpos >= skip

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(meta["args"]["model"])
    dec = lambda t: tok.decode([int(t)]).replace("\n", "⏎").replace("\t", "⇥")
    rng = np.random.default_rng(args.seed)
    for c in args.cols:
        info = columns[c]
        a = np.asarray(traces[:, c], dtype=np.float32)
        print(f"\n{'=' * 100}\nL{args.layer} {args.source} col {c}: {info['cond']}#{info['j']}")
        for pole in args.poles:
            s = a if pole == "pos" else -a
            m = s[valid].max()
            print(f"--- {pole} pole, max {m:.3g} over {valid.sum():,} prefix tokens")
            for lo, hi in BANDS:
                idx = np.flatnonzero(valid & (s >= lo * m) & (s < hi * m))
                frac = len(idx) / valid.sum()
                print(f"  band {lo:.0%}-{min(hi, 1):.0%} of max: {len(idx):,} tokens ({frac:.3%})")
                for g in rng.choice(idx, min(args.n, len(idx)), replace=False):
                    st, ln = w[wid[g]][:2]
                    p0, p1 = max(st, g - args.before), min(st + ln, g + args.after + 1)
                    parts = []
                    for t in range(p0, p1):
                        x = dec(tokens[t])
                        parts.append(f"⟦{x}⟧" if t == g else (f"‹{x}›" if t - st >= skip and s[t] >= s[g] else x))
                    print(f"    [{s[g] / m:4.0%}] " + ("…" if p0 > st else "") + "".join(parts) + "…")


if __name__ == "__main__":
    main()

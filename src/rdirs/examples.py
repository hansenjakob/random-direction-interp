"""Show top-activating contexts for chosen units, with per-token activations.

The collection run keeps, for every unit, the corpus position of each top/bottom window's
peak. This re-runs the model on those windows to recover activations at every token, then
prints the context before each peak with the peak token in ⟦ ⟧ and other strong tokens
(at least --mark of the peak) in ‹ ›.

Usage:
  uv run python -m rdirs.examples --run runs/qwen3-0.6b --corpus-root data/corpus \
      --source fineweb --layer 18 --per-cond 3 --n 6
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from .collect import DTYPES, batch_inputs, make_batches
from .corpus import load_corpus
from .model import MLPCapture, load_truncated, pick_device
from .units import compute_units, to_device


def peak_windows(stats: dict, col: int, pole: str, n: int, starts: np.ndarray) -> list[tuple[int, int, float]]:
    """(window index, global peak position, stored value) for the top n windows of one pole."""
    v, i = (stats["top_v"], stats["top_i"]) if pole == "pos" else (stats["bot_v"], stats["bot_i"])
    out = []
    for r in range(min(n, v.shape[0])):
        g = int(i[r, col])
        if g < 0:
            break
        out.append((int(np.searchsorted(starts, g, side="right") - 1), g, float(v[r, col])))
    return out


def render(tok, ids: np.ndarray, acts: np.ndarray, peak: int, before: int, after: int, mark: float) -> str:
    a, b = max(0, peak - before), min(len(ids), peak + after + 1)
    ref = acts[peak]
    parts = []
    for t in range(a, b):
        s = tok.decode([int(ids[t])]).replace("\n", "⏎").replace("\t", "⇥")
        if t == peak:
            s = f"⟦{s}⟧"
        elif ref != 0 and acts[t] / ref >= mark:
            s = f"‹{s}›"
        parts.append(s)
    return ("…" if a > 0 else "") + "".join(parts) + ("…" if b < len(ids) else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--source", default="fineweb")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--cols", type=int, nargs="*", help="explicit columns (default: --per-cond per condition)")
    ap.add_argument("--per-cond", type=int, default=3)
    ap.add_argument("--conds", nargs="*", help="limit to these conditions")
    ap.add_argument("--poles", nargs="+", default=["pos", "neg"])
    ap.add_argument("--n", type=int, default=6, help="examples per pole")
    ap.add_argument("--summary-n", type=int, default=64, help="windows used for the peak-token summary")
    ap.add_argument("--before", type=int, default=40)
    ap.add_argument("--after", type=int, default=4)
    ap.add_argument("--mark", type=float, default=0.5)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    meta = json.loads((args.run / "meta.json").read_text())
    margs = meta["args"]
    L = args.layer
    columns = meta["units"][str(L)]["columns"]
    if args.cols:
        cols = args.cols
    else:
        seen = collections.Counter()
        cols = []
        for c in columns:
            if args.conds and c["cond"] not in args.conds:
                continue
            if seen[c["cond"]] < args.per_cond:
                cols.append(c["col"])
                seen[c["cond"]] += 1

    tokens, windows, _ = load_corpus(args.corpus_root / args.source)
    starts = windows[:, 0]
    stats = torch.load(args.run / args.source / f"unit_stats_L{L}.pt", weights_only=False)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(margs["model"])

    # Recompute per-token activations on every window we will show.
    want = {(c, p): peak_windows(stats, c, p, args.n, starts) for c in cols for p in args.poles}
    win_idx = np.array(sorted({w for lst in want.values() for w, _, _ in lst}), dtype=np.int64)
    device = pick_device(args.device)
    model = load_truncated(margs["model"], L, DTYPES[margs["dtype"]], device)
    cap = MLPCapture(model, [L])
    units = to_device(torch.load(args.run / f"units_L{L}.pt", weights_only=False), device)
    sub = windows[win_idx]
    acts_by_win = {}
    for idx in make_batches(sub, args.batch_tokens):
        ids, mask, _, _ = batch_inputs(tokens, sub, idx, device)
        a = cap.run(model, ids, mask)[L]
        m = mask.bool()
        vals = compute_units(units, a["h"][m].float(), a["x"][m].float(), a["n"][m].float())[:, cols].cpu().numpy()
        o = 0
        for w in idx:
            n_tok = int(sub[w, 1])
            acts_by_win[int(win_idx[w])] = vals[o : o + n_tok]
            o += n_tok

    col_pos = {c: j for j, c in enumerate(cols)}
    for c in cols:
        info = columns[c]
        tag = f"{info['cond']}#{info['j']}" + (f" (neuron {info['neuron']})" if "neuron" in info else "")
        print(f"\n{'=' * 100}\nL{L} {args.source} col {c}: {tag}")
        for p in args.poles:
            top = peak_windows(stats, c, p, args.summary_n, starts)
            peak_toks = collections.Counter(tok.decode([int(tokens[g])]) for _, g, _ in top)
            common = ", ".join(f"{t!r}×{k}" for t, k in peak_toks.most_common(8))
            print(f"--- {p} pole | peak tokens over top {len(top)} windows: {common}")
            for w, g, v in want[(c, p)]:
                a = acts_by_win[w][:, col_pos[c]]
                peak = g - int(starts[w])
                text = render(tok, tokens[starts[w] : starts[w] + windows[w, 1]], a, peak, args.before, args.after, args.mark)
                print(f"  [{v:+8.3g} | recomputed {a[peak]:+8.3g}] {text}")


if __name__ == "__main__":
    main()

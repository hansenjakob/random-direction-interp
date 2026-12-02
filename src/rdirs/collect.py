"""Run the model over the corpus and save unit traces plus streaming stats.

Usage (dry run):
  uv run python -m rdirs.collect --model Qwen/Qwen3-0.6B --layers 9 18 \
      --corpus-root data/corpus --out runs/qwen3-0.6b --max-tokens 2000000 --trace-tokens 500000

Output in <out>/:
  meta.json                     arguments, model shape, unit columns per layer, per-source info
  units_L{L}.pt                 unit definitions (all weights/directions, CPU tensors)
  <source>/traces_L{L}.npy      float16 [T_trace, n_columns] for the first --trace-tokens tokens,
                                row = global token position in the corpus
  <source>/norms_L{L}.npy       float32 [T_trace, 2]: |h|, |x| per token
  <source>/thresholds_L{L}.npy, tails_L{L}/, sample_L{L}/
                                past the prefix: every unit activation beyond its prefix
                                1% / 99% quantiles, plus a random 1% of token rows (see sparse.py)
  <source>/unit_stats_L{L}.pt   whole-corpus power sums and top/bottom-k windows for every unit
  <source>/neuron_stats_L{L}.pt the same for all real neurons
  <source>/moments_L{L}.pt      mean / second moment of x and h
Window positions below --skip-positions (default 4: the attention sink and the high-norm
tokens right after it) are left out of all stats, moments and calibration. They still act
as context. Traces keep every position, so analysis can choose its own masks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .corpus import load_corpus
from .model import MLPCapture, load_truncated, pick_device
from .sparse import SparseWriter, prefix_thresholds
from .stats import SecondMoment, StreamStats
from .units import build_layer_units, compute_units, gallery_neurons, to_device

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def make_batches(windows: np.ndarray, batch_tokens: int) -> list[np.ndarray]:
    """Group window indices by descending length so padded batch size stays <= batch_tokens."""
    order = np.argsort(-windows[:, 1], kind="stable")
    batches, cur, cur_max = [], [], 0
    for w in order:
        length = int(windows[w, 1])
        if cur and max(cur_max, length) * (len(cur) + 1) > batch_tokens:
            batches.append(np.asarray(cur))
            cur, cur_max = [], 0
        cur.append(w)
        cur_max = max(cur_max, length)
    if cur:
        batches.append(np.asarray(cur))
    return batches


def batch_inputs(tokens, windows, idx, device):
    lens = windows[idx, 1]
    S = int(lens.max())
    ids = np.zeros((len(idx), S), dtype=np.int64)
    mask = np.zeros((len(idx), S), dtype=np.int64)
    gpos, inpos = [], []
    for r, w in enumerate(idx):
        start, length = int(windows[w, 0]), int(windows[w, 1])
        ids[r, :length] = tokens[start : start + length]
        mask[r, :length] = 1
        gpos.append(np.arange(start, start + length))
        inpos.append(np.arange(length))
    return (
        torch.from_numpy(ids).to(device),
        torch.from_numpy(mask).to(device),
        np.concatenate(gpos),
        np.concatenate(inpos),
    )


def select_windows(windows: np.ndarray, max_tokens: int | None) -> np.ndarray:
    """Prefix of windows (in corpus order) up to max_tokens; they cover tokens[0:T]."""
    if not max_tokens:
        return windows
    ends = windows[:, 0] + windows[:, 1]
    n = int(np.searchsorted(ends, max_tokens, side="right"))
    return windows[: max(n, 1)]


def flat(acts: dict, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = mask.bool()
    return acts["h"][m].float(), acts["x"][m].float(), acts["n"][m].float()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--sources", nargs="+", default=["fineweb", "wildchat"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=64, help="units per condition per layer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=DTYPES, default="bf16")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-tokens", type=int, default=16384, help="padded tokens per forward pass")
    ap.add_argument("--calib-tokens", type=int, default=65536, help="from the first source, for C and B_white")
    ap.add_argument("--max-tokens", type=int, default=None, help="per source; for dry runs")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--skip-positions", type=int, default=4)
    ap.add_argument("--trace-tokens", type=int, default=5_000_000,
                    help="full traces for this prefix (rounded up to a window boundary)")
    ap.add_argument("--tail-frac", type=float, default=0.01, help="per pole, past the prefix; 0 disables")
    ap.add_argument("--sample-frac", type=float, default=0.01, help="random token rows past the prefix")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = load_truncated(args.model, max(args.layers), DTYPES[args.dtype], device)
    cfg = model.config
    cap = MLPCapture(model, args.layers)
    print(f"loaded {args.model} blocks 0..{max(args.layers)} on {device} in {time.time() - t0:.0f}s")

    corpora = {s: load_corpus(args.corpus_root / s) for s in args.sources}

    # Calibration: MLP inputs from the first windows of the first source.
    tokens, windows, _ = corpora[args.sources[0]]
    cal_windows = select_windows(windows, args.calib_tokens)
    x_cal = {L: [] for L in args.layers}
    for idx in make_batches(cal_windows, args.batch_tokens):
        ids, mask, _, inpos = batch_inputs(tokens, cal_windows, idx, device)
        acts = cap.run(model, ids, mask)
        keep = torch.from_numpy(inpos >= args.skip_positions).to(device)
        for L in args.layers:
            x_cal[L].append(acts[L]["x"][mask.bool()].float()[keep])

    units = {}
    for L in args.layers:
        xc = torch.cat(x_cal[L])
        u = build_layer_units(model.layers[L].mlp, L, args.k, args.seed, xc,
                              gallery_neurons(args.model, L, cfg.intermediate_size))
        torch.save(u, args.out / f"units_L{L}.pt")
        units[L] = to_device(u, device)
    del x_cal

    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": device,
        "versions": {"rdirs": __version__, "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__},
        "model": {"hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
                  "layers_loaded": cfg.num_hidden_layers},
        "units": {L: {"columns": u["columns"], "calib": u["calib"]} for L, u in units.items()},
        "sources": {},
    }

    for source in args.sources:
        tokens, windows, manifest = corpora[source]
        sel = select_windows(windows, args.max_tokens)
        T = int(sel[-1, 0] + sel[-1, 1])
        sdir = args.out / source
        sdir.mkdir(exist_ok=True)
        ends = sel[:, 0] + sel[:, 1]
        T_tr = int(ends[min(np.searchsorted(ends, args.trace_tokens), len(ends) - 1)])
        n_pre = int(np.searchsorted(ends, T_tr, side="right"))
        sample = np.random.default_rng([args.seed, args.sources.index(source)]).random(T) < args.sample_frac
        writers = {}
        traces, norms, nstats, ustats, moments, absmax = {}, {}, {}, {}, {}, {}
        for L in args.layers:
            ncol = len(units[L]["columns"])
            traces[L] = np.lib.format.open_memmap(sdir / f"traces_L{L}.npy", "w+", np.float16, (T_tr, ncol))
            norms[L] = np.lib.format.open_memmap(sdir / f"norms_L{L}.npy", "w+", np.float32, (T_tr, 2))
            nstats[L] = StreamStats(cfg.intermediate_size, args.topk, device)
            ustats[L] = StreamStats(ncol, args.topk, device)
            moments[L] = {"x": SecondMoment(cfg.hidden_size, device), "h": SecondMoment(cfg.hidden_size, device)}
            absmax[L] = torch.zeros(ncol, device=device)

        # Dense prefix first (so its quantiles can set the sparse thresholds), then the rest.
        pre = make_batches(sel[:n_pre], args.batch_tokens)
        rest = [i + n_pre for i in make_batches(sel[n_pre:], args.batch_tokens)] if n_pre < len(sel) else []
        batches = pre + rest
        t1, done = time.time(), 0
        for b, idx in enumerate(batches):
            if b == len(pre) and rest and args.tail_frac > 0:
                pre_inpos = np.concatenate([np.arange(n) for n in sel[:n_pre, 1]])
                for L in args.layers:
                    traces[L].flush()
                    th = prefix_thresholds(traces[L], pre_inpos >= args.skip_positions, args.tail_frac)
                    writers[L] = SparseWriter(sdir, L, th, device)
                print(f"{source}: thresholds set from {T_tr:,} prefix tokens", flush=True)
            ids, mask, gpos, inpos = batch_inputs(tokens, sel, idx, device)
            acts = cap.run(model, ids, mask)
            keep = torch.from_numpy(inpos >= args.skip_positions).to(device)
            mbool = mask.bool()
            valid = mbool & (torch.arange(mask.shape[1], device=device) >= args.skip_positions)
            win_start = torch.from_numpy(sel[idx, 0]).to(device)
            in_trace = gpos < T_tr
            for L in args.layers:
                h, x, n = flat(acts[L], mask)
                vals = compute_units(units[L], h, x, n)
                absmax[L] = torch.maximum(absmax[L], vals.abs().amax(0))
                if in_trace.any():
                    traces[L][gpos[in_trace]] = vals[torch.from_numpy(in_trace).to(device)].cpu().numpy().astype(np.float16)
                    nrm = torch.stack([h.norm(dim=1), x.norm(dim=1)], 1).cpu().numpy()
                    norms[L][gpos[in_trace]] = nrm[in_trace]
                upad = vals.new_zeros(*mask.shape, vals.shape[1])
                upad[mbool] = vals
                ustats[L].update(upad, valid, win_start)
                del upad
                if L in writers:
                    writers[L].add(vals, gpos, inpos >= args.skip_positions, sample[gpos])
                nstats[L].update(acts[L]["n"].float(), valid, win_start)
                moments[L]["x"].update(x[keep])
                moments[L]["h"].update(h[keep])
            done += len(gpos)
            if b % 20 == 0 or b == len(batches) - 1:
                rate = done / (time.time() - t1)
                print(f"{source}: batch {b + 1}/{len(batches)}  {done:,}/{T:,} tokens  {rate:,.0f} tok/s", flush=True)

        info = {"n_tokens": T, "n_trace_tokens": T_tr, "n_windows": int(len(sel)), "corpus_manifest": manifest,
                "layers": {}}
        for L in args.layers:
            traces[L].flush()
            norms[L].flush()
            if L in writers:
                writers[L].flush()
            torch.save(nstats[L].state(), sdir / f"neuron_stats_L{L}.pt")
            torch.save(ustats[L].state(), sdir / f"unit_stats_L{L}.pt")
            torch.save({k: m.state() for k, m in moments[L].items()}, sdir / f"moments_L{L}.pt")
            am = absmax[L].cpu()
            info["layers"][L] = {"col_absmax": am.tolist(), "fp16_overflow_cols": int((am > 65000).sum()),
                                 "n_tail_entries": writers[L].n_tail if L in writers else 0,
                                 "n_sample_rows": writers[L].n_sample if L in writers else 0}
            if info["layers"][L]["fp16_overflow_cols"]:
                print(f"WARNING: {source} L{L}: {info['layers'][L]['fp16_overflow_cols']} columns exceed fp16 range")
        meta["sources"][source] = info
        (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()

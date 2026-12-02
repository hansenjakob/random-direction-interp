"""Local inference with an MLX 8-bit model, for agent tools (run_text) and bf16 checks.

Mirrors model.py: runs blocks 0..max(layers) only and captures, at each chosen layer,
  h  residual entering the MLP (after attention)
  x  post_attention_layernorm(h), the MLP input
  n  silu(gate_proj(x)) * up_proj(x), the neurons
then computes the same unit columns as the collection run (units.compute_units).

Usage (validation against the bf16 traces of a run):
  uv run --extra local python -m rdirs.local --model mlx-community/Qwen3-32B-8bit \
      --run runs/qwen3-32b --corpus-root data/corpus --n-windows 200
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

CONDITIONS = ("A", "A_gate", "A_up", "A_ref", "B", "B_white", "B_raw", "C", "D", "E")


class LocalModel:
    def __init__(self, name: str, layers: list[int], run: Path | None = None):
        from mlx_lm import load

        self.layers = sorted(set(layers))
        model, self.tokenizer = load(name, lazy=True)
        inner = model.model
        inner.layers = inner.layers[: self.layers[-1] + 1]  # later blocks never materialize
        mx.eval(inner.embed_tokens.parameters(), [l.parameters() for l in inner.layers])
        self.inner = inner
        self.units = {}
        if run is not None:
            import torch

            for L in self.layers:
                u = torch.load(Path(run) / f"units_L{L}.pt", weights_only=False)
                t = {k: mx.array(v.float().numpy()) if v.is_floating_point() else mx.array(v.numpy())
                     for k, v in u["tensors"].items()}
                self.units[L] = {"tensors": t, "columns": u["columns"]}

    def capture(self, ids: np.ndarray) -> dict:
        """ids: int [B, S] (right-padded is fine: causal attention never looks ahead).
        Returns {L: {"h","x","n"}} as mx float32 arrays [B, S, d]."""
        inner = self.inner
        h = inner.embed_tokens(mx.array(ids))
        mask = "causal" if ids.shape[1] > 1 else None
        out = {}
        for i, layer in enumerate(inner.layers):
            mid = h + layer.self_attn(layer.input_layernorm(h), mask, None)
            x = layer.post_attention_layernorm(mid)
            n = nn.silu(layer.mlp.gate_proj(x)) * layer.mlp.up_proj(x)
            if i in self.layers:
                out[i] = {"h": mid.astype(mx.float32), "x": x.astype(mx.float32), "n": n.astype(mx.float32)}
            if i == self.layers[-1]:
                break
            h = mid + layer.mlp.down_proj(n)
        return out

    def unit_acts(self, L: int, h: mx.array, x: mx.array, n: mx.array) -> mx.array:
        """Same columns, same order as units.compute_units. Inputs [T, d] float32."""
        t = self.units[L]["tensors"]
        parts = {
            "A": n[:, t["neuron_idx"]],
            "A_gate": x @ t["Wg_A"].T,
            "A_up": x @ t["Wu_A"].T,
            "A_ref": n[:, t["ref_idx"]] if t["ref_idx"].size else mx.zeros((n.shape[0], 0)),
            "B": x @ t["U"].T,
            "B_white": x @ t["W_white"].T,
            "B_raw": h @ t["U"].T,
            "C": nn.silu(x @ t["Cg"].T) * (x @ t["Cv"].T),
            "D": n @ t["R"].T,
            "E": nn.silu(x @ t["Eg"].T) * (x @ t["Eu"].T),
        }
        return mx.concatenate([parts[c] for c in CONDITIONS], axis=1)

    def run_ids(self, seqs: list[list[int]]) -> dict[int, list[np.ndarray]]:
        """Unit activations for each token sequence: {L: [array [len_i, ncol]]}."""
        S = max(len(s) for s in seqs)
        ids = np.zeros((len(seqs), S), dtype=np.int32)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = s
        acts = self.capture(ids)
        res = {}
        for L, a in acts.items():
            u = self.unit_acts(L, a["h"].reshape(-1, a["h"].shape[-1]), a["x"].reshape(-1, a["x"].shape[-1]),
                               a["n"].reshape(-1, a["n"].shape[-1]))
            u = np.array(u.reshape(len(seqs), S, -1))
            res[L] = [u[r, : len(s)] for r, s in enumerate(seqs)]
        return res

    def run_text(self, texts: list[str], chat: bool = False) -> tuple[list[list[int]], dict]:
        tok = self.tokenizer
        seqs = []
        for t in texts:
            if chat:
                t = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False)
            seqs.append(tok.encode(t, add_special_tokens=False))
        return seqs, self.run_ids(seqs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Qwen3-32B-8bit")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--n-windows", type=int, default=200, help="per source, from the dense trace prefix")
    ap.add_argument("--max-len", type=int, default=512, help="truncate windows for speed")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from .corpus import load_corpus

    meta = json.loads((args.run / "meta.json").read_text())
    layers = sorted(int(L) for L in meta["units"])
    skip = meta["args"]["skip_positions"]
    t0 = time.time()
    lm = LocalModel(args.model, layers, args.run)
    print(f"loaded {args.model} blocks 0..{layers[-1]} in {time.time() - t0:.0f}s; "
          f"peak mem {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)

    report = {}
    for source, sinfo in meta["sources"].items():
        tokens, windows, _ = load_corpus(args.corpus_root / source)
        T = sinfo["n_trace_tokens"]
        cand = np.flatnonzero((windows[:, 0] + windows[:, 1] <= T) & (windows[:, 1] > skip + 8))
        pick = np.sort(np.random.default_rng(args.seed).choice(cand, args.n_windows, replace=False))
        traces = {L: np.load(args.run / source / f"traces_L{L}.npy", mmap_mode="r") for L in layers}
        got = {L: [] for L in layers}
        ref = {L: [] for L in layers}
        t1, ntok = time.time(), 0
        for b0 in range(0, len(pick), args.batch):
            ws = windows[pick[b0 : b0 + args.batch]]
            seqs = [tokens[s : s + min(n, args.max_len)].astype(np.int64).tolist() for s, n, *_ in ws]
            out = lm.run_ids(seqs)
            for L in layers:
                for (s, _, *_), seq, a in zip(ws, seqs, out[L]):
                    got[L].append(a[skip:])
                    ref[L].append(np.asarray(traces[L][s + skip : s + len(seq)], dtype=np.float32))
            ntok += sum(len(s) for s in seqs)
        rate = ntok / (time.time() - t1)
        print(f"\n{source}: {len(pick)} windows, {ntok:,} tokens at {rate:,.0f} tok/s", flush=True)
        report[source] = {}
        for L in layers:
            g, r = np.concatenate(got[L]), np.concatenate(ref[L])
            cols = meta["units"][str(L)]["columns"]
            gc, rc = g - g.mean(0), r - r.mean(0)
            corr = (gc * rc).sum(0) / np.sqrt((gc**2).sum(0) * (rc**2).sum(0) + 1e-30)
            ratio = g.max(0) / np.where(r.max(0) != 0, r.max(0), np.nan)
            # top-1% overlap: do the same tokens make each unit's top 1% in both?
            k = max(1, len(g) // 100)
            top_g = np.argpartition(-g, k, axis=0)[:k]
            top_r = np.argpartition(-r, k, axis=0)[:k]
            overlap = np.array([len(np.intersect1d(top_g[:, c], top_r[:, c])) / k for c in range(g.shape[1])])
            print(f"  L{L}: {'cond':8s} {'corr min':>9s} {'corr med':>9s} {'max ratio med':>14s} {'top1% overlap':>14s}")
            by = {}
            for c in cols:
                by.setdefault(c["cond"], []).append(c["col"])
            report[source][L] = {}
            for cond, idx in by.items():
                print(f"       {cond:8s} {corr[idx].min():9.4f} {np.median(corr[idx]):9.4f} "
                      f"{np.nanmedian(ratio[idx]):14.3f} {np.median(overlap[idx]):14.3f}")
                report[source][L][cond] = {"corr_min": float(corr[idx].min()), "corr_median": float(np.median(corr[idx])),
                                           "max_ratio_median": float(np.nanmedian(ratio[idx])),
                                           "top1_overlap_median": float(np.median(overlap[idx]))}
    out = args.run / "local_validation.json"
    out.write_text(json.dumps({"model": args.model, "args": {k: str(v) for k, v in vars(args).items()},
                               "report": report}, indent=1))
    print(f"\n-> {out}; peak mem {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()

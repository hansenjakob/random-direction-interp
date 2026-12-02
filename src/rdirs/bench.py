"""Throughput check: forward-only vs. forward + capture, per batch size.

Usage:
  uv run python -m rdirs.bench --model Qwen/Qwen3-32B --layers 28 41 55 --corpus-root data/corpus
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .collect import DTYPES, batch_inputs, make_batches, select_windows
from .corpus import load_corpus
from .model import MLPCapture, StopForward, load_truncated, pick_device


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--dtype", choices=DTYPES, default="bf16")
    ap.add_argument("--batch-tokens", type=int, nargs="+", default=[8192, 16384, 32768])
    ap.add_argument("--tokens", type=int, default=400_000, help="tokens per measurement")
    ap.add_argument("--attn", default=None, help="attn_implementation override, e.g. sdpa, flash_attention_2")
    args = ap.parse_args(argv)

    device = pick_device()
    t0 = time.time()
    model = load_truncated(args.model, max(args.layers), DTYPES[args.dtype], device)
    if args.attn:
        model.config._attn_implementation = args.attn
    print(f"loaded in {time.time() - t0:.0f}s; attn={model.config._attn_implementation}; "
          f"mem {torch.cuda.memory_allocated() / 1e9:.1f} GB" if device == "cuda" else "")
    tokens, windows, _ = load_corpus(args.corpus_root / "fineweb")
    sel = select_windows(windows, args.tokens)
    cap = MLPCapture(model, args.layers)

    for bt in args.batch_tokens:
        batches = make_batches(sel, bt)
        for mode in ("capture", "forward"):
            if mode == "forward":
                cap.remove()
            # warmup
            ids, mask, _, _ = batch_inputs(tokens, sel, batches[0], device)
            with torch.no_grad():
                try:
                    cap.run(model, ids, mask) if mode == "capture" else model(input_ids=ids, attention_mask=mask, use_cache=False)
                except StopForward:
                    pass
            torch.cuda.synchronize()
            t1, n, padded = time.time(), 0, 0
            for idx in batches:
                ids, mask, _, _ = batch_inputs(tokens, sel, idx, device)
                with torch.no_grad():
                    if mode == "capture":
                        acts = cap.run(model, ids, mask)
                        for L in args.layers:  # touch outputs like collect does
                            acts[L]["n"].float().amax()
                    else:
                        model(input_ids=ids, attention_mask=mask, use_cache=False)
                n += int(mask.sum())
                padded += mask.numel()
            torch.cuda.synchronize()
            dt = time.time() - t1
            print(f"batch_tokens {bt:6d} {mode:8s}: {n / dt:8,.0f} tok/s  (padding {1 - n / padded:.1%}, "
                  f"peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
            if mode == "forward":
                cap = MLPCapture(model, args.layers)


if __name__ == "__main__":
    main()

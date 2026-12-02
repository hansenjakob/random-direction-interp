"""Build the token corpus by a fixed rule, decided before looking at any results.

Rule (no content filtering for either source):
  * FineWeb: HuggingFaceFW/fineweb_100BT-shuffled at a pinned revision. The FineWeb team
    shuffled it globally (seed 42). Take documents in published order.
  * WildChat: allenai/WildChat-1M at a pinned revision. It has no shuffled release and its
    published order is chronological. Order conversations by `conversation_hash`
    (ascending; duplicates keep the first) and take them in that order. Each
    conversation is rendered with the Qwen3 chat template.
  * One window per document: its first `window` tokens (`max_chunks` = 1), so the token
    budget goes to unique documents. Documents shorter than `min_len` are skipped.
  * Stop after the document that reaches `target_tokens`.
  * Held-out split: documents with doc_index % 5 == 4.

Output per source in <out>/<source>/:
  tokens.npy    uint32 [T]  all windows back to back
  windows.npy   int64 [n_windows, 5]: start, length, doc_index, offset_in_doc, heldout
  docs.jsonl    one line per document: doc_index, id, source metadata
  manifest.json the rule, pinned revision, tokenizer, counts, sha256 of tokens.npy

Usage:
  uv run python -m rdirs.corpus --out data/corpus --tokens 50000000
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

SOURCES = {
    "fineweb": {"repo": "HuggingFaceFW/fineweb_100BT-shuffled", "files": "data/*.parquet"},
    "wildchat": {"repo": "allenai/WildChat-1M", "files": "data/*.parquet"},
}
HELDOUT_MOD = 5
CHARS_PER_WINDOW_TOKEN = 32  # text is cut to window * this many characters before tokenizing


def write_corpus(
    out_dir: Path,
    docs: Iterable[tuple[str, object, dict]],
    tokenize: Callable[[object], list[int]],
    target_tokens: int | None,
    window: int,
    min_len: int,
    manifest: dict,
    max_chunks: int | None = 1,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks, windows, offset = [], [], 0
    extra_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    n_docs = n_skipped = 0
    with open(out_dir / "docs.jsonl", "w") as f:
        for doc_index, (doc_id, content, extra) in enumerate(docs):
            ids = tokenize(content)
            heldout = int(doc_index % HELDOUT_MOD == HELDOUT_MOD - 1)
            starts = list(range(0, len(ids), window))[:max_chunks]
            kept = 0
            for c0 in starts:
                chunk = ids[c0 : c0 + window]
                if len(chunk) < min_len:
                    continue
                chunks.append(np.asarray(chunk, dtype=np.uint32))
                windows.append((offset, len(chunk), doc_index, c0, heldout))
                offset += len(chunk)
                kept += 1
            n_skipped += kept == 0
            f.write(json.dumps({"doc_index": doc_index, "id": doc_id, "n_tokens_seen": len(ids), **extra}) + "\n")
            for key in ("dump", "language", "model"):
                if key in extra:
                    extra_counts[key][str(extra[key])] += 1
            n_docs = doc_index + 1
            if target_tokens is not None and offset >= target_tokens:
                break
    tokens = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint32)
    win = np.asarray(windows, dtype=np.int64).reshape(-1, 5)
    np.save(out_dir / "tokens.npy", tokens)
    np.save(out_dir / "windows.npy", win)
    lengths = win[:, 1] if len(win) else np.zeros(1)
    manifest = {
        **manifest,
        "window": window,
        "max_chunks": max_chunks,
        "min_len": min_len,
        "target_tokens": target_tokens,
        "heldout_rule": f"doc_index % {HELDOUT_MOD} == {HELDOUT_MOD - 1}",
        "n_docs": n_docs,
        "n_docs_skipped_short": int(n_skipped),
        "n_windows": int(len(win)),
        "n_tokens": int(len(tokens)),
        "n_tokens_heldout": int(win[win[:, 4] == 1, 1].sum()) if len(win) else 0,
        "window_length_quantiles": {q: float(np.quantile(lengths, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "frac_windows_full": float((lengths == window).mean()),
        "tokens_sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
        "metadata_counts": {k: dict(v.most_common()) for k, v in extra_counts.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_corpus(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    path = Path(path)
    tokens = np.load(path / "tokens.npy", mmap_mode="r")
    windows = np.load(path / "windows.npy")
    manifest = json.loads((path / "manifest.json").read_text())
    return tokens, windows, manifest


def _revision(repo: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo).sha


def fineweb_docs(tok, window: int, info: dict, batch: int = 512) -> Iterator[tuple[str, list[int], dict]]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    spec = SOURCES["fineweb"]
    rev = _revision(spec["repo"])
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{spec['repo']}@{rev}/{spec['files']}"))
    info.update({**spec, "revision": rev, "n_files": len(files)})
    cap = window * CHARS_PER_WINDOW_TOKEN
    for f in files:
        name = f.rsplit("/", 1)[-1]
        with fs.open(f, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.metadata.num_row_groups):
                rows = pf.read_row_group(rg, columns=["id", "text", "dump", "url"]).to_pylist()
                for i in range(0, len(rows), batch):
                    part = rows[i : i + batch]
                    enc = tok([r["text"][:cap] for r in part], add_special_tokens=False)["input_ids"]
                    for r, ids in zip(part, enc):
                        yield r["id"], ids, {"dump": r["dump"], "url": r["url"], "loc": f"{name}:{rg}"}


def wildchat_docs(tok, window: int, info: dict, batch: int = 256, block: int = 20000):
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    spec = SOURCES["wildchat"]
    rev = _revision(spec["repo"])
    local = snapshot_download(spec["repo"], repo_type="dataset", revision=rev, allow_patterns=[spec["files"]])
    files = sorted(Path(local).glob(spec["files"]))
    entries = []
    for fi, f in enumerate(files):
        col = pq.read_table(f, columns=["conversation_hash"]).column(0).to_pylist()
        entries += [(h, fi, ri) for ri, h in enumerate(col)]
    entries.sort()
    order, seen = [], set()
    for e in entries:
        if e[0] not in seen:
            seen.add(e[0])
            order.append(e)
    info.update({**spec, "revision": rev, "n_files": len(files), "n_conversations": len(entries),
                 "n_duplicate_hashes": len(entries) - len(order)})
    cap = window * CHARS_PER_WINDOW_TOKEN
    cols = ["conversation_hash", "conversation", "language", "model", "timestamp"]
    for b0 in range(0, len(order), block):
        blk = order[b0 : b0 + block]
        by_file = collections.defaultdict(list)
        for j, (_, fi, ri) in enumerate(blk):
            by_file[fi].append((ri, j))
        rows: list = [None] * len(blk)
        for fi, lst in by_file.items():
            got = pq.read_table(files[fi], columns=cols).take([ri for ri, _ in lst]).to_pylist()
            for (_, j), r in zip(lst, got):
                rows[j] = r
        for i in range(0, len(rows), batch):
            part = rows[i : i + batch]
            texts = []
            for r in part:
                msgs = [{"role": m["role"], "content": m["content"] or ""} for m in r["conversation"]]
                texts.append(tok.apply_chat_template(msgs, tokenize=False)[:cap])
            enc = tok(texts, add_special_tokens=False)["input_ids"]
            for r, ids in zip(part, enc):
                yield r["conversation_hash"], ids, {"language": r["language"], "model": r["model"],
                                                    "timestamp": str(r["timestamp"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-32B", help="all Qwen3 sizes share one tokenizer")
    ap.add_argument("--tokens", type=int, default=50_000_000, help="target tokens per source")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--max-chunks", type=int, default=1, help="windows per document")
    ap.add_argument("--min-len", type=int, default=16)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    for source in args.sources:
        info: dict = {}
        gen = fineweb_docs if source == "fineweb" else wildchat_docs
        docs = gen(tok, args.window, info)
        rule = __doc__.split("Output")[0].strip()
        m = write_corpus(args.out / source, docs, lambda ids: ids, args.tokens, args.window, args.min_len,
                         {"source": source, "tokenizer": args.tokenizer, "rule": rule, "sampling": info},
                         max_chunks=args.max_chunks)
        q = m["window_length_quantiles"]
        print(f"{source}: {m['n_tokens']:,} tokens in {m['n_windows']:,} windows from {m['n_docs']:,} docs "
              f"(revision {info['revision'][:10]}); window length median {q[0.5]:.0f}, "
              f"{m['frac_windows_full']:.0%} truncated at {args.window}")
        for key, counts in m["metadata_counts"].items():
            print(f"  {key}: {len(counts)} distinct; top {list(counts.items())[:6]}")


if __name__ == "__main__":
    main()

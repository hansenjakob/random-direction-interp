"""Investigator CLI: blinded access to one unit's evidence, plus live inference.

Units are addressed by opaque ids (e.g. u3f9a). The key mapping ids to layer / column /
condition lives OUTSIDE the project (key_path(), under ~/.local/share/rdirs/keys/) and is read
only by the inference server and the orchestrator's scoring code, never by agent commands.
Activations are shown on the pilot's scale (config.json "scale"): as a rarity score r
(-log10 of the share of corpus tokens at least this extreme on that pole) or, for older pilots,
as % of the pole's corpus max. The positive pole is the unit's largest values, the negative pole
its most negative values.

Setup (not for agents):
  python -m rdirs.tool prepare --run runs/qwen3-32b --corpus-root data/corpus \
      --pilot runs/qwen3-32b/pilot --layer 28 --per-cond A=2 A_ref=2 B=2 C=2 D=2
  python -m rdirs.tool serve --pilot runs/qwen3-32b/pilot          # local 8-bit model

Agent commands (all take --pilot, default from $RDIRS_PILOT):
  info     <uid>                              overview of both poles
  examples <uid> --pole pos|neg [--source web|chat] [--start 0 --n 10]
  bands    <uid> --pole pos|neg --lo 0.2 --hi 0.4 [--n 8] [--source ...]
  search   <uid> REGEX --focus pos|neg [--source ...] [--n 10]
  run      <uid> TEXT [TEXT ...] --focus pos|neg [--chat]
  submit   <uid> --pole pos|neg --label LABEL --explanation TEXT --best-text TEXT --near-miss-text TEXT
  done     <uid>                              checks both poles are recorded
Every agent command is logged to <pilot>/logs/<uid>.jsonl; submit refuses until the pole's
required steps (REQUIRED below) appear in the log, and scores the best / near-miss texts itself.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import secrets
import sys
import urllib.request
from pathlib import Path

import numpy as np

SOURCES = {"web": "fineweb", "chat": "wildchat"}
LABELS = ("one job", "multiple related", "multiple unrelated", "no clear pattern")  # pilot rounds used: two related, several unrelated, not understood
PORT = 8765


def key_path(pilot: Path) -> Path:
    """Where the unblinding key for a pilot lives: outside the repository."""
    import hashlib

    tag = hashlib.sha256(str(Path(pilot).resolve()).encode()).hexdigest()[:10]
    return Path.home() / ".local" / "share" / "rdirs" / "keys" / f"{tag}.json"


# ---------------------------------------------------------------- setup


def _vocab_table(tok) -> np.ndarray:
    n = len(tok)
    table = np.array([tok.decode([i]) for i in range(n)], dtype=object)
    return table


def prepare(args):
    import torch
    from transformers import AutoTokenizer

    from .corpus import load_corpus
    from .sparse import load_tail

    pilot = args.pilot
    pilot.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.run / "meta.json").read_text())
    L = args.layer
    columns = meta["units"][str(L)]["columns"]
    rng = np.random.default_rng(args.seed)
    picks = []
    # --exclude: skip columns already used by other pilot folders (e.g. to run the remaining units)
    used = {v["col"] for ex in args.exclude for v in json.loads(key_path(ex).read_text()).values()}
    for spec in args.per_cond:
        cond, k = spec.split("=")
        cols = [c for c in columns if c["cond"] == cond and c["col"] not in used]
        for i in rng.choice(len(cols), min(int(k), len(cols)), replace=False):
            picks.append(cols[i])
    order = rng.permutation(len(picks))
    key = {}
    for i in order:
        uid = "u" + secrets.token_hex(2)
        while uid in key:
            uid = "u" + secrets.token_hex(2)
        key[uid] = {"layer": L, **picks[i]}
    kp = key_path(pilot)
    kp.parent.mkdir(parents=True, exist_ok=True)
    kp.write_text(json.dumps(key, indent=1))

    tok = AutoTokenizer.from_pretrained(meta["args"]["model"])
    table = _vocab_table(tok)
    np.save(pilot / "vocab.npy", table, allow_pickle=True)
    skip = meta["args"]["skip_positions"]
    for short, source in SOURCES.items():
        tokens, windows, _ = load_corpus(args.corpus_root / source)
        T = meta["sources"][source]["n_trace_tokens"]
        win = windows[windows[:, 0] < T]
        inpos = np.zeros(T, np.int32)
        held = np.zeros(T, bool)
        for s, n, _, _, ho in win:
            n = min(n, T - s)
            inpos[s : s + n] = np.arange(n)
            held[s : s + n] = bool(ho)
        np.savez(pilot / f"prefix_{short}.npz", inpos=inpos, heldout=held)
        # searchable text of the explain-split prefix
        strs = table[np.asarray(tokens[:T])].copy()
        strs[held] = ""
        lens = np.fromiter((len(s) for s in strs), np.int64, len(strs))
        np.save(pilot / f"search_{short}_off.npy", np.concatenate([[0], np.cumsum(lens)]))
        (pilot / f"search_{short}.txt").write_text("".join(strs))
        # unit columns from the dense prefix, in row blocks (one pass over the file)
        tr = np.load(args.run / source / f"traces_L{L}.npy", mmap_mode="r")
        stats = torch.load(args.run / source / f"unit_stats_L{L}.pt", weights_only=False)
        th = np.load(args.run / source / f"thresholds_L{L}.npy")
        items = list(key.items())
        for k0 in range(0, len(items), 100):  # columns in chunks, to bound memory (T x 100 float16)
            chunk = items[k0 : k0 + 100]
            ccols = [v["col"] for _, v in chunk]
            out = np.zeros((T, len(ccols)), np.float16)
            for r0 in range(0, T, 200_000):
                out[r0 : r0 + 200_000] = tr[r0 : r0 + 200_000][:, ccols]
            for j, (uid, v) in enumerate(chunk):
                c = v["col"]
                d = pilot / "units" / uid
                d.mkdir(parents=True, exist_ok=True)
                pos, val = load_tail(args.run / source, L, c)
                np.savez(d / f"{short}.npz", trace=out[:, j], tail_pos=pos, tail_val=val, thresholds=th[:, c],
                         top_v=stats["top_v"][:, c].numpy(), top_i=stats["top_i"][:, c].numpy(),
                         bot_v=stats["bot_v"][:, c].numpy(), bot_i=stats["bot_i"][:, c].numpy(),
                         count=stats["count"], power=stats["power"][:, c].numpy(), n_pos=int(stats["n_pos"][c]))
            del out
        print(f"{source}: prepared {len(key)} units", flush=True)
    (pilot / "config.json").write_text(json.dumps({"run": str(args.run), "corpus_root": str(args.corpus_root),
                                                   "layer": L, "skip": skip, "model": args.model,
                                                   "scale": args.scale}, indent=1))
    (pilot / "results").mkdir(exist_ok=True)
    print(f"prepared {len(key)} units; key written outside the project")


# ---------------------------------------------------------------- shared helpers


class Unit:
    def __init__(self, pilot: Path, uid: str):
        if not re.fullmatch(r"u[0-9a-f]{4}", uid) or not (pilot / "units" / uid).exists():
            sys.exit(f"unknown unit id {uid!r}")
        self.pilot, self.uid = pilot, uid
        self.cfg = json.loads((pilot / "config.json").read_text())
        self.d = {s: dict(np.load(pilot / "units" / uid / f"{s}.npz")) for s in SOURCES}
        self.max = {"pos": max(float(self.d[s]["top_v"][0]) for s in SOURCES),
                    "neg": max(float(-self.d[s]["bot_v"][0]) for s in SOURCES)}
        self.vocab = np.load(pilot / "vocab.npy", allow_pickle=True)
        self._corpus = {}

    def corpus(self, s):
        if s not in self._corpus:
            from .corpus import load_corpus

            self._corpus[s] = load_corpus(Path(self.cfg["corpus_root"]) / SOURCES[s])
            self._corpus[s] = (*self._corpus[s][:2], dict(np.load(self.pilot / f"prefix_{s}.npz")))
        return self._corpus[s]

    def signed(self, pole, v):
        return v if pole == "pos" else -v

    def pct(self, pole, v):
        return 100.0 * self.signed(pole, v) / self.max[pole]

    # ---- rarity: r = -log10(share of corpus tokens at or above this value, for the pole)
    def _rarity_tables(self):
        f = self.pilot / "units" / self.uid / "rarity.npz"
        if f.exists():
            return dict(np.load(f))
        out = {}
        n_total = sum(int(self.d[s]["count"]) for s in SOURCES)
        pre_all = {"pos": [], "neg": []}
        tail_all = {"pos": [], "neg": []}
        hmax = {"pos": -np.inf, "neg": -np.inf}
        for s in SOURCES:
            d = self.d[s]
            meta = dict(np.load(self.pilot / f"prefix_{s}.npz"))
            pre = d["trace"].astype(np.float32)[meta["inpos"] >= self.cfg["skip"]]
            tv = d["tail_val"].astype(np.float32)
            lo, hi = float(d["thresholds"][0]), float(d["thresholds"][1])
            pre_all["pos"].append(pre)
            pre_all["neg"].append(-pre)
            tail_all["pos"].append(tv[tv >= hi])
            tail_all["neg"].append(-tv[tv <= lo])
            hmax["pos"] = max(hmax["pos"], hi)
            hmax["neg"] = max(hmax["neg"], -lo)
        for pole in ("pos", "neg"):
            out[f"{pole}_pre"] = np.sort(np.concatenate(pre_all[pole]))
            out[f"{pole}_tail"] = np.sort(np.concatenate(tail_all[pole]))
            out[f"{pole}_hmax"] = np.float32(hmax[pole])
        out["n_total"] = np.int64(n_total)
        np.savez(f, **out)
        return out

    def rarity(self, pole, v):
        """-log10 of the share of the unit's tokens (whole corpus, both sources) at or above v
        on this pole. Exact in the stored tails, estimated from the dense prefix below them."""
        if not hasattr(self, "_rt"):
            self._rt = self._rarity_tables()
        t = self._rt
        x = np.asarray(self.signed(pole, np.asarray(v, dtype=np.float32)), dtype=np.float32)
        pre, tail = t[f"{pole}_pre"], t[f"{pole}_tail"]
        n_pre, n_total = len(pre), int(t["n_total"])
        c_pre = n_pre - np.searchsorted(pre, x, side="left")
        c_tail = len(tail) - np.searchsorted(tail, x, side="left")
        exact = (c_pre + c_tail) / n_total
        est = c_pre / n_pre
        frac = np.where(x >= t[f"{pole}_hmax"], exact, est)
        return -np.log10(np.clip(frac, 1.0 / n_total, 1.0))

    @property
    def scale(self):
        return self.cfg.get("scale", "pct")

    def score(self, pole, v):
        return self.rarity(pole, v) if self.scale == "rarity" else self.pct(pole, v)

    def fmt(self, x):
        return f"r{x:.1f}" if self.scale == "rarity" else f"{x:.0f}%"

    def mark_default(self):
        return 3.0 if self.scale == "rarity" else 25.0

    def values(self, s, g0, g1):
        """Known activations for global positions [g0, g1): dense in the prefix, else stored
        tail entries; NaN where unknown (below the tail thresholds)."""
        d = self.d[s]
        T = len(d["trace"])
        out = np.full(g1 - g0, np.nan, np.float32)
        a, b = max(g0, 0), min(g1, T)
        if a < b:
            out[a - g0 : b - g0] = d["trace"][a:b]
        if g1 > T:
            p = d["tail_pos"].astype(np.int64)
            m = (p >= max(g0, T)) & (p < g1)
            out[p[m] - g0] = d["tail_val"][m]
        return out

    def render(self, s, g, pole, before=40, after=10, mark=None):
        mark = self.mark_default() if mark is None else mark
        tokens, windows, _ = self.corpus(s)
        w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
        ws, wn = int(windows[w, 0]), int(windows[w, 1])
        a, b = max(ws, g - before), min(ws + wn, g + after + 1)
        vals = self.values(s, a, b)
        parts = []
        for t in range(a, b):
            x = self.vocab[int(tokens[t])].replace("\n", "⏎").replace("\t", "⇥")
            p = float(self.score(pole, vals[t - a])) if not np.isnan(vals[t - a]) else np.nan
            if t == g:
                parts.append(f"[[{x}|{self.fmt(p)}]]")
            elif t - ws >= self.cfg["skip"] and not np.isnan(p) and p >= mark:
                parts.append(f"[{x}|{self.fmt(p)}]")
            else:
                parts.append(x)
        return ("…" if a > ws else "") + "".join(parts) + ("…" if b < ws + wn else "")


def _sources(arg):
    return list(SOURCES) if arg in (None, "both") else [arg]


def _explain_tops(u: Unit, s, pole):
    d = u.d[s]
    v, i = (d["top_v"], d["top_i"]) if pole == "pos" else (d["bot_v"], d["bot_i"])
    tokens, windows, _ = u.corpus(s)
    out = []
    for val, g in zip(v, i):
        if g < 0:
            continue
        w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
        if windows[w, 4]:  # held-out document
            continue
        out.append((float(val), int(g)))
    return out


# ---------------------------------------------------------------- agent commands


def cmd_info(u: Unit, args):
    if u.scale == "rarity":
        print(f"unit {u.uid}. Values are rarity scores r = -log10(share of all ~100M corpus tokens at or "
              f"above this value on that pole): r2 = top 1%, r3 = top 0.1%, r4 = top 0.01%, r5 = top 0.001%; "
              f"the most extreme token is about r8.")
    else:
        print(f"unit {u.uid}. Values are % of each pole's corpus max (pos max {u.max['pos']:.3g}, "
              f"neg max {u.max['neg']:.3g} in raw units).")
    for s in SOURCES:
        d = u.d[s]
        n = d["count"]
        mean = d["power"][0] / n
        sd = np.sqrt(d["power"][1] / n - mean**2)
        if u.scale == "rarity":
            print(f"\n[{s}] {n:,} tokens; {d['n_pos'] / n:.1%} positive")
        else:
            print(f"\n[{s}] {n:,} tokens; {d['n_pos'] / n:.1%} positive; mean {u.pct('pos', mean):+.1f}%, "
                  f"sd {100 * sd / u.max['pos']:.1f}% of pos max")
        for pole in ("pos", "neg"):
            tops = _explain_tops(u, s, pole)
            tokens = u.corpus(s)[0]
            cnt = collections.Counter(u.vocab[int(tokens[g])] for _, g in tops)
            vals = [float(u.score(pole, v)) for v, _ in tops]
            print(f"  {pole}: top {len(tops)} windows span {u.fmt(min(vals))}–{u.fmt(max(vals))}. Peak tokens: "
                  + ", ".join(f"{t!r}×{k}" for t, k in cnt.most_common(10)))
            if u.scale != "rarity":
                pre = u.d[s]["trace"].astype(np.float32)
                meta = u.corpus(s)[2]
                ok = (meta["inpos"] >= u.cfg["skip"]) & ~meta["heldout"]
                p = u.pct(pole, pre[ok])
                print(f"       share of tokens >=10% / >=25% / >=50% of max: "
                      f"{(p >= 10).mean():.3%} / {(p >= 25).mean():.3%} / {(p >= 50).mean():.4%}")


def cmd_examples(u: Unit, args):
    print(f"unit {u.uid}, {args.pole} pole: windows ranked by their peak. [[peak|value]], other strong "
          f"tokens [tok|value] (>= {u.fmt(u.mark_default())}).")
    rows = [(s, v, g) for s in _sources(args.source) for v, g in _explain_tops(u, s, args.pole)]
    rows.sort(key=lambda r: -u.pct(args.pole, r[1]))
    for k, (s, v, g) in enumerate(rows[args.start : args.start + args.n], start=args.start):
        print(f"\n#{k} {s} {u.fmt(float(u.score(args.pole, v)))}: {u.render(s, g, args.pole, args.before, args.after)}")


def cmd_bands(u: Unit, args):
    rng = np.random.default_rng(args.seed)
    rng_txt = (f"r{args.lo:g}–r{args.hi:g}" if u.scale == "rarity" else f"{args.lo:.0%}–{args.hi:.0%} of max")
    print(f"unit {u.uid}, {args.pole} pole, random tokens at {rng_txt} (from the first ~4M tokens of each source):")
    for s in _sources(args.source):
        pre = u.d[s]["trace"].astype(np.float32)
        meta = u.corpus(s)[2]
        ok = (meta["inpos"] >= u.cfg["skip"]) & ~meta["heldout"]
        p = u.score(args.pole, pre)
        f = 1.0 if u.scale == "rarity" else 100.0
        idx = np.flatnonzero(ok & (p >= f * args.lo) & (p < f * args.hi))
        print(f"\n[{s}] {len(idx):,} tokens in band ({len(idx) / ok.sum():.3%})")
        for g in rng.choice(idx, min(args.n, len(idx)), replace=False):
            print(f"  {u.fmt(float(p[g]))}: {u.render(s, int(g), args.pole, args.before, args.after)}")


def cmd_search(u: Unit, args):
    rng = np.random.default_rng(args.seed)
    try:
        rx = re.compile(args.regex)
    except re.error as e:
        sys.exit(f"bad regex: {e}")
    print(f"unit {u.uid}: matches of /{args.regex}/ in the first ~4M tokens of each source; value = strongest "
          f"matched token for each pole ({'rarity score' if u.scale == 'rarity' else '% of that pole max'}).")
    for s in _sources(args.source):
        text = (u.pilot / f"search_{s}.txt").read_text()
        off = np.load(u.pilot / f"search_{s}_off.npy")
        pre = u.d[s]["trace"].astype(np.float32)
        hits = []
        for m in rx.finditer(text):
            a = int(np.searchsorted(off, m.start(), side="right") - 1)
            b = int(np.searchsorted(off, max(m.end(), m.start() + 1), side="left"))
            hits.append((a, max(b, a + 1)))
            if len(hits) >= 200_000:
                break
        if not hits:
            print(f"\n[{s}] no matches")
            continue
        mx = np.array([pre[a:b].max() for a, b in hits])
        mn = np.array([pre[a:b].min() for a, b in hits])
        pp, pn = u.score("pos", mx), u.score("neg", mn)
        t1, t2 = (3.0, 4.0) if u.scale == "rarity" else (25.0, 50.0)
        print(f"\n[{s}] {len(hits):,} matches. pos: median {u.fmt(np.median(pp))}, >={u.fmt(t1)} in {(pp >= t1).mean():.0%}, "
              f">={u.fmt(t2)} in {(pp >= t2).mean():.0%} | neg: median {u.fmt(np.median(pn))}, >={u.fmt(t1)} in {(pn >= t1).mean():.0%}, "
              f">={u.fmt(t2)} in {(pn >= t2).mean():.0%}")
        for k in rng.choice(len(hits), min(args.n, len(hits)), replace=False):
            a, b = hits[k]
            g = a + int(np.argmax(pre[a:b]) if pp[k] >= pn[k] else np.argmin(pre[a:b]))
            pole = "pos" if pp[k] >= pn[k] else "neg"
            print(f"  pos {u.fmt(pp[k])} / neg {u.fmt(pn[k])} (marks: {pole}): {u.render(s, g, pole, args.before, args.after)}")


def _infer(u: Unit, texts: list[str], chat: bool) -> dict:
    req = {"uid": u.uid, "texts": texts, "chat": chat}
    try:
        r = urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{PORT}/run", data=json.dumps(req).encode(),
            headers={"Content-Type": "application/json"}), timeout=600)
    except OSError as e:
        sys.exit(f"inference server not reachable ({e}); ask the orchestrator to start it")
    return json.loads(r.read())


def cmd_run(u: Unit, args):
    if len(args.texts) > 16:
        sys.exit("at most 16 texts per call")
    res = _infer(u, args.texts, args.chat)
    skip = u.cfg["skip"]
    for k, (toks, vals) in enumerate(zip(res["tokens"], res["values"])):
        vals = np.array(vals)
        pp, pn = u.score("pos", vals), u.score("neg", vals)
        mark = args.mark if args.mark is not None else u.mark_default()
        okv = np.arange(len(vals)) >= skip
        ip, ineg = int(np.argmax(np.where(okv, pp, -1e9))), int(np.argmax(np.where(okv, pn, -1e9)))
        parts = []
        for t, (x, a, b) in enumerate(zip(toks, pp, pn)):
            x = x.replace("\n", "⏎")
            if t >= skip and a >= mark and a >= b:
                parts.append(f"[{x}|+{u.fmt(a)}]")
            elif t >= skip and b >= mark:
                parts.append(f"[{x}|-{u.fmt(b)}]")
            else:
                parts.append(x)
        print(f"\ntext {k}: max pos {u.fmt(pp[ip])} at {toks[ip]!r}, max neg {u.fmt(pn[ineg])} at {toks[ineg]!r}"
              f" (first {skip} tokens ignored)\n  " + "".join(parts))
    print(f"\n[+x] = pos pole value, [-x] = neg pole value; shown when >= {u.fmt(mark)}. "
          f"Local 8-bit model; matches the corpus model to within ~1%.")


MAX_COMMANDS = 40  # analysis commands per unit (submit/done not counted)

# Required investigation steps per pole, checked against the unit's command log at submit.
REQUIRED = {
    "examples shown (--n summed over calls)": lambda L, p: sum(e["n"] for e in L if e["cmd"] == "examples" and e["pole"] == p) >= 20,
    "bands calls at 2+ different ranges": lambda L, p: len({(e["lo"], e["hi"]) for e in L if e["cmd"] == "bands" and e["pole"] == p}) >= 2,
    "run calls with --focus on this pole (2+)": lambda L, p: sum(e["cmd"] == "run" and e["focus"] == p for e in L) >= 2,
    "texts run with --focus on this pole (12+)": lambda L, p: sum(e["n_texts"] for e in L if e["cmd"] == "run" and e["focus"] == p) >= 12,
    "search calls with --focus on this pole (1+)": lambda L, p: sum(e["cmd"] == "search" and e["focus"] == p for e in L) >= 1,
}


def _log_path(u: Unit) -> Path:
    return u.pilot / "logs" / f"{u.uid}.jsonl"


def _log(u: Unit, args):
    e = {"cmd": args.cmd, "pole": getattr(args, "pole", None), "focus": getattr(args, "focus", None),
         "n": getattr(args, "n", 0), "lo": getattr(args, "lo", None), "hi": getattr(args, "hi", None),
         "n_texts": len(getattr(args, "texts", []) or [])}
    if args.cmd == "examples":
        e["n"] = args.n
    p = _log_path(u)
    p.parent.mkdir(exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(e) + "\n")


def _read_log(u: Unit) -> list[dict]:
    p = _log_path(u)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def _score(u: Unit, pole: str, texts: list[str], chat: bool) -> list[dict]:
    """Strongest token of each text on the pole (after the skipped positions): % of max,
    rarity score and the token."""
    res = _infer(u, texts, chat)
    out = []
    for toks, vals in zip(res["tokens"], res["values"]):
        v = u.signed(pole, np.array(vals, dtype=np.float32))[u.cfg["skip"]:]
        if not len(v):
            out.append({"pct": float("nan"), "rarity": float("nan"), "token": ""})
            continue
        i = int(np.argmax(v))
        raw = vals[u.cfg["skip"] + i]
        out.append({"pct": float(u.pct(pole, raw)), "rarity": float(u.rarity(pole, raw)),
                    "token": toks[u.cfg["skip"] + i]})
    return out


def cmd_submit(u: Unit, args):
    if args.label not in LABELS:
        sys.exit(f"label must be one of {LABELS}")
    f = u.pilot / "results" / f"{u.uid}.json"
    if f.exists() and args.pole in json.loads(f.read_text()):
        sys.exit(f"the {args.pole} pole of {u.uid} is already submitted; submissions are final")
    log = _read_log(u)
    missing = [name for name, ok in REQUIRED.items() if not ok(log, args.pole)]
    if missing:
        sys.exit(f"not saved: required steps for the {args.pole} pole are missing:\n  - " + "\n  - ".join(missing)
                 + "\nDo these, then submit again.")
    best, near = _score(u, args.pole, [args.best_text, args.near_miss_text], False)
    best_c, near_c = _score(u, args.pole, [args.best_text, args.near_miss_text], True)
    f = u.pilot / "results" / f"{u.uid}.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    res[args.pole] = {"label": args.label, "explanation": args.explanation, "notes": args.notes,
                      "best_text": args.best_text, "best_score": best["pct"], "best_rarity": best["rarity"],
                      "best_token": best["token"], "near_miss_text": args.near_miss_text,
                      "near_miss_score": near["pct"], "near_miss_rarity": near["rarity"], "near_miss_token": near["token"],
                      "best_rarity_chat": best_c["rarity"], "near_miss_rarity_chat": near_c["rarity"],
                      "n_commands": len(log)}
    f.write_text(json.dumps(res, indent=1))
    key = "rarity" if u.scale == "rarity" else "pct"
    print(f"saved {args.pole} pole for {u.uid}. Measured: best text {u.fmt(best[key])} (at {best['token']!r}), "
          f"near miss {u.fmt(near[key])} (at {near['token']!r}).")


def cmd_done(u: Unit, args):
    f = u.pilot / "results" / f"{u.uid}.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    missing = [p for p in ("pos", "neg") if p not in res]
    if missing:
        sys.exit(f"NOT DONE: no submission yet for pole(s): {', '.join(missing)}")
    print(f"done: both poles recorded for {u.uid} ({len(_read_log(u))} commands logged).")


# ---------------------------------------------------------------- server


def serve(args):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import mlx.core as mx

    from .local import LocalModel

    cfg = json.loads((args.pilot / "config.json").read_text())
    key = json.loads(key_path(args.pilot).read_text())
    lm = LocalModel(cfg["model"], [cfg["layer"]], Path(cfg["run"]))
    tok = lm.tokenizer
    # MLX keeps freed buffers for reuse; with a new input shape on almost every request that cache
    # grew without bound (to about 43 GB over a long run). Cap it and clear it after each request.
    mx.set_cache_limit(2 << 30)
    mx.clear_cache()
    print(f"serving {cfg['model']} layer {cfg['layer']} on :{PORT}; peak mem {mx.get_peak_memory() / 1e9:.1f} GB",
          flush=True)

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            texts = [t[:20000] for t in req["texts"][:16]]
            seqs, acts = lm.run_text(texts, chat=req.get("chat", False))
            k = key[req["uid"]]
            vals = [a[:, k["col"]].tolist() for a in acts[k["layer"]]]
            body = json.dumps({"tokens": [[tok.decode([i]) for i in s] for s in seqs], "values": vals}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            mx.clear_cache()
            if (n := getattr(H, "n", 0) + 1) % 200 == 0:
                print(f"{n} requests; active {mx.get_active_memory() / 1e9:.1f} GB, "
                      f"cache {mx.get_cache_memory() / 1e9:.1f} GB, peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
            H.n = n

        def log_message(self, *a):
            pass

    HTTPServer(("127.0.0.1", PORT), H).serve_forever()


def main(argv=None):
    active = Path(".rdirs-pilot")
    default_pilot = Path(os.environ.get("RDIRS_PILOT") or (active.read_text().strip() if active.exists()
                                                           else "runs/qwen3-32b/pilot"))
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--pilot", type=Path, default=argparse.SUPPRESS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=Path, default=default_pilot)
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add = sub.add_parser
    sub.add_parser = lambda name, **kw: _add(name, parents=[common], **kw)
    p = sub.add_parser("prepare")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--corpus-root", type=Path, required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--per-cond", nargs="+", required=True, help="e.g. A=2 B=2")
    p.add_argument("--model", default="mlx-community/Qwen3-32B-8bit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude", type=Path, nargs="*", default=[], help="pilot folders whose units to leave out")
    p.add_argument("--scale", default="rarity", choices=["rarity", "pct"])
    sub.add_parser("serve")
    for name in ("info", "examples", "bands", "search", "run", "submit", "done"):
        p = sub.add_parser(name)
        p.add_argument("uid")
        if name in ("run", "search"):
            p.add_argument("--focus", choices=["pos", "neg"], required=True,
                           help="which pole this call is testing (counts toward that pole's required steps)")
        if name in ("examples", "bands", "submit"):
            p.add_argument("--pole", choices=["pos", "neg"], required=True)
        if name in ("examples", "bands", "search"):
            p.add_argument("--source", choices=["web", "chat", "both"], default="both")
            p.add_argument("--before", type=int, default=40)
            p.add_argument("--after", type=int, default=10)
        if name == "examples":
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--n", type=int, default=10)
        if name == "bands":
            p.add_argument("--lo", type=float, required=True)
            p.add_argument("--hi", type=float, required=True)
            p.add_argument("--n", type=int, default=8)
            p.add_argument("--seed", type=int, default=0)
        if name == "search":
            p.add_argument("regex")
            p.add_argument("--n", type=int, default=10)
            p.add_argument("--seed", type=int, default=0)
        if name == "run":
            p.add_argument("texts", nargs="+")
            p.add_argument("--chat", action="store_true", help="wrap each text as a user turn in the chat template")
            p.add_argument("--mark", type=float, default=None)
        if name == "submit":
            p.add_argument("--label", required=True)
            p.add_argument("--explanation", required=True)
            p.add_argument("--notes", default="")
            p.add_argument("--best-text", required=True,
                           help="your text that should drive this pole highest; the tool runs it and records the score")
            p.add_argument("--near-miss-text", required=True,
                           help="a closely related text that should NOT activate this pole; also scored")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        args.pilot.mkdir(parents=True, exist_ok=True)
        return prepare(args)
    if args.cmd == "serve":
        return serve(args)
    u = Unit(args.pilot, args.uid)
    if args.cmd not in ("submit", "done"):
        if len(_read_log(u)) >= MAX_COMMANDS:
            sys.exit(f"command limit reached ({MAX_COMMANDS} commands for this unit). "
                     f"Submit any pole not yet recorded with what you have, then run done.")
        _log(u, args)
    {"info": cmd_info, "examples": cmd_examples, "bands": cmd_bands, "search": cmd_search,
     "run": cmd_run, "submit": cmd_submit, "done": cmd_done}[args.cmd](u, args)


if __name__ == "__main__":
    main()

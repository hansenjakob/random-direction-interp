"""Scoring stage (orchestrator only; agents never run this): blind writer and judge.

Each scored pole is an investigator's explanation. Tasks carry opaque ids; the mapping from
task id to unit/pole and the judge answers live next to the unblinding key, outside the repo.

  make-writer  -> <pilot>/scoring/writer_task.json
      Per pole: the explanation only. The writer returns 3 blind-max attempts, 5 examples
      and 5 near misses per task (writer_out.json).
  score-writer -> runs every text through the local model; % of the pole's corpus max.
  make-judge   -> <pilot>/scoring/judge_task.json (+ .txt, plain text for the model)
      Per pole: 24 held-out excerpts with one marked token: 6 strong (>=50% of max), 6 medium
      (20-50%), 6 matched negatives (same token string, <5%), 6 random negatives (<5%).
  score-judge  -> AUC of the judge's 0-3 ratings: positives vs all negatives, and vs matched
      negatives only.
  report       -> unblinded table by condition.

Usage:
  python -m rdirs.scoring make-writer --pilot runs/qwen3-32b/pilot
  python -m rdirs.scoring score-writer --pilot runs/qwen3-32b/pilot
  python -m rdirs.scoring make-judge --pilot runs/qwen3-32b/pilot
  python -m rdirs.scoring score-judge --pilot runs/qwen3-32b/pilot
  python -m rdirs.scoring report --pilot runs/qwen3-32b/pilot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .tool import SOURCES, Unit, _infer, key_path

STRONG_PCT = 30.0  # "strong response" threshold for positive controls, as in the post
STRONG_R = 3.0  # rarity version: top 0.1% of corpus tokens on that pole
MEDIAN_R = float(-np.log10(0.5))  # below the median


def _hidden(pilot: Path, name: str) -> Path:
    return key_path(pilot).with_name(key_path(pilot).stem + f"-{name}.json")


def _poles(pilot: Path):
    for f in sorted((pilot / "results").glob("u*.json")):
        res = json.loads(f.read_text())
        for pole in ("pos", "neg"):
            if pole in res:
                yield f.stem, pole, res[pole]


def _task_ids(pilot: Path, rng, prefix: str):
    items = list(_poles(pilot))
    order = rng.permutation(len(items))
    return [(f"{prefix}{i:02d}", items[j]) for i, j in enumerate(order)]


def _render_plain(u: Unit, s: str, g: int, before=40, after=8) -> str:
    tokens, windows, _ = u.corpus(s)
    w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
    ws, wn = int(windows[w, 0]), int(windows[w, 1])
    a, b = max(ws, g - before), min(ws + wn, g + after + 1)
    parts = []
    for t in range(a, b):
        x = u.vocab[int(tokens[t])].replace("\n", "⏎").replace("\t", "⇥")
        parts.append(f"[[{x}]]" if t == g else x)
    return ("…" if a > ws else "") + "".join(parts) + ("…" if b < ws + wn else "")


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


# ---------------------------------------------------------------- writer


def make_writer(args):
    rng = np.random.default_rng(args.seed)
    tasks = _task_ids(args.pilot, rng, "w")
    out = args.pilot / "scoring"
    out.mkdir(exist_ok=True)
    (out / "writer_task.json").write_text(json.dumps(
        [{"task": t, "explanation": r["explanation"]} for t, (_, _, r) in tasks], indent=1, ensure_ascii=False))
    _hidden(args.pilot, "writer").write_text(json.dumps({t: [uid, pole] for t, (uid, pole, _) in tasks}))
    print(f"{len(tasks)} writer tasks -> {out / 'writer_task.json'}")


def score_writer(args):
    m = json.loads(_hidden(args.pilot, "writer").read_text())
    resp = json.loads((args.pilot / "scoring" / f"writer_out{args.wtag}.json").read_text())
    scores = {}
    for task, r in resp.items():
        uid, pole = m[task]
        u = Unit(args.pilot, uid)
        groups = {k: r.get(k, []) for k in ("blind_max", "examples", "near_misses")}
        flat = [t for g in groups.values() for t in g]
        res = _infer(u, flat, False)
        peak = []
        for v in res["values"]:
            v = np.array(v, dtype=np.float32)[u.cfg["skip"]:]
            peak.append(float(v[np.argmax(u.signed(pole, v))]) if len(v) else float("nan"))
        pct = [float(u.pct(pole, x)) for x in peak]
        rar = [float(u.rarity(pole, x)) for x in peak]
        i, sc = 0, {}
        for k, g in groups.items():
            sc[k] = pct[i : i + len(g)]
            sc[k + "_r"] = rar[i : i + len(g)]
            i += len(g)
        frac = lambda xs, t: float(np.mean(np.array(xs) >= t)) if xs else float("nan")
        scores[task] = {"uid": uid, "pole": pole, **sc,
                        "blind_max_best": max(sc["blind_max"]) if sc["blind_max"] else float("nan"),
                        "blind_max_best_r": max(sc["blind_max_r"]) if sc["blind_max_r"] else float("nan"),
                        "examples_strong": frac(sc["examples"], STRONG_PCT),
                        "near_misses_strong": frac(sc["near_misses"], STRONG_PCT),
                        "examples_strong_r": frac(sc["examples_r"], STRONG_R),
                        "near_misses_strong_r": frac(sc["near_misses_r"], STRONG_R)}
        v = scores[task]
        print(f"{task}: blind max {v['blind_max_best']:.0f}% / r{v['blind_max_best_r']:.1f}; examples strong "
              f"{v['examples_strong']:.0%} / {v['examples_strong_r']:.0%} (r>=3); near misses strong "
              f"{v['near_misses_strong']:.0%} / {v['near_misses_strong_r']:.0%}")
    (args.pilot / "scoring" / f"writer_scores{args.wtag}.json").write_text(json.dumps(scores, indent=1))


# ---------------------------------------------------------------- judge


def _heldout_items(u: Unit, pole: str, rng, n=6, bands="pct"):
    if bands == "rarity":
        return _heldout_items_rarity(u, pole, rng, n)
    strong, medium, matched, rand = [], [], [], []
    for s in SOURCES:
        d = u.d[s]
        tokens, windows, meta = u.corpus(s)
        v, i = (d["top_v"], d["top_i"]) if pole == "pos" else (d["bot_v"], d["bot_i"])
        for val, g in zip(v, i):
            if g < 0:
                continue
            w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
            if windows[w, 4] and u.pct(pole, val) >= 50 and g - windows[w, 0] >= u.cfg["skip"]:
                strong.append((s, int(g), float(u.pct(pole, val))))
        p = u.pct(pole, d["trace"].astype(np.float32))
        ok = (meta["inpos"] >= u.cfg["skip"]) & meta["heldout"]
        med = np.flatnonzero(ok & (p >= 20) & (p < 50))
        medium += [(s, int(g), float(p[g])) for g in rng.choice(med, min(n, len(med)), replace=False)]
        low = ok & (np.abs(p) < 5)
        rnd = np.flatnonzero(low)
        rand += [(s, int(g), float(p[g])) for g in rng.choice(rnd, min(n, len(rnd)), replace=False)]
    rng.shuffle(strong)
    rng.shuffle(medium)
    strong, medium = strong[:n], medium[:n]
    # matched negatives: same token id as a positive item, low activation, held-out prefix
    for s, g, _ in strong + medium:
        tokens, windows, meta = u.corpus(s)
        tid = int(tokens[g])
        d = u.d[s]
        T = len(d["trace"])
        p = u.pct(pole, d["trace"].astype(np.float32))
        cand = np.flatnonzero((np.asarray(tokens[:T]) == tid) & (meta["inpos"] >= u.cfg["skip"]) & meta["heldout"]
                              & (np.abs(p) < 5))
        if len(cand):
            c = int(rng.choice(cand))
            if all(c != m[1] for m in matched):
                matched.append((s, c, float(p[c])))
        if len(matched) >= n:
            break
    rng.shuffle(rand)
    return {"strong": strong, "medium": medium, "matched": matched, "random": rand[:n]}


def _heldout_items_rarity(u: Unit, pole: str, rng, n=6):
    """Rarity-matched bands from the held-out dense prefix: strong r>=4 (top 0.01%), medium
    3<=r<4 (top 0.1%-0.01%), negatives below the pole's median; matched negatives share the
    token id of a positive item."""
    cand = {"strong": [], "medium": [], "random": []}
    low_by_src = {}
    for s in SOURCES:
        tokens, windows, meta = u.corpus(s)
        d = u.d[s]
        r = u.rarity(pole, d["trace"].astype(np.float32))
        ok = (meta["inpos"] >= u.cfg["skip"]) & meta["heldout"]
        for c, m in (("strong", r >= 4), ("medium", (r >= 3) & (r < 4)), ("random", r < MEDIAN_R)):
            idx = np.flatnonzero(ok & m)
            cand[c] += [(s, int(g), float(r[g])) for g in rng.choice(idx, min(4 * n, len(idx)), replace=False)]
        low_by_src[s] = ok & (r < MEDIAN_R)
    out = {}
    for c in cand:
        rng.shuffle(cand[c])
        out[c] = cand[c][:n]
    matched = []
    for s, g, _ in out["strong"] + out["medium"]:
        tokens, _, _ = u.corpus(s)
        T = len(u.d[s]["trace"])
        tid = int(tokens[g])
        idx = np.flatnonzero((np.asarray(tokens[:T]) == tid) & low_by_src[s])
        if len(idx):
            c = int(rng.choice(idx))
            if all(c != m[1] for m in matched):
                matched.append((s, c, float(u.rarity(pole, u.d[s]["trace"][c]))))
        if len(matched) >= n:
            break
    out["matched"] = matched
    return out


def _top_heldout(u: Unit, pole: str, n: int) -> list[tuple]:
    """The pole's highest activations in held-out documents (from the full-corpus top tails, which
    the investigator never sees), at most one per document: [(source, global_pos, rarity)]."""
    best = {}
    for s in SOURCES:
        d = u.d[s]
        tokens, windows, _ = u.corpus(s)
        v, i = (d["top_v"], d["top_i"]) if pole == "pos" else (d["bot_v"], d["bot_i"])
        for val, g in zip(v, i):
            if g < 0:
                continue
            w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
            if windows[w, 4] and g - windows[w, 0] >= u.cfg["skip"]:
                r = float(u.rarity(pole, val))
                if (s, w) not in best or r > best[(s, w)][2]:
                    best[(s, w)] = (s, int(g), r)
    return sorted(best.values(), key=lambda t: -t[2])[:n]


def _span_ok(u: Unit, s: str, a: int, span: int) -> bool:
    """Span [a, a+span) lies inside one document, after the skipped first positions."""
    _, windows, _ = u.corpus(s)
    w = int(np.searchsorted(windows[:, 0], a, side="right") - 1)
    ws, wn = int(windows[w, 0]), int(windows[w, 1])
    return a - ws >= u.cfg["skip"] and a + span <= ws + wn


def _heldout_spans(u: Unit, pole: str, rng, n=6, n_top=0, span=16) -> dict:
    """Span-level judge items from held-out documents: [(source, span_start, span_max_rarity)].
    Bands by the strongest token in the span: top (highest held-out activations), strong r>=4,
    medium 3<=r<4; negatives are spans whose maximum is below the median span maximum, and matched
    negatives are such low spans containing a positive span's peak token."""
    cand = {"strong": [], "medium": [], "random": []}
    low_spans = {}
    for s in SOURCES:
        tokens, windows, meta = u.corpus(s)
        r = u.rarity(pole, u.d[s]["trace"].astype(np.float32))
        T = len(r)
        ok = (meta["inpos"] >= u.cfg["skip"]) & meta["heldout"]
        inpos = meta["inpos"]
        starts = np.arange(T - span + 1)
        valid = ok[: T - span + 1] & (inpos[span - 1:] == inpos[: T - span + 1] + span - 1)
        wmax = np.lib.stride_tricks.sliding_window_view(r, span).max(axis=1)
        thr = float(np.median(wmax[valid]))
        low = valid & (wmax < thr)
        low_spans[s] = (low, wmax)
        for c, lo, hi in (("strong", 4.0, np.inf), ("medium", 3.0, 4.0)):
            peaks = np.flatnonzero(ok & (r >= lo) & (r < hi))
            got = 0
            for g in rng.choice(peaks, min(20 * n, len(peaks)), replace=False):
                a = int(g) - int(rng.integers(span))  # peak lands at a random position in the span
                if 0 <= a < len(valid) and valid[a] and lo <= wmax[a] < hi:
                    cand[c].append((s, a, float(wmax[a])))
                    got += 1
                if got >= 4 * n:
                    break
        idx = np.flatnonzero(low)
        cand["random"] += [(s, int(a), float(wmax[a])) for a in rng.choice(idx, min(4 * n, len(idx)), replace=False)]
    out = {}
    if n_top:
        top = []
        for s, g, rv in _top_heldout(u, pole, 3 * n_top):
            a = g - int(rng.integers(span))
            if _span_ok(u, s, a, span):
                top.append((s, a, rv))
        out["top"] = top[:n_top]
    for c in ("strong", "medium", "random"):
        rng.shuffle(cand[c])
        keep = []
        for it in cand[c]:  # no two items from overlapping spans
            if not any(it[0] == k[0] and abs(it[1] - k[1]) < span for k in keep):
                keep.append(it)
            if len(keep) == n:
                break
        out[c] = keep
    matched = []
    for s, a, _ in out.get("top", []) + out["strong"] + out["medium"]:
        if s not in low_spans:
            continue
        tokens, _, _ = u.corpus(s)
        low, wmax = low_spans[s]
        T = len(u.d[s]["trace"])
        seg = np.asarray(tokens[a: a + span])
        if a + span <= T:
            r = u.rarity(pole, u.d[s]["trace"][a: a + span].astype(np.float32))
            tid = int(seg[int(np.argmax(r))])
        else:  # top item beyond the dense prefix: its peak is the span's top-tail token
            continue
        occ = np.flatnonzero(np.asarray(tokens[:T]) == tid)
        rng.shuffle(occ)
        for q in occ[:2000]:
            b = int(q) - int(rng.integers(span))
            if 0 <= b < len(low) and low[b] and all(not (m[0] == s and abs(m[1] - b) < span) for m in matched):
                matched.append((s, b, float(wmax[b])))
                break
        if len(matched) >= n:
            break
    out["matched"] = matched
    return out


def _span_stats(u: Unit, pole: str, s: str, span: int):
    """Held-out span starts that lie in one document, each span's max rarity, and the median of
    those maxima (span negatives must fall below it)."""
    tokens, windows, meta = u.corpus(s)
    r = u.rarity(pole, u.d[s]["trace"].astype(np.float32))
    T = len(r)
    ok = (meta["inpos"] >= u.cfg["skip"]) & meta["heldout"]
    valid = ok[: T - span + 1] & (meta["inpos"][span - 1:] == meta["inpos"][: T - span + 1] + span - 1)
    wmax = np.lib.stride_tricks.sliding_window_view(r, span).max(axis=1)
    return valid, wmax, float(np.median(wmax[valid]))


def _pair_spans(u: Unit, pole: str, rng, cats: dict, span=16) -> dict:
    """Span items paired with token items: each span contains its token item's exact position.
    Positives: the peak token at a random position in the span. Negatives: an offset whose span
    maximum is below the median span maximum; if none works, a fresh low span with the same token
    (matched) or any low span (random), flagged paired=False.
    Returns {cat: [(source, span_start, span_max_or_None, token_pos, paired)]}."""
    stats = {s: _span_stats(u, pole, s, span) for s in SOURCES}
    out = {}
    for c, items in cats.items():
        neg = c in ("matched", "random")
        lst = []
        for s, g, _ in items:
            valid, wmax, thr = stats[s]
            offs = rng.permutation(span)
            hit = None
            for o in offs:
                a = g - int(o)
                if neg:
                    if 0 <= a < len(valid) and valid[a] and wmax[a] < thr:
                        hit = (s, a, float(wmax[a]), g, True)
                elif 0 <= a < len(valid) and valid[a]:
                    hit = (s, a, float(wmax[a]), g, True)
                elif a >= len(valid) and _span_ok(u, s, a, span):  # top item beyond the dense prefix
                    hit = (s, a, None, g, True)
                if hit:
                    break
            if hit is None and neg:
                tokens, _, _ = u.corpus(s)
                low = np.flatnonzero(valid & (wmax < thr))
                if c == "matched":
                    tid = int(tokens[g])
                    occ = np.flatnonzero(np.asarray(tokens[: len(u.d[s]["trace"])]) == tid)
                    starts = [int(q) - int(o) for q in rng.permutation(occ)[:500] for o in rng.permutation(span)[:4]]
                    low_set = set(low.tolist())
                    starts = [a for a in starts if a in low_set]
                    if starts:
                        hit = (s, starts[0], float(wmax[starts[0]]), g, False)
                if hit is None and len(low):
                    a = int(rng.choice(low))
                    hit = (s, a, float(wmax[a]), g, False)
            if hit is not None:
                lst.append(hit)
        out[c] = lst
    return out


def _render_span(u: Unit, s: str, a: int, span=16, before=28, after=5) -> str:
    """The same ~49-token excerpt as the token-level judge, with a span marked [[ ... ]]."""
    tokens, windows, _ = u.corpus(s)
    w = int(np.searchsorted(windows[:, 0], a, side="right") - 1)
    ws, wn = int(windows[w, 0]), int(windows[w, 1])
    lo, hi = max(ws, a - before), min(ws + wn, a + span + after)
    tok = lambda t: u.vocab[int(tokens[t])].replace("\n", "⏎").replace("\t", "⇥")
    body = ("…" if lo > ws else "") + "".join(tok(t) for t in range(lo, a)) + "[["
    body += "".join(tok(t) for t in range(a, a + span)) + "]]"
    return body + "".join(tok(t) for t in range(a + span, hi)) + ("…" if hi < ws + wn else "")


def format_judge_task(task: dict) -> str:
    """Plain-text rendering of one judge task (explanation + numbered excerpts), for a model to read."""
    lines = [f"=== Task {task['task']} ===", f"Explanation: {task['explanation']}", "", "Excerpts:"]
    lines += [f"{it['id']}: {it['text']}" for it in task["items"]]
    return "\n".join(lines)


def _write_judge(args, tag: str, public: list, answers: dict) -> None:
    out = args.pilot / "scoring"
    out.mkdir(exist_ok=True)
    (out / f"judge_task{tag}.json").write_text(json.dumps(public, indent=1, ensure_ascii=False))
    (out / f"judge_task{tag}.txt").write_text("\n\n".join(format_judge_task(t) for t in public) + "\n")
    _hidden(args.pilot, "judge" + tag).write_text(json.dumps(answers))
    print(f"{len(public)} judge tasks -> {out / f'judge_task{tag}.json'} (+ .txt)")


def make_judge(args):
    """--level token|span: one task set under --tag. --level pair: a token set (tag + "_tok") and a
    span set (tag + "_span") built on the same corpus positions; answers record source/position
    so items can be matched across the two."""
    rng = np.random.default_rng(args.seed)
    tasks = _task_ids(args.pilot, rng, "j")
    levels = ("tok", "span") if args.level == "pair" else (args.level,)
    public = {lv: [] for lv in levels}
    answers = {lv: {} for lv in levels}
    for t, (uid, pole, r) in tasks:
        u = Unit(args.pilot, uid)
        sets = {}
        if args.level == "span":
            cats = _heldout_spans(u, pole, rng, n=args.n, n_top=args.top)
            sets["span"] = {c: [(s, a, v, None, None) for s, a, v in lst] for c, lst in cats.items()}
        else:
            cats = _heldout_items(u, pole, rng, n=args.n, bands=args.bands)
            if args.top:
                cats = {"top": _top_heldout(u, pole, args.top), **cats}
            key = "tok" if args.level == "pair" else "token"
            sets[key] = {c: [(s, g, v, g, None) for s, g, v in lst] for c, lst in cats.items()}
            if args.level == "pair":
                sets["span"] = _pair_spans(u, pole, rng, cats)
        for lv, cats in sets.items():
            render = (lambda s, a: _render_span(u, s, a)) if lv == "span" else (lambda s, g: _render_plain(u, s, g))
            items = [(c, it) for c, lst in cats.items() for it in lst]
            order = rng.permutation(len(items))
            pub, ans = [], {}
            for k, j in enumerate(order):
                c, (s, a, v, g, paired) = items[j]
                iid = f"{t}-{k:02d}"
                pub.append({"id": iid, "text": render(s, a)})
                ans[iid] = {"cat": c, "pct": v, "src": s, "start": int(a),
                            **({"token": int(g)} if g is not None else {}),
                            **({"paired": paired} if paired is not None else {})}
            public[lv].append({"task": t, "explanation": r["explanation"], "items": pub})
            answers[lv][t] = {"uid": uid, "pole": pole, "bands": args.bands, "level": lv, "items": ans}
            print(f"{t} {lv}: " + ", ".join(f"{c} {len(v)}" for c, v in cats.items()))
    for lv in levels:
        _write_judge(args, args.tag + (f"_{lv}" if args.level == "pair" else ""), public[lv], answers[lv])


def score_judge(args):
    answers = json.loads(_hidden(args.pilot, "judge" + args.tag).read_text())
    preds = json.loads((args.pilot / "scoring" / f"judge_out{args.tag}{args.jtag}.json").read_text())
    scores = {}
    for t, a in answers.items():
        pr = preds.get(t, {})
        rows = [(a["items"][i]["cat"], float(pr[i])) for i in a["items"] if i in pr]
        r = {c: np.array([x for cc, x in rows if cc == c]) for c in ("top", "strong", "medium", "matched", "random")}
        pos = np.concatenate([r["top"], r["strong"], r["medium"]])
        neg = np.concatenate([r["matched"], r["random"]])
        scores[t] = {"uid": a["uid"], "pole": a["pole"], "n_rated": len(rows), "n_items": len(a["items"]),
                     "auc_all": _auc(pos, neg), "auc_matched": _auc(pos, r["matched"]),
                     "auc_strong_vs_neg": _auc(r["strong"], neg), "auc_top_vs_neg": _auc(r["top"], neg),
                     "mean_rating": {c: float(v.mean()) if len(v) else float("nan") for c, v in r.items()}}
        print(f"{t}: AUC all {scores[t]['auc_all']:.2f}, vs matched {scores[t]['auc_matched']:.2f} "
              f"({len(rows)}/{len(a['items'])} rated)")
    (args.pilot / "scoring" / f"judge_scores{args.tag}{args.jtag}.json").write_text(json.dumps(scores, indent=1))


# ---------------------------------------------------------------- report


def report(args):
    key = json.loads(key_path(args.pilot).read_text())
    sd = args.pilot / "scoring"
    wf = sd / f"writer_scores{args.wtag}.json"
    w = json.loads(wf.read_text()) if wf.exists() else {}
    jf = sd / f"judge_scores{args.tag}{args.jtag}.json"
    j = json.loads(jf.read_text()) if jf.exists() else {}
    by_pole = {}
    for v in w.values():
        by_pole.setdefault((v["uid"], v["pole"]), {}).update(
            blind=v["blind_max_best"], ex=v["examples_strong"], nm=v["near_misses_strong"],
            blind_r=v.get("blind_max_best_r", np.nan), ex_r=v.get("examples_strong_r", np.nan),
            nm_r=v.get("near_misses_strong_r", np.nan))
    for v in j.values():
        by_pole.setdefault((v["uid"], v["pole"]), {}).update(auc=v["auc_all"], aucm=v["auc_matched"])
    labels = {(uid, pole): r["label"] for uid, pole, r in _poles(args.pilot)}
    order = ["A", "A_ref", "B", "B_white", "B_raw", "C", "D", "E", "A_gate", "A_up"]
    rows = sorted(by_pole.items(), key=lambda kv: (order.index(key[kv[0][0]]["cond"]), kv[0]))
    print(f"{'cond':6s} {'unit':6s} {'pole':4s} {'label':18s} {'bmax%':>6s} {'bmax_r':>6s} {'ex30%':>6s} {'ex_r3':>6s} "
          f"{'nm30%':>6s} {'nm_r3':>6s} {'AUC':>5s} {'AUCm':>5s}")
    agg = {}
    for (uid, pole), m in rows:
        c = key[uid]["cond"]
        g = lambda k: m.get(k, np.nan)
        print(f"{c:6s} {uid:6s} {pole:4s} {labels.get((uid, pole), '?'):18s} {g('blind'):6.0f} {g('blind_r'):6.1f} "
              f"{g('ex'):6.0%} {g('ex_r'):6.0%} {g('nm'):6.0%} {g('nm_r'):6.0%} {g('auc'):5.2f} {g('aucm'):5.2f}")
        agg.setdefault(c, []).append(m)
    print("\nmedians by condition:")
    for c, ms in agg.items():
        med = lambda k: np.nanmedian([m.get(k, np.nan) for m in ms])
        onejob = np.mean([labels.get(key_uid_pole, "") == "one job" for key_uid_pole in
                          [(uid, pole) for (uid, pole), _ in rows if key[uid]["cond"] == c]])
        print(f"  {c:6s} n={len(ms):2d}  one job {onejob:.0%}  blind max {med('blind'):.0f}% / r{med('blind_r'):.1f}  "
              f"examples strong {med('ex'):.0%} / {med('ex_r'):.0%}  near misses strong {med('nm'):.0%} / {med('nm_r'):.0%}  "
              f"AUC {med('auc'):.2f}  AUC vs matched {med('aucm'):.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make-writer", "score-writer", "make-judge", "score-judge", "report"])
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bands", choices=["pct", "rarity"], default="rarity", help="judge item bands (make-judge)")
    ap.add_argument("--level", choices=["token", "span", "pair"], default="token",
                    help="make-judge: rate one marked token, the strongest point in a marked 16-token span, "
                         "or both on the same corpus positions (pair: writes TAG_tok and TAG_span)")
    ap.add_argument("--n", type=int, default=6, help="make-judge: items per band (strong, medium, matched, random)")
    ap.add_argument("--top", type=int, default=0,
                    help="make-judge: add N 'top' items, the pole's highest activations in held-out documents")
    ap.add_argument("--tag", default="", help="suffix for judge task/answer/score files, to keep variants apart")
    ap.add_argument("--jtag", default="", help="extra suffix for judge outputs/scores only (e.g. a judge model)")
    ap.add_argument("--wtag", default="", help="suffix for writer output/score files (e.g. a writer model)")
    args = ap.parse_args(argv)
    {"make-writer": make_writer, "score-writer": score_writer, "make-judge": make_judge,
     "score-judge": score_judge, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()

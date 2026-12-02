"""Per-condition summary of a scored run (orchestrator only: reads the blinding key).

For each judge variant: per-pole AUC (positives = top+strong+medium vs matched+random
negatives), AUC vs matched negatives, per-band AUC vs all negatives, precision/recall at
rating >= 2, plus investigator label shares. Means over poles; +- is the standard error.

  uv run python -m rdirs.summary --pilot runs/qwen3-32b/full_L28 [--tags _p_tok _p_span] [--jtag _hapi]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .scoring import _hidden
from .tool import key_path

ORDER = ["A", "A_ref", "A_gate", "A_up", "E", "C", "D", "B", "B_white", "B_raw"]
NAMES = {"A": "real neuron", "A_ref": "gallery neuron", "A_gate": "gate pre-act", "A_up": "up pre-act",
         "E": "shuffled weights", "C": "random SwiGLU", "D": "random in neuron space", "B": "random direction",
         "B_white": "whitened random dir", "B_raw": "random dir, raw resid"}
LABEL = {"two related": "multiple related", "several unrelated": "multiple unrelated", "not understood": "no clear pattern"}
POS, NEG = ("top", "strong", "medium"), ("matched", "random")


def _auc(p, n) -> float:
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return float("nan")
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def pole_metrics(pilot: Path, tag: str, jtag: str) -> list[dict]:
    H = json.loads(_hidden(pilot, "judge" + tag).read_text())
    O = json.loads((pilot / "scoring" / f"judge_out{tag}{jtag}.json").read_text())
    rows = []
    for t, a in H.items():
        r = {c: [] for c in POS + NEG}
        for iid, h in a["items"].items():
            if iid in O.get(t, {}):
                r[h["cat"]].append(O[t][iid])
        pos, neg = sum((r[c] for c in POS), []), sum((r[c] for c in NEG), [])
        tp, fp = sum(x >= 2 for x in pos), sum(x >= 2 for x in neg)
        rows.append({"uid": a["uid"], "pole": a["pole"], "auc": _auc(pos, neg), "auc_m": _auc(pos, r["matched"]),
                     **{f"auc_{c}": _auc(r[c], neg) for c in POS},
                     "prec2": tp / (tp + fp) if tp + fp else float("nan"), "rec2": tp / len(pos) if pos else float("nan")})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--tags", nargs="+", default=["_p_tok", "_p_span"])
    ap.add_argument("--jtag", default="_hapi")
    args = ap.parse_args(argv)
    key = json.loads(key_path(args.pilot).read_text())
    conds = [c for c in ORDER if any(v["cond"] == c for v in key.values())]
    ms = lambda v: (np.nanmean(v), np.nanstd(v, ddof=1) / np.sqrt(np.sum(~np.isnan(v))) if len(v) > 1 else np.nan)
    for tag in args.tags:
        rows = pole_metrics(args.pilot, tag, args.jtag)
        print(f"\n{args.pilot.name}  judge {tag}{args.jtag}  ({len(rows)} poles)")
        print(f"{'condition':24s} {'n':>3s}  {'AUC':>11s}  {'vs matched':>10s}  {'top':>5s} {'strong':>6s} {'medium':>6s}  {'P@2':>5s} {'R@2':>5s}")
        for c in conds:
            sel = [r for r in rows if key[r["uid"]]["cond"] == c]
            g = lambda k: np.array([r[k] for r in sel], float)
            m, se = ms(g("auc"))
            print(f"{NAMES[c]:24s} {len(sel):3d}  {m:.2f} ±{se:.2f}  {np.nanmean(g('auc_m')):10.2f}  "
                  f"{np.nanmean(g('auc_top')):5.2f} {np.nanmean(g('auc_strong')):6.2f} {np.nanmean(g('auc_medium')):6.2f}  "
                  f"{np.nanmean(g('prec2')):5.2f} {np.nanmean(g('rec2')):5.2f}")
    print(f"\ninvestigator labels ({args.pilot.name})")
    labs = {c: Counter() for c in conds}
    for f in (args.pilot / "results").glob("u*.json"):
        res = json.loads(f.read_text())
        for pole in ("pos", "neg"):
            if pole in res:
                labs[key[f.stem]["cond"]][LABEL.get(res[pole]["label"], res[pole]["label"])] += 1
    names = ["one job", "multiple related", "multiple unrelated", "no clear pattern"]
    print(f"{'condition':24s} " + " ".join(f"{n:>18s}" for n in names))
    for c in conds:
        tot = sum(labs[c].values())
        print(f"{NAMES[c]:24s} " + " ".join(f"{labs[c][n] / tot:18.0%}" for n in names))


if __name__ == "__main__":
    main()

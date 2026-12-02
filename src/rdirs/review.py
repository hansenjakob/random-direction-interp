"""Build the unit review page: a self-contained HTML file with, per unit and pole, the top examples
and random samples from rarity bands (per-token rarity shading), every investigator round's
explanation with its judge AUC, and the held-out judge items with each round's ratings.
Conditions are included but hidden behind a toggle on the page.

  uv run python -m rdirs.review --pilot runs/qwen3-32b/pilot_r --html review.html

Rounds default to the L28 pilot rounds (DEFAULT_ROUNDS); override with repeated
--round "NAME=PILOT:JTAG:JUDGE", e.g. --round "Haiku 4=runs/qwen3-32b/pilot_h4:_hapi:Haiku API".
A round needs <pilot>/results/; judge AUCs and ratings are added when
<pilot>/scoring/judge_scores_r{JTAG}.json and judge_out_r{JTAG}.json exist.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .scoring import _hidden
from .tool import SOURCES, Unit, _explain_tops, key_path

BANDS = [(5, 6), (4, 5), (3, 4), (2, 3)]
TEMPLATE = Path(__file__).with_name("review_template.html")
R = "runs/qwen3-32b"
DEFAULT_ROUNDS = [  # (name, pilot, judge tag, judge name); all judged by the Haiku API judge
    ("Opus · % of max", f"{R}/pilot", "_hapi", "Haiku API"),
    ("Opus", f"{R}/pilot_r", "_hapi", "Haiku API"),
    ("Sonnet", f"{R}/pilot_sonnet", "_hapi", "Haiku API"),
    ("Haiku 1", f"{R}/pilot_haiku", "_hapi", "Haiku API"),
    ("Haiku 2", f"{R}/pilot_haiku2", "_hapi", "Haiku API"),
    ("Haiku 3", f"{R}/pilot_haiku3", "_hapi", "Haiku API"),
    ("Haiku · claude -p", f"{R}/pilot_cli", "_hapi", "Haiku API"),
]


def _clean(x):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(x, np.integer):
        return int(x)
    return x


def _snippet(u: Unit, s: str, g: int, pole: str, before: int, after: int) -> dict:
    tokens, windows, _ = u.corpus(s)
    w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
    ws, wn = int(windows[w, 0]), int(windows[w, 1])
    a, b = max(ws, g - before), min(ws + wn, g + after + 1)
    vals = u.values(s, a, b)
    r = np.where(np.isnan(vals), np.nan, u.rarity(pole, np.nan_to_num(vals)))
    skip = u.cfg["skip"]
    toks = [str(u.vocab[int(tokens[t])]) for t in range(a, b)]
    rr = [None if (np.isnan(x) or t - ws < skip) else round(float(x), 1) for t, x in zip(range(a, b), r)]
    return {"src": s, "peak": g - a, "r": rr, "toks": toks, "cut_left": a > ws, "cut_right": b < ws + wn}


def _load_rounds(rounds) -> list[dict]:
    out = []
    for name, pilot, jtag, judge in rounds:
        p = Path(pilot)
        if not (p / "results").is_dir():
            print(f"skipping round {name!r}: no {p / 'results'}")
            continue
        sd = p / "scoring"
        js = sd / f"judge_scores_r{jtag}.json"
        jo = sd / f"judge_out_r{jtag}.json"
        scores = json.loads(js.read_text()) if js.exists() else {}
        ratings = json.loads(jo.read_text()) if jo.exists() else {}
        by_pole = {(v["uid"], v["pole"]): (t, v) for t, v in scores.items()}
        out.append({"name": name, "pilot": p, "judge": judge, "by_pole": by_pole, "ratings": ratings})
    return out


def _judge_items(pilot: Path) -> dict:
    """(uid, pole) -> list of {id, text, cat, r} from the pilot's rarity judge task and hidden answers."""
    tasks = {t["task"]: t for t in json.loads((pilot / "scoring" / "judge_task_r.json").read_text())}
    ans = json.loads(_hidden(pilot, "judge_r").read_text())
    out = {}
    for t, a in ans.items():
        items = []
        for it in tasks[t]["items"]:
            h = a["items"][it["id"]]
            items.append({"id": it["id"][len(t) + 1:], "text": it["text"].replace("⟦", "[[").replace("⟧", "]]"),
                          "cat": h["cat"], "r": round(float(h["pct"]), 1)})
        out[(a["uid"], a["pole"])] = items
    return out


def build(pilot: Path, rounds, n_top=20, n_band=6, before=32, after=10, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    key = json.loads(key_path(pilot).read_text())
    cfg = json.loads((pilot / "config.json").read_text())
    run = Path(cfg["run"])
    diag = {}
    f = run / "fineweb" / f"diagnostics_L{cfg['layer']}.csv"
    if f.exists():
        for row in csv.DictReader(open(f)):
            diag[int(row["col"])] = row
    rounds = _load_rounds(rounds)
    jitems = _judge_items(pilot)
    units = []
    for uid in sorted(key):
        u = Unit(pilot, uid)
        k = key[uid]
        poles = {}
        for pole in ("pos", "neg"):
            tops = [(s, v, g) for s in SOURCES for v, g in _explain_tops(u, s, pole)]
            tops.sort(key=lambda t: -u.pct(pole, t[1]))
            top = []
            for s, v, g in tops[:n_top]:
                sn = _snippet(u, s, g, pole, before, after)
                sn["rpeak"] = round(float(u.rarity(pole, v)), 1)
                top.append(sn)
            bands = []
            for lo, hi in BANDS:
                cand = []
                for s in SOURCES:
                    meta = u.corpus(s)[2]
                    r = u.rarity(pole, u.d[s]["trace"].astype(np.float32))
                    ok = (meta["inpos"] >= u.cfg["skip"]) & ~meta["heldout"]
                    idx = np.flatnonzero(ok & (r >= lo) & (r < hi))
                    cand += [(s, int(g), float(r[g])) for g in rng.choice(idx, min(n_band, len(idx)), replace=False)]
                rng.shuffle(cand)
                items = []
                for s, g, rv in cand[:n_band]:
                    sn = _snippet(u, s, g, pole, before, after)
                    sn["rpeak"] = round(rv, 1)
                    items.append(sn)
                bands.append({"lo": lo, "hi": hi, "items": items})
            rinfo = []
            judge = [dict(it, ratings={}) for it in jitems.get((uid, pole), [])]
            for rd in rounds:
                f = rd["pilot"] / "results" / f"{uid}.json"
                res = json.loads(f.read_text()).get(pole, {}) if f.exists() else {}
                t, sc = rd["by_pole"].get((uid, pole), (None, {}))
                rinfo.append({"name": rd["name"], "judge": rd["judge"], "label": res.get("label"),
                              "explanation": res.get("explanation"), "best_text": res.get("best_text"),
                              "best_r": res.get("best_rarity"), "near_text": res.get("near_miss_text"),
                              "near_r": res.get("near_miss_rarity"), "auc": sc.get("auc_all"),
                              "auc_m": sc.get("auc_matched")})
                rt = rd["ratings"].get(t, {}) if t else {}
                for it in judge:
                    v = rt.get(f"{t}-{it['id']}")
                    if v is not None:
                        it["ratings"][rd["name"]] = v
            poles[pole] = {"top": top, "bands": bands, "rounds": rinfo, "judge": judge}
        d = diag.get(k["col"], {})
        units.append({
            "uid": uid,
            "hidden": {"cond": k["cond"], "neuron": k.get("neuron"), "layer": k["layer"],
                       "kurtosis": float(d["kurtosis"]) if d else None},
            "frac_pos": {s: float(u.d[s]["n_pos"] / u.d[s]["count"]) for s in SOURCES},
            "poles": poles,
        })
    return _clean({"layer": cfg["layer"], "model": "Qwen3-32B", "rounds": [r["name"] for r in rounds],
                   "units": units})


def write_html(data: dict, out: Path) -> None:
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    js = js.replace("</", "<\\/").replace("�", "\\ufffd")  # safe inside <script>; no raw U+FFFD
    page = TEMPLATE.read_text()
    assert page.count("__DATA__") == 1
    out.write_text(page.replace("__DATA__", js))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=Path, default=Path(f"{R}/pilot_r"),
                    help="pilot whose unit data, key and judge items are used")
    ap.add_argument("--round", action="append", default=None, help='"NAME=PILOT:JTAG:JUDGE" (repeatable)')
    ap.add_argument("--html", type=Path, default=Path("review.html"))
    ap.add_argument("--json", type=Path, default=None, help="also write the raw data")
    args = ap.parse_args(argv)
    rounds = DEFAULT_ROUNDS
    if args.round:
        rounds = []
        for s in args.round:
            name, rest = s.split("=", 1)
            pilot, jtag, judge = (rest.split(":") + ["", ""])[:3]
            rounds.append((name, pilot, jtag, judge or "judge"))
    data = build(args.pilot, rounds)
    write_html(data, args.html)
    if args.json:
        args.json.write_text(json.dumps(data, ensure_ascii=False))
    print(f"{len(data['units'])} units, {len(data['rounds'])} rounds -> {args.html} "
          f"({args.html.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

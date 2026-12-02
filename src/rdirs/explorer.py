"""Build the unit explorer for scored runs: an index of every unit (inline in the page) plus
per-unit detail shards loaded on demand (top examples and rarity-band samples with per-token
rarity, investigator explanations and tests, every judge item with both judges' ratings, and
the blind writer's texts with their measured rarity).

Reads the blinding keys (orchestrator only).

  uv run python -m rdirs.explorer runs/qwen3-32b/{full,rest}_L{28,41,55} --out runs/qwen3-32b/explorer
  uv run python -m rdirs.explorer --out runs/qwen3-32b/explorer --site site/   # static copy for GitHub Pages etc.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .review import _clean, _snippet
from .scoring import _hidden
from .summary import LABEL, NEG, POS, _auc
from .tool import SOURCES, Unit, _explain_tops, key_path

TEMPLATE = Path(__file__).with_name("explorer_template.html")
BANDS = [(5, 6, 3), (4, 5, 3), (3, 4, 3), (2, 3, 2)]  # (lo, hi, samples)
N_TOP, BEFORE, AFTER, SHARD = 10, 24, 8, 24
JUDGES = ("_p_tok", "_p_span")
JTAG, WTAG = "_hapi", "_hapi"
LINKED = ("A", "A_gate", "A_up")  # a neuron, its gate and its value pre-activation share a neuron index
EXCLUDE = {"E"}  # conditions run but left out of the writeup, so not shown


def _r1(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


def _pilot_tables(pilot: Path):
    """Per (uid, pole): judge items with ratings and AUCs, writer texts with rarity."""
    sd = pilot / "scoring"
    judge = {}
    for tag in JUDGES:
        H = json.loads(_hidden(pilot, "judge" + tag).read_text())
        T = {t["task"]: t for t in json.loads((sd / f"judge_task{tag}.json").read_text())}
        O = json.loads((sd / f"judge_out{tag}{JTAG}.json").read_text())
        for t, a in H.items():
            j = judge.setdefault((a["uid"], a["pole"]), {"items": {}, "auc": {}})
            r = {c: [] for c in POS + NEG}
            texts = {it["id"]: it["text"] for it in T[t]["items"]}
            for iid, h in a["items"].items():
                rating = O.get(t, {}).get(iid)
                if rating is not None:
                    r[h["cat"]].append(rating)
                # each span item contains its paired token item's position: pair on (source, token)
                it = j["items"].setdefault((h["src"], h["token"]), {"src": h["src"]})
                it[tag[3:]] = [h["cat"], _r1(h["pct"]), rating, texts[iid].replace("⟦", "[[").replace("⟧", "]]")]
            pos, neg = sum((r[c] for c in POS), []), sum((r[c] for c in NEG), [])
            j["auc"][tag[3:]] = _auc(pos, neg)
    writer = {}
    m = json.loads(_hidden(pilot, "writer").read_text())
    out = json.loads((sd / f"writer_out{WTAG}.json").read_text())
    sc = json.loads((sd / f"writer_scores{WTAG}.json").read_text())
    for t, (uid, pole) in m.items():
        if t in out and t in sc:
            writer[(uid, pole)] = {k: [{"text": x, "r": _r1(v)} for x, v in zip(out[t][k], sc[t][f"{k}_r"])]
                                   for k in ("blind_max", "examples", "near_misses")}
    return judge, writer


def _signed_r(u: Unit, s: str, g: int, a: int, b: int) -> list:
    """Rarity of u's activations on [a, b), signed by pole (+ positive pole, - negative pole);
    None where unknown (outside the dense prefix and below the stored tails) or before the skip."""
    tokens, windows, _ = u.corpus(s)
    w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
    ws = int(windows[w, 0])
    v = u.values(s, a, b)
    z = np.nan_to_num(v)
    r = np.where(z >= 0, u.rarity("pos", z), -u.rarity("neg", z))
    return [None if (np.isnan(x) or t - ws < u.cfg["skip"]) else round(float(y), 1) for t, x, y in zip(range(a, b), v, r)]


def _span(u: Unit, s: str, g: int) -> tuple[int, int]:
    """Same window bounds as review._snippet."""
    _, windows, _ = u.corpus(s)
    w = int(np.searchsorted(windows[:, 0], g, side="right") - 1)
    ws, wn = int(windows[w, 0]), int(windows[w, 1])
    return max(ws, g - BEFORE), min(ws + wn, g + AFTER + 1)


def _add_linked(sn: dict, sibs: list, s: str, g: int):
    if sibs:
        a, b = _span(sibs[0][1], s, g)
        sn["sib"] = {c: _signed_r(su, s, g, a, b) for c, su in sibs}


def _unit_detail(args):
    pilot, uid, seed, linked = args
    u = Unit(Path(pilot), uid)
    sibs = [(c, Unit(Path(p), i)) for c, p, i in linked]
    rng = np.random.default_rng(seed)
    poles = {}
    for pole in ("pos", "neg"):
        tops = [(s, v, g) for s in SOURCES for v, g in _explain_tops(u, s, pole)]
        tops.sort(key=lambda t: -u.pct(pole, t[1]))
        top = []
        for s, v, g in tops[:N_TOP]:
            sn = _snippet(u, s, g, pole, BEFORE, AFTER)
            sn["rpeak"] = round(float(u.rarity(pole, v)), 1)
            _add_linked(sn, sibs, s, g)
            top.append(sn)
        bands = []
        r_all = {s: u.rarity(pole, u.d[s]["trace"].astype(np.float32)) for s in SOURCES}
        for lo, hi, n in BANDS:
            cand = []
            for s in SOURCES:
                meta = u.corpus(s)[2]
                ok = (meta["inpos"] >= u.cfg["skip"]) & ~meta["heldout"]
                idx = np.flatnonzero(ok & (r_all[s] >= lo) & (r_all[s] < hi))
                cand += [(s, int(g), float(r_all[s][g])) for g in rng.choice(idx, min(n, len(idx)), replace=False)]
            rng.shuffle(cand)
            items = []
            for s, g, rv in cand[:n]:
                sn = _snippet(u, s, g, pole, BEFORE, AFTER)
                sn["rpeak"] = round(rv, 1)
                _add_linked(sn, sibs, s, g)
                items.append(sn)
            bands.append({"lo": lo, "hi": hi, "items": items})
        poles[pole] = {"top": top, "bands": bands}
    frac = {s: float(u.d[s]["n_pos"] / u.d[s]["count"]) for s in SOURCES}
    return poles, frac


def build(pilots: list[Path], out: Path, workers: int):
    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    for f in (out / "data").glob("s*.txt"):  # stale shards from a larger earlier build
        f.unlink()
    index, jobs, extra = [], [], {}
    for pilot in pilots:
        key = json.loads(key_path(pilot).read_text())
        judge, writer = _pilot_tables(pilot)
        for n, uid in enumerate(sorted(key)):
            if key[uid]["cond"] in EXCLUDE:
                continue
            res_f = pilot / "results" / f"{uid}.json"
            res = json.loads(res_f.read_text()) if res_f.exists() else {}
            uid_full = f"{pilot.name}:{uid}"
            row = {"id": uid_full, "uid": uid, "layer": key[uid]["layer"], "cond": key[uid]["cond"],
                   "set": pilot.name.split("_")[0], "p": {}}
            if row["cond"] in LINKED:
                row["_nid"] = (row["layer"], key[uid]["neuron"])
            det = {}
            for pole in ("pos", "neg"):
                r = res.get(pole, {})
                j = judge.get((uid, pole), {"items": {}, "auc": {}})
                w = writer.get((uid, pole))
                row["p"][pole] = {
                    "label": LABEL.get(r.get("label"), r.get("label")), "expl": r.get("explanation"),
                    "tok": _r1(j["auc"].get("tok")), "span": _r1(j["auc"].get("span")),
                    "bm": w["blind_max"][0]["r"] if w and w["blind_max"] else None,
                    "best": _r1(r.get("best_rarity")), "near": _r1(r.get("near_miss_rarity")),
                }
                det[pole] = {"notes": r.get("notes"), "best_text": r.get("best_text"), "near_text": r.get("near_miss_text"),
                             "best_tok": r.get("best_token"), "near_tok": r.get("near_miss_token"),
                             "n_cmd": r.get("n_commands"), "judge": list(j["items"].values()), "writer": w}
            index.append(row)
            extra[uid_full] = det
            jobs.append((str(pilot), uid, zlib.crc32(uid_full.encode())))
    # link each neuron with its gate and value pre-activation (same layer and neuron index)
    by_nid = {}
    for row in index:
        if "_nid" in row:
            by_nid.setdefault(row["_nid"], {})[row["cond"]] = row
    for i, row in enumerate(index):
        nid = row.pop("_nid", None)
        sib = {c: r for c, r in by_nid.get(nid, {}).items() if c != row["cond"]} if nid else {}
        if sib:
            row["sib"] = {c: r["id"] for c, r in sib.items()}
        jobs[i] = (*jobs[i], [(c, str(Path(jobs[i][0]).parent / r["id"].split(":")[0]), r["uid"]) for c, r in sorted(sib.items())])
    order = sorted(range(len(index)), key=lambda i: (index[i]["layer"], index[i]["cond"], index[i]["uid"]))
    index = [index[i] for i in order]
    jobs = [jobs[i] for i in order]
    for i, row in enumerate(index):
        row["shard"] = i // SHARD
    print(f"{len(index)} units; reading traces with {workers} workers", flush=True)
    shard, cur = {}, 0
    with ProcessPoolExecutor(workers) as ex:
        for i, (poles, frac) in enumerate(ex.map(_unit_detail, jobs, chunksize=4)):
            row = index[i]
            if row["shard"] != cur:
                _write_shard(out, cur, shard)
                shard, cur = {}, row["shard"]
            det = extra[row["id"]]
            for pole in ("pos", "neg"):
                det[pole].update(poles[pole])
            shard[row["id"]] = {"frac_pos": frac, **det}
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(index)}", flush=True)
    _write_shard(out, cur, shard)
    js = json.dumps(_clean({"model": "Qwen3-32B", "units": index}), ensure_ascii=False, separators=(",", ":"))
    (out / "index.json").write_text(js)
    render(out)
    print(f"-> {out / 'index.html'} ({(out / 'index.html').stat().st_size / 1e6:.1f} MB), "
          f"{cur + 1} shards ({sum(f.stat().st_size for f in (out / 'data').iterdir()) / 1e6:.0f} MB)")


def render(out: Path):
    """Put the unit index into the page template (rerun alone after editing the template)."""
    js = (out / "index.json").read_text().replace("</", "<\\/").replace("�", "\\ufffd")
    page = TEMPLATE.read_text()
    assert page.count("__INDEX__") == 1
    page = page.replace("__INDEX__", js)
    # A full document with a charset, so any static server shows the text as UTF-8.
    cut = page.index("</style>") + len("</style>")  # title, metas, fonts and styles go in <head>
    head, body = SKELETON.split("</head>")
    (out / "index.html").write_text(head + page[:cut] + "\n</head>" + body + page[cut:].lstrip() + "\n</body>\n</html>\n")


SKELETON = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>
</head>
<body>
"""


def export_site(out: Path, site: Path):
    """Standalone copy for any static host (GitHub Pages, Netlify, S3, `python -m http.server`):
    the page with its own HTML skeleton, the data shards, and .nojekyll so Pages serves files as-is."""
    import shutil

    render(out)
    site.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "index.html", site / "index.html")
    if (site / "data").exists():
        shutil.rmtree(site / "data")
    shutil.copytree(out / "data", site / "data")
    (site / ".nojekyll").write_text("")
    size = sum(f.stat().st_size for f in site.rglob("*") if f.is_file())
    print(f"-> {site} ({size / 1e6:.0f} MB, {len(list((site / 'data').iterdir()))} data files). "
          f"Serve over HTTP; opening index.html from disk blocks the data fetches.")


def _write_shard(out: Path, n: int, shard: dict):
    js = json.dumps(_clean(shard), ensure_ascii=False, separators=(",", ":"))
    # gzip + base64 text (artifact hosting serves .txt but not .gz); the page decodes it
    (out / "data" / f"s{n:03d}.txt").write_text(base64.b64encode(gzip.compress(js.encode(), mtime=0)).decode())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pilots", type=Path, nargs="*")
    ap.add_argument("--render-only", action="store_true", help="only refill the page from <out>/index.json")
    ap.add_argument("--out", type=Path, default=Path("runs/qwen3-32b/explorer"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--site", type=Path, default=None,
                    help="write a standalone static-site copy of <out> here (no rebuild)")
    args = ap.parse_args(argv)
    if args.site:
        export_site(args.out, args.site)
    elif args.render_only:
        render(args.out)
    else:
        build(args.pilots, args.out, args.workers)


if __name__ == "__main__":
    main()

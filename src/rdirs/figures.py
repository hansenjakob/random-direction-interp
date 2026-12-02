"""Tables and figures for the writeup (writeup.md), from the scored full runs.

Reads each run folder's results, scoring outputs and blinding keys (orchestrator only), the
per-unit activation statistics in <pilot>/units/, and the whole-layer neuron statistics in
runs/qwen3-32b/fineweb/neuron_stats_L*.pt. Writes PNG figures and figures/tables.md
(Markdown tables plus the image links, ready to paste).

  uv run --extra figures python -m rdirs.figures [--out figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .explorer import _pilot_tables
from .scoring import _hidden  # noqa: F401  (blinding helpers live with scoring)
from .summary import LABEL
from .tool import SOURCES, key_path

RUN = Path("runs/qwen3-32b")
PILOTS = [RUN / f"{s}_L{L}" for L in (28, 41, 55) for s in ("full", "rest")]
LAYERS = (28, 41, 55)
# Shuffled-weight neurons (E) were dropped from the writeup.
ORDER = ["A_ref", "A", "A_gate", "A_up", "B_raw", "B_white", "B", "D", "C"]
NAME = {"A_ref": "Gallery neuron", "A": "Neuron (random sample)", "A_gate": "Gate pre-activation",
        "A_up": "Value pre-activation", "B_raw": "Random dir., raw residual", "B_white": "Random dir., whitened",
        "B": "Random dir., MLP input", "D": "Random dir., neuron space", "C": "Random SwiGLU"}
GROUPS = [("Trained", ["A_ref", "A", "A_gate", "A_up"]),
          ("Random residual directions", ["B_raw", "B_white", "B"]),
          ("Random nonlinear / neuron space", ["D", "C"])]
NULL = ["B", "D", "C"]
LABELS = ["one job", "multiple related", "multiple unrelated", "no clear pattern"]
THRESH = (3, 4, 5, 6)
POS, NEG = ("top", "strong", "medium"), ("matched", "random")

# Palette (reference data-viz palette, light surface): categorical slots 1-4, a blue ramp, ink.
INK, INK2, INK3, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
SUMMARY = "#333333"  # mid gray: all-layer interval and marker, drawn under the per-layer dots
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
LAYER_C = dict(zip(LAYERS, CAT[:3]))
# row offsets (y axis points down): all-layer summary just above the label, layer dots just below
SUM_DY, LAYER_DY = -0.13, dict.fromkeys(LAYERS, 0.13)
RAMP = ["#184f95", "#3987e5", "#86b6ef", "#cde2fb"]


# ---------------------------------------------------------------- data

def _auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return np.nan
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def _unit_stats(pilot: Path, uid: str) -> dict:
    n = 0.0
    s = np.zeros(4)
    mx, mn = -np.inf, -np.inf
    for src in SOURCES:
        d = np.load(pilot / "units" / uid / f"{src}.npz")
        n += float(d["count"])
        s += d["power"].astype(float)
        mx, mn = max(mx, float(d["top_v"][0])), max(mn, float(-d["bot_v"][0]))
    m1, m2, m3, m4 = s / n
    var = m2 - m1 ** 2
    kurt = (m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4) / var ** 2  # not excess: Gaussian = 3
    sd = float(np.sqrt(var))
    return {"mean": m1, "sd": sd, "max": mx, "min": -mn, "kurt": float(kurt),
            "z": {"pos": (mx - m1) / sd, "neg": (mn + m1) / sd}, "peak": {"pos": mx, "neg": mn}}


def _neuron_max_pct() -> dict:
    """Per layer: percentile of each neuron's absolute max (largest |activation|, either sign) among
    all neurons of its layer, and the pole holding that max ("pos" or "neg")."""
    import torch

    out = {}
    for L in LAYERS:
        s = torch.load(RUN / "fineweb" / f"neuron_stats_L{L}.pt")
        hi, lo = s["top_v"][0].double().numpy(), -s["bot_v"][0].double().numpy()
        amax = np.maximum(hi, lo)
        out[L] = (amax.argsort().argsort() / (len(amax) - 1) * 100, np.where(lo > hi, "neg", "pos"))
    return out


def load() -> tuple[list[dict], list[dict]]:
    """Returns (units, poles). Each pole row carries its unit's condition, layer and id."""
    npct = _neuron_max_pct()
    units, poles = [], []
    for pilot in PILOTS:
        key = json.loads(key_path(pilot).read_text())
        judge, writer_r = _pilot_tables(pilot)
        wm = json.loads(_hidden(pilot, "writer").read_text())
        wpct = json.loads((pilot / "scoring" / "writer_scores_hapi.json").read_text())
        wpct = {tuple(wm[t]): v for t, v in wpct.items() if t in wm}
        for uid, k in key.items():
            if k["cond"] not in ORDER:
                continue
            st = _unit_stats(pilot, uid)
            uref = f"{pilot.name}:{uid}"
            neuron = k["cond"] in ("A", "A_ref")  # whole-layer percentiles exist for neurons only
            mp = float(npct[k["layer"]][0][k["neuron"]]) if neuron else np.nan
            dom = str(npct[k["layer"]][1][k["neuron"]]) if neuron else None
            units.append({"id": uref, "cond": k["cond"], "layer": k["layer"], "max_pct": mp, "dom": dom, **{x: st[x] for x in ("sd", "max", "min", "kurt")},
                          "z_pos": st["z"]["pos"], "z_neg": st["z"]["neg"]})
            res_f = pilot / "results" / f"{uid}.json"
            res = json.loads(res_f.read_text()) if res_f.exists() else {}
            for pole in ("pos", "neg"):
                j = judge.get((uid, pole), {"items": {}, "auc": {}})
                row = {"id": uref, "cond": k["cond"], "layer": k["layer"], "pole": pole, "max_pct": mp, "dom": pole == dom,
                       "nid": (k["layer"], k.get("neuron")),
                       "z": st["z"][pole], "label": LABEL.get(res.get(pole, {}).get("label"), res.get(pole, {}).get("label"))}
                for v in ("tok", "span"):
                    items = [it[v] for it in j["items"].values() if v in it and it[v][2] is not None]
                    neg = [rt for cat, r, rt, _ in items if cat in NEG]
                    row[v] = _auc([rt for cat, r, rt, _ in items if cat in POS], neg)
                    row[f"{v}_it"] = [(cat in POS, rt) for cat, r, rt, _ in items if cat in POS or cat in NEG]
                    for t in THRESH:
                        row[f"{v}_r{t}"] = _auc([rt for cat, r, rt, _ in items if cat in POS and r is not None and r >= t], neg)
                w, wp = writer_r.get((uid, pole)), wpct.get((uid, pole))
                if w and wp:
                    hi_r = [x["r"] for x in w["blind_max"] + w["examples"] if x["r"] is not None]
                    nm_r = [x["r"] for x in w["near_misses"] if x["r"] is not None]
                    row.update(bm_r=w["blind_max"][0]["r"], top6_r=max(hi_r), nm_max_r=max(nm_r), nm_mean_r=float(np.mean(nm_r)),
                               bm_pct=wp["blind_max"][0], top6_pct=max(wp["blind_max"] + wp["examples"]),
                               nm_max_pct=max(wp["near_misses"]), sep=_auc(hi_r, nm_r))
                poles.append(row)
    return units, poles


def mean_se(rows: list[dict], k: str) -> tuple[float, float, int]:
    """Mean over rows and its standard error clustered by unit (a unit's two poles are not independent)."""
    v = [(r["id"], r[k]) for r in rows if r.get(k) is not None and np.isfinite(r[k])]
    if len(v) < 2:
        return np.nan, np.nan, len(v)
    x = np.array([b for _, b in v])
    m = float(x.mean())
    s = {}
    for i, b in v:
        s[i] = s.get(i, 0.0) + b - m
    g = len(s)
    return m, float(np.sqrt(g / (g - 1) * sum(t * t for t in s.values())) / len(x)), len(x)


def sel(rows, cond=None, layer=None):
    return [r for r in rows if (cond is None or r["cond"] == cond) and (layer is None or r["layer"] == layer)]


# ---------------------------------------------------------------- tables

def md_table(head: list[str], body: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---" if a == "l" else "---:" for a in align]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, sep] + body) + "\n"


f2 = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.2f}"
f3 = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.3f}"
f1 = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.1f}"
pc = lambda x: "–" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def tables(units, poles) -> dict[str, str]:
    T = {}
    med = lambda rows, k: float(np.median([r[k] for r in rows]))
    body = []
    for c in ORDER:
        u = sel(units, c)
        body.append([NAME[c], len(u), f1(med(u, "z_pos")), f1(med(u, "z_neg")), f1(med(u, "kurt"))]
                    + [f1(med(sel(u, c, L), "kurt")) for L in LAYERS])
    T["stats"] = md_table(["Unit type", "Units", "Max (s.d. above mean)", "Min (s.d. below mean)", "Kurtosis",
                           "Kurtosis L28", "L41", "L55"], body)
    g = [u for u in units if u["cond"] == "A_ref"]
    a = [u for u in units if u["cond"] == "A"]
    body = [[NAME[c], len(x), f1(np.median([u["max_pct"] for u in x])), pc(np.mean([u["max_pct"] > 90 for u in x])),
             pc(np.mean([u["max_pct"] > 99 for u in x])), pc(np.mean([u["dom"] == "neg" for u in x]))] for c, x in (("A_ref", g), ("A", a))]
    T["gallery_pct"] = md_table(["Neurons", "n", "Median percentile of absolute max", "Above 90th percentile", "Above 99th",
                                 "Absolute max on negative pole"], body)
    body = []
    for c in ORDER:
        s = sel(poles, c)
        m, se, n = mean_se(s, "tok")
        body.append([NAME[c], n, f"{m:.3f} ± {se:.3f}"] + [f2(mean_se(sel(s, layer=L), "tok")[0]) for L in LAYERS]
                    + [f"{mean_se(s, 'span')[0]:.3f} ± {mean_se(s, 'span')[1]:.3f}"])
    T["auc"] = md_table(["Unit type", "Poles", "Token AUC", "L28", "L41", "L55", "Span AUC"], body)
    for v, vn in (("tok", "token"), ("span", "span")):
        body = [[NAME[c]] + [f3(mean_se(sel(poles, c), f"{v}_r{t}")[0]) for t in THRESH] for c in ORDER]
        T[f"thresh_{v}"] = md_table(["Unit type"] + [f"r ≥ {t}" for t in THRESH], body)
    body = []
    for c in ORDER:
        s = [r for r in sel(poles, c) if r.get("bm_r") is not None]
        sh = lambda k, t: np.mean([r[k] >= t for r in s])
        body.append([NAME[c], f1(mean_se(s, "bm_r")[0]), pc(sh("bm_r", 5)), pc(sh("bm_r", 6)), f"{mean_se(s, 'bm_pct')[0]:.0f}%",
                     f1(mean_se(s, "top6_r")[0]), pc(sh("top6_r", 6)), f"{mean_se(s, 'top6_pct')[0]:.0f}%",
                     f1(mean_se(s, "nm_max_r")[0]), pc(sh("nm_max_r", 3)), f3(mean_se(s, "sep")[0])])
    T["blind"] = md_table(["Unit type", "Blind max r", "≥ r5", "≥ r6", "Blind max % of max", "Best of 6 r", "Best of 6 ≥ r6",
                           "Best of 6 % of max", "Near-miss max r", "Near miss ≥ r3", "High vs near-miss AUC"], body)
    body = []
    for c in ORDER:
        s = sel(poles, c)
        body.append([NAME[c], len(s)] + [pc(np.mean([r["label"] == l for r in s])) for l in LABELS])
    T["labels"] = md_table(["Unit type", "Poles"] + [l.capitalize() for l in LABELS], body)
    pairs = [("A", "A_gate"), ("A", "A_up"), ("A_gate", "A_up"), ("A_ref", "A"), ("A_up", "B_raw"), ("B_raw", "B"),
             ("B_white", "B"), ("B", "C"), ("B", "D")]
    body = []
    for x, y in pairs:
        (mx_, sx, _), (my, sy, _) = mean_se(sel(poles, x), "tok"), mean_se(sel(poles, y), "tok")
        d, se = mx_ - my, np.hypot(sx, sy)
        body.append([f"{NAME[x]} − {NAME[y]}", f"{d:+.3f}", f"{se:.3f}", f"{d / se:.1f}"])
    T["contrasts"] = md_table(["Comparison (token AUC)", "Difference", "s.e.", "z"], body)
    body = []
    for c in ("A",):  # population percentiles exist for neurons only
        s = sel(poles, c)
        for lo, hi in ((0, 50), (50, 80), (80, 90), (90, 101)):
            b = [r for r in s if r["dom"] and lo <= r["max_pct"] < hi]
            m, se, n = mean_se(b, "tok")
            body.append([NAME[c], f"{lo}–{min(hi, 100)}", n, f"{m:.3f} ± {se:.3f}", f1(mean_se(b, "bm_r")[0])])
    gp = [r for r in poles if r["cond"] == "A_ref" and r["dom"]]
    m, se, n = mean_se(gp, "tok")
    body.append([NAME["A_ref"], f"median {np.median([r['max_pct'] for r in gp]):.0f}", n, f"{m:.3f} ± {se:.3f}", f1(mean_se(gp, "bm_r")[0])])
    T["matched"] = md_table(["Unit type", "Absolute max percentile", "Poles (the max's pole)", "Token AUC", "Blind max r"], body)
    body = []
    for name, _, us, ps in _cmp_rows(units, poles):
        md = lambda k: np.median([u[k] for u in us])
        ms = lambda k, f="{:.3f}": f"{f.format(mean_se(ps, k)[0])} ± {f.format(mean_se(ps, k)[1])}"
        body.append([name, len(us), f"{md('max_pct'):.0f}", f"{md('z_abs'):.0f}", f"{md('kurt'):.0f}",
                     ms("tok"), ms("span"), ms("bm_r", "{:.2f}"), f"{100 * mean_se(ps, 'one')[0]:.0f}%"])
    T["gallery_cmp"] = md_table(["Group", "Units", "Abs. max pct.", "Abs. max (s.d.)", "Kurtosis",
                                 "Token AUC", "Span AUC", "Blind max r", "One job"], body)
    body = []
    for c in ORDER:
        cell = []
        for k in ("tok", "span"):
            for pole in ("pos", "neg"):
                m, se, _ = mean_se([r for r in sel(poles, c) if r["pole"] == pole], k)
                cell.append(f"{m:.3f} ± {se:.3f}")
        cell += [pc(np.mean([r["label"] == "one job" for r in sel(poles, c) if r["pole"] == pole])) for pole in ("pos", "neg")]
        body.append([NAME[c]] + cell)
    T["poles"] = md_table(["Unit type", "Token AUC, positive", "Token AUC, negative", "Span AUC, positive", "Span AUC, negative",
                           "One job, positive", "One job, negative"], body)
    pairs, body = _gate_pairs(poles), []
    for ref, rname in PAIR_REFS:
        cell = []
        for k, _ in PAIR_SCORES:
            m, se, n = mean_se(_pair_diff(pairs, k, ref), "d")
            cell.append("–" if not n else f"{m:+.3f} ± {se:.3f}" if k != "bm_r" else f"{m:+.2f} ± {se:.2f}")
        body.append([rname] + cell)
    T["gate_pairs"] = md_table(["Gate (+) minus neuron pole"] + [t for _, t in PAIR_SCORES], body)
    return T


# ---------------------------------------------------------------- figures

def _style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 10,
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "x",
        "grid.color": GRID, "grid.linewidth": 0.8, "ytick.left": False, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
        "legend.fontsize": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _rows_y():
    """y positions for unit types, with a gap between groups; top row first."""
    y, pos, gaps = 0.0, {}, []
    for gi, (_, cs) in enumerate(GROUPS):
        if gi:
            gaps.append(y + 0.35)
            y += 0.7
        for c in cs:
            pos[c] = y
            y += 1
    return pos, gaps


def _type_axis(ax, pos, gaps):
    ax.set_yticks(list(pos.values()), [NAME[c] for c in pos])
    ax.set_ylim(max(pos.values()) + 0.7, -0.7)
    for g in gaps:
        ax.axhline(g, color=GRID, lw=0.8)


def _layer_legend(fig, extra=None):
    from matplotlib.lines import Line2D

    h = ([extra] if extra else []) + [Line2D([], [], ls="", marker="o", ms=6, color=LAYER_C[L], label=f"Layer {L}") for L in LAYERS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=len(h), handletextpad=0.3, columnspacing=1.6)


def fig_auc(poles, out: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pos, gaps = _rows_y()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
    for ax, v, title in zip(axes, ("tok", "span"), ("Token-level judge", "Span-level judge")):
        # null = [mean_se(sel(poles, c), v)[0] for c in NULL]
        # ax.axvspan(min(null), max(null), color="#eef0f3", zorder=0)
        for c in ORDER:
            m, se, _ = mean_se(sel(poles, c), v)
            for i, L in enumerate(LAYERS):
                ax.plot(mean_se(sel(poles, c, L), v)[0], pos[c] + LAYER_DY[L], "o", ms=5.5, color=LAYER_C[L], mec=SURF, mew=1, zorder=6)
            ax.plot([m - 1.96 * se, m + 1.96 * se], [pos[c] + SUM_DY] * 2, color=SUMMARY, lw=2, solid_capstyle="round", zorder=4)
            ax.plot(m, pos[c] + SUM_DY, "o", ms=8, color=SUMMARY, mec=SURF, mew=1.5, zorder=5)
        ax.set_title(title)
        ax.set_xlim(0.5, 0.76)
        ax.set_xlabel("AUC")
        _type_axis(ax, pos, gaps)
    _layer_legend(fig, Line2D([], [], ls="-", marker="o", ms=7, color=SUMMARY, lw=2, label="All layers, 95% CI"))
    # fig.text(0.99, -0.02, "Shaded: range of the three null controls (random MLP-input direction, neuron-space direction, random SwiGLU).",
    #          ha="right", fontsize=8, color=INK2)
    fig.savefig(out / "auc_by_type.png")
    plt.close(fig)


POLE_C = {"pos": CAT[0], "neg": CAT[3]}
POLE_DY = {"pos": -0.15, "neg": 0.15}


def fig_poles(poles, out: Path):
    """Positive and negative poles side by side for the trained units: judge AUCs and the share labelled one job."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    trained = GROUPS[0][1]
    pos, gaps = {c: float(i) for i, c in enumerate(trained)}, []
    rows = [dict(r, one=float(r["label"] == "one job")) for r in poles]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for ax, k, title in zip(axes, ("tok", "span", "one"), ("Token-judge AUC", "Span-judge AUC", "Labelled “one job”")):
        for c in trained:
            for pole in ("pos", "neg"):
                m, se, _ = mean_se([r for r in sel(rows, c) if r["pole"] == pole], k)
                lo, hi = m - 1.96 * se, m + 1.96 * se
                y = pos[c] + POLE_DY[pole]
                ax.plot([lo, hi], [y, y], color=POLE_C[pole], lw=2, solid_capstyle="round", zorder=3)
                ax.plot(m, y, "o", ms=6.5, color=POLE_C[pole], mec=SURF, mew=1, zorder=4)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        _type_axis(ax, pos, gaps)
    for ax in axes[:2]:
        ax.set_xlim(0.5, 0.78)
        ax.set_xlabel("AUC (0.5 = chance)")
    axes[2].set_xlim(0, 0.9)
    axes[2].xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
    axes[2].set_xlabel("Share of poles")
    h = [Line2D([], [], ls="-", marker="o", ms=6.5, lw=2, color=POLE_C[p], label=l)
         for p, l in (("pos", "Positive pole"), ("neg", "Negative pole"))]
    fig.legend(handles=h + [Line2D([], [], ls="", label="(mean, 95% CI)")], loc="lower center",
               bbox_to_anchor=(0.55, 0.98), ncol=3, handletextpad=0.4, columnspacing=1.6)
    fig.savefig(out / "auc_by_pole.png")
    plt.close(fig)


PAIR_SCORES = [("tok", "Token-judge AUC"), ("span", "Span-judge AUC"), ("sep", "Writer separation AUC"),
               ("bm_r", "Blind max rarity r")]
# Which neuron pole the gate is compared with. Picking the neuron's better-scoring pole on the same
# scores favours the neuron (the pick rides on judge noise), so it is shown only as a bound.
PAIR_REFS = [("value", "Value preactivation's better pole"), ("dom", "Pole with max activation"),
             ("xfit", "Better pole, cross-fitted"), ("best", "Better pole (biased)")]
XFIT_SPLITS = 100


def _xfit_better(it_pos, it_neg, rng) -> float:
    """Score of the neuron's better pole without selection bias: split each pole's judge items in
    half (stratified by positive/negative), pick the pole on one half, score it on the other; both
    directions, averaged over random splits. The half-size pick is noisier, so this leans low."""
    def split(it):
        m = np.zeros(len(it), bool)
        for flag in (True, False):
            ix = [i for i, (a, _) in enumerate(it) if a == flag]
            rng.shuffle(ix)
            m[ix[: len(ix) // 2]] = True
        return [x for x, f in zip(it, m) if f], [x for x, f in zip(it, m) if not f]

    def auc(it):
        return _auc([b for a, b in it if a], [b for a, b in it if not a])

    vals = []
    for _ in range(XFIT_SPLITS):
        (pa, pb), (na, nb) = split(it_pos), split(it_neg)
        for (sp, sn), (ep, en) in (((pa, na), (pb, nb)), ((pb, nb), (pa, na))):
            a1, a2 = auc(sp), auc(sn)
            vals.append(auc(ep) if a1 > a2 or (a1 == a2 and rng.random() < 0.5) else auc(en))
    return float(np.nanmean(vals))


def _gate_pairs(poles):
    """One row per sampled neuron: its gate's positive pole, its value's poles and its own poles,
    with the neuron score under each pole choice in PAIR_REFS."""
    by = {}
    for r in poles:
        if r["cond"] in ("A", "A_gate", "A_up"):
            by.setdefault(r["nid"], {})[(r["cond"], r["pole"])] = r
    fin = lambda x: x is not None and np.isfinite(x)
    rng = np.random.default_rng(0)
    out = []
    for nid, d in sorted(by.items()):
        if not {("A", "pos"), ("A", "neg"), ("A_gate", "pos")} <= set(d):
            continue
        npos, nneg = d[("A", "pos")], d[("A", "neg")]
        dom = npos if npos["dom"] else nneg
        ref = {}
        for k, _ in PAIR_SCORES:
            a, b = npos.get(k), nneg.get(k)
            if not (fin(a) and fin(b)):
                continue
            ref[("dom", k)] = dom.get(k)
            ref[("best", k)] = max(a, b)
            vp, vn = d.get(("A_up", "pos"), {}).get(k), d.get(("A_up", "neg"), {}).get(k)
            if fin(vp) and fin(vn):
                ref[("value", k)] = a if vp >= vn else b
            if npos.get(f"{k}_it") and nneg.get(f"{k}_it"):
                ref[("xfit", k)] = _xfit_better(npos[f"{k}_it"], nneg[f"{k}_it"], rng)
        out.append({"id": nid, "layer": nid[0], "gate": d[("A_gate", "pos")], "ref": ref})
    return out


def _pair_diff(pairs, k, ref):
    """Rows of gate(+) minus the chosen neuron pole on score k, dropping pairs where either is missing."""
    rows = []
    for p in pairs:
        a, b = p["gate"].get(k), p["ref"].get((ref, k))
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
            rows.append({"id": p["id"], "layer": p["layer"], "d": a - b, "a": a, "b": b})
    return rows


def fig_gate_pairs(poles, out: Path):
    """Each sampled neuron against its own gate pre-activation (positive pole)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pairs = _gate_pairs(poles)
    scores = PAIR_SCORES[:2]  # judge AUCs only
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 6.9), gridspec_kw={"height_ratios": [1.25, 1.2], "hspace": 0.6})
    for j, (k, title) in enumerate(scores):
        ax = axes[0, j]
        rows = _pair_diff(pairs, k, "dom")
        for L in LAYERS:
            rr = [r for r in rows if r["layer"] == L]
            ax.plot([r["b"] for r in rr], [r["a"] for r in rr], "o", ms=3.5, color=LAYER_C[L], alpha=0.7, mec="none")
        v = [r["a"] for r in rows] + [r["b"] for r in rows]
        lo, hi = min(v), max(v)
        pad = 0.04 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK3, lw=0.8, ls=":", zorder=0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("Neuron, dominant pole")
        ax.grid(color=GRID); ax.set_axisbelow(True)
        ax.tick_params(axis="y", left=True, colors=INK2)
        if j == 0:
            ax.set_ylabel("Gate, positive pole")

        ax = axes[1, j]
        for i, (ref, _) in enumerate(PAIR_REFS):
            rows = _pair_diff(pairs, k, ref)
            m, se, _ = mean_se(rows, "d")
            ax.plot([m - 1.96 * se, m + 1.96 * se], [i + SUM_DY] * 2, color=GRID, lw=3, solid_capstyle="round", zorder=3)
            biased = ref == "best"
            ax.plot(m, i + SUM_DY, "o", ms=6.5, color=SURF if biased else SUMMARY, mec=SUMMARY if biased else SURF,
                    mew=1.3 if biased else 1, zorder=4)
            for L in LAYERS:
                ml, _, _ = mean_se([r for r in rows if r["layer"] == L], "d")
                ax.plot(ml, i + LAYER_DY[L], "o", ms=5, color=LAYER_C[L], mec=SURF, mew=0.8, zorder=6)
        ax.axvline(0, color=INK3, lw=0.8, ls=":")
        ax.set_yticks(range(len(PAIR_REFS)), [n for _, n in PAIR_REFS] if j == 0 else [])
        ax.set_ylim(len(PAIR_REFS) - 0.5, -0.5)
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, -0.012), hi)
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
        ax.set_xlabel("Gate (+) minus neuron")
    n = len(pairs)
    fig.text(0.07, 0.955, "Neurons vs corresponding gates",
             fontsize=10.5, color=INK, weight="bold")
    fig.text(0.07, 0.44, "Gate positive pole minus neuron pole (mean, 95% CI)",
             fontsize=10.5, color=INK, weight="bold")
    h = [Line2D([], [], ls="", marker="o", ms=6, color=LAYER_C[L], label=f"Layer {L}") for L in LAYERS]
    h.append(Line2D([], [], ls="-", lw=3, color=GRID, marker="o", ms=6.5, mfc=SUMMARY, mec=SURF, label="All layers"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=4, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(out / "gate_vs_neuron.png")
    plt.close(fig)


def fig_thresholds(poles, out: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, (gname, cs) in zip(axes, GROUPS):
        for i, c in enumerate(cs):
            ms = [mean_se(sel(poles, c), f"tok_r{t}") for t in THRESH]
            m = np.array([x[0] for x in ms]); se = np.array([x[1] for x in ms])
            ax.fill_between(THRESH, m - 1.96 * se, m + 1.96 * se, color=CAT[i], alpha=0.15, lw=0)
            ax.plot(THRESH, m, "-o", color=CAT[i], lw=2, ms=5, mec=SURF, mew=1, label=NAME[c])
        ax.set_title(gname)
        ax.set_xticks(THRESH, [f"r ≥ {t}" for t in THRESH])
        ax.grid(axis="y", color=GRID)
        ax.axhline(0.5, color=INK3, lw=0.8, ls=":")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_xlabel("Positives: held-out tokens at or above")
    axes[0].set_ylabel("Token-judge AUC vs negatives")
    axes[0].tick_params(axis="y", left=True, colors=INK2)
    axes[0].set_ylim(0.45, 0.95)
    fig.savefig(out / "auc_by_threshold.png")
    plt.close(fig)


def fig_stats(units, out: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pos, gaps = _rows_y()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
    for ax, k, title, xl in ((axes[0], "z_pos", "Largest activation", "Max, s.d. above mean"),
                             (axes[1], "kurt", "Tail heaviness", "Kurtosis")):
        for c in ORDER:
            u = sel(units, c)
            q1, q2, q3 = np.percentile([x[k] for x in u], [25, 50, 75])
            ax.plot([q1, q3], [pos[c] + SUM_DY] * 2, color=SUMMARY, lw=2, solid_capstyle="round", zorder=4)
            ax.plot(q2, pos[c] + SUM_DY, "o", ms=8, color=SUMMARY, mec=SURF, mew=1.5, zorder=5)
            for L in LAYERS:
                ax.plot(np.median([x[k] for x in sel(u, layer=L)]), pos[c] + LAYER_DY[L], "o", ms=5.5, color=LAYER_C[L], mec=SURF, mew=1, zorder=6)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel(xl)
        _type_axis(ax, pos, gaps)
    axes[1].axvline(3, color=INK3, lw=0.8, ls=":")
    _layer_legend(fig, Line2D([], [], ls="-", marker="o", ms=7, color=SUMMARY, lw=2, label="Median, IQR"))
    fig.savefig(out / "unit_stats.png")
    plt.close(fig)


def fig_gallery(units, poles, out: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    for c, col in (("A", CAT[0]), ("A_ref", CAT[1])):
        x = np.sort([u["max_pct"] for u in units if u["cond"] == c])
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=col, lw=2, label=f"{NAME[c]} (n={len(x)})")
    ax.plot([0, 100], [0, 1], color=INK3, lw=0.8, ls=":")
    ax.set_xlabel("Percentile of the neuron's absolute max among all 25,600 neurons in its layer")
    ax.set_ylabel("Share of neurons at or below")
    ax.tick_params(axis="y", left=True, colors=INK2)
    ax.grid(axis="y", color=GRID)
    ax.set_title("Gallery neurons have unusually large maxima")
    ax.legend(loc="upper left")
    ax = axes[1]
    bins = [(0, 50), (50, 80), (80, 90), (90, 101)]
    xs = [25, 65, 85, 95]
    s = [r for r in poles if r["cond"] == "A" and r["dom"]]
    ms = [mean_se([r for r in s if lo <= r["max_pct"] < hi], "tok") for lo, hi in bins]
    m = np.array([x[0] for x in ms]); se = np.array([x[1] for x in ms])
    ax.errorbar(xs, m, yerr=1.96 * se, color=CAT[0], lw=2, marker="o", ms=6, capsize=0, label=NAME["A"])
    for x, (_, _, n) in zip(xs, ms):
        ax.annotate(f"n={n}", (x, 0.56), ha="center", fontsize=8, color=INK2)
    g = [r for r in poles if r["cond"] == "A_ref" and r["dom"]]
    gm, gse, _ = mean_se(g, "tok")
    gx = float(np.median([r["max_pct"] for r in g]))
    ax.errorbar([gx + 2], [gm], yerr=[1.96 * gse], color=CAT[1], marker="D", ms=7, lw=2, capsize=0, label=f"{NAME['A_ref']} (median percentile)")
    ax.set_xticks(xs, ["0–50", "50–80", "80–90", "90–100"])
    ax.set_xlabel("Absolute max percentile (bin)")
    ax.set_ylabel("Token AUC, pole holding the max")
    ax.tick_params(axis="y", left=True, colors=INK2)
    ax.grid(axis="y", color=GRID)
    ax.set_ylim(0.55, 0.85)
    ax.set_title("Matched on max, sampled neurons catch up")
    ax.legend(loc="upper left")
    fig.tight_layout(w_pad=3)
    fig.savefig(out / "gallery_vs_sampled.png")
    plt.close(fig)


# Gallery vs sampled neurons: groups of units, each scored on the pole holding its absolute max.
TOP_PCT = 80  # "matched" sampled neurons: absolute max at or above this percentile of their layer
CMP_GROUPS = [("Gallery neurons", "A_ref", 0, CAT[1]), ("Sampled neurons", "A", 0, CAT[0]),
              (f"Sampled, abs. max ≥ {TOP_PCT}th pct.", "A", TOP_PCT, RAMP[0])]
CMP_STATS = [("max_pct", "Abs. max, percentile in layer", False), ("z_abs", "Abs. max (s.d. from mean)", True),
             ("kurt", "Kurtosis", True)]
CMP_SCORES = [("tok", "Token-judge AUC"), ("span", "Span-judge AUC"), ("bm_r", "Blind max rarity")]


def _cmp_rows(units, poles):
    """Per group: its units and their positive-pole rows (with a 0/1 'one' for the one-job label)."""
    out = []
    for name, c, lo, col in CMP_GROUPS:
        us = [dict(u, z_abs=max(u["z_pos"], u["z_neg"]), negdom=float(u["dom"] == "neg"))
              for u in units if u["cond"] == c and u["max_pct"] >= lo]
        ids = {u["id"] for u in us}
        ps = [dict(r, one=float(r["label"] == "one job")) for r in poles if r["id"] in ids and r["dom"]]
        out.append((name, col, us, ps))
    return out


def fig_gallery_cmp(units, poles, out: Path):
    import matplotlib.pyplot as plt

    groups = _cmp_rows(units, poles)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.6), sharey=True)
    ys = np.arange(len(groups))
    panels = [(ax, k, t, "units", lg) for ax, (k, t, lg) in zip(axes[0], CMP_STATS)] + \
             [(ax, k, t, "poles", False) for ax, (k, t) in zip(axes[1], CMP_SCORES)]
    for ax, k, title, kind, logx in panels:
        for y, (name, col, us, ps) in zip(ys, groups):
            rows = us if kind == "units" else ps
            v = np.array([r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])], float)
            share = k in ("one", "negdom")
            if not share:  # individual units / poles behind the summary
                ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=9, color=col, alpha=0.3, lw=0, zorder=2)
            if kind == "units" and not share:  # skewed: median and interquartile range
                lo, mid, hi = np.percentile(v, [25, 50, 75])
            else:  # mean and 95% CI
                mid, se, _ = mean_se(rows, k)
                lo, hi = mid - 1.96 * se, mid + 1.96 * se
                if share:  # a share: keep the interval inside 0-100%
                    lo, hi = max(lo, 0.0), min(hi, 1.0)
            ax.plot([lo, hi], [y, y], color=SUMMARY, lw=2.2, solid_capstyle="round", zorder=4)
            ax.plot(mid, y, "o", ms=8, color=col, mec=SUMMARY, mew=1.5, zorder=5)
        if logx:
            ax.set_xscale("log")
        if share:
            ax.set_xlim(0, 1)
            ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
        ax.set_title(title, fontsize=9.5, fontweight="normal", color=INK)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_yticks(ys, [g[0] for g in groups])
        ax.set_ylim(len(groups) - 0.4, -0.6)
    axes[1, 0].axvline(0.5, color=INK3, lw=0.8, ls=":")
    axes[1, 1].axvline(0.5, color=INK3, lw=0.8, ls=":")
    axes[0, 2].axvline(3, color=INK3, lw=0.8, ls=":")
    fig.text(0.0, 1.0, "Activation statistics (median and interquartile range)", fontweight="bold", va="bottom")
    fig.text(0.0, 0.47, "Interpretability scores (max pole; mean and 95% CI)", fontweight="bold", va="bottom")
    fig.tight_layout(h_pad=3.2, w_pad=1.2)
    fig.savefig(out / "gallery_vs_neurons.png")
    plt.close(fig)


def fig_blind(poles, out: Path):
    import matplotlib.pyplot as plt

    pos, gaps = _rows_y()
    series = [("bm", "Blind max (1 prompt)", CAT[0], "o"), ("top6", "Best of 6 (blind max + 5 examples)", CAT[1], "s"),
              ("nm_max", "Highest near miss", CAT[2], "^")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
    for ax, suf, title, xl in ((axes[0], "_r", "Rarity scale", "Mean peak rarity r (r5 = top 0.001% of tokens)"),
                               (axes[1], "_pct", "Percent of max", "Mean peak, % of the pole's corpus max")):
        for j, (k, lab, col, mk) in enumerate(series):
            for c in ORDER:
                m, se, _ = mean_se(sel(poles, c), k + suf)
                yy = pos[c] + (j - 1) * 0.22
                ax.plot([m - 1.96 * se, m + 1.96 * se], [yy] * 2, color=col, lw=1.6, zorder=3)
                ax.plot(m, yy, mk, color=col, ms=6, mec=SURF, mew=1, zorder=4, label=lab if c == ORDER[0] else None)
        ax.set_title(title)
        ax.set_xlabel(xl)
        _type_axis(ax, pos, gaps)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.0, 1.06), ncol=3)
    fig.savefig(out / "blind_max.png")
    plt.close(fig)


def fig_labels(poles, out: Path):
    import matplotlib.pyplot as plt

    pos, gaps = _rows_y()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for c in ORDER:
        s = sel(poles, c)
        left = 0.0
        for i, l in enumerate(LABELS):
            v = np.mean([r["label"] == l for r in s])
            ax.barh(pos[c], max(v - 0.004, 0), left=left + (0.002 if i else 0), height=0.62, color=RAMP[i],
                    label=l.capitalize() if c == ORDER[0] else None)
            if i == 0:
                ax.text(v / 2, pos[c], f"{100 * v:.0f}%", va="center", ha="center", fontsize=8.5, color="#ffffff")
            left += v
    ax.set_xlim(0, 1)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
    ax.set_xlabel("Share of poles")
    _type_axis(ax, pos, gaps)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=4)
    fig.savefig(out / "labels.png")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    units, poles = load()
    _style()
    fig_stats(units, args.out)
    fig_gallery(units, poles, args.out)
    fig_gallery_cmp(units, poles, args.out)
    fig_auc(poles, args.out)
    fig_poles(poles, args.out)
    fig_gate_pairs(poles, args.out)
    fig_thresholds(poles, args.out)
    fig_blind(poles, args.out)
    fig_labels(poles, args.out)
    T = tables(units, poles)
    md = f"""# Tables and figures for writeup.md

Generated by `uv run --extra figures python -m rdirs.figures`. {len(units)} units, {len(poles)} poles; shuffled-weight neurons excluded.
Means are over poles; ± is a standard error clustered by unit. Images are relative to this folder.

## Unit activation statistics

![Activation statistics by unit type](unit_stats.png)

Medians over units. Max and min are the unit's corpus extremes, in standard deviations from its mean.

{T['stats']}
## Gallery neurons vs sampled neurons

![Gallery neurons vs sampled neurons](gallery_vs_sampled.png)

Percentile of each neuron's absolute corpus max (largest activation of either sign) among all 25,600 neurons at its layer:

{T['gallery_pct']}
Judge AUC on the pole holding the absolute max, sampled neurons binned by that percentile:

{T['matched']}

![Gallery vs sampled neurons: statistics and scores](gallery_vs_neurons.png)

Activation statistics are medians over units; scores are on the pole holding each neuron's absolute max, mean ± s.e.
"Sampled, abs. max ≥ 80th pct." is the subset of sampled neurons whose absolute max is in the top 20% of their layer.

{T['gallery_cmp']}
## Judge AUC by unit type

![Judge AUC by unit type](auc_by_type.png)

{T['auc']}
{T['contrasts']}

### Positive vs negative pole

![Judge AUC and one-job share by pole](auc_by_pole.png)

{T['poles']}
### Neurons vs their own gate pre-activation

![Each sampled neuron against its gate pre-activation](gate_vs_neuron.png)

Paired over the sampled neurons: the gate's positive pole minus a pole of the same neuron. Neuron pole choices: the pole matching the value pre-activation's better-scoring pole (the value's scores are independent of the neuron's judge noise); the dominant pole, holding the neuron's absolute max (picked by activation size); the better pole cross-fitted on the neuron's own judge items (pick on half the items, score on the other half; the half-size pick is noisier, so this favours the gate somewhat); and the plain better pole, which rides on judge noise and favours the neuron. ± is a standard error over neurons.

{T['gate_pairs']}
## AUC at different rarity thresholds

![AUC at different rarity thresholds](auc_by_threshold.png)

Positives are held-out tokens at or above each rarity; negatives are the same below-median set throughout. Token judge:

{T['thresh_tok']}
Span judge:

{T['thresh_span']}
## Blind maximum, best of 6 and near misses

![Blind max on rarity and percent-of-max scales](blind_max.png)

"Best of 6" is the highest of the blind-max text and the 5 example texts. "High vs near-miss AUC" is, per pole, the
chance that one of those 6 texts out-scores one of the 5 near misses.

{T['blind']}
## Investigator labels

![Investigator labels by unit type](labels.png)

{T['labels']}"""
    (args.out / "tables.md").write_text(md)
    print(f"{len(units)} units, {len(poles)} poles -> {args.out}/ ({', '.join(sorted(p.name for p in args.out.glob('*.png')))}, tables.md)")


if __name__ == "__main__":
    main()

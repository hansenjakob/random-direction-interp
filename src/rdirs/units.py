"""Unit definitions: real neurons and the random controls compared against them.

All units read from the same captured activations at one layer:
  h  residual stream before the MLP           [T, d]
  x  RMSNorm(h) * gamma, the MLP input         [T, d]
  n  silu(W_g x) * (W_u x), the neurons        [T, d_mlp]

Conditions (one trace column per unit):
  A        real neuron n_i, uniform sample
  A_gate   real gate pre-activation w_g,i . x   (same i as A)
  A_up     real up pre-activation   w_u,i . x   (same i as A)
  A_ref    Goodfire gallery neurons at this layer (Qwen3-32B only)
  B        random unit direction u . x
  B_white  random direction in whitened x space: z . Sigma^{-1/2} x
  B_raw    same u as B, applied to the raw residual h
  C        random SwiGLU silu(g . x) * (v . x), each pre-activation scaled to the
           median std of the real gate / up pre-activations
  D        random unit direction in neuron space r . n
  E        real W_g / W_u rows (independent neuron sample) with entries permuted
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

CONDITIONS = ("A", "A_gate", "A_up", "A_ref", "B", "B_white", "B_raw", "C", "D", "E")
GALLERY = Path(__file__).resolve().parents[2] / "reference" / "goodfire_neuron_gallery.json"


def gallery_neurons(model_name: str, layer: int, d_mlp: int) -> list[int]:
    """Neuron indices from Goodfire's gallery for this layer (dense Qwen3-32B only)."""
    if "Qwen3-32B" not in model_name or not GALLERY.exists():
        return []
    entries = json.loads(GALLERY.read_text())
    idx = sorted({e["N"] for e in entries if e["k"] == "d" and e["L"] == layer})
    return [i for i in idx if i < d_mlp]


def _unit_rows(g: torch.Generator, k: int, d: int) -> torch.Tensor:
    v = torch.randn(k, d, generator=g, dtype=torch.float64)
    return (v / v.norm(dim=1, keepdim=True)).float()


@torch.no_grad()
def build_layer_units(
    mlp: torch.nn.Module,
    layer: int,
    k: int,
    seed: int,
    x_cal: torch.Tensor,
    ref_idx: list[int],
    whiten_eps: float = 1e-3,
) -> dict:
    """Draw all units for one layer. x_cal: [T_cal, d] float32 calibration inputs (MLP side).

    Random draws use a CPU generator seeded per layer, so they are identical on any device.
    """
    device = x_cal.device
    Wg = mlp.gate_proj.weight.float()
    Wu = mlp.up_proj.weight.float()
    d_mlp, d = Wg.shape
    g = torch.Generator().manual_seed(seed * 1000 + layer)

    neuron_idx = torch.randperm(d_mlp, generator=g)[:k]
    e_src = torch.randperm(d_mlp, generator=g)[:k]
    U = _unit_rows(g, k, d)
    R = _unit_rows(g, k, d_mlp)
    Z = torch.randn(k, d, generator=g, dtype=torch.float64)
    Cg = torch.randn(k, d, generator=g)
    Cv = torch.randn(k, d, generator=g)
    perm_g = torch.stack([torch.randperm(d, generator=g) for _ in range(k)])
    perm_u = torch.stack([torch.randperm(d, generator=g) for _ in range(k)])

    # E: permute entries within each real row (keeps the row's norm and value distribution).
    Wg_E = Wg[e_src.to(Wg.device)].cpu()
    Wu_E = Wu[e_src.to(Wu.device)].cpu()
    Eg = torch.gather(Wg_E, 1, perm_g)
    Eu = torch.gather(Wu_E, 1, perm_u)

    # C: scale each random pre-activation to the median std of the real ones on x_cal.
    gate_med = (x_cal @ Wg.to(device).T).std(0).median()
    up_med = (x_cal @ Wu.to(device).T).std(0).median()
    Cg = Cg.to(device)
    Cv = Cv.to(device)
    Cg = Cg * (gate_med / (x_cal @ Cg.T).std(0))[:, None]
    Cv = Cv * (up_med / (x_cal @ Cv.T).std(0))[:, None]

    # B_white: w = (Sigma + eps*mean_eig*I)^{-1/2} z, normalized.
    xc = x_cal.cpu().double()
    xc = xc - xc.mean(0)
    sigma = xc.T @ xc / (xc.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(sigma)
    evals = evals.clamp_min(0) + whiten_eps * evals.mean()
    W_white = (Z @ evecs) * evals.rsqrt() @ evecs.T
    W_white = (W_white / W_white.norm(dim=1, keepdim=True)).float()

    ref = torch.tensor(ref_idx, dtype=torch.long)
    t = {
        "neuron_idx": neuron_idx,
        "ref_idx": ref,
        "Wg_A": Wg[neuron_idx.to(Wg.device)].cpu(),
        "Wu_A": Wu[neuron_idx.to(Wu.device)].cpu(),
        "U": U,
        "W_white": W_white,
        "Cg": Cg.cpu(),
        "Cv": Cv.cpu(),
        "R": R,
        "e_src": e_src,
        "Eg": Eg,
        "Eu": Eu,
    }
    columns = []
    for cond in CONDITIONS:
        n_units = len(ref_idx) if cond == "A_ref" else k
        for j in range(n_units):
            col = {"col": len(columns), "cond": cond, "j": j}
            if cond in ("A", "A_gate", "A_up"):
                col["neuron"] = int(neuron_idx[j])
            elif cond == "A_ref":
                col["neuron"] = int(ref_idx[j])
            elif cond == "E":
                col["neuron"] = int(e_src[j])
            columns.append(col)
    return {
        "layer": layer,
        "seed": seed,
        "k": k,
        "calib": {"gate_std_median": float(gate_med), "up_std_median": float(up_med),
                  "n_tokens": int(x_cal.shape[0]), "whiten_eps": whiten_eps},
        "tensors": t,
        "columns": columns,
    }


def to_device(units: dict, device) -> dict:
    out = dict(units)
    out["tensors"] = {k: v.to(device) for k, v in units["tensors"].items()}
    return out


@torch.no_grad()
def compute_units(units: dict, h: torch.Tensor, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """All unit activations for one layer, [T, n_columns], in CONDITIONS order. Inputs float32."""
    t = units["tensors"]
    parts = {
        "A": n[:, t["neuron_idx"]],
        "A_gate": x @ t["Wg_A"].T,
        "A_up": x @ t["Wu_A"].T,
        "A_ref": n[:, t["ref_idx"]],
        "B": x @ t["U"].T,
        "B_white": x @ t["W_white"].T,
        "B_raw": h @ t["U"].T,
        "C": F.silu(x @ t["Cg"].T) * (x @ t["Cv"].T),
        "D": n @ t["R"].T,
        "E": F.silu(x @ t["Eg"].T) * (x @ t["Eu"].T),
    }
    return torch.cat([parts[c] for c in CONDITIONS], dim=1)

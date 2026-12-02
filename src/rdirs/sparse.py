"""Sparse storage for tokens past the dense trace prefix.

Per unit, thresholds are the `tail_frac` and 1 - `tail_frac` quantiles over valid prefix
tokens. Past the prefix we keep every activation at or beyond either threshold (both poles),
plus a seeded random sample of token positions with all units (an unbiased look at the bulk).

Layout in <run>/<source>/:
  thresholds_L{L}.npy            float32 [2, ncol]: lower, upper
  tails_L{L}/{chunk}_pos.npy     uint32 [N] global token positions, sorted by column
  tails_L{L}/{chunk}_val.npy     float16 [N]
  tails_L{L}/{chunk}_off.npy     int64 [ncol + 1]; column c is entries off[c]:off[c+1]
  sample_L{L}/{chunk}_pos.npy    uint32 [M]
  sample_L{L}/{chunk}_vals.npy   float16 [M, ncol]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def prefix_thresholds(traces: np.ndarray, valid: np.ndarray, tail_frac: float, col_block: int = 32) -> np.ndarray:
    """[2, ncol] lower/upper quantiles of each column over rows where valid."""
    ncol = traces.shape[1]
    out = np.zeros((2, ncol), dtype=np.float32)
    for c0 in range(0, ncol, col_block):
        block = np.asarray(traces[:, c0 : c0 + col_block])[valid].astype(np.float32)
        out[:, c0 : c0 + col_block] = np.quantile(block, [tail_frac, 1 - tail_frac], axis=0)
    return out


class SparseWriter:
    def __init__(self, sdir: Path, layer: int, thresholds: np.ndarray, device, flush_entries: int = 50_000_000):
        self.tdir = sdir / f"tails_L{layer}"
        self.sdir = sdir / f"sample_L{layer}"
        self.tdir.mkdir(parents=True, exist_ok=True)
        self.sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / f"thresholds_L{layer}.npy", thresholds)
        self.lo = torch.from_numpy(thresholds[0]).to(device)
        self.hi = torch.from_numpy(thresholds[1]).to(device)
        self.ncol = thresholds.shape[1]
        assert self.ncol < 2**16
        self.flush_entries = flush_entries
        self.chunk = 0
        self.n_tail = 0
        self.n_sample = 0
        self._reset()

    def _reset(self):
        self.t_pos, self.t_col, self.t_val, self.s_pos, self.s_vals = [], [], [], [], []
        self.n_buf = 0

    @torch.no_grad()
    def add(self, vals: torch.Tensor, gpos: np.ndarray, valid: np.ndarray, sample: np.ndarray):
        """vals [T, ncol] on device; gpos, valid, sample: numpy [T]."""
        v = torch.from_numpy(valid).to(vals.device)
        hit = ((vals >= self.hi) | (vals <= self.lo)) & v[:, None]
        r, c = hit.nonzero(as_tuple=True)
        self.t_pos.append(gpos[r.cpu().numpy()].astype(np.uint32))
        self.t_col.append(c.cpu().numpy().astype(np.uint16))
        self.t_val.append(vals[r, c].cpu().numpy().astype(np.float16))
        self.n_buf += len(r)
        rows = valid & sample
        if rows.any():
            self.s_pos.append(gpos[rows].astype(np.uint32))
            self.s_vals.append(vals[torch.from_numpy(rows).to(vals.device)].cpu().numpy().astype(np.float16))
        if self.n_buf >= self.flush_entries:
            self.flush()

    def flush(self):
        if self.t_pos:
            pos, col, val = (np.concatenate(x) for x in (self.t_pos, self.t_col, self.t_val))
            order = np.argsort(col, kind="stable")
            off = np.searchsorted(col[order], np.arange(self.ncol + 1)).astype(np.int64)
            name = f"{self.chunk:04d}"
            np.save(self.tdir / f"{name}_pos.npy", pos[order])
            np.save(self.tdir / f"{name}_val.npy", val[order])
            np.save(self.tdir / f"{name}_off.npy", off)
            self.n_tail += len(pos)
        if self.s_pos:
            name = f"{self.chunk:04d}"
            pos = np.concatenate(self.s_pos)
            np.save(self.sdir / f"{name}_pos.npy", pos)
            np.save(self.sdir / f"{name}_vals.npy", np.concatenate(self.s_vals))
            self.n_sample += len(pos)
        if self.t_pos or self.s_pos:
            self.chunk += 1
        self._reset()


def load_tail(sdir: Path, layer: int, col: int) -> tuple[np.ndarray, np.ndarray]:
    """All stored past-prefix tail entries of one unit: (global positions, values)."""
    tdir = Path(sdir) / f"tails_L{layer}"
    pos, val = [], []
    for off_f in sorted(tdir.glob("*_off.npy")):
        name = off_f.name[:-len("_off.npy")]
        off = np.load(off_f)
        a, b = off[col], off[col + 1]
        pos.append(np.load(tdir / f"{name}_pos.npy", mmap_mode="r")[a:b])
        val.append(np.load(tdir / f"{name}_val.npy", mmap_mode="r")[a:b])
    if not pos:
        return np.zeros(0, np.uint32), np.zeros(0, np.float16)
    return np.concatenate(pos), np.concatenate(val)


def load_sample(sdir: Path, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """Random-sample rows past the prefix: (global positions [M], values [M, ncol])."""
    d = Path(sdir) / f"sample_L{layer}"
    names = sorted(f.name[:-len("_pos.npy")] for f in d.glob("*_pos.npy"))
    if not names:
        return np.zeros(0, np.uint32), np.zeros((0, 0), np.float16)
    return (np.concatenate([np.load(d / f"{n}_pos.npy") for n in names]),
            np.concatenate([np.load(d / f"{n}_vals.npy") for n in names]))

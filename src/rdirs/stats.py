"""Streaming statistics that are too large to keep as full traces."""

from __future__ import annotations

import torch


def acc_dtype(device) -> torch.dtype:
    # MPS has no float64.
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


class StreamStats:
    """Per-column statistics over the whole corpus.

    power sums (orders 1-4) and positive counts over valid tokens, plus the top/bottom-k
    *windows* ranked by each window's max/min, with the global token position of that peak.
    Ranking windows (not tokens) keeps one long document from filling a unit's top-k.
    """

    def __init__(self, width: int, k: int, device):
        self.k = k
        self.acc = acc_dtype(device)
        self.count = 0
        self.power = torch.zeros(4, width, dtype=self.acc, device=device)
        self.n_pos = torch.zeros(width, dtype=torch.long, device=device)
        self.top_v = torch.full((k, width), -torch.inf, device=device)
        self.top_i = torch.full((k, width), -1, dtype=torch.long, device=device)
        self.bot_v = torch.full((k, width), torch.inf, device=device)
        self.bot_i = torch.full((k, width), -1, dtype=torch.long, device=device)

    @staticmethod
    def _merge(old_v, old_i, new_v, new_i, k, largest):
        v = torch.cat([old_v, new_v])
        i = torch.cat([old_i, new_i])
        v, sel = v.topk(k, dim=0, largest=largest)
        return v, torch.gather(i, 0, sel)

    @torch.no_grad()
    def update(self, pad: torch.Tensor, valid: torch.Tensor, win_start: torch.Tensor):
        """pad: [B, S, W] float32; valid: [B, S] bool; win_start: [B] global position of token 0."""
        a = pad[valid]
        if a.shape[0] == 0:
            return
        self.count += a.shape[0]
        # Row chunks keep the high-precision temporaries small for wide inputs (all neurons).
        step = max(1, (1 << 26) // a.shape[1])
        for r0 in range(0, a.shape[0], step):
            p = a[r0 : r0 + step].to(self.acc)
            cur = p
            for m in range(4):
                self.power[m] += cur.sum(0)
                if m < 3:
                    cur = cur * p
        self.n_pos += (a > 0).sum(0)
        del a, p, cur
        inval = ~valid[..., None]
        vmax, amax = pad.masked_fill(inval, -torch.inf).max(1)
        self.top_v, self.top_i = self._merge(self.top_v, self.top_i, vmax, win_start[:, None] + amax, self.k, True)
        vmin, amin = pad.masked_fill(inval, torch.inf).min(1)
        self.bot_v, self.bot_i = self._merge(self.bot_v, self.bot_i, vmin, win_start[:, None] + amin, self.k, False)

    def state(self) -> dict:
        return {
            "count": self.count,
            "power": self.power.cpu().double(),
            "n_pos": self.n_pos.cpu(),
            "top_v": self.top_v.cpu(),
            "top_i": self.top_i.cpu(),
            "bot_v": self.bot_v.cpu(),
            "bot_i": self.bot_i.cpu(),
        }


class SecondMoment:
    """Running sum and sum of outer products, for mean and covariance of a d-dim activation."""

    def __init__(self, d: int, device):
        self.acc = acc_dtype(device)
        self.count = 0
        self.s1 = torch.zeros(d, dtype=self.acc, device=device)
        self.s2 = torch.zeros(d, d, dtype=self.acc, device=device)

    @torch.no_grad()
    def update(self, v: torch.Tensor):
        self.count += v.shape[0]
        self.s1 += v.sum(0).to(self.acc)
        self.s2 += (v.T @ v).to(self.acc)

    def state(self) -> dict:
        return {"count": self.count, "s1": self.s1.cpu().double(), "s2": self.s2.cpu().double()}


def covariance(state: dict) -> tuple[torch.Tensor, torch.Tensor]:
    n = state["count"]
    mean = state["s1"] / n
    cov = state["s2"] / n - torch.outer(mean, mean)
    return mean, cov * n / (n - 1)

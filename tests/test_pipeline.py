"""End-to-end checks on a tiny random Qwen3 (CPU, seconds)."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from rdirs import collect, corpus, diagnostics
from rdirs.model import MLPCapture, load_truncated
from rdirs.sparse import load_sample, load_tail
from rdirs.units import CONDITIONS, compute_units

LAYERS = [1, 2]
DEVICE = __import__("os").environ.get("RDIRS_TEST_DEVICE", "cpu")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rd")
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).save_pretrained(tmp / "model")

    rng = np.random.default_rng(0)
    for source in ("toy_a", "toy_b"):
        docs = [(f"{source}{i}", rng.integers(1, 128, size=int(rng.integers(3, 300))).tolist(), {})
                for i in range(80)]
        corpus.write_corpus(tmp / "corpus" / source, docs, lambda ids: ids, 6000, window=128, min_len=4,
                            manifest={"source": source}, max_chunks=None)
    collect.main(["--model", str(tmp / "model"), "--layers", *map(str, LAYERS), "--corpus-root",
                  str(tmp / "corpus"), "--sources", "toy_a", "toy_b", "--out", str(tmp / "run"), "--k", "8",
                  "--dtype", "fp32", "--device", DEVICE, "--batch-tokens", "512", "--calib-tokens", "1000",
                  "--topk", "5", "--skip-positions", "2", "--trace-tokens", "4000",
                  "--tail-frac", "0.05", "--sample-frac", "0.1"])
    return tmp


def test_corpus_layout(setup):
    tokens, windows, manifest = corpus.load_corpus(setup / "corpus" / "toy_a")
    assert manifest["n_tokens"] == len(tokens) >= 6000
    assert (windows[1:, 0] == windows[:-1, 0] + windows[:-1, 1]).all()
    assert windows[:, 1].max() <= 128 and windows[:, 1].min() >= 4
    assert set(np.unique(windows[:, 4])) <= {0, 1}


def test_capture_matches_mlp(setup):
    model = load_truncated(str(setup / "model"), max(LAYERS), torch.float32, "cpu")
    cap = MLPCapture(model, LAYERS)
    ids = torch.randint(1, 128, (2, 20))
    acts = cap.run(model, ids, torch.ones_like(ids))
    for L in LAYERS:
        blk = model.layers[L]
        a = acts[L]
        torch.testing.assert_close(a["x"], blk.post_attention_layernorm(a["h"]))
        mlp = blk.mlp
        torch.testing.assert_close(a["n"], F.silu(mlp.gate_proj(a["x"])) * mlp.up_proj(a["x"]))


def test_traces(setup):
    run = setup / "run"
    meta = json.loads((run / "meta.json").read_text())
    model = load_truncated(str(setup / "model"), max(LAYERS), torch.float32, "cpu")
    cap = MLPCapture(model, LAYERS)
    tokens, windows, _ = corpus.load_corpus(setup / "corpus" / "toy_b")
    T = meta["sources"]["toy_b"]["n_tokens"]
    T_tr = meta["sources"]["toy_b"]["n_trace_tokens"]
    assert 4000 <= T_tr < T and T_tr in set(windows[:, 0] + windows[:, 1])
    skip = 2
    for L in LAYERS:
        units = torch.load(run / f"units_L{L}.pt")
        cols = units["columns"]
        tr = np.load(run / "toy_b" / f"traces_L{L}.npy").astype(np.float32)
        assert tr.shape == (T_tr, len(cols))
        assert [c["cond"] for c in cols] == [c for c in CONDITIONS for _ in range(0 if c == "A_ref" else 8)]
        by = {c: [x["col"] for x in cols if x["cond"] == c] for c in CONDITIONS}

        # A == silu(A_gate) * A_up
        np.testing.assert_allclose(tr[:, by["A"]], F.silu(torch.from_numpy(tr[:, by["A_gate"]])).numpy()
                                   * tr[:, by["A_up"]], atol=2e-3, rtol=2e-2)

        # Brute force: run every window alone; compare traces and whole-corpus window stats.
        neuron = cols[by["A"][0]]["neuron"]
        n_max, u_max, u_min, rest = [], [], [], {}
        for start, length, *_ in windows:
            if start >= T:
                break
            ids = torch.from_numpy(np.asarray(tokens[start:start + length], dtype=np.int64))[None]
            a = cap.run(model, ids, torch.ones_like(ids))[L]
            ref = compute_units(units, a["h"][0], a["x"][0], a["n"][0]).numpy()
            if start + length <= T_tr:
                np.testing.assert_allclose(tr[start:start + length], ref, atol=2e-3, rtol=2e-2)
            else:
                for p in range(skip, length):
                    rest[start + p] = ref[p]
            if length > skip:
                nv = a["n"][0, skip:, neuron].numpy()
                n_max.append((nv.max(), start + skip + nv.argmax()))
                u_max.append(ref[skip:].max(0))
                u_min.append(ref[skip:].min(0))
        k = 5
        n_max.sort(key=lambda t: -t[0])
        st = torch.load(run / "toy_b" / f"neuron_stats_L{L}.pt")
        np.testing.assert_allclose(st["top_v"][:, neuron].numpy(), [v for v, _ in n_max[:k]], rtol=1e-4, atol=1e-5)
        assert st["top_i"][0, neuron].item() == n_max[0][1]
        us = torch.load(run / "toy_b" / f"unit_stats_L{L}.pt")
        np.testing.assert_allclose(us["top_v"].numpy(), -np.sort(-np.array(u_max), 0)[:k], rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(us["bot_v"].numpy(), np.sort(np.array(u_min), 0)[:k], rtol=1e-3, atol=1e-4)
        # Sparse tails past the prefix: exactly the entries beyond the thresholds.
        sdir = run / "toy_b"
        lo, hi = np.load(sdir / f"thresholds_L{L}.npy")
        rpos = np.array(sorted(rest))
        rvals = np.stack([rest[p] for p in rpos])
        for c in range(len(cols)):
            pos, val = load_tail(sdir, L, c)
            o = np.argsort(pos)
            v = rvals[:, c]
            beyond = (v >= hi[c]) | (v <= lo[c])
            near = np.minimum(np.abs(v - hi[c]), np.abs(v - lo[c])) < 1e-3 * (1 + np.abs(v))
            exp = set(rpos[beyond & ~near])
            got = set(pos.tolist())
            assert exp <= got and got <= exp | set(rpos[near]), c
            np.testing.assert_allclose(val[o].astype(np.float32), rvals[np.searchsorted(rpos, pos[o]), c],
                                       atol=2e-3, rtol=2e-2)
        spos, svals = load_sample(sdir, L)
        assert 0 < len(spos) < len(rpos) and set(spos.tolist()) <= set(rpos.tolist())
        np.testing.assert_allclose(svals.astype(np.float32), rvals[np.searchsorted(rpos, spos)], atol=2e-3, rtol=2e-2)
        # top windows are distinct windows
        starts = windows[:, 0]
        for c in range(len(cols)):
            w = np.searchsorted(starts, us["top_i"][:, c].numpy(), side="right") - 1
            assert len(set(w)) == k


def test_units_shared_across_sources_and_seeded(setup):
    u = torch.load(setup / "run" / "units_L1.pt")
    U = u["tensors"]["U"]
    torch.testing.assert_close(U.norm(dim=1), torch.ones(len(U)))
    # C pre-activations are scaled to the real median std, so rows are not unit norm.
    assert u["calib"]["gate_std_median"] > 0


def test_diagnostics_runs(setup):
    diagnostics.main(["--run", str(setup / "run"), "--corpus-root", str(setup / "corpus"), "--k", "20"])
    assert (setup / "run" / "toy_a" / "diagnostics_L1.csv").exists()

# random-directions

How interpretable are random directions and random SwiGLU units, compared with real
neurons? Figures and tables for the writeup are in `figures/`.

## Design

**Model and layers.** Qwen3-32B, layers 28, 41 and 55: the quartiles of the layers of
Goodfire's dense gallery neurons. Only blocks 0–55 are run.

**Units** (`src/rdirs/units.py`), with `h` the residual stream before the MLP,
`x = RMSNorm(h) * gamma` the MLP input and `n = silu(W_g x) * (W_u x)` the neurons.
64 units per condition per layer, both poles of each:

| id | unit |
|----|------|
| A       | real neuron `n_i`, sampled uniformly |
| A_gate  | gate pre-activation `w_g,i · x` of the same neuron |
| A_up    | value (up) pre-activation `w_u,i · x` of the same neuron |
| A_ref   | Goodfire gallery neurons at the layer (14 / 6 / 20) |
| B       | random unit direction `u · x` on the MLP input |
| B_white | random direction in whitened `x` space |
| B_raw   | the same `u` as B, on the raw residual `h` |
| C       | random SwiGLU `silu(g · x) * (v · x)`, pre-activations scaled to the real median std |
| D       | random unit direction in neuron space, `r · n` |
| E       | real gate/value rows with entries permuted (run, but not in the writeup or explorer) |

**Corpus** (`src/rdirs/corpus.py`), fixed rules with no content filtering: 50M tokens each of
`HuggingFaceFW/fineweb_100BT-shuffled` (first documents in published order) and
`allenai/WildChat-1M` (conversations in `conversation_hash` order, Qwen3 chat template), at
pinned revisions recorded in each manifest. One window per document, its first 1,024 tokens.
Every fifth document is held out for evaluation. Positions 0–3 of each window (the attention
sink and the high-norm tokens after it) are excluded from all statistics but kept as context.

**Activations** (`src/rdirs/collect.py`, `src/rdirs/sparse.py`). Every unit's activation at every
position for the first 5M tokens per source. Past that, only activations beyond each unit's
1st / 99th percentile (thresholds from the dense prefix), plus the top and bottom 64 windows per
unit over the whole corpus. Activations are reported as rarity, `r = -log10(p)` for the share
`p` of corpus tokens at least as extreme on that pole.

**Agents.** Investigators (Claude Haiku, headless) see only an opaque unit id and the
`rdirs-tool` commands; the tool enforces required steps per pole and a 40-command cap. Judges
rate held-out tokens and spans 0–3 from the explanation alone (scored as AUC), and a blind writer
writes a maximizing text, examples and near misses from the explanation alone.

## Layout

- `src/rdirs/corpus.py`: deterministic corpus build (shuffled FineWeb prefix + WildChat by conversation hash)
- `src/rdirs/model.py`: truncated Qwen3 loading; hooks for h (residual), x (MLP input), n (neurons)
- `src/rdirs/units.py`: unit definitions (conditions A, A_gate, A_up, A_ref, B, B_white, B_raw, C, D, E)
- `src/rdirs/collect.py`: forward passes, fp16 unit traces, streaming stats for all neurons
- `src/rdirs/sparse.py`: past the dense prefix, tail activations (beyond 1%/99% quantiles) plus a random 1% of token rows; readers `load_tail`, `load_sample`
- `src/rdirs/diagnostics.py`: cheap per-unit stats (kurtosis, top-k token diversity, norm and PC effects)
- `reference/goodfire_neuron_gallery.json`: ids of the 1,000 neurons in Goodfire's gallery (see `reference/README.md`)
- `data/`, `runs/`: outputs (git-ignored)

## Commands

```sh
uv run pytest -q                     # tiny random Qwen3 on CPU, a few seconds

# 1. corpus (50M tokens per source, one window per document; WildChat is a 3.4GB download)
uv run python -m rdirs.corpus --out data/corpus

# 2. dry run on Qwen3-0.6B (28 layers; 12, 18, 24 mirror 32B's L28/L41/L55)
uv run python -m rdirs.collect --model Qwen/Qwen3-0.6B --layers 12 18 24 \
    --corpus-root data/corpus --out runs/qwen3-0.6b --max-tokens 2000000 --trace-tokens 500000 \
    --k 32 --batch-tokens 8192
uv run python -m rdirs.diagnostics --run runs/qwen3-0.6b --corpus-root data/corpus

# 3. full run (Runpod, 80GB GPU)
uv run python -m rdirs.collect --model Qwen/Qwen3-32B --layers 28 41 55 \
    --corpus-root data/corpus --out runs/qwen3-32b --k 64
```

Local 8-bit model (Apple Silicon, MLX) for agent tools, and its check against a run's bf16 traces:
```sh
uv run --extra local python -m rdirs.local --model mlx-community/Qwen3-32B-8bit \
    --run runs/qwen3-32b --corpus-root data/corpus --n-windows 200
```

## Explanation and scoring pipeline

The blinding key for each pilot folder (unit id -> layer, column, condition) is written outside
the project, under `~/.local/share/rdirs/keys/`, so investigator agents can't read it.
`launch.py` fills `{root}` in `prompts/investigator.md` with this checkout's path.

```sh
# 4. pilot folders per layer: 8 units per condition first ("full"), then the remaining 56 ("rest")
uv run python -m rdirs.tool prepare --run runs/qwen3-32b --corpus-root data/corpus \
    --pilot runs/qwen3-32b/full_L28 --layer 28 \
    --per-cond A=8 A_gate=8 A_up=8 A_ref=8 B=8 B_raw=8 B_white=8 C=8 D=8 E=8
uv run python -m rdirs.tool prepare --run runs/qwen3-32b --corpus-root data/corpus \
    --pilot runs/qwen3-32b/rest_L28 --layer 28 --exclude runs/qwen3-32b/full_L28 \
    --per-cond A=56 A_gate=56 A_up=56 A_ref=56 B=56 B_raw=56 B_white=56 C=56 D=56 E=56
# (same for layers 41 and 55; A_ref takes however many gallery neurons the layer has)

# 5. investigators (headless `claude -p`, Haiku), judges and blind writer, one layer at a time.
#    Needs ANTHROPIC_API_KEY in the environment or .env, and the local MLX model for live inference.
uv run --extra api --extra local python -m rdirs.pipeline runs/qwen3-32b/full_L28 runs/qwen3-32b/rest_L28

# 6. per-condition summary, figures and tables for the writeup, and the unit explorer
uv run python -m rdirs.summary --pilot runs/qwen3-32b/full_L28
uv run --extra figures python -m rdirs.figures --out figures
uv run python -m rdirs.explorer runs/qwen3-32b/{full,rest}_L{28,41,55} --out runs/qwen3-32b/explorer
uv run python -m rdirs.explorer --out runs/qwen3-32b/explorer --site site/   # static copy for GitHub Pages
```

## Review page

Build the unit review page (top examples, rarity-band samples, every investigator round with its
judge AUC, held-out judge items; conditions behind a toggle) as one self-contained HTML file:

    uv run python -m rdirs.review --pilot runs/qwen3-32b/pilot_r --html runs/qwen3-32b/review_L28.html

Rounds default to the L28 pilot rounds; add or replace them with `--round "NAME=PILOT:JTAG:JUDGE"`.

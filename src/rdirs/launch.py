"""Run investigator agents headless with `claude -p`, one process per unit.

Each agent gets prompts/investigator.md (filled in), only the Bash tool, and permission to run
only `uv run rdirs-tool ...`; anything else is denied by the permission layer, not just the prompt.
`--bare` skips CLAUDE.md, auto-memory and hooks, so agents see nothing about the project beyond
the prompt and the tool. Auth is ANTHROPIC_API_KEY (read once here, from the environment or .env).

The pilot is passed to each agent's tool calls via RDIRS_PILOT, so rounds on different pilots can
run at the same time. Per-unit output (result text, turns, tokens, cost) goes to
<pilot>/agent_runs/<uid>.json; results themselves are recorded by `rdirs-tool submit` as before.

  uv run --extra api python -m rdirs.launch --pilot runs/qwen3-32b/pilot_x [--units u23c9,u59cd]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .api_judge import _api_key

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT / "prompts" / "investigator.md"


def run_unit(uid: str, pilot: Path, args, env: dict) -> dict:
    prompt = (PROMPT.read_text().replace("{uid}", uid).replace("{model_name}", args.model_name)
              .replace("{root}", str(ROOT)))
    cmd = ["claude", "-p", "--bare", "--model", args.model, "--effort", args.effort,
           "--tools", "Bash", "--allowedTools", "Bash(uv run rdirs-tool:*)",
           "--permission-mode", "dontAsk", "--output-format", "json",
           "--no-session-persistence", "--max-budget-usd", str(args.max_usd)]
    t0 = time.time()
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=ROOT,
                       env={**env, "RDIRS_PILOT": str(pilot)}, timeout=args.timeout)
    rec = {"uid": uid, "model": args.model, "effort": args.effort, "seconds": round(time.time() - t0),
           "returncode": p.returncode}
    try:
        rec["output"] = json.loads(p.stdout)
    except json.JSONDecodeError:
        rec["stdout"], rec["stderr"] = p.stdout[-4000:], p.stderr[-4000:]
    res = pilot / "results" / f"{uid}.json"
    rec["poles_recorded"] = sorted(json.loads(res.read_text())) if res.exists() else []
    out = pilot / "agent_runs"
    out.mkdir(exist_ok=True)
    (out / f"{uid}.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--units", default=None, help="comma-separated uids (default: all in <pilot>/units)")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--model-name", default="Qwen3-32B", help="fills {model_name} in the prompt")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-usd", type=float, default=1.0, help="per-unit spend cap passed to claude -p")
    ap.add_argument("--timeout", type=int, default=1800, help="per-unit wall-clock limit, seconds")
    args = ap.parse_args(argv)

    pilot = args.pilot.resolve()
    uids = args.units.split(",") if args.units else sorted(p.name for p in (pilot / "units").iterdir())
    key = _api_key()
    if not key:
        sys.exit("no ANTHROPIC_API_KEY in the environment or ./.env")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}  # don't inherit this session
    env["ANTHROPIC_API_KEY"] = key

    with ThreadPoolExecutor(args.workers) as ex:
        recs = list(ex.map(lambda u: run_unit(u, pilot, args, env), uids))
    for r in recs:
        o = r.get("output", {})
        u = o.get("usage", {})
        print(f"{r['uid']}: poles {','.join(r['poles_recorded']) or 'NONE'}  turns {o.get('num_turns')}  "
              f"cost ${o.get('total_cost_usd', float('nan')):.3f}  in {u.get('input_tokens')} "
              f"cache-read {u.get('cache_read_input_tokens')} out {u.get('output_tokens')}  {r['seconds']}s"
              + ("" if r["returncode"] == 0 else f"  rc={r['returncode']}"))
    tot = sum(r.get("output", {}).get("total_cost_usd", 0) for r in recs)
    print(f"total ${tot:.2f} for {len(recs)} units")


if __name__ == "__main__":
    main()

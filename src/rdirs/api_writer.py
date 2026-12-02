"""Run the blind writer through the Claude API: one request per task, structured JSON output.

Writes <pilot>/scoring/writer_out{wtag}.json in the same format the subagent writer used, so
`python -m rdirs.scoring score-writer --pilot P --wtag WTAG` scores it (that step runs the texts
through the local model server). Token usage per task goes to writer_usage{wtag}.json.

  uv run --extra api python -m rdirs.api_writer --pilot runs/qwen3-32b/pilot_r --wtag _hapi
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from .api_judge import _api_key

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "writer_api.md"
COUNTS = {"blind_max": 1, "examples": 5, "near_misses": 5}  # matches prompts/writer_api.md
# A single blind-max text is a string, not a list, so the writer can't hedge with several attempts.
SCHEMA = {"type": "object",
          "properties": {k: ({"type": "string"} if n == 1 else {"type": "array", "items": {"type": "string"}})
                         for k, n in COUNTS.items()},
          "required": list(COUNTS), "additionalProperties": False}


def write_task(client: anthropic.Anthropic, task: dict, template: str, model: str, effort: str) -> tuple[dict, dict]:
    for attempt in range(2):
        resp = client.messages.create(
            model=model, max_tokens=16000,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": template.replace("{explanation}", task["explanation"])}],
        )
        if resp.stop_reason != "refusal":
            break
    if resp.stop_reason == "refusal":
        # Declined twice: skip this task (score-writer only scores tasks present in the output).
        cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
        print(f"{task['task']}: refused twice (category {cat}); skipped", flush=True)
        u = resp.usage
        return None, {"input": u.input_tokens, "output": u.output_tokens, "request_id": resp._request_id,
                      "refused": cat or True}
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"{task['task']}: stop_reason {resp.stop_reason}")
    out = json.loads(next(b.text for b in resp.content if b.type == "text"))
    out = {k: [v] if isinstance(v, str) else v for k, v in out.items()}
    bad = {k: len(out[k]) for k, n in COUNTS.items() if len(out[k]) != n}
    out = {k: out[k][:n] for k, n in COUNTS.items()}  # schema can't pin array length; trim extras
    u = resp.usage
    return out, {"input": u.input_tokens, "output": u.output_tokens, "request_id": resp._request_id,
                 **({"wrong_counts": bad} if bad else {})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--wtag", default="_hapi", help="suffix for this writer's outputs")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--tasks", default=None, help="comma-separated task ids (default: all)")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args(argv)

    key = _api_key()
    if not key:
        sys.exit("no ANTHROPIC_API_KEY in the environment or ./.env")
    client = anthropic.Anthropic(api_key=key)
    template = PROMPT.read_text()
    sd = args.pilot / "scoring"
    tasks = json.loads((sd / "writer_task.json").read_text())
    if args.tasks:
        keep = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["task"] in keep]

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda t: write_task(client, t, template, args.model, args.effort), tasks))
    out = {t["task"]: r for t, (r, _) in zip(tasks, results) if r is not None}
    usage = {t["task"]: u for t, (_, u) in zip(tasks, results)}
    (sd / f"writer_out{args.wtag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (sd / f"writer_usage{args.wtag}.json").write_text(json.dumps(
        {"model": args.model, "effort": args.effort, "tasks": usage}, indent=1))
    ti, to = sum(u["input"] for u in usage.values()), sum(u["output"] for u in usage.values())
    short = [t for t, u in usage.items() if "wrong_counts" in u]
    print(f"{len(out)} tasks written with {args.model} (effort {args.effort}); "
          f"tokens in {ti:,} / out {to:,} (per task {ti // len(out):,} / {to // len(out):,})"
          + (f"; wrong text counts in {short}" if short else ""))


if __name__ == "__main__":
    main()

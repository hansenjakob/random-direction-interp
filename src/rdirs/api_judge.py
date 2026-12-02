"""Run the judge through the Claude API: one request per task, structured JSON output.

Writes <pilot>/scoring/judge_out{tag}{jtag}.json in the same format the subagent judges used,
so `python -m rdirs.scoring score-judge --pilot P --tag TAG --jtag JTAG` scores it unchanged.
Token usage per task goes to judge_usage{tag}{jtag}.json.

The API key is read from ANTHROPIC_API_KEY in the environment, else from ./.env
(read once; with 1Password secret injection this triggers an auth prompt).

  uv run --extra api python -m rdirs.api_judge --pilot runs/qwen3-32b/pilot_r --tag _r --jtag _hapi
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import dotenv_values

from .scoring import format_judge_task

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "judge_api.md"


def _api_key() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    env = Path(".env")
    if not env.exists():
        return None
    # With 1Password's mounted .env, a read returns nothing while another process has it open,
    # so retry a few times before giving up.
    for attempt in range(4):
        key = dotenv_values(env).get("ANTHROPIC_API_KEY")
        if key:
            return key
        time.sleep(2)
    return None


def _schema(ids: list[str]) -> dict:
    return {"type": "object",
            "properties": {i: {"type": "integer", "enum": [0, 1, 2, 3]} for i in ids},
            "required": ids, "additionalProperties": False}


def judge_task(client: anthropic.Anthropic, task: dict, template: str, model: str, effort: str) -> tuple[dict, dict]:
    # Items are shown as 00, 01, ... within the request, so every task with the same number of items
    # shares one output schema (the API limits how often new schemas are compiled).
    orig = [it["id"] for it in task["items"]]
    task = {**task, "items": [{**it, "id": f"{k:02d}", "text": it["text"].replace("⟦", "[[").replace("⟧", "]]")}
                              for k, it in enumerate(task["items"])]}
    ids = [it["id"] for it in task["items"]]
    schema = SINGLE_SCHEMA if len(ids) == 1 else _schema(ids)
    for attempt in range(2):
        resp = client.messages.create(
            model=model, max_tokens=16000,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": template.replace("{task}", format_judge_task(task))}],
        )
        if resp.stop_reason != "refusal":
            break
    if resp.stop_reason == "refusal":
        # Excerpts are raw web/chat text (e.g. "ignore previous instructions"); a declined task is
        # left unrated rather than stopping the run. score-judge skips unrated items.
        cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
        print(f"{task['task']}: refused twice (category {cat}); left unrated", flush=True)
        u = resp.usage
        return {}, {"input": u.input_tokens, "output": u.output_tokens, "request_id": resp._request_id,
                    "refused": cat or True}
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"{task['task']}: stop_reason {resp.stop_reason}")
    out = json.loads(next(b.text for b in resp.content if b.type == "text"))
    out = {orig[0]: out["rating"]} if len(ids) == 1 else {orig[int(k)]: v for k, v in out.items()}
    u = resp.usage
    return out, {"input": u.input_tokens, "output": u.output_tokens, "request_id": resp._request_id}


SINGLE_SCHEMA = {"type": "object", "properties": {"rating": {"type": "integer", "enum": [0, 1, 2, 3]}},
                 "required": ["rating"], "additionalProperties": False}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--tag", default="_r", help="judge task suffix (judge_task{tag}.json)")
    ap.add_argument("--jtag", default="_hapi", help="suffix for this judge's outputs")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--tasks", default=None, help="comma-separated task ids (default: all)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--prompt", type=Path, default=PROMPT, help="prompt template (judge_api_span.md for span tasks)")
    ap.add_argument("--single", action="store_true", help="one request per item instead of per task")
    ap.add_argument("--shuffle", type=int, default=None, help="reorder items within each task with this seed")
    args = ap.parse_args(argv)

    key = _api_key()
    if not key:
        sys.exit("no ANTHROPIC_API_KEY in the environment or ./.env")
    client = anthropic.Anthropic(api_key=key)
    template = args.prompt.read_text()
    sd = args.pilot / "scoring"
    tasks = json.loads((sd / f"judge_task{args.tag}.json").read_text())
    if args.tasks:
        keep = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["task"] in keep]
    if args.shuffle is not None:  # same items, different order within each task
        rng = random.Random(args.shuffle)
        tasks = [{**t, "items": rng.sample(t["items"], len(t["items"]))} for t in tasks]
    # one request per task, or (--single) one request per item
    reqs = [(t["task"], {**t, "items": [it]}) for t in tasks for it in t["items"]] if args.single \
        else [(t["task"], t) for t in tasks]

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda r: judge_task(client, r[1], template, args.model, args.effort), reqs))
    out, usage = {}, {}
    for (tid, _), (r, u) in zip(reqs, results):
        out.setdefault(tid, {}).update(r)
        acc = usage.setdefault(tid, {"input": 0, "output": 0, "requests": 0})
        acc["input"] += u["input"]
        acc["output"] += u["output"]
        acc["requests"] += 1
        if u.get("refused"):
            acc["refused"] = u["refused"]
    (sd / f"judge_out{args.tag}{args.jtag}.json").write_text(json.dumps(out, indent=1))
    (sd / f"judge_usage{args.tag}{args.jtag}.json").write_text(json.dumps(
        {"model": args.model, "effort": args.effort, "tasks": usage}, indent=1))
    ti, to = sum(u["input"] for u in usage.values()), sum(u["output"] for u in usage.values())
    print(f"{len(out)} tasks judged with {args.model} (effort {args.effort}); "
          f"tokens in {ti:,} / out {to:,} (per task {ti // len(out):,} / {to // len(out):,})")


if __name__ == "__main__":
    main()

"""Run the full pipeline for prepared pilot folders, one layer at a time, reading the API key once.

Per folder: start the model server, run investigators on units without both poles recorded
(stalled units get one retry with a fresh log), build the paired judge set, judge and score
both variants, write and score the blind-max/writer texts, stop the server. Safe to rerun:
finished investigators are skipped and finished judge/writer outputs are kept.

  uv run --extra api --extra local python -m rdirs.pipeline runs/qwen3-32b/rest_L28 runs/qwen3-32b/rest_L41
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import api_judge, api_writer, launch, scoring

JUDGES = (("_p_tok", "prompts/judge_api.md"), ("_p_span", "prompts/judge_api_span.md"))


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def start_server(pilot: Path) -> subprocess.Popen:
    logf = pilot / "server.log"
    start = logf.stat().st_size if logf.exists() else 0  # only look at what this server writes
    out = open(logf, "a")
    proc = subprocess.Popen(["uv", "run", "--extra", "local", "python", "-u", "-m", "rdirs.tool", "serve",
                             "--pilot", str(pilot)], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(900):
        time.sleep(1)
        with open(logf) as f:
            f.seek(start)
            text = f.read()
        if "serving" in text:
            log(text.strip().splitlines()[-1])
            return proc
        if proc.poll() is not None:
            break
    stop_server(proc)
    raise RuntimeError(f"server for {pilot} did not start; see {pilot / 'server.log'}")


def stop_server(proc: subprocess.Popen):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def unfinished(pilot: Path) -> list[str]:
    todo = []
    for d in sorted((pilot / "units").iterdir()):
        res = pilot / "results" / f"{d.name}.json"
        if not (res.exists() and {"pos", "neg"} <= set(json.loads(res.read_text()))):
            todo.append(d.name)
    return todo


def investigate(pilot: Path, workers: int):
    todo = unfinished(pilot)
    for attempt in (1, 2):
        if not todo:
            return
        log(f"investigators: {len(todo)} units (attempt {attempt})")
        launch.main(["--pilot", str(pilot), "--units", ",".join(todo), "--workers", str(workers)])
        todo = unfinished(pilot)
        for u in todo:  # set partial logs aside so the retry starts from zero commands
            for f in (pilot / "logs" / f"{u}.jsonl", pilot / "agent_runs" / f"{u}.json"):
                if f.exists():
                    f.rename(f.with_name(f"{f.stem}.attempt{attempt}{f.suffix}"))
    if todo:
        log(f"still unfinished after retry: {todo}")


def run_pilot(pilot: Path, workers: int):
    sd = pilot / "scoring"
    proc = start_server(pilot)
    try:
        investigate(pilot, workers)
        if not (sd / "judge_task_p_tok.json").exists():
            scoring.main(["make-judge", "--pilot", str(pilot), "--tag", "_p", "--level", "pair", "--n", "12", "--top", "6"])
        for tag, prompt in JUDGES:
            if not (sd / f"judge_out{tag}_hapi.json").exists():
                log(f"judge {tag}")
                api_judge.main(["--pilot", str(pilot), "--tag", tag, "--jtag", "_hapi", "--prompt", prompt, "--workers", "8"])
            scoring.main(["score-judge", "--pilot", str(pilot), "--tag", tag, "--jtag", "_hapi"])
        if not (sd / "writer_out_hapi.json").exists():
            log("writer")
            scoring.main(["make-writer", "--pilot", str(pilot)])
            api_writer.main(["--pilot", str(pilot), "--wtag", "_hapi", "--workers", "8"])
        scoring.main(["score-writer", "--pilot", str(pilot), "--wtag", "_hapi"])
    finally:
        stop_server(proc)
    log(f"{pilot} done")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pilots", type=Path, nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    key = api_judge._api_key()
    if not key:
        sys.exit("no ANTHROPIC_API_KEY (is 1Password locked, or is something else reading .env?)")
    os.environ["ANTHROPIC_API_KEY"] = key
    log("key ok")
    for p in args.pilots:
        run_pilot(p, args.workers)
    log("ALL DONE")


if __name__ == "__main__":
    main()

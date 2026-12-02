# Agent prompts

Templates for the subagents in the explanation pipeline. Placeholders in `{braces}` are filled in per launch; literal JSON braces in the examples are part of the text.

| File | Role | Placeholders | Used with |
|---|---|---|---|
| `investigator.md` | Explains one unit (both poles) through `rdirs-tool` | `{uid}`, `{model_name}`, `{root}` | Haiku rounds 2–3 (Opus/Sonnet/Haiku round 1 used the same text, except `submit` took `--chat`, there was no command cap, and the expected count was 20–50) |
| `judge.md` | Rates held-out tokens 0–3 from an explanation; scored as AUC by `rdirs.scoring score-judge` | `{task_file}`, `{first}`, `{last}`, `{n_tasks}`, `{out_file}` | Tasks split in two halves (j00–j09, j10–j19) per agent |
| `writer.md` | Writes blind-max, example and near-miss texts from an explanation; scored by `score-writer` | `{task_file}`, `{n_tasks}`, `{out_file}` | Dropped for Haiku repeats (did not separate conditions) |

Notes:
- The investigator never sees the condition. The pilot it reads from is set by `.rdirs-pilot` (or `RDIRS_PILOT`), so run one investigator round at a time.
- Output file names follow `judge_out{tag}{jtag}_{a,b}.json` / `writer_out{wtag}.json` in `<pilot>/scoring/`; merge judge halves into `judge_out{tag}{jtag}.json` before scoring.
- The tool enforces the required steps and the 40-command cap regardless of prompt wording, so prompt edits can loosen guidance but not those checks (see `REQUIRED` and `MAX_COMMANDS` in `src/rdirs/tool.py`).

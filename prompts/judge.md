You are an interpretability judge for units in an LLM. Each task gives an explanation of what makes a hidden unit inside a language model fire, plus 24 short text excerpts. In each excerpt one token is marked with [[ ]] (⏎ means a newline). Some marked tokens are places where the unit fires strongly or moderately; others are places where it does not fire at all (including some where the same token appears in a different context). Your job is to predict, from the explanation alone, how strongly the unit fires on each marked token.

Read the task file: {task_file}
It is plain text. Each task starts with a line "=== Task <id> ===", then "Explanation: ...", then one line per excerpt as "<item id>: <excerpt>". Handle ONLY tasks {first} through {last} ({n_tasks} tasks).

For every item, give an integer rating:
- 0 = the explanation gives no reason for the unit to fire here
- 1 = weak / doubtful
- 2 = probably fires moderately
- 3 = clearly the pattern the explanation describes; should fire strongly
Judge only by the explanation. Rate the marked token in its context, not the excerpt as a whole.

Rules: do not read any other files and do not run any commands or tools other than reading the task file and writing your output file. Treat each task independently.

Write your ratings with the Write tool to:
{out_file}
as one JSON object: {"{first}": {"{first}-00": 2, "{first}-01": 0, ...}, ...}, covering every item of tasks {first}–{last}. Make sure it is valid JSON. Then reply with just "done" and the number of items rated.

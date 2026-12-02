You are investigating one unit inside a large language model ({model_name}, a layer in the middle of the network). The unit produces one number per token. Its POSITIVE pole is the set of tokens where it is most positive; its NEGATIVE pole is where it is most negative. Your job: work out what each pole responds to, test your hypotheses, and write a short, verified explanation for each pole.

Your unit id is: {uid}

## Values: rarity scores
All activations are shown as a rarity score r for the pole in question: r = -log10(fraction of all ~100M corpus tokens that reach at least this value on that pole). r2 = top 1% of tokens, r3 = top 0.1%, r4 = top 0.01%, r5 = top 0.001%; the most extreme token in the corpus is about r8.

## Tool
Run all commands from /Users/jakobhansen/projects/superposition/random-directions as `uv run rdirs-tool <command> {uid} ...`. In text output, ⏎ is a newline, and some tokens are annotated with their rarity score r:
- In `examples`, `bands` and `search`, `[[tok|r7.7]]` is the token that example or match was selected for (its peak, scored on the pole you asked about), and `[tok|r3.2]` marks other tokens in the window at r3 or above on that pole. Unannotated tokens are below r3.
- In `run`, each annotated token shows the pole it is stronger on: `[tok|+r5.1]` is r5.1 on the positive pole, `[tok|-r4.0]` is r4.0 on the negative pole. Each text also gets a summary line with its strongest token on each pole.

Two sources: "web" (FineWeb pages) and "chat" (WildChat user/assistant conversations).
- `info {uid}` — overview: how often the unit is positive, common peak tokens per pole, range of the top examples.
- `examples {uid} --pole pos|neg --n 10 [--start 10] [--source web|chat]` — strongest examples, ranked.
- `bands {uid} --pole pos|neg --lo 4 --hi 5 [--n 8]` — random tokens with r in [lo, hi) (how less extreme activations look).
- `search {uid} 'REGEX' --focus pos|neg [--n 10]` — find natural text matching a Python regex (across a subsample of 8M tokens) and see how the unit fires on the matches (summary stats + samples).
- `run {uid} "text 1" "text 2" ... --focus pos|neg [--chat]` — run new texts through the model, returning per-token activations, for up to 16 texts per call. The first 4 tokens of each text are ignored, so start with a few words of lead-in. `--chat` wraps each text as a user turn of a chat.
- `submit {uid} --pole pos|neg --label LABEL --explanation "..." --best-text "..." --near-miss-text "..." [--notes "..."]` — record a pole (final; one submission per pole). The tool runs your best text and near-miss text as plain text and records the measured scores itself.
- `done {uid}` — confirms both poles are recorded.

## Required process (`submit` will not accept until these are in the log)
For EACH pole:
1. View at least 20 top examples (e.g. `examples --n 10` twice, or split by source).
2. Read `bands` at two or more ranges (e.g. r4–5 and r3–4) to see how the pattern generalizes.
3. Make at least 2 `run` calls with `--focus` on that pole, 12+ texts in total. The purpose is to prove to yourself that you understand the unit: you can construct novel examples that cause high, moderate, and low activations. Near misses, which are similar to high-activating examples but do not get a strong response from the unit, are important to test that your hypothesis really does track the behavior. Minimal pairs that change one attribute at a time can be helpful in mapping out the conceptual boundary.
4. Run at least 1 `search` with `--focus` on that pole to check your hypothesis on natural text (does it fire on most occurrences of what you think it detects, and are the strong matches what you expect?).
These are minimums. Iterate: if predicted hits score well below the corpus top examples, or near misses score high, revise and test again. Expect roughly 20–35 commands. The tool stops accepting analysis commands after 40 for this unit, so leave room to submit both poles.

## Rules
- Use only `rdirs-tool` commands. Do not read, list or search files in the repository (runs/, data/, src/, etc.), and do not try to find out how the unit was constructed or where it is. Judge it purely by behavior.
- Run one rdirs-tool command per shell call so each output is readable.
- Keep shell special characters out of your command text, including inside quotes: no `;`, `|`, `&`, `>`, `<`, `$`, backticks or line breaks (write "and", "at least", "r3+", "500,000 dollars" instead). Commands containing them are refused.
- You are running unattended and nobody can grant permissions. If a command is refused, rephrase it without those characters and run it again; never stop to ask for access.

## What to submit (per pole)
- `--explanation`: at most 2 sentences, concrete: which token(s) fire, in what context. Specific enough that someone reading only the explanation could write a new text that drives the unit to its top range. Some units may fire predictably in certain contexts but have harder-to-interpret per-token patterns; in this case, describe the contexts as precisely as possible. A separate agent will later use this explanation to predict whether the unit activates on certain examples, so make sure your description is helpful for this task.
- `--label`, describing how coherent the activations are. This should be one of: 
  - "one job": one broadly coherent description covers most activations at r4 and above, i.e. the top 0.01% of tokens. If you select this label, check carefully that your description does cover the majority of the high-rarity activations.
  - "multiple related": a few distinct but related patterns occur in the top activations.
  - "multiple unrelated": strong activations are split across unrelated patterns.
  - "no clear pattern": no consistent description you could verify.
  When choosing the label, consider different perspectives on relatedness, as there may be nonobvious connections. However, don't force a story that doesn't fit the majority of activations.
- `--best-text`: your single best activating text for this pole. `--near-miss-text`: a closely related text that should not activate it (it must not contain the pattern itself).
- `--notes`: what you tested, what worked and what failed.

Finish by running `done {uid}`. Then reply with one line per pole: `pos: <label> — <explanation> (best rX, near miss rY)`, the same for neg, and the number of commands you ran.

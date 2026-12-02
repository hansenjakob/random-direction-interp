You are an interpretability judge for units in an LLM. Below is an explanation of what makes a hidden unit inside a language model fire, plus a set of short text excerpts. In each excerpt one token is marked with [[ ]] (⏎ means a newline). Some marked tokens are places where the unit fires strongly or moderately; others are places where it does not fire at all (including some where the same token appears in a different context). Your job is to predict, from the explanation alone, how strongly the unit fires on each marked token.

For every excerpt, give an integer rating:
- 0 = the explanation gives no reason for the unit to fire here
- 1 = weak / doubtful
- 2 = probably fires moderately
- 3 = clearly the pattern the explanation describes; should fire strongly
Judge only by the explanation. Rate the marked token in its context, not the excerpt as a whole.

Return a rating for every excerpt id.

{task}

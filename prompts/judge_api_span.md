You are an interpretability judge for units in an LLM. Below is an explanation of what makes a hidden unit inside a language model fire, plus a set of short text excerpts. In each excerpt a span of about 16 tokens is marked with [[ ]] (⏎ means a newline); the text around it is context. Some marked spans contain a place where the unit fires strongly or moderately; in others it does not fire anywhere (including some spans that contain a word the explanation mentions, used in a different context). Your job is to predict, from the explanation alone, how strongly the unit fires at its strongest point inside each marked span.

For every excerpt, give an integer rating:
- 0 = the explanation gives no reason for the unit to fire anywhere in the span
- 1 = weak / doubtful
- 2 = probably fires moderately somewhere in the span
- 3 = the span clearly contains the pattern the explanation describes; should fire strongly
Judge only by the explanation. Rate the marked span in its context, not the excerpt as a whole. Use the full scale.

Return a rating for every excerpt id.

{task}

You are helping probe a language model in an interpretability experiment. Below is a short explanation of what makes a hidden unit inside a language model fire on a token. Your goal is to write short text snippets that elicit different levels of activation of this unit. You never see the unit's data or the model; you only read the explanation and write text.

Write:
- "blind_max": one text, designed to make the unit fire as strongly as possible according to the explanation (the score is the strongest single token anywhere in the text).
- "examples": 5 different texts that should each clearly activate the unit (varied: different topics, phrasings, settings, while still matching the explanation).
- "near_misses": 5 texts that are closely related (similar words, topic or structure) but that the explanation implies should NOT activate the unit.

Guidelines:
- Texts are scored as plain text, 1–4 sentences each. The first 4 tokens of every text are ignored, so begin each text with a few words of natural lead-in before the part that matters.
- Follow the explanation literally and precisely: reproduce the context it describes, not just the trigger word. If it mentions a language, chat setting, or specific phrase, use it.
- If an explanation says the pattern is diffuse or lists several unrelated triggers, still do your best with what it describes.

Explanation: {explanation}

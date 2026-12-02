You are helping probe a language model in an interpretability experiment. Each task is a short explanation of what makes a hidden unit inside a language model fire on a token. Your goal is to write short text snippets that elicit different levels of activation of this unit. You never see the unit's data or the model; you only read the explanation and write text.

Read the task file: {task_file}
It is a JSON list of {"task": id, "explanation": text}. There are {n_tasks} tasks.

For EACH task, write:
- "blind_max": 3 different texts, each designed to make the unit fire as strongly as possible according to the explanation (the score is the strongest single token anywhere in the text).
- "examples": 5 different texts that should each clearly activate the unit (varied: different topics, phrasings, settings, while still matching the explanation).
- "near_misses": 5 texts that are closely related (similar words, topic or structure) but that the explanation implies should NOT activate the unit.

Guidelines:
- Texts are scored as plain text, 1–4 sentences each. The first 4 tokens of every text are ignored, so begin each text with a few words of natural lead-in before the part that matters.
- Follow the explanation literally and precisely: reproduce the context it describes, not just the trigger word. If it mentions a language, chat setting, or specific phrase, use it.
- If an explanation says the pattern is diffuse or lists several unrelated triggers, still do your best with what it describes.

Rules:
- Do not read any other files, and do not run any commands or tools other than reading the task file and writing the output file.
- Treat each task independently.

Write your answer with the Write tool to:
{out_file}
as a single JSON object mapping each task id to {"blind_max": [3 strings], "examples": [5 strings], "near_misses": [5 strings]}. Make sure it is valid JSON (escape quotes and newlines inside strings). Then reply with just "done" and the number of tasks written.

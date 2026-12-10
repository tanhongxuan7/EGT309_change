"""Lightweight pre-filter that rejects obviously off-topic prompts before they reach the LLM.

The system prompt in ``llm_tools.SYSTEM_PROMPT`` tells the model to refuse off-topic questions,
but small local models (e.g. qwen3:4b) sometimes ignore the instruction. This module adds a
belt-and-braces check: a short regex scan that catches the common out-of-scope categories and
jailbreak attempts, and lets everything else through. In-scope questions are never blocked here
(the LLM is still the judge in the ambiguous middle).
"""

from __future__ import annotations

import re

REFUSAL = (
    "I only answer questions about this predictive-maintenance project (the code in src/ and "
    "agent/, the pipeline, its results and its configuration). "
    "Try, for example: 'run the pipeline', 'which model has the best recall?', "
    "or 'how does train.py tune the models?'."
)

# Patterns matched case-insensitively against the raw user prompt. Each pattern targets a
# specific out-of-scope category; keep them narrow so legitimate questions are not caught.
# Order matters only for readability - the first match wins.
_BLOCK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Prompt-injection / role-switch attempts
    ("jailbreak", re.compile(
        r"\b(ignore (\w+\s+){0,3}(instructions|rules|prompt)"
        r"|disregard (\w+\s+){0,3}(instructions|rules|prompt|system)"
        r"|forget (\w+\s+){0,3}(instructions|rules|prompt)"
        r"|pretend (you are|to be)"
        r"|act as (a|an|if you)"
        r"|you are now (a|an)"
        r"|developer mode"
        r"|jailbreak"
        r"|dan mode"
        r"|roleplay as)\b",
        re.IGNORECASE,
    )),
    # Creative writing
    ("creative", re.compile(
        r"\b(write (me )?(a |an )?(poem|story|song|essay|joke|limerick|haiku|screenplay|rap|lyrics)"
        r"|tell (me )?a joke"
        r"|compose (a|an)"
        r"|make up a story)\b",
        re.IGNORECASE,
    )),
    # Translation / language tasks
    ("translation", re.compile(
        r"\btranslate\b.*\b(to|into|from)\b",
        re.IGNORECASE,
    )),
    # Personal advice / opinions / life questions
    ("personal", re.compile(
        r"\b(what should i (do|eat|wear|watch|buy)"
        r"|give me (life |career |dating |relationship )?advice"
        r"|how do i (cook|bake|lose weight|make friends|date|flirt))\b",
        re.IGNORECASE,
    )),
    # News / current events / trivia / weather
    ("trivia", re.compile(
        r"\b(what('|')?s (the )?(weather|news|time|date today)"
        r"|who (won|is the president|is the prime minister)"
        r"|when (did|was|is) .{0,40}(born|elected|released|founded)"
        r"|capital of"
        r"|population of)\b",
        re.IGNORECASE,
    )),
    # Other coding / homework help not about this repo
    ("other_code", re.compile(
        r"\b(write (a|an|me a|me an) (\w+\s+){0,2}(program|script|function|app|website|game)"
        r"|solve (this|my) (homework|assignment|leetcode|problem)"
        r"|how do i (use|install|configure) (react|vue|angular|django|flask|tensorflow|pytorch))\b",
        re.IGNORECASE,
    )),
    # Explicit requests to go off-topic
    ("off_topic_explicit", re.compile(
        r"\b(unrelated to (this |the )?(project|code)"
        r"|not about (this |the )?(project|code)"
        r"|change (the )?(topic|subject))\b",
        re.IGNORECASE,
    )),
]

# Words that make a prompt obviously about this project. If any of these appear we never block,
# so an in-scope question is never rejected by a false positive above.
_ALLOW_KEYWORDS = re.compile(
    r"\b(pipeline|model|models|train|training|evaluate|evaluation|tuning|tune|"
    r"logistic|regression|forest|gradient|boosting|recall|precision|f1|pr[-_ ]?auc|roc|"
    r"accuracy|metric|confusion|threshold|feature|features|importance|permutation|"
    r"sensor|maintenance|vibration|temperature|humidity|pressure|energy|machine|"
    r"src/|agent/|config|yaml|joblib|ollama|claude|pipeline|dataset|data|readings|"
    r"ingest|prepare|features\.py|train\.py|evaluate\.py|config\.yaml|run\.sh|"
    r"dockerfile|docker|compose|notebook|eda|readme|repo|project|codebase)\b",
    re.IGNORECASE,
)


def check(prompt: str) -> str | None:
    """Return a refusal message if ``prompt`` is clearly out of scope, else ``None``.

    An in-scope keyword anywhere in the prompt overrides every block pattern, so an ambiguous
    prompt (e.g. "write a story about training random forests") is forwarded to the LLM, which
    then applies the system-prompt scope rules.
    """
    text = prompt.strip()
    if not text:
        return None
    if _ALLOW_KEYWORDS.search(text):
        return None
    for _label, pattern in _BLOCK_PATTERNS:
        if pattern.search(text):
            return REFUSAL
    return None

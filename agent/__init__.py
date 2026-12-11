"""Pipeline assistant: runs the ML pipeline in ``src/`` and displays the model results.

This package is a helper around the pipeline, not part of it. ``src/`` works on its own
(``./run.sh`` or ``python -m src.<step>``); this package only calls those same steps.

- ``pipeline_tools``: runs the pipeline steps and reads their outputs (no LLM needed)
- ``report``: formats the saved metrics, training summary and feature importance as tables
- ``ollama_agent``: optional chat agent (local Ollama model) that uses the two modules above as tools
- ``__main__``: command line, e.g. ``python -m agent run`` or ``python -m agent chat``
"""

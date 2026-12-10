"""Chat backend using a local model served by Ollama (free; runs on your own PC).

Install Ollama (https://ollama.com), download a model that supports tool calling, e.g.
``ollama pull qwen3:8b``, and keep Ollama running. The client connects to ``OLLAMA_HOST``
(default http://localhost:11434; from Docker, http://host.docker.internal:11434).

Small local models are slower and less reliable than large hosted models at choosing tools, so the loop
below checks every tool call: unknown tools and bad arguments are reported back to the model
instead of crashing. They also tend to answer code questions without opening the file, so a
file named in the question (e.g. "features.py") is read for the model before it answers.
"""

from __future__ import annotations

import re
from typing import Any, Callable

import ollama

from agent.code_tools import mentioned_files
from agent.llm_tools import SYSTEM_PROMPT, build_tools
from agent.pipeline_tools import PipelineRunner

DEFAULT_MODEL = "qwen3:4b"
MAX_ITERATIONS = 10  # Upper bound on model calls per user message
# Ollama's default context (4096 tokens) is too small for result tables and source files; beyond
# it the oldest messages, including the instructions, are silently dropped. For qwen3:8b, 32K
# tokens take about 10 GB of GPU memory in total (5.2 GB model + about 4.5 GB conversation cache).
CONTEXT_TOKENS = 32768
# Before each request, the oldest questions are dropped once the history passes this size, so the
# instructions are never pushed out. About 2 characters per token leaves room for the reply.
HISTORY_CHAR_BUDGET = CONTEXT_TOKENS * 2
THINK_TAGS = re.compile(r"<think>.*?</think>", re.DOTALL)  # Reasoning some models leave in the text


class OllamaAgent:
    """Multi-turn chat with a local model, keeping the conversation history between questions."""

    def __init__(
        self,
        runner: PipelineRunner,
        model: str = DEFAULT_MODEL,
        client: ollama.Client | None = None,
        show: Callable[[str], None] = print,
    ) -> None:
        self.model = model
        self.client = client or ollama.Client()  # Reads OLLAMA_HOST from the environment
        self.show = show
        self.tools = {tool.name: tool for tool in build_tools(runner, show)}
        self.tool_schemas = [
            {"type": "function", "function": {
                "name": tool.name, "description": tool.description, "parameters": tool.parameters,
            }}
            for tool in self.tools.values()
        ]
        self.history: list[Any] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def ask(self, question: str) -> None:
        """Send one user message and run the model's tool calls until it gives an answer.

        On an error the history is rolled back to before this question.
        """
        saved_length = len(self.history)
        self.history.append({"role": "user", "content": question})
        try:
            self._read_mentioned_files(question)
            self._run_turn()
        except Exception:
            del self.history[saved_length:]
            raise

    def _read_mentioned_files(self, question: str) -> None:
        """Add a read_file call and its result for each project file the question names."""
        for path in mentioned_files(question):
            arguments = {"path": path}
            self.show(f"\n[tool] read_file({_format_arguments(arguments)})  (named in the question)")
            self.history += [
                {"role": "assistant", "content": "",
                 "tool_calls": [{"function": {"name": "read_file", "arguments": arguments}}]},
                {"role": "tool", "tool_name": "read_file",
                 "content": self.tools["read_file"].call(arguments)},
            ]

    def transcript(self) -> list[tuple[str, str]]:
        """Return the conversation so far as (question, final answer) pairs."""
        pairs: list[tuple[str, str]] = []
        for message in self.history:
            role, content = _field(message, "role"), _field(message, "content") or ""
            if role == "user":
                pairs.append((content, ""))
            elif role == "assistant" and pairs and not _field(message, "tool_calls"):
                text = THINK_TAGS.sub("", content).strip()
                if text:
                    pairs[-1] = (pairs[-1][0], text)
        return pairs

    def add_transcript(self, pairs: list[tuple[str, str]]) -> None:
        """Continue a conversation started with another backend."""
        for question, answer in pairs:
            if answer:
                self.history += [{"role": "user", "content": question},
                                 {"role": "assistant", "content": answer}]

    def _trim_history(self) -> None:
        """Drop the oldest questions, with their tool calls and answers, while over budget."""
        while sum(_size(message) for message in self.history) > HISTORY_CHAR_BUDGET:
            starts = [i for i, message in enumerate(self.history) if _field(message, "role") == "user"]
            if len(starts) < 2:
                return  # Only the current question is left; keep it
            del self.history[starts[0]:starts[1]]

    def _run_turn(self) -> None:
        for _ in range(MAX_ITERATIONS):
            self._trim_history()
            response = self.client.chat(
                model=self.model, messages=self.history, tools=self.tool_schemas,
                options={"num_ctx": CONTEXT_TOKENS},
            )
            message = response.message
            self.history.append(message)

            text = THINK_TAGS.sub("", message.content or "").strip()
            if text:
                self.show(f"\n{self.model}: {text}")
            if not message.tool_calls:
                return  # The model answered without asking for a tool: the turn is done

            for call in message.tool_calls:
                name, arguments = call.function.name, dict(call.function.arguments or {})
                self.show(f"\n[tool] {name}({_format_arguments(arguments)})")
                tool = self.tools.get(name)
                result = tool.call(arguments) if tool else (
                    f"Error: unknown tool {name!r}. Available tools: {', '.join(self.tools)}."
                )
                self.history.append({"role": "tool", "tool_name": name, "content": result})
        self.show("\n(Stopped after too many tool calls. Try a more specific question.)")


def _field(message: Any, name: str) -> Any:
    """Read a field of a history entry (a plain dict or an ``ollama.Message``)."""
    return message.get(name) if isinstance(message, dict) else getattr(message, name, None)


def _size(message: Any) -> int:
    calls = _field(message, "tool_calls") or []
    return (len(_field(message, "content") or "") + len(_field(message, "thinking") or "")
            + sum(len(str(call)) for call in calls))


def _format_arguments(arguments: dict[str, Any]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in arguments.items())

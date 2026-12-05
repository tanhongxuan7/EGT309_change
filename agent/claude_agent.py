"""Chat backend using the Claude API (paid; needs ANTHROPIC_API_KEY).

The agent loop is the Anthropic SDK's tool runner (``client.beta.messages.tool_runner``); the
tools and instructions come from ``agent.llm_tools`` and are shared with the Ollama backend.
"""

from __future__ import annotations

from typing import Any, Callable

import anthropic
from anthropic import beta_tool

from agent.llm_tools import SYSTEM_PROMPT, build_tools
from agent.pipeline_tools import PipelineRunner

DEFAULT_MODEL = "claude-opus-5-5"
MAX_ITERATIONS = 20  # Upper bound on model calls per user message
EFFORT = "medium"
# On a safety refusal the API re-runs the request on a fallback model it picks per category
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeAgent:
    """Multi-turn chat with Claude, keeping the conversation history between questions."""

    def __init__(
        self,
        runner: PipelineRunner,
        model: str = DEFAULT_MODEL,
        client: anthropic.Anthropic | None = None,
        show: Callable[[str], None] = print,
    ) -> None:
        self.model = model
        self.client = client or anthropic.Anthropic()
        self.show = show
        self.history: list[dict[str, Any]] = []
        self.tools = [
            beta_tool(tool.function, name=tool.name, description=tool.description,
                      input_schema=tool.parameters)
            for tool in build_tools(runner, show)
        ]

    def ask(self, question: str) -> None:
        """Send one user message and let Claude call tools until it has answered.

        Claude's text is printed as it arrives. On an error the history is rolled back to
        before this question, so the conversation stays valid and the user can try again.
        """
        saved_length = len(self.history)
        self.history.append({"role": "user", "content": question})
        try:
            self._run_turn()
        except Exception:
            del self.history[saved_length:]
            raise

    def transcript(self) -> list[tuple[str, str]]:
        """Return the conversation so far as (question, final answer) pairs."""
        pairs: list[tuple[str, str]] = []
        for entry in self.history:
            content = entry["content"]
            if entry["role"] == "user" and isinstance(content, str):
                pairs.append((content, ""))  # A question (tool results are lists of blocks)
            elif entry["role"] == "assistant" and pairs:
                blocks = [content] if isinstance(content, str) else content
                text = "\n".join(
                    block if isinstance(block, str) else block.get("text", "")
                    for block in blocks
                    if isinstance(block, str) or _block_type(block) == "text"
                ).strip()
                if text:
                    pairs[-1] = (pairs[-1][0], text)
        return pairs

    def add_transcript(self, pairs: list[tuple[str, str]]) -> None:
        """Continue a conversation started with another backend."""
        for question, answer in pairs:
            if answer:
                self.history += [{"role": "user", "content": question},
                                 {"role": "assistant", "content": answer}]

    def _run_turn(self) -> None:
        runner = self.client.beta.messages.tool_runner(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=self.tools,
            messages=list(self.history),
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},  # Re-use the system prompt + tools across turns
            betas=[FALLBACK_BETA],
            fallbacks="default",
            max_iterations=MAX_ITERATIONS,
        )
        # Mirror the conversation while iterating: append each assistant message, then the tool
        # results that answer it (computed once by the runner and re-used on its next request).
        for message in runner:
            self.history.append(_history_entry(message))
            for block in message.content:
                if block.type == "text" and block.text.strip():
                    self.show(f"\nClaude: {block.text.strip()}")

            if message.stop_reason in ("refusal", "max_tokens"):
                if message.stop_reason == "refusal":
                    self.show("\n(The request was declined. Try rephrasing it.)")
                else:
                    self.show("\n(The answer was cut off. Ask Claude to continue.)")
                if any(block.type == "tool_use" for block in message.content):
                    self.history.pop()  # A tool call without its result would break the next request
                return

            tool_results = runner.generate_tool_call_response()
            if tool_results is not None:
                self.history.append(tool_results)


def _history_entry(message: Any) -> dict[str, Any]:
    """Return an assistant message as a request param, ready to send back on the next turn.

    After a mid-output fallback (a ``fallback`` block in the content), thinking and tool_use
    blocks that come before the last ``fallback`` block must not be sent back.
    """
    entry = message.to_param()
    content = entry["content"]
    fallback_positions = [i for i, block in enumerate(content) if _block_type(block) == "fallback"]
    if fallback_positions:
        boundary = fallback_positions[-1]
        dropped = {"thinking", "redacted_thinking", "tool_use"}
        entry["content"] = [
            block for i, block in enumerate(content)
            if i >= boundary or _block_type(block) not in dropped
        ]
    return entry


def _block_type(block: Any) -> str | None:
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)

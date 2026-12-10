"""Command line for the pipeline assistant.

  python -m agent                     # chat (same as `python -m agent chat`)
  python -m agent run                 # run prepare -> train -> evaluate, then show the results
  python -m agent run --set tuning.enabled=false     # quick run without hyperparameter tuning
  python -m agent results             # show the results of the last run
  python -m agent chat --backend claude              # chat with Claude instead of the local model
  python -m agent ask "Which model has the best recall?"   # one question, then exit

"run" and "results" need no LLM at all. "chat" and "ask" talk to an LLM that can run the
pipeline, explain the results and read the project's code. The default is a free local model
(--backend ollama, needs Ollama running). The Claude API (--backend claude, paid, needs
ANTHROPIC_API_KEY) is the backup: when the local model fails and a key is set, the chat switches
to Claude automatically. In the chat, type /claude or /local to switch by hand.
Defaults come from $AGENT_BACKEND and $AGENT_FALLBACK.
Every command accepts repeated --set KEY=VALUE config overrides; run and results also take
--feature-set (sensor or all).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Callable

from src.config import FEATURE_SETS, PROJECT_ROOT

from agent import guardrails
from agent.pipeline_tools import PipelineRunner

COMMANDS = ("run", "results", "chat", "ask")
EXIT_PROMPTS = {"exit", "quit", "q", "/exit", "/quit"}
SWITCH_PROMPTS = {"/claude": "claude", "/local": "ollama", "/ollama": "ollama"}
BACKENDS = ("ollama", "claude")
BACKEND_LABELS = {"ollama": "local model", "claude": "Claude API"}
# Model used when --model is not given: an environment variable, else the backend's default
MODEL_ENV_VARS = {"claude": "CLAUDE_MODEL", "ollama": "OLLAMA_MODEL"}
NO_LLM_HINT = "`python -m agent run` and `results` work without any LLM."

# explain(error) -> (message, fatal): message is None for an unexpected error (re-raised); fatal
# is True when trying again with the same backend cannot help (e.g. Ollama is not running).
Explain = Callable[[Exception], "tuple[str | None, bool]"]


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="Config override, e.g. --set tuning.enabled=false. Can be repeated. "
             "For chat/ask it applies to every step the LLM runs.",
    )
    # In chat/ask the LLM chooses the feature set itself, so only run/results take this option
    feature_set = argparse.ArgumentParser(add_help=False)
    feature_set.add_argument(
        "--feature-set", choices=FEATURE_SETS, default="sensor",
        help="Feature set to run or show (default: sensor).",
    )

    parser = argparse.ArgumentParser(
        prog="python -m agent", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", parents=[common, feature_set], help="Run the whole pipeline, then show results."
    )
    run.add_argument("--models", nargs="+", default=[], metavar="NAME", help="Only these models.")
    commands.add_parser(
        "results", parents=[common, feature_set], help="Show the results of the last run."
    )
    for name, help_text in (("chat", "Interactive chat with an LLM (default)."),
                            ("ask", "Ask the LLM one question.")):
        command = commands.add_parser(name, parents=[common], help=help_text)
        command.add_argument(
            "--backend", choices=BACKENDS, default=os.environ.get("AGENT_BACKEND") or "ollama",
            help="ollama (local model, free) or claude (Claude API, paid). "
                 "Default: $AGENT_BACKEND, else ollama.",
        )
        command.add_argument(
            "--fallback", choices=("claude", "none"),
            default=os.environ.get("AGENT_FALLBACK") or "claude",
            help="What to use when the local model fails: claude (only if ANTHROPIC_API_KEY is "
                 "set) or none. Default: $AGENT_FALLBACK, else claude.",
        )
        command.add_argument(
            "--model",
            help="Model name for --backend. Default: $OLLAMA_MODEL or qwen3:8b for ollama; "
                 "$CLAUDE_MODEL or claude-opus-5-5 for claude.",
        )
        if name == "ask":
            command.add_argument("question", help="The question to ask.")
    return parser


def run_command(args: argparse.Namespace) -> int:
    """Run the pipeline end to end and print the results table."""
    runner = PipelineRunner()
    steps = runner.run_pipeline(args.feature_set, args.overrides, args.models)
    print()
    for step in steps:
        print(f"  {step.step:<9} {'ok' if step.succeeded else 'FAILED':<7} {step.seconds:6.1f}s")
    if not steps[-1].succeeded:
        print(f"\nStep '{steps[-1].step}' failed; see the log above.", file=sys.stderr)
        return 1
    print()
    print(runner.results_report(args.feature_set, args.overrides))
    return 0


def results_command(args: argparse.Namespace) -> int:
    print(PipelineRunner().results_report(args.feature_set, args.overrides))
    return 0


def chat_command(args: argparse.Namespace) -> int:
    """Start the chat; ``ask`` sends one question, ``chat`` loops until the user exits."""
    # --set overrides apply to every step the model runs and every results lookup in this session
    session = ChatSession(
        PipelineRunner(base_overrides=args.overrides), args.backend, args.model,
        fallback=args.fallback == "claude",
    )
    if args.command == "ask":
        return 0 if session.ask(args.question) else 1

    print(f"Pipeline assistant ({session.describe()}). Type a question, or 'exit' to quit.")
    print("Try: 'run the pipeline', 'show the results', 'how does train.py tune the models?'")
    print("Commands: /claude or /local to switch model, exit to quit.")
    for prompt in _prompt_user():
        if prompt.lower() in SWITCH_PROMPTS:
            session.switch(SWITCH_PROMPTS[prompt.lower()])
        elif not session.ask(prompt):
            return 1
    return 0


class ChatSession:
    """One conversation that can move between the local model and the Claude API.

    Agents are created when first used. When the local model fails and the fallback is enabled
    (with an API key), the question is asked again with Claude, which then takes over; the
    questions and answers so far are passed on so the conversation continues.
    """

    def __init__(self, runner: PipelineRunner, backend: str, model: str | None, fallback: bool):
        self.runner = runner
        self.models = {backend: model} if model else {}  # --model applies to the chosen backend
        self.fallback = fallback
        self.agents: dict[str, tuple[Any, Explain]] = {}
        self.active = backend

    def describe(self) -> str:
        agent, _ = self._agent(self.active)
        backup = ""
        if self.active == "ollama" and self.fallback:
            backup = (", backup: Claude API" if _claude_key_set()
                      else ", no backup: set ANTHROPIC_API_KEY to use Claude when this fails")
        return f"{BACKEND_LABELS[self.active]} {agent.model}{backup}"

    def switch(self, backend: str) -> None:
        """Continue the conversation with ``backend``."""
        if backend == self.active:
            print(f"Already using the {BACKEND_LABELS[backend]}.")
            return
        previous, _ = self._agent(self.active)
        agent, _ = self._agent(backend)
        agent.history = agent.history[:1] if backend == "ollama" else []  # Keep only the system prompt
        agent.add_transcript(previous.transcript())
        self.active = backend
        print(f"Switched to the {BACKEND_LABELS[backend]} ({agent.model}).")

    def ask(self, question: str) -> bool:
        """Answer one question; return False when the chat cannot continue."""
        refusal = guardrails.check(question)
        if refusal:
            print(f"\n{refusal}")
            return True
        agent, explain = self._agent(self.active)
        try:
            agent.ask(question)
            return True
        except Exception as error:
            message, fatal = explain(error)
            if message is None:
                raise
            print(f"\n{message}", file=sys.stderr)
            if self.active == "ollama" and self.fallback and _claude_key_set():
                print("\nAsking the Claude API instead (backup). Type /local to go back later.")
                self.switch("claude")
                return self.ask(question)
            return not fatal

    def _agent(self, backend: str) -> tuple[Any, Explain]:
        if backend not in self.agents:
            model = self.models.get(backend) or os.environ.get(MODEL_ENV_VARS[backend])
            factory = _ollama_agent if backend == "ollama" else _claude_agent
            self.agents[backend] = factory(self.runner, model)
        return self.agents[backend]


def _claude_key_set() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def _claude_agent(runner: PipelineRunner, model: str | None) -> tuple[Any, Explain]:
    """Return the Claude agent and a function that explains its expected errors."""
    import anthropic  # Imported here so the ollama backend does not need this package

    from agent.claude_agent import DEFAULT_MODEL, ClaudeAgent

    no_key = f"Set ANTHROPIC_API_KEY in .env (see .env.example), or use the local model. {NO_LLM_HINT}"

    def explain(error: Exception) -> tuple[str | None, bool]:
        if isinstance(error, anthropic.AuthenticationError):
            return f"Claude rejected the API key. {no_key}", True
        if isinstance(error, TypeError) and "authentication" in str(error):  # No credentials set
            return f"No Claude API key found. {no_key}", True
        if isinstance(error, anthropic.RateLimitError):
            return "Rate limited by the Claude API. Wait a moment and try again.", False
        if isinstance(error, anthropic.APIConnectionError):
            return "Could not reach the Claude API. Check the internet connection.", False
        if isinstance(error, anthropic.APIStatusError):
            return f"Claude API error {error.status_code}: {error.message}", False
        return None, True

    return ClaudeAgent(runner, model=model or DEFAULT_MODEL), explain


def _ollama_agent(runner: PipelineRunner, model: str | None) -> tuple[Any, Explain]:
    """Return the local Ollama agent and a function that explains its expected errors."""
    import ollama

    from agent.ollama_agent import DEFAULT_MODEL, OllamaAgent

    agent = OllamaAgent(runner, model=model or DEFAULT_MODEL)
    host = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"

    def explain(error: Exception) -> tuple[str | None, bool]:
        if isinstance(error, ConnectionError):
            return (
                f"Could not reach Ollama at {host}. Start the Ollama app (or `ollama serve`) and "
                f"try again. {NO_LLM_HINT}", True,
            )
        if isinstance(error, ollama.ResponseError):
            if error.status_code == 404:
                return f"Model '{agent.model}' is not downloaded. Run: ollama pull {agent.model}", True
            if "does not support tools" in str(error):
                return (
                    f"Model '{agent.model}' cannot call tools. Use one tagged 'tools' on "
                    "ollama.com, e.g. qwen3:8b.", True,
                )
            return f"Ollama error {error.status_code}: {error.error}", False
        return None, True

    return agent, explain


def _prompt_user():
    """Yield what the user types until they exit."""
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt.lower() in EXIT_PROMPTS:
            return
        if prompt:
            yield prompt


def load_env_file(path=PROJECT_ROOT / ".env") -> None:
    """Read KEY=VALUE settings from .env, as docker compose does, without overriding variables
    that are already set. This lets local runs use the same settings as the container."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.strip().partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if separator and key and not key.startswith("#") and value:
            os.environ.setdefault(key, value)


def main(argv: list[str] | None = None) -> int:
    load_env_file()  # Before the parser is built: it reads its defaults from the environment
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0] not in COMMANDS and argv[0] not in ("-h", "--help")):
        argv = ["chat", *argv]  # `python -m agent` (with or without options) starts the chat
    args = build_parser().parse_args(argv)
    handlers = {"run": run_command, "results": results_command, "chat": chat_command, "ask": chat_command}
    try:
        return handlers[args.command](args)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())

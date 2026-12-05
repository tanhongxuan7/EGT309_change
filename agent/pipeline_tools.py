"""Run the pipeline steps and read their outputs.

Nothing here depends on an LLM provider: the same functions back the offline commands
(``python -m agent run`` / ``results``) and the tools the chat agent calls.

Each step runs as its own process (``python -m src.prepare_data`` and so on), exactly as
``run.sh`` and docker-compose.yml run it, so the agent cannot drift from the real pipeline.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable

from src.config import DEFAULT_CONFIG_PATH, FEATURE_SETS, PROJECT_ROOT, PipelineConfig, load_config

from agent.report import build_results_report

# Pipeline steps in the order they must run, and the module that implements each one
STEP_MODULES = {
    "prepare": "src.prepare_data",
    "train": "src.train",
    "evaluate": "src.evaluate",
}
STEPS = tuple(STEP_MODULES)

# "section.key=value" as accepted by the pipeline's --set option
OVERRIDE_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*=\S.*$")
MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")

LOG_TAIL_LINES = 40  # Log lines kept per step for the summary (the full log is printed live)


@dataclass
class StepResult:
    """Outcome of one pipeline step."""

    step: str
    command: list[str]
    return_code: int
    seconds: float
    log_tail: list[str]

    @property
    def succeeded(self) -> bool:
        return self.return_code == 0

    def describe(self) -> str:
        """Return a status line; for a failed step, also the last lines of its log."""
        if self.succeeded:
            return f"Step '{self.step}' succeeded in {self.seconds:.1f}s."
        return (
            f"Step '{self.step}' FAILED (exit code {self.return_code}) after {self.seconds:.1f}s.\n"
            f"Last log lines:\n" + "\n".join(self.log_tail)
        )


@dataclass
class PipelineRunner:
    """Runs pipeline steps with a fixed set of base config overrides.

    ``base_overrides`` are applied to every step and every results lookup (for example to write
    outputs to another folder); per-call ``overrides`` are added after them. ``echo`` receives
    each log line as it is produced so long runs show progress; pass ``None`` to stay quiet.
    """

    base_overrides: list[str] = field(default_factory=list)
    echo: Callable[[str], None] | None = print

    def __post_init__(self) -> None:
        validate_overrides(self.base_overrides)

    def run_step(
        self,
        step: str,
        feature_set: str = "sensor",
        overrides: Iterable[str] = (),
        models: Iterable[str] = (),
    ) -> StepResult:
        """Run one step (``prepare``, ``train`` or ``evaluate``) and return its outcome."""
        if step not in STEP_MODULES:
            raise ValueError(f"Unknown step {step!r}; choose from {', '.join(STEPS)}.")
        command = self._build_command(step, feature_set, list(overrides), list(models))

        if self.echo:
            self.echo(f"==> Running {step}: {' '.join(command[1:])}")
        tail: deque[str] = deque(maxlen=LOG_TAIL_LINES)
        start = time.perf_counter()
        with subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # The pipeline logs to stderr; keep both streams in order
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                line = line.rstrip()
                tail.append(line)
                if self.echo:
                    self.echo(f"  [{step}] {line}")
        return StepResult(step, command, process.returncode, time.perf_counter() - start, list(tail))

    def run_pipeline(
        self,
        feature_set: str = "sensor",
        overrides: Iterable[str] = (),
        models: Iterable[str] = (),
    ) -> list[StepResult]:
        """Run prepare -> train -> evaluate, stopping at the first step that fails."""
        overrides, models = list(overrides), list(models)
        results = []
        for step in STEPS:
            result = self.run_step(step, feature_set, overrides, models)
            results.append(result)
            if not result.succeeded:
                break
        return results

    def load_config(self, feature_set: str = "sensor", overrides: Iterable[str] = ()) -> PipelineConfig:
        """Load src/config.yaml with the base and per-call overrides applied."""
        _check_feature_set(feature_set)
        overrides = [*self.base_overrides, *overrides]
        validate_overrides(overrides)
        return load_config(DEFAULT_CONFIG_PATH, [*overrides, f"data.feature_set={feature_set}"])

    def results_report(self, feature_set: str = "sensor", overrides: Iterable[str] = ()) -> str:
        """Return the formatted results of the last evaluation for ``feature_set``."""
        return build_results_report(self.load_config(feature_set, overrides))

    def _build_command(
        self, step: str, feature_set: str, overrides: list[str], models: list[str]
    ) -> list[str]:
        """Return the argument list for one step (no shell is involved)."""
        _check_feature_set(feature_set)
        validate_overrides(overrides)
        for name in models:
            if not MODEL_NAME_PATTERN.fullmatch(name):
                raise ValueError(f"Invalid model name {name!r}.")

        command = [sys.executable, "-m", STEP_MODULES[step], "--feature-set", feature_set]
        if models and step != "prepare":  # Data preparation does not take --models
            command += ["--models", *models]
        for override in [*self.base_overrides, *overrides]:
            command += ["--set", override]
        return command


def validate_overrides(overrides: Iterable[str]) -> None:
    """Raise if an override is not of the form ``section.key=value``.

    The pipeline itself validates the key and value; this only rejects malformed input early.
    """
    for override in overrides:
        if not OVERRIDE_PATTERN.fullmatch(override):
            raise ValueError(f"Override {override!r} must look like section.key=value.")


def read_config_file() -> str:
    """Return the text of src/config.yaml (the default settings, with comments)."""
    return DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")


def _check_feature_set(feature_set: str) -> None:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {', '.join(FEATURE_SETS)}; got {feature_set!r}.")

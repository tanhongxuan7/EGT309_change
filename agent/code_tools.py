"""Read-only access to the project's source files, so the chat can answer questions about the code.

Only text files inside the project folder are reachable. Secrets (``.env``), version control,
caches, data and model files are never listed or read.
"""

from __future__ import annotations

from pathlib import Path

from src.config import PROJECT_ROOT

TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".txt", ".sh", ".toml", ".cfg", ".ini"}
TEXT_NAMES = {"Dockerfile", ".dockerignore", ".gitignore", ".gitattributes", ".env.example"}
SKIPPED_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "data", "saved_model", "reports",
                ".venv", "venv", "node_modules", "ProjectData"}
MAX_READ_LINES = 250    # Lines per read_file call: keeps a small local model's context from overflowing
MAX_SEARCH_HITS = 40


def project_files() -> list[Path]:
    """Return every readable text file in the project, as paths relative to the project root."""
    files = []
    for path in sorted(PROJECT_ROOT.rglob("*")):
        relative = path.relative_to(PROJECT_ROOT)
        if any(part in SKIPPED_DIRS for part in relative.parts[:-1]):
            continue
        if path.is_file() and _is_readable(path):
            files.append(relative)
    return files


def list_files() -> str:
    """List the project's source and config files with their line counts."""
    lines = [f"{path.as_posix()} ({_line_count(PROJECT_ROOT / path)} lines)" for path in project_files()]
    return "Project files:\n" + "\n".join(lines)


def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Return lines ``start_line``..``end_line`` of a project file, numbered like an editor."""
    target = _resolve(path)
    all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, int(start_line))
    end = min(len(all_lines), int(end_line) if end_line else start + MAX_READ_LINES - 1)
    end = min(end, start + MAX_READ_LINES - 1)
    if start > len(all_lines):
        return f"{path} has only {len(all_lines)} lines."

    numbered = [f"{number:4d}  {all_lines[number - 1]}" for number in range(start, end + 1)]
    header = f"{target.relative_to(PROJECT_ROOT).as_posix()}, lines {start}-{end} of {len(all_lines)}"
    footer = (f"\n(More below: call read_file with start_line={end + 1}.)"
              if end < len(all_lines) else "")
    return header + "\n" + "\n".join(numbered) + footer


def search_code(text: str) -> str:
    """Find lines containing ``text`` (case-insensitive plain text; ``a|b`` finds either)."""
    needles = [part.strip().lower() for part in text.split("|") if part.strip()]
    if not needles:
        raise ValueError("Give some text to search for.")
    hits = []
    for relative in project_files():
        content = (PROJECT_ROOT / relative).read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(content.splitlines(), start=1):
            if any(needle in line.lower() for needle in needles):
                hits.append(f"{relative.as_posix()}:{number}: {line.strip()}")
    if not hits:
        return f"No lines contain {text!r}. Read the most likely file with read_file instead."
    shown = hits[:MAX_SEARCH_HITS]
    more = f"\n({len(hits) - len(shown)} more matches not shown; search for something more specific.)"
    return "\n".join(shown) + (more if len(hits) > len(shown) else "")


def mentioned_files(text: str, limit: int = 2) -> list[str]:
    """Return project files named in ``text`` (e.g. "features.py" or "src/train.py")."""
    lowered = text.lower()
    named = [path.as_posix() for path in project_files() if path.name.lower() in lowered]
    return named[:limit]


def _resolve(path: str) -> Path:
    """Return the file for ``path`` if it is a readable project file, else raise ValueError."""
    target = (PROJECT_ROOT / path.strip().lstrip("/\\")).resolve()
    if not target.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"{path!r} is outside the project.")
    relative = target.relative_to(PROJECT_ROOT)
    if any(part in SKIPPED_DIRS for part in relative.parts[:-1]) or not _is_readable(target):
        raise ValueError(f"{path!r} cannot be read. Call list_files to see the readable files.")
    if not target.is_file():
        raise FileNotFoundError(f"{path!r} does not exist. Call list_files to see the project files.")
    return target


def _is_readable(path: Path) -> bool:
    if path.name.startswith(".env") and path.name != ".env.example":
        return False  # Never expose secrets
    return path.suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES


def _line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8", errors="replace").splitlines())

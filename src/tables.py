"""Format rows of values as a bordered plain-text table for terminal output.

Plain ASCII is used for the borders so the table displays correctly in any terminal, log file or
Docker container.
"""

from __future__ import annotations

from typing import Any, Collection, Sequence


def format_table(
    headers: Sequence[Any],
    rows: Sequence[Sequence[Any]],
    breaks_before: Collection[int] = (),
) -> str:
    """Return ``rows`` as a grid with ``headers`` on top.

    The first column is left-aligned (row labels); the others are right-aligned so numbers line
    up. ``breaks_before`` lists row indexes that get a horizontal rule above them, to separate
    groups of rows.
    """
    cells = [[str(value) for value in row] for row in [headers, *rows]]
    if any(len(row) != len(headers) for row in cells):
        raise ValueError("Every row must have the same number of values as the headers.")
    widths = [max(len(row[column]) for row in cells) for column in range(len(headers))]
    rule = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def format_row(row: list[str]) -> str:
        label = f" {row[0]:<{widths[0]}} "
        values = [f" {value:>{width}} " for value, width in zip(row[1:], widths[1:])]
        return "|" + "|".join([label, *values]) + "|"

    lines = [rule, format_row(cells[0]), rule]
    for index, row in enumerate(cells[1:]):
        if index in breaks_before:
            lines.append(rule)
        lines.append(format_row(row))
    lines.append(rule)
    return "\n".join(lines)

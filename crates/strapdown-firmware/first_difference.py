#!/usr/bin/env python3
"""Names the first step and the first state in which two runs of a program differ.

Each line of a run is a step: what it is called, then a name and a value for each state, with two spaces or more
between them, such as ` 3 s  position_x 4150a1c2e5a4b1f0  roll 3f847ae147ae147b`. A line that isn't like that is
compared as a whole.
"""

import re
import sys
from pathlib import Path


def fields(line: str) -> list[str]:
    """The step and the states of a line."""
    return [field for field in re.split(r"\s{2,}", line.strip()) if field]


def states(line: str) -> tuple[str, dict[str, str]] | None:
    """What the step of a line is called and the value of each of its states, or nothing if it isn't such a line."""
    step, *rest = fields(line) or [""]
    pairs = [field.split(" ", 1) for field in rest]
    if not rest or any(len(pair) != 2 for pair in pairs):
        return None
    return step, {name: value for name, value in pairs}


def difference_in_line(number: int, here: str, there: str) -> str:
    """What differs between two lines that aren't the same."""
    ours, theirs = states(here), states(there)
    whole_lines = f"The first difference is in line {number}:\n  here:  {here!r}\n  there: {there!r}"
    if ours is None or theirs is None or ours[0] != theirs[0] or ours[1].keys() != theirs[1].keys():
        return whole_lines
    step, values = ours
    names = [name for name, value in values.items() if theirs[1][name] != value]
    if not names:
        # The same states, written differently: other spaces, or a name that is there twice.
        return whole_lines
    first = names[0]
    text = (
        f'The first difference is at "{step}", in "{first}":\n'
        f"  here:  {values[first]}\n  there: {theirs[1][first]}"
    )
    if len(names) > 1:
        text += f"\nAlso different at that step: {', '.join(names[1:])}"
    return text


def first_difference(here: list[str], there: list[str]) -> str | None:
    """What differs first between two runs, or nothing if they are the same."""
    for number, (ours, theirs) in enumerate(zip(here, there), start=1):
        if ours != theirs:
            return difference_in_line(number, ours, theirs)
    if len(here) != len(there):
        return f"One run has {len(here)} lines and the other {len(there)}. They are the same as far as both go."
    return None


def main(arguments: list[str]) -> int:
    """Compares the two files that are named."""
    if len(arguments) != 2:
        print("usage: first_difference.py HERE THERE", file=sys.stderr)
        return 2
    here, there = (Path(name).read_text(encoding="utf-8").splitlines() for name in arguments)
    difference = first_difference(here, there)
    if difference is None:
        return 0
    print(difference, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""crates/strapdown-firmware/first_difference.py: where two runs differ first."""

import importlib.util
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "crates" / "strapdown-firmware" / "first_difference.py"
SPEC = importlib.util.spec_from_file_location("first_difference", PATH)
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)

RUN = [" 1 s  north 3ff0  east 4000  roll 0000", " 2 s  north 3ff1  east 4001  roll 0001"]


class FirstDifference(unittest.TestCase):
    def test_runs_that_are_the_same_have_none(self):
        self.assertIsNone(compare.first_difference(RUN, list(RUN)))

    def test_it_names_the_first_step_and_the_first_state(self):
        other = [RUN[0], " 2 s  north 3ff1  east 4002  roll 0002"]
        text = compare.first_difference(RUN, other)
        self.assertIn('at "2 s", in "east"', text)
        self.assertIn("here:  4001", text)
        self.assertIn("there: 4002", text)
        self.assertIn("Also different at that step: roll", text)

    def test_a_later_step_that_differs_too_is_not_named(self):
        other = [" 1 s  north 3ff0  east 4000  roll 0009", " 2 s  north 0000  east 4001  roll 0001"]
        text = compare.first_difference(RUN, other)
        self.assertIn('at "1 s", in "roll"', text)
        self.assertNotIn("north", text)

    def test_a_line_without_states_is_shown_whole(self):
        text = compare.first_difference(["fused [1, 2]"], ["fused [1, 3]"])
        self.assertIn("line 1", text)
        self.assertIn("fused [1, 3]", text)

    def test_lines_with_other_states_are_shown_whole(self):
        text = compare.first_difference([" 1 s  north 3ff0"], [" 1 s  east 3ff0"])
        self.assertIn("line 1", text)

    def test_the_same_states_written_differently_are_shown_whole(self):
        line = " 1 s  north 3ff0  east 4000"
        others = [line + " ", " 1 s   north 3ff0  east 4000", line + "\r", line + "  east 4000"]
        for other in others:
            text = compare.first_difference([line], [other])
            self.assertIn("line 1", text, other)
            self.assertIn(repr(other), text)

    def test_a_run_that_stops_early_differs(self):
        text = compare.first_difference(RUN, RUN[:1])
        self.assertIn("2 lines and the other 1", text)


if __name__ == "__main__":
    unittest.main()

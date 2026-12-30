"""The parts of crates/strapdown-footprint/report.py that read names and runs."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "crates" / "strapdown-footprint" / "report.py"
SPEC = importlib.util.spec_from_file_location("footprint_report", PATH)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)

GENERIC = (
    "_RINvNtNtCs7cTJ8IqS6iQ_9strapdown3ins4late4fuseINtNtCs1HWNK31YIZY_8estimate8gaussian12KalmanFilterdEE"
    "CslvL4eQBgO7H_19strapdown_footprint"
)
METHOD = (
    "_RNvXs6_NtCs1HWNK31YIZY_8estimate8gaussianINtB5_12KalmanFilterINtNtCs7cTJ8IqS6iQ_9strapdown5state8NavState"
    "dKj4_Kj13_EEINtNtB7_6filter6UpdatedE6updateCslvL4eQBgO7H_19strapdown_footprint"
)


class Names(unittest.TestCase):
    def test_a_generic_function_is_counted_for_the_crate_that_wrote_it(self):
        self.assertEqual(report.owner(GENERIC), "strapdown")
        self.assertEqual(report.short(GENERIC), "strapdown::ins::late::fuse")

    def test_a_method_of_an_impl_keeps_its_name(self):
        self.assertEqual(report.owner(METHOD), "estimate")
        self.assertEqual(report.short(METHOD), "estimate::gaussian::..::update")

    def test_a_plain_path_is_whole(self):
        symbol = "_RNvNtNtCs7tMavVy0JCv_4libm4math8rem_pio28rem_pio2"
        self.assertEqual(report.short(symbol), "libm::math::rem_pio2::rem_pio2")

    def test_a_name_that_rustc_did_not_mangle_stays(self):
        self.assertEqual(report.owner("Reset"), "other")
        self.assertEqual(report.short("__aeabi_memcpy4"), "__aeabi_memcpy4")


class Runs(unittest.TestCase):
    def test_the_lines_of_a_firmware_are_read(self):
        lines = [
            "configuration 3 f32 delayed-horizon spread",
            "bytes ins 20568",
            "bytes navigation 62496",
            "stack held 142104",
            "stack start 344600",
            "stack step 51000",
            "clock 50000 2000000",
            "ticks all 1250 4948000 31871",
            "ticks fix 25 373000 31871",
            "fused 23 23 119 47",
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.txt"
            path.write_text("\n".join(lines) + "\n")
            run = report.read_run(path)
        self.assertEqual((run["imus"], run["number"], run["history"]), (3, "f32", "delayed-horizon"))
        self.assertEqual(run["fixes"], "spread")
        self.assertEqual(run["bytes_navigation"], [62496])
        self.assertEqual(run["stack_held"], [142104])
        self.assertEqual(run["stack_step"], [51000])
        self.assertEqual(run["clock"], [50000, 2000000])
        self.assertEqual(run["ticks_all"], [1250, 4948000, 31871])


class Baseline(unittest.TestCase):
    def run_with(self, **numbers):
        return {"name": "one-f64-on-time-at-once", **{key: 1000 for key in report.COMPARED}, **numbers}

    def test_numbers_within_the_tolerance_pass(self):
        baseline = report.baseline_of([self.run_with()])
        runs = [self.run_with(instructions_worst=1010, instructions_mean=990, stack_bytes_to_step=970)]
        self.assertEqual(report.off_the_baseline(runs, baseline), [])

    def test_a_number_that_got_worse_is_named(self):
        baseline = report.baseline_of([self.run_with()])
        lines = report.off_the_baseline([self.run_with(instructions_worst=1011)], baseline)
        expected = "one-f64-on-time-at-once: the worst step is 1,011, 1.1% more than the 1,000 of the baseline."
        self.assertEqual(lines, [expected])

    def test_a_size_may_move_more_than_a_count_of_instructions(self):
        baseline = report.baseline_of([self.run_with()])
        self.assertEqual(report.off_the_baseline([self.run_with(navigation_bytes=1030)], baseline), [])
        lines = report.off_the_baseline([self.run_with(navigation_bytes=1031)], baseline)
        expected = "one-f64-on-time-at-once: the navigation is 1,031, 3.1% more than the 1,000 of the baseline."
        self.assertEqual(lines, [expected])

    def test_a_baseline_of_zero_is_named_without_a_share(self):
        baseline = report.baseline_of([self.run_with(stack_bytes_to_start=0)])
        self.assertEqual(report.off_the_baseline([self.run_with(stack_bytes_to_start=0)], baseline), [])
        lines = report.off_the_baseline([self.run_with(stack_bytes_to_start=8)], baseline)
        expected = "one-f64-on-time-at-once: the stack to start is 8, and was 0 in the baseline."
        self.assertEqual(lines, [expected])

    def test_a_number_that_got_better_asks_for_a_new_baseline_too(self):
        baseline = report.baseline_of([self.run_with()])
        lines = report.off_the_baseline([self.run_with(flash_bytes_of_the_navigation=900)], baseline)
        expected = "one-f64-on-time-at-once: the flash is 900, 10.0% less than the 1,000 of the baseline."
        self.assertEqual(lines, [expected])

    def test_a_run_and_a_baseline_need_each_other(self):
        lines = report.off_the_baseline([self.run_with()], {"three-f32-on-time-spread": {}})
        expected = [
            "three-f32-on-time-spread: is in the baseline and was not measured.",
            "one-f64-on-time-at-once: has no baseline.",
        ]
        self.assertEqual(lines, expected)

    def test_the_baseline_in_the_repository_has_every_run_and_number(self):
        baseline = report.json.loads(report.BASELINE.read_text())
        self.assertEqual(list(baseline), report.ORDER)
        for numbers in baseline.values():
            self.assertEqual(list(numbers), list(report.COMPARED))


if __name__ == "__main__":
    unittest.main()

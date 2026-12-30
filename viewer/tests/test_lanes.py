import numpy as np

from strapdown_viewer.lanes import SILENT, Lane


def test_only_changes_are_kept():
    lane = Lane()
    assert lane.add(np.arange(5.0), ["a", "a", "b", "b", "a"]) == [(0.0, "a"), (2.0, "b"), (4.0, "a")]
    assert lane.add(np.array([5.0, 6.0]), ["a", "c"]) == [(6.0, "c")]


def test_a_long_silence_is_a_state_from_when_a_message_was_due():
    lane = Lane()
    lane.add(np.arange(5.0), ["a"] * 5)
    assert lane.add(np.array([20.0, 21.0]), ["a", "a"]) == [(5.0, SILENT), (20.0, "a")]


def test_a_lane_that_stops_becomes_silent_once():
    lane = Lane()
    lane.add(np.arange(5.0), ["a"] * 5)
    assert lane.wait_until(6.0) == []
    assert lane.wait_until(9.0) == [(5.0, SILENT)]
    assert lane.wait_until(12.0) == []


def test_two_lost_messages_are_no_silence():
    lane = Lane()
    lane.add(np.arange(5.0), ["a"] * 5)
    assert lane.add(np.array([7.0]), ["a"]) == []

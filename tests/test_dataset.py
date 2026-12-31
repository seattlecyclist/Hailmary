"""SYNTHETIC series."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from baseline import day_range, yes_no
from dataset import passage


def test_passage_is_the_run_nearest_the_report():
    m = np.arange(-60, 61, 2.0); v = np.zeros(len(m)); v[(m >= -50) & (m <= -40)] = 9; v[(m >= -12) & (m <= 6)] = 20; v[(m >= -4) & (m <= 0)] = 0
    a, b = passage(m, v); assert (m[a], m[b]) == (-12, 6)          # a short lull does not split it
    v[(m >= -12) & (m <= 6)] = 0; a, b = passage(m, v); assert (m[a], m[b]) == (-50, -40)
    assert passage(m, v * 0) is None and passage(m, v * np.nan) is None


def test_scores():
    y = np.array([1, 1, 0, 0], bool); assert yes_no(y, np.array([1, 0, 1, 0], bool)) == {"hit_rate": .5, "false_alarm_share": .5, "csi": round(1 / 3, 3)}
    mean, lo, hi = day_range(np.array(["a", "a", "b"]), np.array([1., 1, 4])); assert mean == 2 and lo == 1 and hi == 4

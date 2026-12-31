"""SYNTHETIC storm outlines."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from fetch_probhail import highest, storms


def test_highest_probability_within_reach():
    box = lambda w, s, e, n: [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
    f = lambda c, p: {"geometry": {"type": "Polygon", "coordinates": c}, "models": {"probhail": {"PROB": p}}}
    s = storms({"features": [f(box(-97.1, 32.9, -96.9, 33.1), "40"), f(box(-97.05, 32.95, -96.95, 33.05), "70"), f(box(-90, 40, -89, 41), "99")]})
    assert highest(s, 33.0, -97.0, 2) == 70
    assert highest(s, 33.09, -97.0, 2) == 40          # 4 km outside the inner storm
    assert highest(s, 33.115, -97.0, 2) == 40         # 1.7 km outside the outer storm
    assert np.isnan(highest(s, 33.2, -97.0, 2))

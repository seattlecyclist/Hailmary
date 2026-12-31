"""The 2026 pass marks, on SYNTHETIC results."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from final import marks

SIZES = ("1in", "1.5in", "2in")
WIN = {s: [.005, .001, .009] for s in SIZES}
GOOD = {"gain_over_corrected_mesh": WIN, "dfw": {"gain_over_corrected_mesh": {s: [.001, -.01, .01] for s in SIZES}},
        "calibration": {s: {"worst_gap": .05} for s in SIZES}, "gain_over_published_mesh": {"radius_0": WIN, "radius_2": WIN}}


def test_one_inch_is_not_judged():
    h = json.loads(json.dumps(GOOD)); h["gain_over_corrected_mesh"]["1in"] = [0, -.01, .01]; h["calibration"]["1in"]["worst_gap"] = .5
    assert all(marks(h).values())


def test_each_miss_is_caught():
    for size in ("1.5in", "2in"):
        for mark, change in (("1_beats_corrected_mesh", lambda h: h["gain_over_corrected_mesh"].update({size: [.005, -.001, .01]})),
                             ("2_no_worse_in_dfw", lambda h: h["dfw"]["gain_over_corrected_mesh"].update({size: [-.001, -.01, .01]})),
                             ("3_chances_within_10_points", lambda h: h["calibration"].update({size: {"worst_gap": .11}})),
                             ("4_beats_published_mesh", lambda h: h["gain_over_published_mesh"].update(radius_2={**WIN, size: [.005, -.001, .01]}))):
            h = json.loads(json.dumps(GOOD)); change(h); assert [k for k, v in marks(h).items() if not v] == [mark]

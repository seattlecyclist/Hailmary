"""All radar values and reports here are SYNTHETIC. Nothing is downloaded."""
import datetime as dt, os, sys
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import fetch_features as ff
from grid import LAT0, LON0, NX, NY, cell

T0 = dt.datetime(2099, 5, 1, 20, 0)
NAN = float("nan")


def test_points_on_a_corner_pick_the_same_square_everywhere():
    for i in range(2000, 2400):
        assert cell(round(LAT0 - i / 100, 2), round(LON0 + i / 100, 2)) == (i, i)
        assert cell(round(33.7 - (i - 2000) / 1000 * 4, 2), -97.0, 33.7, -98.2, 180, 230)[1] == 120
    assert cell(60, -100) is None


def test_flags_keep_no_coverage_apart_from_nothing_detected():
    a = ff.clean(np.array([-3, -999, -1, -99, 0, 25.4], "float32"))
    assert np.isnan(a[:2]).all() and a[2:].tolist() == pytest.approx([0, 0, 0, 25.4])


def test_rings():
    p = np.zeros((21, 21), "float32"); p[10, 10] = 1; p[10, 12] = 7; p[15, 10] = 9; p[14, 14] = 99
    assert ff.patch_stats(p).tolist() == [1, 1, 7, 9]
    p[:] = NAN; assert np.isnan(ff.patch_stats(p)).all()


def test_summary_uses_only_radar_available_at_the_time():
    t = [0, 120, 240, 360]; s = np.array([[10.] * 4, [30.] * 4, [30.] * 4, [80.] * 4])
    top, held = ff.summarise(t, s, levels=[25])
    assert top[0] == 80 and held[0, 0] == 6
    top, held = ff.summarise(t, s, as_of=470, levels=[25])      # the 360 s file is out at 480 s
    assert top[0] == 30 and held[0, 0] == 4
    assert np.isnan(ff.summarise(t, s, as_of=60, levels=[25])[0]).all()


def test_outage_is_not_counted_as_time_above_a_level():
    _, held = ff.summarise([0, 3600], np.array([[30.] * 4, [NAN] * 4]), levels=[25])
    assert held[0, 0] == 5


@pytest.fixture
def fake(monkeypatch, tmp_path):
    labels = tmp_path / "SYNTHETIC_labels.csv"
    labels.write_text("event_id,begin_utc,size_in,lat,lon\n1,2099-05-01T20:00:00Z,1.0,33.0,-97.0\n2,2099-05-02T20:00:00Z,2.0,34.0,-98.0\n")
    state = dict(bad=set(), reads=[])
    def keys(product, day):
        start = dt.datetime.combine(day, dt.time())
        return {start + dt.timedelta(minutes=10 * k): f"{product}|{(start + dt.timedelta(minutes=10 * k)).isoformat()}" for k in range(144)}
    def grid(key):
        state["reads"].append(key)
        if key in state["bad"]: raise OSError("synthetic failure")
        g = np.zeros((NY, NX), "float32"); r, c = cell(33.0, -97.0); g[r, c] = dt.datetime.fromisoformat(key.split("|")[1]).minute + 1
        return g, (0.0, 1.0)
    monkeypatch.setattr(ff, "keys", keys); monkeypatch.setattr(ff, "grid", grid); monkeypatch.setattr(ff, "CORE", ["MESH_00.50"])
    out = tmp_path / "out"
    def run(*more): return ff.main(["--labels", str(labels), "--out", str(out), "--start", "2099-01-01", "--end", "2100-01-01", "--workers", "2", *more])
    return state, run, out


def test_one_bad_file_does_not_lose_the_run_and_resume_fetches_only_it(fake):
    state, run, out = fake; bad = "MESH_00.50|2099-05-01T20:00:00"; state["bad"].add(bad)
    assert run() == 1
    assert len(list(out.glob("*.npz"))) == 2 and len(state["reads"]) == 44
    z = np.load(out / "2099-05-01_MESH_00.50.npz"); assert z["failed"].sum() == 1 and np.isnan(z["series"][0, z["failed"]]).all()
    state["bad"].clear(); state["reads"].clear()
    assert run() == 0 and state["reads"] == [bad]
    z = np.load(out / "2099-05-01_MESH_00.50.npz"); assert not z["failed"].any() and z["patches"][0, 10, 10] == 51
    state["reads"].clear(); assert run() == 0 and state["reads"] == []


def test_resume_refuses_a_different_window(fake):
    _, run, _ = fake; run()
    with pytest.raises(SystemExit, match="another window"): run("--before", "90")


def test_failed_listing_is_reported_and_others_still_run(fake, monkeypatch):
    _, run, out = fake; good = ff.keys
    monkeypatch.setattr(ff, "keys", lambda p, d: (_ for _ in ()).throw(OSError("synthetic")) if d.day == 1 else good(p, d))
    assert run() == 1 and [p.name for p in out.glob("*")] == ["2099-05-02_MESH_00.50.npz"]


def test_24_bit_fields_unpack():
    v = np.arange(NY * NX).reshape(NY, NX) % 2 ** 24; packed = np.stack([v & 255, v >> 8 & 255, v >> 16], -1).astype("uint8")
    assert np.array_equal(ff.crop((packed, (0., 1.)), 3000, 4000), ff.crop((v, (0., 1.)), 3000, 4000))

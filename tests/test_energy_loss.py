"""The energy-loss burst: its model, its fit, and how it enters the failure per hit."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from radchain import energy_loss as el

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
sys.path.insert(0, str(ANALYSIS))


# ---------------------------------------------------------------- the model

def test_decay_probability_by_hand():
    loss = el.EnergyLoss(0.5, 10.0)
    assert loss.decay_probability(2.0, 0.0) == pytest.approx(1 - math.exp(-math.exp(-0.05)))
    assert loss.decay_probability(0.0, 0.0) == 0
    assert loss.decay_probability(-1.0, 0.0) == 0
    assert loss.decay_probability(2.0, 0.0, 0.5) == pytest.approx(1 - math.exp(-0.5 * math.exp(-0.05)))
    late = loss.decay_probability(2.0, 200.0)
    assert 0 < late < 1e-8


@pytest.mark.parametrize("g, t", [(-1, 10), (float("nan"), 10), (1, 0), (1, -3), (1, float("inf"))])
def test_bad_strengths_are_refused(g, t):
    with pytest.raises(ValueError):
        el.EnergyLoss(g, t)
    with pytest.raises(ValueError):
        el.EnergyLoss(1.0, 10.0, 1.5)


def test_data_channel_is_the_twirl_of_amplitude_damping():
    """Compare with the twirl computed from the Kraus operators."""
    paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    for g in (0.0, 1e-4, 0.03, 0.4, 1.0):
        kraus = [np.diag([1, math.sqrt(1 - g)]), np.array([[0, math.sqrt(g)], [0, 0]])]
        want = [sum(abs(np.trace(P.conj().T @ K) / 2) ** 2 for K in kraus) for P in paulis]
        got = [float(v) for v in el.data_channel(g)]
        assert got == pytest.approx(want[1:], abs=1e-12)
        assert sum(got) <= 1


def test_measure_flip():
    assert float(el.measure_flip(0.2, False)) == pytest.approx(0.1)
    assert float(el.measure_flip(0.2, True)) == pytest.approx((1 - math.sqrt(0.8)) / 2)
    assert float(el.measure_flip(1.0, True)) == pytest.approx(0.5)


def test_cases_are_ordered():
    s = np.array([0.5, 2.0, 10.0])
    total = {c: sum(v.decay_probability(s, t) for t in range(300)) for c, v in el.CASES.items()}
    assert list(el.CASES) == ["weak", "short", "long"]
    assert (total["weak"] < total["short"]).all() and (total["short"] < total["long"]).all()


# ------------------------------------------------------------------ the fit

def _bursts(n=1500, seed=0):
    """Made-up bursts: shifts falling off with distance from a random centre."""
    rng = np.random.default_rng(seed)
    xy = np.array([(i, j) for i in range(10) for j in range(6)], float)
    c = rng.uniform(0, 1, (n, 2)) * [9, 5]
    r = np.hypot(*(xy[None] - c[:, None]).transpose(2, 0, 1))
    return rng.lognormal(1.0, 0.8, n)[:, None] * np.exp(-r / 1.5)


@pytest.mark.parametrize("t", [el.T_SHORT_US, el.T_LONG_US])
def test_fit_hits_its_target_on_a_new_seed(t):
    D = _bursts()
    g = el.fit_g(D, t)
    assert np.median(el.largest_decay_count(D, el.EnergyLoss(g, t), seed=99)) == el.MEDIAN_DECAYED


def test_fit_scales_with_the_shift():
    D = _bursts()
    assert el.fit_g(2 * D, 10.0) == pytest.approx(el.fit_g(D, 10.0) / 2, rel=0.02)


def test_fit_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="no G"):
        el.fit_g(np.zeros((300, 60)), 10.0)
    with pytest.raises(ValueError, match="non-empty"):
        el.fit_g(np.zeros((0, 60)), 10.0)


def test_shipped_strengths_come_from_the_fit():
    """A third of one seed of the shipped fit."""
    short, long_ = el.fit_reference(1, n_positions=1000)
    assert short == pytest.approx(el.G_SHORT, rel=0.08)
    assert long_ == pytest.approx(el.G_LONG, rel=0.08)


# ------------------------------------------------- the failure calculation

pf = pytest.importorskip("rad_pfail_physics")
stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")


def _segs(n, d=3, p=0.0):
    return [(n, np.full(len(pf.layout(d)[0]), p))]


def test_shift_only_circuit_is_unchanged_by_the_new_arguments():
    q = {b: k for k, b in enumerate(pf.layout(3)[0])}
    a = pf.burst_circuit(3, _segs(5, p=0.01), q)[0]
    b = pf.burst_circuit(3, _segs(5, p=0.01), q, "z", el.EnergyLoss(0.0, 10.0), np.full(len(q), 1e6))[0]
    assert a == b
    with pytest.raises(ValueError):
        pf.burst_circuit(3, _segs(5), q, loss=el.CASES["weak"])


@pytest.mark.parametrize("basis", ["z", "x"])
def test_energy_loss_lands_where_it_should(basis):
    """Every qubit gets one channel per round, with the X checks told apart."""
    qubits = pf.layout(3)[0]
    q = {b: k for k, b in enumerate(qubits)}
    df0 = np.full(len(qubits), 1e6)
    loss = el.EnergyLoss(1.0, 10.0)
    c = pf.burst_circuit(3, _segs(4), q, basis, loss, df0)[0]
    data, flips = [], []
    for i in c.flattened():
        if i.name == "PAULI_CHANNEL_1":
            data += [(t.value, i.gate_args_copy()) for t in i.targets_copy()]     # stim merges equal neighbours
        elif i.name == "X_ERROR" and i.gate_args_copy()[0] > 0.01:
            flips += [(t.value, i.gate_args_copy()[0]) for t in i.targets_copy()]
    assert len(data) == 9 * 4 and len(flips) == 8 * 4
    g0 = float(loss.decay_probability(1.0, 0))
    assert data[0][1] == pytest.approx([float(v) for v in el.data_channel(g0)])
    first = dict(flips[:8])
    x_like = [k for k, v in first.items() if v == pytest.approx(float(el.measure_flip(g0, True)))]
    z_like = [k for k, v in first.items() if v == pytest.approx(g0 / 2)]
    assert len(x_like) == len(z_like) == 4
    # told apart without looking at gates: at the start of a Z memory only the
    # Z checks have a known outcome, so only they have a detector in round 0
    base = pf.base_circuit(3, 4, "z")
    at = {tuple(v[:2]): k for k, v in base.get_final_qubit_coordinates().items()}
    z_checks = {at[tuple(v[:2])] for v in base.get_detector_coordinates().values() if v[2] == 0}
    assert set(z_like) == z_checks and not set(x_like) & z_checks


def test_join_windows():
    # parity of independent flips: full = short xor tail
    n, e, tail = 0.05, 0.3, 0.1

    def both(a, b):
        return a * (1 - b) + b * (1 - a)
    assert float(pf.join_windows(both(n, tail), n, e)) == pytest.approx(both(e, tail))
    assert float(pf.join_windows(0.2, 0.1, 0.1)) == pytest.approx(0.2)      # no energy loss, no change
    assert float(pf.join_windows(0.49, 0.48, 0.5)) == pytest.approx(0.49)   # already scrambled


def test_base_error_is_removed_by_parity():
    def mix(q, f0):
        return q * (1 - f0) + f0 * (1 - q)
    for f0 in (0.0, 0.02, 0.17, 0.4):
        assert pf._loss_from_flips({b: mix(0.3, f0) for b in "zx"}, {b: f0 for b in "zx"}) == pytest.approx(0.6)
        assert pf._loss_from_flips({b: 0.5 for b in "zx"}, {b: f0 for b in "zx"}) == pytest.approx(1.0)


def test_first_rounds():
    segs = [(20, np.ones(3)), (25, np.zeros(3))]
    assert [n for n, _ in pf._first_rounds(segs, 30, 3)] == [20, 10]
    padded = pf._first_rounds(segs, 60, 3)
    assert [n for n, _ in padded] == [20, 25, 15] and not padded[-1][1].any()


def test_decoders_of_the_two_bases_are_kept_apart():
    pf._CACHE.clear()
    for b in "zx":
        c = pf.base_circuit(3, 10, b)
        assert pf.logical_fail(c, c, 2000, 1, b) < 0.05
    assert len(pf._CACHE) == 2


@pytest.fixture(scope="module")
def ready():
    from radchain import qp_shift
    pf._init(5, 50_000, 3, None, {"thickness_mm": 0.381}, qp_shift.K_WILLOW_KHZ_PER_KEV, el.CASES)
    keep, pf.MAX_ROUNDS = pf.MAX_ROUNDS, 800        # a shorter tail, for speed
    yield pf
    pf.MAX_ROUNDS = keep


def test_one_strike(ready):
    args = (0, 800.0, 0.2, 0.1, 5, 400, 0.5, True, 5, False)
    r = ready.one_event_loss(args)
    p = r["p_loss"]
    assert set(p) == {"off", "weak", "short", "long"}
    assert r["rounds"] > r["flips"]["window"] == pf.SHORT_ROUNDS
    assert p["short"]["raw"] > p["off"]["raw"] + 3 * math.hypot(p["short"]["se"], p["off"]["se"])
    assert p["weak"]["raw"] < p["long"]["raw"]
    assert all(0 <= v["p"] <= 1 and v["se"] > 0 for v in p.values())
    assert r == ready.one_event_loss(args)
    json.dumps(r)


def test_a_destroyed_qubit_reads_one(ready, monkeypatch):
    """At d = 5 the base error is large; dividing by 1 - f0 made this about 0.76."""
    monkeypatch.setattr(ready, "MAX_ROUNDS", 5000)
    r = ready.one_event_loss((0, 5000.0, 0.0, 0.0, 5, 300, 0.5, True, 5, False))
    assert r["flips"]["full_base"]["z"] > 0.08
    assert r["p_loss"]["long"]["raw"] == pytest.approx(1.0, abs=0.12)


def test_half_the_exposure_loses_less(ready, monkeypatch):
    monkeypatch.setattr(ready, "LOSS", {"full": el.EnergyLoss(el.G_LONG, 35.0), "half": el.EnergyLoss(el.G_LONG, 35.0, 0.5)})
    p = ready.one_event_loss((0, 300.0, 0.2, 0.1, 5, 1000, 0.5, True, 5, False))["p_loss"]
    assert p["half"]["raw"] < p["full"]["raw"]


def test_zero_strength_changes_nothing(ready, monkeypatch):
    monkeypatch.setattr(ready, "LOSS", {"none": el.EnergyLoss(0.0, 10.0)})
    p = ready.one_event_loss((0, 300.0, 0.2, 0.1, 5, 1000, 0.5, True, 5, False))["p_loss"]
    assert abs(p["none"]["raw"] - p["off"]["raw"]) < 4 * math.hypot(p["none"]["se"], p["off"]["se"])


def test_joining_agrees_with_the_full_window(ready):
    """The same strike with the energy loss run over every round instead."""
    a = (0, 800.0, 0.2, 0.1, 5, 500, 0.5, True)
    p, q = (ready.one_event_loss(a + (s, full))["p_loss"] for s, full in ((5, False), (6, True)))
    for c in p:
        assert abs(p[c]["raw"] - q[c]["raw"]) < 4 * math.hypot(p[c]["se"], q[c]["se"])


def test_a_hit_too_weak_for_the_shift_still_runs(ready):
    """Below the shift's cut-off the old code skipped the event altogether."""
    args = (0, 2.0, 0.2, 0.1, 5, 200, 0.5, True, 5)
    assert ready.one_event(args)["rounds"] == 0
    r = ready.one_event_loss(args + (False,))
    assert r["rounds"] == pf.SHORT_ROUNDS and r["flips"]["window"] == pf.SHORT_ROUNDS


# ------------------------------------------------------------- the readers

@pytest.fixture
def results(tmp_path, monkeypatch):
    ap = pytest.importorskip("rad_apply_perase")
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(ap, "HERE", str(tmp_path))
    E = np.geomspace(35, 4500, 24)
    P = np.minimum(0.45, E / 8000)
    old = {"d": 7, "events": [{"e_keV": e, "f_burst": p, "f_base": 0.0} for e, p in zip(E, P)]}
    new = {"d": 7, "energy_loss": {"weak": {}, "long": {}},
           "events": [{"e_keV": e, "p_loss": {"weak": {"raw": p, "se": 1e-3}, "long": {"raw": min(1, 2 * p), "se": 1.0}}}
                      for e, p in zip(E, P)]}
    for tag, r in (("old", old), ("new", new)):
        (tmp_path / "results" / f"rad_pfail_{tag}.json").write_text(json.dumps(r))
    return ap


def test_old_files_are_read_with_a_warning(results, capsys):
    (label, (fn, _, complete)), = results.loss_curves("old").items()
    assert "leaves out the energy loss" in capsys.readouterr().out
    assert label == "old [no energy loss]" and not complete
    P, _ = results.perase_curve("old")
    e = np.array([50.0, 400.0, 3000.0])
    assert fn(e) == pytest.approx(np.minimum(1, 2 * P(e)))


def test_new_files_give_every_strength_and_are_not_doubled(results, capsys):
    c = results.loss_curves("new")
    out = capsys.readouterr().out
    assert "leaves out" not in out and "[long] is within 2 standard errors" in out and "[weak] is" not in out
    assert list(c) == ["new [weak]", "new [long]"] and all(v[2] for v in c.values())
    e = np.array([400.0])
    assert c["new [long]"][0](e) == pytest.approx(2 * c["new [weak]"][0](e), rel=0.05)
    assert c["new [weak]"][0](e) == pytest.approx(400 / 8000, rel=0.15)
    with pytest.raises(SystemExit, match="loss_curves"):
        results.perase_curve("new")


def test_version_3_curves_are_not_taken_for_shift_only(results, tmp_path, capsys):
    """Same format as the old files, but the energy loss is in f_burst."""
    p = tmp_path / "results" / "rad_pfail_old.json"
    r = json.loads(p.read_text())
    for e in r["events"]:
        e["f_burst_raw"] = e["f_burst"]
    was = results.loss_curves("old")["old [no energy loss]"][0]
    capsys.readouterr()
    p.write_text(json.dumps(r))
    (label, (fn, _, complete)), = results.loss_curves("old").items()
    out = capsys.readouterr().out
    assert label == "old [paper version 3]" and complete and "leaves out" not in out
    assert fn(np.array([100.0, 900.0])) == pytest.approx(was(np.array([100.0, 900.0])))


def test_unflagged_losses_count_against_the_policies():
    ep = pytest.importorskip("rad_erasure_policy")
    E = np.array([[100.0, 0, 0, 0, 0], [400.0, 0, 0, 0, 0]])

    def fn(e):
        return np.where(e > 0, 0.25, 0.0)
    old, new = ep.per_event(E, fn), ep.per_event_all(E, fn)
    assert old["ranked"].tolist() == [0, 0] and old["lost_per_chip"].tolist() == [0, 0.25]
    assert new["ranked"] == pytest.approx([0.25, 0]) and new["lost_per_chip"] == pytest.approx([0.25, 0.25])
    assert new["oracle"] == pytest.approx([0, 0])


def test_parts_with_and_without_energy_loss_do_not_merge(tmp_path, monkeypatch):
    mg = pytest.importorskip("rad_pfail_merge")
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(mg, "HERE", str(tmp_path))
    part = {"d": 7, "seed": 1, "events": [{"e_keV": 1.0}]}
    more = {"d": 7, "seed": 2, "events": [{"e_keV": 2.0}]}
    for n, r in (("a_part01", part), ("a_part02", dict(more, energy_loss={"low": 1})), ("b_part01", part), ("b_part02", more),
                 ("c_part01", part), ("c_part02", part), ("e_part01", dict(part, nph=1)), ("e_part02", dict(more, nph=2))):
        (tmp_path / "results" / f"rad_pfail_{n}.json").write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="energy_loss differs"):
        mg.merge("a")
    mg.merge("b")
    out = json.loads((tmp_path / "results" / "rad_pfail_b.json").read_text())
    assert len(out["events"]) == 2 and "energy_loss" not in out and out["seeds"] == [1, 2]
    with pytest.raises(SystemExit, match="same hits"):
        mg.merge("c")
    with pytest.raises(SystemExit, match="nph differs"):
        mg.merge("e")
    mg.merge("b")                               # the same parts again
    own = tmp_path / "results" / "rad_pfail_b.json"
    own.write_text(json.dumps(part))            # a single run of the same name
    with pytest.raises(SystemExit, match="--overwrite"):
        mg.merge("b")
    assert json.loads(own.read_text()) == part
    mg.merge("b", overwrite=True)
    assert len(json.loads(own.read_text())["events"]) == 2


def test_fetching_puts_version_3_beside_your_own_results(results, tmp_path, capsys):
    import zipfile
    fd = pytest.importorskip("fetch_data")
    res = tmp_path / "results"
    old = json.loads((res / "rad_pfail_old.json").read_text())
    z = tmp_path / "curves.zip"
    with zipfile.ZipFile(z, "w") as f:
        for k, c in enumerate((*fd.STRENGTHS, "shift", "lowz"), 1):
            r = dict(old, events=[dict(e, f_burst=e["f_burst"] * k / 10, f_burst_raw=0.0) for e in old["events"]])
            f.writestr(f"{fd.TOP}v3/curves/{c}/results/rad_pfail_p.json", json.dumps(r))
            f.writestr(f"{fd.TOP}v3/curves/{c}/results/rad_code_block.json", "{}")
    assert fd.unpack_curves(str(z), str(tmp_path)) == 3
    assert sorted(p.name for p in (res / "paper_v3").iterdir()) == ["c35", "high", "low"]
    c = results.loss_curves("p")
    assert "leaves out" not in capsys.readouterr().out
    assert list(c) == [f"p [paper version 3, {n}]" for n in fd.STRENGTHS] and all(v[2] for v in c.values())
    e = np.array([400.0])
    low, mid, high = (v[0](e)[0] for v in c.values())
    assert mid == pytest.approx(2 * low) and high == pytest.approx(3 * low)
    (res / "rad_pfail_p.json").write_text((res / "rad_pfail_new.json").read_text())
    assert list(results.loss_curves("p")) == ["p [weak]", "p [long]"]       # your own result comes first
    (res / "rad_pfail_p.json").unlink()
    (res / "paper_v3" / "high" / "rad_pfail_p.json").unlink()
    with pytest.raises(SystemExit, match="--curves-only"):
        results.loss_curves("p")                # never fewer than three strengths


def test_fetching_sets_the_version_1_curves_aside(tmp_path):
    import zipfile
    fd = pytest.importorskip("fetch_data")
    z = tmp_path / "r.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(f"{fd.TOP}bench/rad_data/block/X1_muon_1.json", "{}")
        f.writestr(f"{fd.TOP}bench/rad_data/../../../out.json", "{}")
    res = tmp_path / "d" / "results"
    res.mkdir(parents=True)
    v1 = {"seconds": 12.5, "events": [{"e_keV": 50.0, "f_burst": 0.1}]}
    v3 = {"seconds": 12.5, "events": [{"e_keV": 50.0, "f_burst": 0.2, "f_burst_raw": 0.19}]}
    (res / "paper_v3" / "low").mkdir(parents=True)
    for name, old in (("same", v1), ("mine", dict(v1, seconds=13.0)), ("copied", v3)):
        (res / "rad_pfail_{}.json".format(name)).write_text(json.dumps(old))
        (res / "paper_v3" / "low" / "rad_pfail_{}.json".format(name)).write_text(json.dumps(v3))
    (res / "paper_v3" / "low" / "rad_pfail_absent.json").write_text(json.dumps(v3))
    with pytest.raises(SystemExit, match="refusing"):
        fd.unpack_deposits(str(z), str(tmp_path / "d"))
    with zipfile.ZipFile(z) as f, zipfile.ZipFile(tmp_path / "ok.zip", "w") as g:
        for i in f.namelist():
            if ".." not in i:
                g.writestr(i, f.read(i))
    assert fd.unpack_deposits(str(tmp_path / "ok.zip"), str(tmp_path / "d")) == 1
    assert fd.set_version_1_aside(str(tmp_path / "d")) == 1 and fd.set_version_1_aside(str(tmp_path / "d")) == 0
    assert not (res / "rad_pfail_same.json").exists() and (res / "paper_v1" / "rad_pfail_same.json").exists()
    assert (res / "rad_pfail_mine.json").exists() and (res / "rad_pfail_copied.json").exists()
    assert (tmp_path / "d" / "rad_data" / "block" / "X1_muon_1.json").exists()


def test_a_source_that_was_not_run_is_empty(tmp_path, monkeypatch, capsys):
    """The paper's data has no gamma run for XQ100; two scripts stopped there."""
    cb = pytest.importorskip("rad_code_block")
    monkeypatch.setattr(cb, "DATA", str(tmp_path))
    with pytest.raises(SystemExit, match="deposit data"):
        cb.load("XQ100", "muon")
    with pytest.raises(SystemExit, match="deposit data"):
        cb.load("XQ100", "gamma-lines")         # nothing for this layout at all
    (tmp_path / "XQ100_muon_1.json").write_text(json.dumps({"events": [[1, 2, 3, 4, 5]], "n_primaries": 10, "gen_area_cm2": 2.0}))
    assert cb.load("XQ100", "muon")[1] == 10
    ev, n, _ = cb.load("XQ100", "gamma-lines")
    assert n == 0 and ev.shape == (0, 5) and "muons only" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="X1_muon"):
        cb.load("X1", "muon")
    (tmp_path / "X1_muon_1.json").write_text((tmp_path / "XQ100_muon_1.json").read_text())
    with pytest.raises(SystemExit, match="X1_gamma-lines"):
        cb.load("X1", "gamma-lines")            # only XQ100 may lack gammas


# ------------------------------------------------------------ the command line

@pytest.fixture
def cli(tmp_path, monkeypatch):
    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["rad_pfail_physics.py", "--d", "3", "--events", "2", "--shots", "20",
                                          "--workers", "1", "--nph", "5000", *argv])
        pf.main()
        return {p.name: json.loads(p.read_text()) for p in (tmp_path / "results").glob("*.json")}
    monkeypatch.setattr(pf, "HERE", str(tmp_path))
    return run


def test_command_line(cli, capsys):
    files = cli()
    new = files["rad_pfail_d3_conv0.5_echo.json"]
    assert new["energy_loss"]["short"]["g_per_us_mhz"] == el.G_SHORT and not new["full_window"]
    assert set(new["events"][0]["p_loss"]) == {"off", "weak", "short", "long"}
    assert "with energy loss" in capsys.readouterr().out
    # other settings never replace it silently
    for argv in (["--g", "1", "1"], ["--full-window"], ["--measure-exposure", "0.5"], ["--events", "1"],
                 ["--seed", "9"], ["--nph", "6000"]):
        with pytest.raises(SystemExit, match="--overwrite"):
            cli(*argv)
    old = cli("--energy-loss", "off")["rad_pfail_d3_conv0.5_echo_shiftonly.json"]
    assert "energy_loss" not in old and "p_fail_raw" in old["events"][0]
    assert "TOO LOW" in capsys.readouterr().out
    # the default K given by hand is still the default; another seed is another sample
    from radchain import qp_shift
    again = cli("--k", str(qp_shift.K_WILLOW_KHZ_PER_KEV), "--seed", "4", "--tag", "b")["rad_pfail_b.json"]
    assert again["energy_loss"] == new["energy_loss"] and again["events"] != new["events"]


def test_a_patch_wider_than_the_die_is_called_out(capsys, monkeypatch):
    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop
    monkeypatch.setattr(pf, "refuse_other_settings", stop)
    for d, n in ((7, None), (9, 48), (11, 128)):
        monkeypatch.setattr(sys, "argv", ["rad_pfail_physics.py", "--d", str(d)])
        with pytest.raises(Stop):
            pf.main()
        out = capsys.readouterr().out
        assert (f"{n} of the" in out) if n else ("outside" not in out)


def test_old_cu_trap_results_are_not_replaced_or_merged(cli, tmp_path, monkeypatch):
    """Before 1.4.0 the Cu traps were too weak, and the files did not say so."""
    import rad_pfail_merge as mg
    monkeypatch.setattr(mg, "HERE", str(tmp_path))
    cu = ("--trap-model", "yelton", "--cu-um", "10", "--trap-pitch", "0.5", "--trap-coverage", "0.5")
    for k in ("1", "2"):
        files = cli(*cu, "--seed", k, "--tag", f"x_part0{k}")
    assert all(f["cu_face"] == "flat" for f in files.values())
    mg.merge("x")
    res = tmp_path / "results"
    assert json.loads((res / "rad_pfail_x.json").read_text())["cu_face"] == "flat"
    old = files["rad_pfail_x_part02.json"]
    del old["cu_face"]
    (res / "rad_pfail_x_part02.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="before 1.4.0"):
        mg.merge("x")
    with pytest.raises(SystemExit, match="cu_face"):
        cli(*cu, "--seed", "2", "--tag", "x_part02")
    assert "cu_face" not in cli("--tag", "plain")["rad_pfail_plain.json"]


@pytest.mark.parametrize("argv", [["--energy-loss", "off", "--g", "1", "1"], ["--energy-loss", "off", "--full-window"],
                                  ["--shots", "0"], ["--measure-exposure", "2"], ["--g", "-1", "1"]])
def test_command_line_refuses(cli, argv):
    with pytest.raises(SystemExit):
        cli(*argv)

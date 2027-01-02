"""Back-side Cu trap absorption (radchain.cu_trap)."""
import math

import numpy as np
import pytest

from radchain import cu_trap as C
from radchain import phonon

# Reference p_energy at cut 0.382 meV (Yelton's 191 ueV junction gap), cosine
# launch, from the Y1b stage's graded table (RESULT-Y1B-2026-12-10, "Main
# numbers"). A and B are G4CMP g4cmp-V10-05-00 runs (40,000-80,000 phonons,
# SE <= 0.001); C_Y is the Python Yelton-as-printed arm.
#            (E meV, d um): (A tracked G4CMP, B stock KaplanQP G4CMP, C_Y)
Y1B = {
    (0.4, 1.0): (0.518, 0.557, 0.558),
    (0.76, 1.0): (0.521, 0.526, 0.659),
    (1.5, 1.0): (0.469, 0.453, 0.624),
    (3.0, 1.0): (0.401, 0.412, 0.574),
    (10.0, 1.0): (0.286, 0.396, 0.553),
    (0.4, 10.0): (0.735, 0.736, 0.736),
    (0.76, 10.0): (0.653, 0.726, 0.735),
    (1.5, 10.0): (0.550, 0.724, 0.735),
    (3.0, 10.0): (0.456, 0.724, 0.734),
    (10.0, 10.0): (0.321, 0.724, 0.734),
}
#: Y1b's pre-registered agreement band between a G4CMP arm and its Python twin.
TOL_G4CMP = 0.02
#: Same model, different seed and n: well inside this.
TOL_PY = 0.005


@pytest.mark.parametrize("E,d", sorted(Y1B))
def test_reproduces_y1b_table(E, d):
    a, b, cy = Y1B[(E, d)]
    got = {m: C.trap_absorption(E, d, model=m, cut_meV=0.382,
                                face="open").p_energy
           for m in C.MODELS}
    assert abs(got["tracked"] - a) <= TOL_G4CMP
    assert abs(got["kaplanqp"] - b) <= TOL_G4CMP
    assert abs(got["yelton"] - cy) <= TOL_PY


def test_returned_spectrum_mean_matches_y1b():
    # Mean energy of returned pair-breaking phonons, 10 meV into 10 um and 1 um
    # (RESULT-Y1B: tracked 1.40 / 1.28, Yelton 0.46 / 0.69, KaplanQP 0.50 / 0.80).
    want = {("tracked", 10.0): 1.40, ("yelton", 10.0): 0.46, ("kaplanqp", 10.0): 0.50,
            ("tracked", 1.0): 1.28, ("yelton", 1.0): 0.69, ("kaplanqp", 1.0): 0.80}
    for (m, d), w in want.items():
        r = C.trap_absorption(10.0, d, model=m, cut_meV=0.382, face="open")
        assert r.returned_mean_meV == pytest.approx(w, abs=0.03), (m, d)


@pytest.mark.parametrize("model", C.MODELS)
def test_never_above_interface_ceiling(model):
    for E in (0.37, 1.0, 5.0, 20.0):
        for d in (0.1, 1.0, 30.0):
            for face, top in (("flat", C.P_SI_CU), ("open", C.P_SI_CU_OPEN)):
                r = C.trap_absorption(E, d, model=model, n=2000, face=face)
                assert 0.0 <= r.p_energy <= top
                assert 0.0 <= r.p_number <= top


def test_thick_film_near_cut():
    # A 0.4 meV phonon into 30 um of Cu. In the escape-rule models any phonon
    # emitted inside must cross the film thickness again, so nothing returns and
    # p = P_SI_CU exactly. In the tracked model the first pair break is within a
    # few um of the Si and an excitation that took most of the energy can still
    # emit a phonon above the cut from there, so a little comes back.
    for m in ("kaplanqp", "yelton"):
        assert C.trap_absorption(0.4, 30.0, model=m).p_energy == C.P_SI_CU
    t30 = C.trap_absorption(0.4, 30.0, model="tracked").p_energy
    t1 = C.trap_absorption(0.4, 1.0, model="tracked").p_energy
    assert C.P_SI_CU - 0.01 < t30 < C.P_SI_CU
    assert t1 < t30


def test_deterministic_and_seed_sensitive():
    a = C.trap_absorption(3.0, 1.0, n=3000, seed=5)
    b = C.trap_absorption(3.0, 1.0, n=3000, seed=5)
    c = C.trap_absorption(3.0, 1.0, n=3000, seed=6)
    assert a == b
    assert a.p_energy != c.p_energy


def test_spectrum_fractions_add_up():
    r = C.trap_absorption(5.0, 1.0, model="kaplanqp")
    returned = sum(r.spectrum_energy_fraction)
    assert r.p_energy == pytest.approx(C.P_SI_CU * (1.0 - returned), abs=1e-9)
    assert r.spectrum_edges_meV[0] == pytest.approx(r.cut_meV)
    assert r.spectrum_edges_meV[-1] == pytest.approx(5.0)


def test_default_cut_is_twice_film_gap():
    assert C.DEFAULT_CUT_MEV == pytest.approx(2 * phonon.DELTA_FILM_EV * 1e3)
    assert C.trap_absorption(1.0, 1.0, n=500).cut_meV == pytest.approx(0.36)


@pytest.mark.parametrize("kw,msg", [
    (dict(energy_meV=0.3, cu_um=1.0), "cannot break a pair"),
    (dict(energy_meV=0.36, cu_um=1.0), "cannot break a pair"),
    (dict(energy_meV=1.0, cu_um=0.0), "cu_um"),
    (dict(energy_meV=float("nan"), cu_um=1.0), "energy_meV"),
    (dict(energy_meV=1.0, cu_um=1.0, n=10), "n must be"),
    (dict(energy_meV=1.0, cu_um=1.0, model="kqp"), "model must be"),
])
def test_refusals(kw, msg):
    with pytest.raises(ValueError, match=msg):
        C.trap_absorption(**kw)


def test_spectrum_absorption_is_energy_weighted():
    e, w = [1.0, 10.0], [3.0, 1.0]
    p1 = C.trap_absorption(1.0, 10.0).p_energy
    p10 = C.trap_absorption(10.0, 10.0).p_energy
    want = (3 * 1.0 * p1 + 1 * 10.0 * p10) / (3 * 1.0 + 10.0)
    assert C.spectrum_absorption(e, w, 10.0) == pytest.approx(want, rel=1e-12)
    with pytest.raises(ValueError):
        C.spectrum_absorption([1.0, 2.0], [1.0], 1.0)
    with pytest.raises(ValueError):
        C.spectrum_absorption([1.0], [0.0], 1.0)
    with pytest.raises(ValueError, match="cannot break a pair"):
        C.spectrum_absorption([0.2, 2.0], [1.0, 1.0], 1.0)


def test_range_and_kernel_mapping():
    # With the flat face the models nearly agree on thick Cu, and no simulated
    # fixed absorption falls inside their range.
    f = C.trap_absorption_range(10.0, 10.0, cut_meV=0.382)
    assert f.low > 0.7 and f.high <= C.P_SI_CU
    k = C.kernel_absorptions(f)
    assert k["inside"] == [] and k["above_ceiling"] == [1.0]
    r = C.trap_absorption_range(10.0, 10.0, cut_meV=0.382, face="open")
    assert set(r.values) == set(C.MODELS)
    assert r.low == min(r.values.values()) and r.high == max(r.values.values())
    assert r.low < 0.4 and r.high > 0.7          # the ~2x model spread on thick Cu
    k = C.kernel_absorptions(r)
    assert k["inside"] == [0.5]
    assert k["nearest"]["tracked"] == 0.2
    assert k["nearest"]["yelton"] == 0.5
    assert k["above_ceiling"] == [1.0]
    with pytest.raises(ValueError, match="weights"):
        C.trap_absorption_range([1.0, 2.0], 1.0)


def test_simulated_absorptions_match_recorded_kernels():
    b = phonon.get_backend()
    recorded = sorted({c.trap_absorption for c in b.configs()
                       if c.trap_coverage > 0 and not c.trap_model})
    assert tuple(recorded) == C.SIMULATED_TRAP_ABSORPTIONS


# ---- the flat Si/Cu face ------------------------------------------------------

# Kept energy per phonon that enters, flat face, cut 0.3503131 meV, from the C++
# copper code in g4cmp/cutrap.patch (200,000 phonons each, SE <= 0.0008).
#            (E meV, d um): (tracked, kaplanqp, yelton)
CPP_FLAT = {
    (0.5, 1.0): (0.9017, 0.9133, 0.9670),
    (0.5, 10.0): (0.9954, 0.9960, 1.0000),
    (1.5, 1.0): (0.9143, 0.8205, 0.9683),
    (1.5, 10.0): (0.9689, 0.9901, 0.9996),
    (5.0, 1.0): (0.8980, 0.7784, 0.9537),
    (5.0, 10.0): (0.9375, 0.9901, 0.9995),
    (10.0, 1.0): (0.8815, 0.7752, 0.9522),
    (10.0, 10.0): (0.9181, 0.9902, 0.9996),
    (30.0, 1.0): (0.8543, 0.7749, 0.9519),
    (30.0, 10.0): (0.8891, 0.9901, 0.9996),
}


@pytest.mark.parametrize("E,d", sorted(CPP_FLAT))
def test_flat_face_matches_the_g4cmp_trap_code(E, d):
    for m, want in zip(C.MODELS, CPP_FLAT[(E, d)]):
        r = C.trap_absorption(E, d, model=m, cut_meV=C.KERNEL_CUT_MEV)
        assert r.p_energy / C.P_SI_CU == pytest.approx(want, abs=0.01), m


def test_the_face_table_gives_the_published_averages():
    # La Magna and Catelani, arXiv:2607.13870: Table 2 (Cu to Si, L and T) and
    # Table 3 (both directions).
    c, tl, tt, (mean_l, mean_t) = C._face_table()
    assert len(c) == 4001 and tl.min() >= 0 and max(tl.max(), tt.max()) <= 1
    assert mean_l == pytest.approx(0.387, abs=6e-4)
    assert mean_t == pytest.approx(0.137, abs=6e-4)


def test_the_two_directions_balance():
    # In equilibrium the flow into the Cu equals the flow out, type by type
    # summed: sum over types of (transmission / speed^2) is the same both ways.
    _, _, _, (out_l, out_t) = C._face_table()
    vl, vt = C._V_MODE[:2]
    wl, wt = C._V_SI[:2]
    out = out_l / vl ** 2 + 2 * out_t / vt ** 2
    into = C.P_SI_CU * (1 / wl ** 2 + 2 / wt ** 2)
    assert out == pytest.approx(into, rel=0.01)
    # The old pair, 0.736 in and everything out, is off by a factor of six.
    old_out = 1 / vl ** 2 + 2 / vt ** 2
    old_in = C.P_SI_CU_OPEN * (1 / wl ** 2 + 2 / wt ** 2)
    assert old_out / old_in > 6


@pytest.mark.parametrize("model", C.MODELS)
def test_the_flat_face_always_strengthens_the_trap(model):
    for E in (0.5, 3.0, 20.0):
        for d in (0.3, 1.0, 10.0):
            a = C.trap_absorption(E, d, model=model, n=4000)
            b = C.trap_absorption(E, d, model=model, n=4000, face="open")
            assert a.face == "flat" and b.face == "open"
            assert a.p_energy > b.p_energy


def test_an_unknown_face_is_refused():
    with pytest.raises(ValueError, match="face must be one of"):
        C.trap_absorption(3.0, 1.0, face="rough")


def test_the_range_passes_the_face_on():
    a = C.trap_absorption_range(10.0, 1.0, n=3000)
    b = C.trap_absorption_range(10.0, 1.0, n=3000, face="open")
    assert a.ceiling == C.P_SI_CU and b.ceiling == C.P_SI_CU_OPEN
    assert all(a.values[m] > b.values[m] for m in C.MODELS)
    w = C.trap_absorption_range([1.0, 10.0], 1.0, weights=[1, 1], n=3000, face="open")
    assert w.ceiling == C.P_SI_CU_OPEN and w.high < a.low

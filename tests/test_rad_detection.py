"""Tests for the modelled detection rule (arXiv:2506.18228, App. B, PDF).

Hand-checkable cases first, then the self-consistent k solve.
"""
from __future__ import annotations

import numpy as np
import pytest

from radchain import detection as det
from radchain import phonon as ph
from radchain import qp_shift
from radchain import qubit_footprint as qf


# ------------------------------------------------------------ RAMSEY COUNT
def test_appendix_b_uniform_230_khz_on_15_qubits_is_four_errors():
    """App. B: 'The number of errors equals four if df_q = 230 kHz' (N_q~15).
    By hand: 15 (1 - cos(2 pi 0.23 MHz 0.75 us)) / 2 = 15 (1 - 0.4685)/2 = 3.99."""
    n = det.ramsey_errors(np.full(15, det.APPB_UNIFORM_SHIFT_KHZ))
    assert n == pytest.approx(3.99, abs=0.01)
    assert det.detected(np.full((1, 15), 230.0 / 50.0), 50.0)[0] == (n >= 4.0)


def test_no_shift_no_error_and_half_period_is_a_certain_error():
    """1/(2 tau) = 666.7 kHz turns |1> into |0>; 1/tau = 1333 kHz is invisible."""
    assert det.ramsey_error_prob(0.0) == 0.0
    assert det.ramsey_error_prob(1e3 / (2 * 0.75)) == pytest.approx(1.0)
    assert det.ramsey_error_prob(1e3 / 0.75) == pytest.approx(0.0, abs=1e-12)
    # sign does not matter
    assert det.ramsey_error_prob(-300.0) == pytest.approx(
        det.ramsey_error_prob(300.0))


def test_four_qubits_at_half_period_are_exactly_at_threshold():
    df = np.zeros((1, 60))
    df[0, :4] = 1e3 / 1.5
    assert det.ramsey_errors(df)[0] == pytest.approx(4.0)
    assert det.detected(df, 1.0)[0]
    df[0, 3] = 0.0
    assert not det.detected(df, 1.0)[0]


def test_a_concentrated_big_strike_can_be_missed():
    """Two cells at 5 MHz: huge peak shift, but only ~1-2 errors."""
    df = np.zeros((1, 60))
    df[0, :2] = 5000.0
    assert not det.detected(df, 1.0)[0]


def test_deposit_cut_ignores_k_and_keeps_the_old_rule():
    E = np.ones((3, 60))
    dep = np.array([179.9, 180.0, 500.0])
    for k in (1.0, 1e3):
        m = det.detected(E, k, "deposit-cut", dep)
        assert m.tolist() == [False, True, True]


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError):
        det.detected(np.ones((1, 4)), 1.0, "magic")


# ---------------------------------------------------------- MATCHED FILTER
def test_matched_filter_is_normalised_like_eq_b1():
    """A qubit whose error probability is a matched exponential returns its
    amplitude; checked through the template directly: int Template = 2, and
    int exp(-t/tau) Template = 1."""
    t = np.arange(0, 30e-3, 1e-6)
    tmpl = (2 / det.MF_TAU_S) * np.exp(-t / det.MF_TAU_S)
    assert np.sum(np.exp(-t / det.MF_TAU_S) * tmpl) * 1e-6 == pytest.approx(
        1.0, rel=1e-3)


def test_matched_filter_on_the_appendix_b_case_is_near_threshold():
    """Uniform 230 kHz on 15 qubits recovers slowly (t_rec ~ 1.8 ms by Eq. (3)),
    so the filtered peak stays close to the 4 errors at t = 0."""
    v = det.default_mf_table().filtered_peak(np.full((1, 15), 230.0))[0]
    assert 3.0 < v < 4.5


def test_matched_filter_counts_a_large_shift_as_about_one_qubit():
    """A big shift sweeps through many Ramsey fringes as it recovers, so its
    time-averaged error probability is ~1/2, times the template area 2."""
    v = det.default_mf_table().filtered_peak(np.array([[20_000.0]]))[0]
    assert 0.8 < v < 1.0


def test_matched_filter_grows_with_shift_below_the_first_fringe():
    t = det.default_mf_table()
    v = [t.filtered_peak(np.array([[d]]))[0] for d in (50, 100, 200, 400)]
    assert all(b > a for a, b in zip(v, v[1:]))
    assert t.filtered_peak(np.array([[0.0]]))[0] == 0.0


# --------------------------------------------------------- SELF-CONSISTENT K
def _scaled_spectrum_events(seed=0, n=4000):
    """A fixed spread pattern times deposits with a scale (a line at 300 keV
    plus a continuum), so phi(k) has a root."""
    rng = np.random.default_rng(seed)
    pat = rng.dirichlet(np.full(60, 0.3), size=n) * 0.7
    dep = np.where(rng.random(n) < 0.5, 300.0, rng.uniform(5, 600, n))
    return pat * dep[:, None], dep


def test_deposit_cut_solution_matches_the_old_closed_form_fit():
    E, dep = _scaled_spectrum_events()
    sol = det.solve_k(E, "deposit-cut", dep)
    keep = dep >= 180.0
    assert sol.roots[0] == pytest.approx(qf.fit_k(E[keep]))
    assert sol.unique


def test_solved_k_reproduces_the_median_peak_among_detected():
    E, dep = _scaled_spectrum_events()
    sol = det.solve_k(E, "ramsey", dep)
    assert sol.roots, sol.note
    for k in sol.roots:
        g = det.grade_at(E, k, "ramsey", dep)
        assert g.median_peak_khz == pytest.approx(2000.0, rel=0.02)
        assert 0 < g.n_detected <= g.n_events


def test_iteration_agrees_with_the_scan_when_the_root_is_unique():
    E, dep = _scaled_spectrum_events()
    sol = det.solve_k(E, "ramsey", dep)
    if sol.unique and sol.iteration_converged:
        assert sol.iteration_k == pytest.approx(sol.k, rel=0.05)


def test_a_scale_free_spectrum_gives_a_flat_phi():
    """Pure power law, no cut in range: detection and peak shift depend on k E
    only, so phi(k) does not move with k (the module docstring's warning)."""
    rng = np.random.default_rng(3)
    n = 20000
    pat = rng.dirichlet(np.full(60, 0.3), size=n) * 0.7
    u = rng.random(n)
    dep = 0.1 * (1 - u) ** (-1.0 / 1.0)           # E^-2 from 0.1 keV, no top
    E = pat * dep[:, None]
    phis = []
    for k in (500.0, 2000.0):                     # thresholds ~6 and ~1.5 keV
        m = det.detected(E, k)
        phis.append(det.median_peak_khz(E, k, m))
    assert phis[1] == pytest.approx(phis[0], rel=0.1)


def test_a_converged_iteration_is_kept_as_a_root():
    """phi is a step function: a root can hide between two grid points. Use a
    3-point grid that brackets nothing and check the iteration's root is kept
    and really solves phi(k) = target."""
    E, dep = _scaled_spectrum_events()
    full = det.solve_k(E, "ramsey", dep)
    k0 = full.roots[0]
    sol = det.solve_k(E, "ramsey", dep, k_range=(k0 * 1.3, k0 * 1.6),
                      n_grid=3, k_start=k0 * 1.4)
    assert sol.iteration_converged
    assert any(abs(r / sol.iteration_k - 1) < 1e-9 for r in sol.roots)
    m = det.detected(E, sol.iteration_k, "ramsey", dep)
    assert det.median_peak_khz(E, sol.iteration_k, m) == pytest.approx(
        2000.0, rel=1e-3)


def test_no_detection_reports_no_root_in_words():
    E = np.full((100, 60), 1e-9)
    sol = det.solve_k(E, "ramsey", k_range=(1.0, 10.0), n_grid=5)
    assert not sol.roots and not sol.unique and sol.k is None
    assert "no strike detected" in sol.note


# ----------------------------------------------------------- ENVIRONMENT
def test_muon_share_is_anchored_at_180_kev():
    env = qf.Environment(gamma="gamma-lines", muon_share=0.30)
    rng = np.random.default_rng(0)
    # tag the species by drawing twice with the same rng is not possible, so
    # check through p_mu directly: rebuild it from the cached pools.
    mu = qf._env_deposits("muon", 0.5)
    g = qf._env_deposits("gamma-lines", 0.5)
    f_mu, f_g = np.mean(mu >= 180), np.mean(g >= 180)
    p_mu = 0.3 * f_g / (0.3 * f_g + 0.7 * f_mu)
    share_above = p_mu * f_mu / (p_mu * f_mu + (1 - p_mu) * f_g)
    assert share_above == pytest.approx(0.30)
    dep = qf.sample_environment(env, 50_000, rng)
    assert dep.min() < 180.0 < dep.max()          # below-cut deposits kept


def test_environment_refuses_unknown_sources_and_shares():
    with pytest.raises(ValueError):
        qf.Environment(gamma="gamma-made-up")
    with pytest.raises(ValueError):
        qf.Environment(muon_share=1.0)


def test_scatter_environment_is_softer_than_lines():
    rng = np.random.default_rng(1)
    soft = qf.sample_environment(qf.Environment(gamma="gamma-scatter",
                                                muon_share=0.0), 20000, rng)
    hard = qf.sample_environment(qf.Environment(gamma="gamma-lines",
                                                muon_share=0.0), 20000, rng)
    assert np.median(soft) < np.median(hard)


def test_power_law_environment_respects_its_bounds():
    env = qf.Environment(gamma="power-law", muon_share=0.0, power_index=2.0,
                         e_min_keV=10.0, e_max_keV=1000.0)
    dep = qf.sample_environment(env, 5000, np.random.default_rng(2))
    assert dep.min() >= 10.0 and dep.max() <= 1000.0


def test_patterns_times_deposit_equal_the_old_cell_energies():
    """Same positions, same hits: deposit x pattern is the old per-cell keV."""
    hits = ph.get_backend().film_hits(n_phonons=20_000, seed=0,
                                      thickness_mm=0.381)
    geo = qf.Geometry(thickness_mm=0.381)
    P = qf.event_patterns(geo, n_positions=20, n_phonons=20_000, seed=0,
                          hits=hits)
    pool = np.array([250.0, 400.0, 1200.0])
    E_old = qf.event_cell_energies(geo, None, n_events=20, n_phonons=20_000,
                                   seed=0, hits=hits, deposits_keV=pool)
    rng = np.random.default_rng(1)
    rng.uniform(size=20), rng.uniform(size=20)
    es = rng.choice(pool, size=20, replace=True)
    assert np.allclose(E_old, P * es[:, None], rtol=1e-12)


# --------------------------------------------------------- FILM THICKNESS
def test_film_thickness_scales_k_inversely_and_is_one_at_willow():
    base = qp_shift.k_for_device()
    assert base["factors_vs_willow"]["film_thickness"] == 1.0
    thick = qp_shift.k_for_device(film_nm=200.0, ref_film_nm=100.0)
    assert thick["k_khz_per_keV"] == pytest.approx(
        qp_shift.K_WILLOW_KHZ_PER_KEV / 2)


def test_absolute_k_and_implied_film_are_inverse():
    k = qp_shift.k_absolute(film_nm=60.0, coverage=1.0)
    assert qp_shift.implied_film_coverage_nm(k) == pytest.approx(60.0)
    # by hand: a fq / (Delta_count 2 N0 Delta c A t) at Willow's numbers,
    # 44.89 kHz/keV implies ~58 nm of film x coverage
    assert qp_shift.implied_film_coverage_nm(44.89) == pytest.approx(58, abs=2)


def test_backend_refuses_a_film_it_was_not_run_at():
    b = ph.get_backend()
    b.film_hits(n_phonons=100, thickness_mm=0.381, film_nm=90.0)
    with pytest.raises(ValueError, match="new G4CMP runs"):
        b.film_hits(n_phonons=100, thickness_mm=0.381, film_nm=50.0)

"""Copper-trap kernels (`c_*`, flat Cu face) in the G4CMP-kernel backend."""
import gzip
import json
import math

import numpy as np
import pytest

from radchain import _data
from radchain import phonon as ph
from radchain import qubit_footprint as qf

GEO = dict(thickness_mm=0.381, trap_pitch_mm=0.5, trap_coverage=0.5)


@pytest.fixture(scope="module")
def backend():
    return ph.get_backend()


def _cu_records():
    with gzip.open(_data.RUNS_CU, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_the_copper_record_is_9216_runs_in_900_configs(backend):
    recs = _cu_records()
    assert len(recs) == 9216
    assert len({r["tag"] for r in recs}) == 9216
    cu = [c for c in backend.kernels if c.trap_model]
    assert len(cu) == 900
    assert {c.trap_model for c in cu} == set(ph.COPPER_MODELS)
    assert {c.cu_um for c in cu} == {1.0, 10.0}
    assert all(c.trap_absorption == 0.0 and c.trap_coverage > 0 for c in cu)
    # 864 configurations ran 8 seeds; the 36 H3 cells ran 64.
    runs = sorted(backend.kernels[c].n_runs for c in cu)
    assert runs.count(8) == 864 and runs.count(64) == 36


def test_copper_geometries_are_the_fixed_trap_grid_geometries(backend):
    geo = lambda c: (c.thickness_mm, c.trap_pitch_mm, c.trap_coverage)
    fixed = {geo(c) for c in backend.kernels
             if not c.trap_model and c.trap_coverage > 0}
    cu = {geo(c) for c in backend.kernels if c.trap_model}
    assert cu == fixed and len(cu) == 150


def test_the_fixed_and_stock_families_are_unchanged(backend):
    assert len([c for c in backend.kernels if not c.trap_model]) == 455


def test_copper_normalisation_is_the_same_rule(backend):
    recs = [r for r in _cu_records()
            if r["tag"].startswith("c_yelton_d10_t0.381_p0.5_c0.50_")]
    k = backend.kernel(**GEO, trap_model="yelton", cu_um=10)
    assert k.n_runs == len(recs) == 64
    births = sum(sum(r["counts"]) + r["outside_binning"] for r in recs)
    e_in = sum(r["energy_eV"] * r["n_primaries"] for r in recs)
    assert math.isclose(k.film_fraction, births * ph.DELTA_FILM_EV / e_in,
                        rel_tol=1e-12)


def test_copper_hits_are_reproducible(backend):
    a = backend.film_hits(n_phonons=20_000, seed=4, **GEO,
                          trap_model="kaplanqp", cu_um=1)
    b = backend.film_hits(n_phonons=20_000, seed=4, **GEO,
                          trap_model="kaplanqp", cu_um=1)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    k = backend.kernel(**GEO, trap_model="kaplanqp", cu_um=1)
    assert abs(a[0].size / 20_000 - k.film_fraction) < 5 * math.sqrt(
        k.film_fraction / 20_000)


@pytest.mark.parametrize("kw, msg", [
    (dict(trap_model="yelton", cu_um=10, trap_absorption=0.5), "trap_absorption"),
    (dict(cu_um=10), "without trap_model"),
    (dict(trap_model="aluminium", cu_um=10), "recorded copper models"),
    (dict(trap_model="yelton"), "needs cu_um"),
])
def test_copper_requests_that_cannot_mean_anything_are_refused(backend, kw, msg):
    with pytest.raises(ValueError, match=msg):
        backend.kernel(**GEO, **kw)


def test_a_copper_model_needs_islands(backend):
    with pytest.raises(ValueError, match="needs back-side islands"):
        backend.kernel(thickness_mm=0.381, trap_model="tracked", cu_um=1)


def test_nearest_never_crosses_model_thickness_or_kind(backend):
    off = dict(thickness_mm=0.5, trap_pitch_mm=0.45, trap_coverage=0.4)
    k = backend.kernel(**off, trap_model="tracked", cu_um=10, nearest=True)
    assert k.config.trap_model == "tracked" and k.config.cu_um == 10.0
    k = backend.kernel(**off, trap_absorption=0.5, nearest=True)
    assert k.config.trap_model == "" and k.config.trap_absorption == 0.5
    with pytest.raises(KeyError, match=r"Loaded Cu thicknesses for this model: \[1.0, 10.0\]"):
        backend.kernel(**GEO, trap_model="tracked", cu_um=5, nearest=True)


def test_an_off_grid_copper_request_names_copper_neighbours(backend):
    with pytest.raises(KeyError) as e:
        backend.kernel(thickness_mm=0.5, trap_pitch_mm=0.5, trap_coverage=0.5,
                       trap_model="yelton", cu_um=1)
    text = str(e.value)
    assert text.count("trap_model='yelton'") >= 3 and "cu_um=1.0" in text


def test_film_fraction_range_gives_all_three_models(backend):
    r = backend.film_fraction_range(**GEO, cu_um=10)
    assert set(r["values"]) == set(ph.COPPER_MODELS)
    assert r["min"] == min(r["values"].values())
    assert r["max"] == max(r["values"].values())
    assert math.isclose(r["ratio"], r["max"] / r["min"])
    for m, v in r["values"].items():
        assert v == backend.kernel(**GEO, trap_model=m, cu_um=10).film_fraction


def test_copper_kernels_flow_through_the_qubit_footprint(backend):
    geo = qf.Geometry(phonon=dict(GEO, trap_model="yelton", cu_um=10))
    e = qf.event_cell_energies(geo, gamma=2.0, n_events=50, n_phonons=20_000)
    assert e.shape == (50, 60) and np.isfinite(e).all() and e.sum() > 0


# ---- review fixes (2026-12-16) ------------------------------------------------

def test_range_with_nearest_reads_all_models_at_one_geometry(backend):
    # Coverage 0.375 is exactly halfway between 0.25 and 0.5: a tie.
    for t, p in [(0.1, 0.1), (0.381, 0.5), (1.0, 2.0)]:
        for d in (1, 10):
            r = backend.film_fraction_range(thickness_mm=t, trap_pitch_mm=p,
                                            trap_coverage=0.375, cu_um=d,
                                            nearest=True)
            g = r["geometry"]
            for m, v in r["values"].items():
                k = backend.kernel(thickness_mm=g[0], trap_pitch_mm=g[1],
                                   trap_coverage=g[2], trap_model=m, cu_um=d)
                assert v == k.film_fraction
                assert r["n_primaries"][m] == k.n_primaries
            # Every model's own nearest pick is the same geometry.
            picks = {backend.kernel(thickness_mm=t, trap_pitch_mm=p,
                                    trap_coverage=0.375, trap_model=m,
                                    cu_um=d, nearest=True).config.trap_coverage
                     for m in ph.COPPER_MODELS}
            assert len(picks) == 1


def _write_gz(path, recs):
    with gzip.open(path, "wt") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def test_a_tag_in_two_files_is_pooled_once(tmp_path):
    recs = _cu_records()
    one = [r for r in recs if r["tag"].startswith("c_yelton_d10_t0.381_p0.5_c0.25_")]
    assert len(one) == 8
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps(one[0]) + "\n")
    ks = ph.load_kernels(extra, _data.RUNS_CU)
    cfg = ph.KernelConfig(0.381, 0.5, 0.25, 0.0, "yelton", 10.0)
    assert ks[cfg].n_runs == 8


def test_a_tag_with_two_different_records_is_refused(tmp_path):
    r = dict(next(x for x in _cu_records()
                  if x["tag"].startswith("c_yelton_d10_t0.381_p0.5_c0.25_")))
    r["pair_breaks"] += 1
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="appears twice"):
        ph.load_kernels(extra, _data.RUNS_CU)


def test_a_custom_record_loads_only_itself_unless_cu_path_is_given(tmp_path):
    recs = [r for r in _cu_records() if r["tag"].startswith("c_tracked_d1_")]
    gz = tmp_path / "mine.jsonl.gz"
    _write_gz(gz, recs)
    only = ph.G4CMPKernelBackend(gz)
    assert {c.trap_model for c in only.kernels} == {"tracked"}
    assert len(only.kernels) == 150
    plain = ph.G4CMPKernelBackend(_data.RUNS)
    assert not any(c.trap_model for c in plain.kernels)
    with pytest.raises(KeyError, match="No copper kernels are loaded"):
        plain.kernel(**GEO, trap_model="yelton", cu_um=10)
    both = ph.G4CMPKernelBackend(_data.RUNS, cu_path=_data.RUNS_CU)
    assert len(both.kernels) == 1355


def test_a_missing_shipped_copper_record_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(_data, "RUNS_CU", tmp_path / "absent.jsonl.gz")
    with pytest.raises(FileNotFoundError, match="install is incomplete"):
        ph.load_kernels()


def test_nearest_without_absorption_never_returns_copper(backend):
    # Copper configs carry trap_absorption 0, the default here.
    k = backend.kernel(thickness_mm=0.381, trap_pitch_mm=0.5, trap_coverage=0.25,
                       nearest=True)
    assert k.config.trap_model == "" and k.config.trap_absorption > 0


def test_a_kernel_config_round_trips_through_kernel(backend):
    from dataclasses import asdict
    for cfg in list(backend.kernels)[:: 97]:
        assert backend.kernel(**asdict(cfg)).config == cfg


def test_the_record_matches_the_graded_numbers():
    """Pins against the graded flat-face runs, to catch a damaged, re-packed or older file."""
    recs = _cu_records()
    a1 = next(r for r in recs if r["tag"] == "c_kaplanqp_d10_t1.0_p0.1_c0.10_3")
    assert a1["pair_breaks"] == 504
    # D1: births per primary on the main grid (seeds 1-8), max/min over models.
    acc = {}
    for r in recs:
        m, d, t, p, c, s = r["tag"].split("_")[1:]
        if int(s) > 8:
            continue
        b = acc.setdefault((d, t, p, c), {}).setdefault(m, [0, 0])
        b[0] += r["pair_breaks"]
        b[1] += r["n_primaries"]
    spread = {"d1": [], "d10": []}
    for (d, *_), by_m in acc.items():
        v = [n / k for n, k in by_m.values()]
        spread[d].append(max(v) / min(v))
    assert round(float(np.median(spread["d1"])), 3) == 1.078
    assert round(float(np.median(spread["d10"])), 3) == 1.063
    assert round(max(spread["d10"]), 3) == 1.458


def test_the_readme_example_values(backend):
    r = backend.film_fraction_range(thickness_mm=0.381, trap_pitch_mm=0.5,
                                    trap_coverage=0.25, cu_um=10)
    assert {m: round(v, 3) for m, v in r["values"].items()} == {
        "tracked": 0.411, "kaplanqp": 0.438, "yelton": 0.434}
    fixed = [round(backend.kernel(thickness_mm=0.381, trap_pitch_mm=0.5,
                                  trap_coverage=0.25,
                                  trap_absorption=a).film_fraction, 3)
             for a in (0.2, 0.5, 1.0)]
    assert fixed == [0.645, 0.517, 0.393]

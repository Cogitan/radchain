"""`radchain.chain`: one design from a hit to the logical qubit."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from radchain import chain
from radchain import phonon as ph

pytest.importorskip("stim")
pytest.importorskip("pymatching")

ROOT = Path(__file__).resolve().parents[1]
COPPER = chain.Design(0.381, 0.5, 0.5, trap_model="kaplanqp", cu_um=10)
SMALL = dict(hits=4, shots=40, distance=3, n_phonons=20_000)


@pytest.fixture(scope="module")
def pair():
    return chain.compare(chain.weakest_copper(), COPPER, hit=2000, **SMALL)


def test_it_matches_the_command_line_stage(pair, tmp_path, monkeypatch):
    """Same hits, phonons and seeds give the same numbers as rad_pfail_physics."""
    from radchain import energy_loss as el
    from radchain import qp_shift
    from radchain.analysis import rad_pfail_physics as pf
    r = pair.b
    pf._init(3, 20_000, 3, None, {"thickness_mm": 0.381, "trap_pitch_mm": 0.5, "trap_coverage": 0.5,
                                  "trap_model": "kaplanqp", "cu_um": 10}, qp_shift.K_WILLOW_KHZ_PER_KEV, el.CASES)
    i = int(np.argmax(r.peak_shift_mhz))
    row = r.rows[i]
    assert row["n_over_1MHz"] > 0
    seed = int(np.random.SeedSequence([3, i]).generate_state(1)[0])
    assert pf.one_event_loss((i, 2000.0, row["x0"], row["y0"], 3, 40, 0.5, True, seed, False)) == row


def test_both_designs_get_the_same_hits(pair):
    where = [[(r["e_keV"], r["x0"], r["y0"]) for r in x.rows] for x in (pair.a, pair.b)]
    assert where[0] == where[1]
    assert pair.notes == [n for n in pair.notes if "base" not in n and "die" not in n]


def test_more_copper_breaks_fewer_pairs(pair):
    assert pair.b.film_fraction < pair.a.film_fraction
    k = ph.get_backend().kernel(**{"thickness_mm": 0.381, "trap_pitch_mm": 0.5, "trap_coverage": 0.5,
                                   "trap_model": "kaplanqp", "cu_um": 10})
    assert pair.b.film_fraction == pytest.approx(k.film_fraction, abs=0.02)
    near = pair.a.peak_shift_mhz > 1                 # the other hits land beside the small patch
    assert near.any() and (pair.b.peak_shift_mhz < pair.a.peak_shift_mhz)[near].all()
    assert (pair.b.half_recovery_ms > pair.a.half_recovery_ms)[near].all()    # a smaller shift halves later


def test_printout_gives_every_stage_and_strength(pair):
    one, two = str(pair.a), str(pair)
    for s in ("hit ", "spread", "qubits", "logical qubit", *chain.CASE_NAMES.values(), "Quote the three"):
        assert s in one
    for s in (*chain.CASE_NAMES.values(), "B - A", "Quote the three"):
        assert s in two
    d, se = pair.difference("long")
    assert d == pytest.approx(pair.b.loss("long")[0] - pair.a.loss("long")[0]) and se > 0


def test_unequal_designs_are_called_out():
    bare, weak = chain.Design(), chain.weakest_copper()
    assert "weakest_copper" in chain.geometry_note(bare, COPPER)
    assert "one island" in chain.geometry_note(weak, chain.weakest_copper(trap_pitch_mm=4.0))
    assert chain.geometry_note(weak, COPPER) is None and chain.geometry_note(bare, chain.Design(0.6)) is None


def test_nearest_is_judged_by_the_geometry_used():
    near = chain.Design(0.381, 3.5, 0.05, 0.2, nearest=True)
    assert "one island" in chain.geometry_note(near, chain.weakest_copper())


def test_half_described_copper_is_refused():
    for bad in (dict(trap_pitch_mm=0.5), dict(trap_absorption=1.0), dict(trap_pitch_mm=0.5, trap_absorption=1.0),
                dict(trap_pitch_mm=0.5, trap_coverage=0.5), dict(trap_model="yelton", cu_um=10)):
        with pytest.raises(ValueError, match="needs trap_pitch_mm"):
            chain.Design(**bad)


def test_a_source_gives_its_own_spectrum():
    thin, thick = chain.Design(0.2), chain.Design(0.6)
    a, b = (chain.draw_hits(d, "muon", 4000, 1) for d in (thin, thick))
    from radchain import env_grid
    s = env_grid.spectrum("silicon", "muon", 0.2)
    assert np.mean(a) == pytest.approx(np.average(s.deposits_keV, weights=s.weights), rel=0.1)
    assert np.mean(b >= a) > 0.95            # drawn by rank: a thicker chip takes more from the same muon
    assert (chain.draw_hits(thin, 250, 3, 1) == 250).all()
    for bad in ("muons", "1000"):
        with pytest.raises(ValueError, match="source must be"):
            chain.draw_hits(thin, bad, 3, 1)
    for bad in (0, -5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="hit must be"):
            chain.draw_hits(thin, bad, 3, 1)


def _die(_):
    import os
    os._exit(1)


def test_two_processes_give_the_same_and_a_dead_one_stops_the_run(pair):
    from radchain.analysis import rad_pfail_physics as pf
    assert chain.run(COPPER, hit=2000, workers=2, **SMALL).rows == pair.b.rows
    setup = (3, 1000, 3, None, {"thickness_mm": 0.381}, 1.0, {})
    with pytest.raises(RuntimeError, match="fewer workers"):
        list(pf.run_jobs(_die, [1, 2], 2, setup))


def test_bad_requests_are_refused_in_words():
    with pytest.raises(ValueError, match="run all three"):
        chain.Design(cu_um=10)
    for bad in (dict(distance=4), dict(distance=9), dict(hits=0), dict(shots=0), dict(workers=0), dict(n_phonons=0)):
        with pytest.raises(ValueError):
            chain.run(chain.Design(), **{**SMALL, **bad})
    with pytest.raises(KeyError):
        chain.run(chain.Design(0.45), **SMALL)          # not simulated


def test_the_geometry_used_is_named_with_nearest():
    r = chain.run(chain.Design(0.4, nearest=True), hit=100, **SMALL)
    assert any("0.381 mm" in n for n in r.notes)


def test_command(capsys):
    small = ["--hits", "1", "--shots", "20", "--distance", "3", "--workers", "1", "--hit", "300"]
    chain.main(small)
    assert "logical qubit" in capsys.readouterr().out
    chain.main(small + ["--nearest", "--thickness", "0.4", "--trap-pitch", "0.5", "--trap-coverage", "0.5",
                        "--trap-absorption", "1", "--against-weakest"])
    out = capsys.readouterr().out
    assert out.count("closest simulated geometry") == 2 and "300 keV each" in out and "shot noise only" in out
    for bad in (["--hit", "muons"], ["--trap-pitch", "0.5"], ["--against-weakest"], ["--thickness", "0.45"], ["--cu-um", "10"]):
        with pytest.raises(SystemExit) as e:
            chain.main(small + bad)
        assert e.value.code != 0
        assert "Traceback" not in capsys.readouterr().err


# ------------------------------------------- the analysis scripts in the package

NAMES = sorted(p.stem for p in (ROOT / "analysis").glob("*.py"))


def test_old_import_gives_the_same_module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "analysis"))
    import importlib
    for n in NAMES:
        assert importlib.import_module(n) is importlib.import_module(f"radchain.analysis.{n}")
    assert len(NAMES) == 12


def test_old_command_still_works():
    r = subprocess.run([sys.executable, str(ROOT / "analysis" / "rad_pfail_physics.py"), "--help"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "--measure-exposure" in r.stdout


def test_the_work_folder(tmp_path, monkeypatch):
    from radchain.analysis import _work
    monkeypatch.delenv("RADCHAIN_WORK", raising=False)
    assert Path(_work.work_dir()) == ROOT / "analysis"              # a clone, as before 1.5.0
    monkeypatch.setenv("RADCHAIN_WORK", str(tmp_path / "w"))
    assert Path(_work.work_dir()) == tmp_path / "w"
    monkeypatch.delenv("RADCHAIN_WORK")
    monkeypatch.setattr(_work, "__file__", str(tmp_path / "lib" / "site-packages" / "radchain" / "analysis" / "_work.py"))
    monkeypatch.chdir(tmp_path)
    assert Path(_work.work_dir()) == tmp_path / "radchain-work"     # never inside the install
    assert not (tmp_path / "radchain-work").exists()

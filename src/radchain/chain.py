"""chain.py: one chip design, from a hit to the logical qubit, and two compared.

    from radchain import chain
    copper = chain.Design(thickness_mm=0.381, trap_pitch_mm=0.5, trap_coverage=0.5,
                          trap_model="kaplanqp", cu_um=10)
    print(chain.run(copper, hit=1000))                                # 1 MeV hits
    print(chain.compare(chain.weakest_copper(0.381), copper, hit=1000))

or, without writing any Python,

    radchain --trap-pitch 0.5 --trap-coverage 0.5 --trap-model kaplanqp --cu-um 10 --hit 1000

Each hit lands at a random place on a 12 mm die that carries one distance-d
surface code patch on a 1.15 mm pitch, and goes through every stage. The patch is
about 1.6 d mm wide, so at small d some hits land beside it, and the averages
include those. Above d = 7 it no longer fits on the die, and `run` refuses.

  hit            the energy left in the die: a number in keV, or a draw from the
                 shipped Geant4 spectrum of a source at the design's thickness
  spread         where that energy breaks pairs (the recorded G4CMP runs)
  qubits         each qubit's frequency shift and its recovery
  logical qubit  the chance that the hit destroys it (Stim and PyMatching), from
                 the shift alone and with the energy loss at three strengths

The last stage is `radchain.analysis.rad_pfail_physics`, with its defaults; use
that command for long runs, other response constants or other assumptions.

WHAT IT IS FOR: comparing designs. `compare` sends the same hits through both,
so most of the luck of where they land cancels. WHAT IT IS NOT FOR: predicting a
real chip's failure rate. The response is fitted to one device, and no
measurement checks the loss per hit (README, Known limits). Everything here is
per hit: how often hits come is a separate question (`rate_crosscheck`).
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from radchain import env_grid
from radchain import phonon as ph

CASES = ("off", "weak", "short", "long")
CASE_NAMES = {"off": "frequency shift alone", "weak": "with energy loss, weak",
              "short": "with energy loss, short", "long": "with energy loss, long"}
#: The trap grid's G4CMP die holds one island at this pitch, right under the hit.
ONE_ISLAND_PITCH_MM = 4.0


@dataclass(frozen=True)
class Design:
    """A chip, in the terms the recorded G4CMP runs cover:

      thickness_mm     0.1, 0.2, 0.381, 0.6, 1.0
      trap_pitch_mm    0.1, 0.25, 0.5, 1, 2, 4 (leave all trap fields out for a bare chip)
      trap_coverage    0.05, 0.1, 0.25, 0.5, 0.75 of the back
      and either trap_absorption, 0.2, 0.5 or 1.0, or trap_model with cu_um, 1 or 10

    With `trap_model` the absorption follows from the copper. `nearest=True` accepts
    the closest simulated geometry instead of refusing; the result says which."""
    thickness_mm: float = 0.381
    trap_pitch_mm: float = 0.0
    trap_coverage: float = 0.0
    trap_absorption: float = 0.0
    trap_model: str | None = None
    cu_um: float | None = None
    nearest: bool = False

    def __post_init__(self):
        if self.cu_um is not None and self.trap_model is None:
            raise ValueError("cu_um needs trap_model: 'tracked', 'kaplanqp' or 'yelton'. No "
                             "measurement picks one, so run all three and quote the range")
        asked = (self.trap_pitch_mm, self.trap_coverage, self.trap_absorption, self.trap_model)
        if any(asked) and not (self.trap_pitch_mm > 0 and self.trap_coverage > 0
                               and (self.trap_absorption > 0 or self.trap_model)):
            raise ValueError("a design with traps needs trap_pitch_mm, trap_coverage, and either "
                             "trap_absorption or trap_model with cu_um")

    @property
    def has_traps(self) -> bool:
        return self.trap_pitch_mm > 0 and self.trap_coverage > 0

    def __str__(self) -> str:
        if not self.has_traps:
            return f"{self.thickness_mm:g} mm chip, no copper"
        what = (f"{self.cu_um:g} um copper ({self.trap_model})" if self.trap_model
                else f"traps of absorption {self.trap_absorption:g}")
        return (f"{self.thickness_mm:g} mm chip, {what}, {self.trap_coverage:.0%} of the back, "
                f"{self.trap_pitch_mm:g} mm pitch")


def weakest_copper(thickness_mm: float = 0.381, trap_pitch_mm: float = 0.5) -> Design:
    """The closest thing to "no copper" that shares a die with the copper runs.

    5% coverage at absorption 0.2. Use it, not a design without traps, as the
    reference for a copper design: see `geometry_note`."""
    return Design(thickness_mm, trap_pitch_mm, 0.05, 0.2)


def _simulated(d: Design) -> Design:
    """The geometry whose record is used: `d`, or the closest one with `nearest`."""
    if not d.nearest:
        return d
    k = ph.get_backend().kernel(**_phonon(d)).config
    return Design(k.thickness_mm, k.trap_pitch_mm, k.trap_coverage, k.trap_absorption,
                  k.trap_model or None, k.cu_um or None, True)


def geometry_note(a: Design, b: Design) -> str | None:
    """Why two designs are not on equal terms, in words, or None."""
    a, b = _simulated(a), _simulated(b)
    if a.has_traps != b.has_traps:
        return ("one design has copper and the other has none. Their G4CMP runs used different dies "
                "(4 mm without a housing against 8 mm with one), so part of the difference is the die. "
                "Use chain.weakest_copper(thickness, pitch) as the reference instead")
    if a.has_traps and (a.trap_pitch_mm == ONE_ISLAND_PITCH_MM) != (b.trap_pitch_mm == ONE_ISLAND_PITCH_MM):
        return ("at 4 mm pitch the simulated die holds one island, right under the hit; at the other "
                "pitches the hit falls between islands. Part of the difference is that")
    return None


def draw_hits(design: Design, hit, n: int, seed: int) -> np.ndarray:
    """Deposits in keV: `hit` itself, or n draws from a source's spectrum.

    The draws are by rank, so two thicknesses get matching hits."""
    if not isinstance(hit, str):
        e = float(hit)
        if not (math.isfinite(e) and e > 0):
            raise ValueError(f"hit must be an energy in keV above 0 or one of {env_grid.SOURCES}, got {hit!r}")
        return np.full(n, e)
    s = env_grid.spectrum("silicon", hit, design.thickness_mm)
    order = np.argsort(s.deposits_keV, kind="stable")
    cum = np.cumsum(s.weights[order])
    u = np.random.default_rng([seed, 1]).random(n) * cum[-1]
    return s.deposits_keV[order][np.minimum(np.searchsorted(cum, u), len(order) - 1)].astype(float)


@dataclass
class Result:
    """Every stage for one design. `rows` holds the single hits."""
    design: Design
    hit: float | str
    distance: int
    shots: int
    film_fraction: float
    rows: list = field(repr=False)
    notes: list = field(default_factory=list)

    @property
    def deposits_keV(self) -> np.ndarray:
        return np.array([r["e_keV"] for r in self.rows])

    @property
    def peak_shift_mhz(self) -> np.ndarray:
        return np.array([r["peak_khz"] for r in self.rows]) / 1e3

    @property
    def qubits_over_1mhz(self) -> np.ndarray:
        return np.array([r["n_over_1MHz"] for r in self.rows])

    @property
    def half_recovery_ms(self) -> np.ndarray:
        """Time for each hit's largest shift to halve (recombination only)."""
        from radchain.analysis import rad_pfail_physics as pf
        df = self.peak_shift_mhz * 1e6
        t = np.full(len(df), np.inf)                  # a hit that shifts nothing has nothing to recover
        return np.divide(pf.R_RECOMB_S * pf.A_COEFF * pf.FQ_HZ * 1e3, df, out=t, where=df > 0)

    def _source(self) -> str:
        e = self.deposits_keV
        return (f"{self.hit}, {np.median(e):.3g} keV median ({e.min():.3g} to {e.max():.3g})"
                if isinstance(self.hit, str) else f"{e[0]:g} keV each")

    def loss(self, case: str) -> tuple[float, float]:
        """(mean chance that a hit destroys the logical qubit, standard error).

        `case` is "off" (frequency shift alone), "weak", "short" or "long"."""
        return _mean_se([r["p_loss"][case]["raw"] for r in self.rows],
                        [r["p_loss"][case]["se"] for r in self.rows])

    def __str__(self) -> str:
        n_q, side = _patch(self.distance)
        half = float(np.median(self.half_recovery_ms))
        out = [f"{self.design}",
               f"  hit            {len(self.rows)} hits anywhere on a 12 mm die: {self._source()}",
               f"  spread         {self.film_fraction:.0%} of the energy breaks pairs in the qubit film",
               f"  qubits         {np.median(self.qubits_over_1mhz):g} of {n_q} shifted by over 1 MHz; largest shift "
               f"{np.median(self.peak_shift_mhz):.2g} MHz"
               + (f", halved in {half:.2g} ms" if math.isfinite(half) else "") + " (medians)",
               f"  logical qubit  chance that a hit destroys it (distance {self.distance}, {side:.1f} mm across)"]
        for c in CASES:
            p, se = self.loss(c)
            out.append(f"                   {CASE_NAMES[c]:26s} {p:+.3f} +- {se:.3f}")
        return "\n".join(out + _closing(self.notes))


@dataclass
class Comparison:
    """Two designs under the same hits. `difference` is b minus a."""
    a: Result
    b: Result
    notes: list = field(default_factory=list)

    def difference(self, case: str) -> tuple[float, float]:
        pa, pb = ([r["p_loss"][case] for r in x.rows] for x in (self.a, self.b))
        return _mean_se([q["raw"] - p["raw"] for p, q in zip(pa, pb)],
                        [math.hypot(p["se"], q["se"]) for p, q in zip(pa, pb)])

    def __str__(self) -> str:
        a, b = self.a, self.b
        out = [f"A: {a.design}", f"B: {b.design}",
               f"  the same {len(a.rows)} hits on both, anywhere on a 12 mm die: {a._source()}"
               + (f" on A, {b._source()} on B" if isinstance(a.hit, str) else ""),
               "  logical qubit of distance {}, {} qubits, {:.1f} mm across".format(a.distance, *_patch(a.distance)), "",
               f"  {'':42s} {'A':>16s} {'B':>16s} {'B - A':>18s}",
               f"  {'energy that breaks pairs in the film':42s} {a.film_fraction:16.0%} {b.film_fraction:16.0%}",
               f"  {'qubits shifted by over 1 MHz, median':42s} {np.median(a.qubits_over_1mhz):16g} {np.median(b.qubits_over_1mhz):16g}"]
        for c in CASES:
            (pa, sa), (pb, sb), (d, sd) = a.loss(c), b.loss(c), self.difference(c)
            out.append(f"  {'loss, ' + CASE_NAMES[c]:42s} {pa:+.3f} +- {sa:.3f} {pb:+.3f} +- {sb:.3f} "
                       f"{d:+.3f} +- {sd:.3f}{'' if abs(d) > 2 * sd else '  not resolved'}")
        return "\n".join(out + _closing(self.notes))


def _patch(distance: int) -> tuple[int, float]:
    """(qubits, side in mm) of the surface code patch."""
    from radchain.analysis import rad_pfail_physics as pf
    _, xy = pf.layout(distance)
    return len(xy), float(np.ptp(xy, axis=0).max())


def _mean_se(values, shot_se) -> tuple[float, float]:
    """Mean, and the larger of its spread over hits and its shot noise."""
    v, s = np.asarray(values, float), np.asarray(shot_se, float)
    n = len(v)
    spread = float(v.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return float(v.mean()), max(spread, float(np.sqrt((s ** 2).sum()) / n))


def _closing(notes) -> list:
    return [f"  NOTE: {n}." for n in notes] + [
        "  Quote the three energy-loss strengths as a range: no measurement checks the loss per hit.",
        "  A value within about 2 standard errors (+-) of 0 is not resolved; more hits or shots narrow it.",
        "  +- leaves out the sampling error of the G4CMP record (typically 0.02 in the share of energy that",
        "  breaks pairs). It is the same for every hit, so more hits do not reduce it."]


def run(design: Design, hit: float | str = 1000.0, *, hits: int = 20, shots: int = 200,
        distance: int = 5, seed: int = 3, n_phonons: int = 200_000, workers: int = 1) -> Result:
    """Send `hits` hits through the whole chain for one design.

    hit       energy left in the die, keV, or a source: "muon", "gamma-lines" or
              "gamma-flat" (every deposit it makes, including weak ones)
    workers   processes, about 0.6 GB each at distance 5. A script that sets more than 1 must
              call this under `if __name__ == "__main__":`
    """
    try:
        import pymatching  # noqa: F401
        import stim  # noqa: F401
    except ImportError as e:
        raise ImportError('the logical-qubit stage needs stim and pymatching: pip install "radchain[analysis]"') from e
    from radchain import energy_loss as el
    from radchain import qp_shift
    from radchain.analysis import rad_pfail_physics as pf

    for name, v, low in (("hits", hits, 1), ("shots", shots, 1), ("n_phonons", n_phonons, 1), ("workers", workers, 1)):
        if int(v) != v or v < low:
            raise ValueError(f"{name} must be a whole number of at least {low}, got {v!r}")
    hits, shots, n_phonons, workers = int(hits), int(shots), int(n_phonons), int(workers)
    if distance < 3 or distance % 2 != 1:
        raise ValueError(f"distance must be odd and at least 3, got {distance!r}")
    distance = int(distance)
    if _patch(distance)[1] > pf.DIE_MM:
        raise ValueError(f"a distance-{distance} patch is {_patch(distance)[1]:.1f} mm wide and does not fit on "
                         f"the {pf.DIE_MM:g} mm die: use 7 or less")
    phonon = _phonon(design)
    hx, _ = ph.get_backend().film_hits(n_phonons=n_phonons, seed=seed, **phonon)
    e = draw_hits(design, hit, hits, seed)
    h = pf.DIE_MM / 2
    xy = np.random.default_rng([seed, 2]).uniform(-h, h, (hits, 2))
    jobs = [(i, float(e[i]), float(xy[i, 0]), float(xy[i, 1]), distance, shots, 0.5, True,
             int(np.random.SeedSequence([seed, i]).generate_state(1)[0]), False) for i in range(hits)]
    setup = (distance, n_phonons, seed, None, phonon, qp_shift.K_WILLOW_KHZ_PER_KEV, dict(el.CASES))
    if workers == 1:
        pf._init(*setup)
        rows = [pf.one_event_loss(j) for j in jobs]
    else:
        rows = sorted(pf.run_jobs(pf.one_event_loss, jobs, workers, setup), key=lambda r: r["i"])
    notes = []
    if design.nearest:
        used = _simulated(design)
        if str(used) != str(design):
            notes.append(f"the closest simulated geometry was used: {used}")
    f0 = float(np.median([r["flips"]["full_base"]["z"] for r in rows]))
    if f0 > 0.3:
        notes.append(f"the code's own errors already flip {f0:.0%} of shots, too many to resolve a hit: "
                     "use a larger distance")
    worst = max(r["p_loss"][c]["se"] for r in rows for c in CASES)
    if f0 <= 0.3 and worst / math.sqrt(hits) > 0.1:
        notes.append("too few hits or shots to say anything about the logical qubit")
    if hits == 1:
        notes.append("with one hit, +- is shot noise only and says nothing about where the hit lands")
    return Result(design, hit, distance, shots, len(hx) / n_phonons, rows, notes)


def compare(a: Design, b: Design, hit: float | str = 1000.0, **options) -> Comparison:
    """`run` both designs under the same hits. Takes the same options as `run`."""
    note = geometry_note(a, b)
    ra, rb = run(a, hit, **options), run(b, hit, **options)
    return Comparison(ra, rb, ([note] if note else []) + [f"{n}: {x}" for n, r in (("A", ra), ("B", rb)) for x in r.notes])


def _phonon(d: Design) -> dict:
    """The backend's geometry keywords. The Cu ones only where they are set, so
    that a backend without them still works."""
    return {n: v for n, v in asdict(d).items() if v is not None}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="radchain", description="One chip design, from a hit to the logical qubit.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Simulated geometries: thickness 0.1, 0.2, 0.381, 0.6, 1.0 mm; trap pitch 0.1, 0.25, 0.5,\n"
               "1, 2, 4 mm; coverage 0.05, 0.1, 0.25, 0.5, 0.75; and either --trap-absorption 0.2, 0.5, 1.0\n"
               "or --trap-model with --cu-um 1 or 10.\n\n"
               "Example: radchain --trap-pitch 0.5 --trap-coverage 0.5 --trap-model kaplanqp --cu-um 10 "
               "--against-weakest")
    ap.add_argument("--hit", default="1000", help="energy left in the die in keV (default 1000), or one of "
                    + ", ".join(env_grid.SOURCES))
    ap.add_argument("--thickness", type=float, default=0.381, metavar="MM")
    ap.add_argument("--trap-pitch", type=float, default=0.0, metavar="MM")
    ap.add_argument("--trap-coverage", type=float, default=0.0, metavar="SHARE")
    ap.add_argument("--trap-absorption", type=float, default=0.0)
    ap.add_argument("--trap-model", choices=("tracked", "kaplanqp", "yelton"))
    ap.add_argument("--cu-um", type=float)
    ap.add_argument("--nearest", action="store_true", help="accept the closest simulated geometry")
    ap.add_argument("--against-weakest", action="store_true",
                    help="compare with the weakest copper layout of the same thickness and pitch")
    ap.add_argument("--distance", type=int, default=5, help="surface code distance (default 5)")
    ap.add_argument("--hits", type=int, default=20)
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                    help="processes, about 0.6 GB each at distance 5 (default: up to 4)")
    a = ap.parse_args(argv)
    try:
        hit = float(a.hit)
    except ValueError:
        hit = a.hit
        if hit not in env_grid.SOURCES:
            ap.error(f"--hit must be an energy in keV or one of {', '.join(env_grid.SOURCES)}")
    opts = dict(hits=a.hits, shots=a.shots, distance=a.distance, seed=a.seed, workers=a.workers)
    try:
        d = Design(a.thickness, a.trap_pitch, a.trap_coverage, a.trap_absorption, a.trap_model, a.cu_um, a.nearest)
        if a.against_weakest:
            if not d.has_traps:
                ap.error("--against-weakest needs a copper design: --trap-pitch and --trap-coverage")
            print(compare(replace(weakest_copper(d.thickness_mm, d.trap_pitch_mm), nearest=d.nearest), d, hit, **opts))
        else:
            print(run(d, hit, **opts))
    except (ValueError, KeyError, ImportError, RuntimeError) as e:
        ap.exit(1, f"radchain: {e.args[0] if e.args else e}\n".replace("nearest=True", "--nearest"))


if __name__ == "__main__":
    main()

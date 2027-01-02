"""Physics replacement for the "erased if E >= E*" proxy: P_loss(E), the chance
that a hit of energy E destroys the chip's logical qubit.


Chain, per event (deposit E at strike (x0, y0) on a 12 mm Willow-class die
carrying a distance-d rotated surface code):
  1. Phonon transport (a radchain.phonon backend; default: recorded G4CMP
     kernels, stock geometry at --thickness) gives the fraction of phonon
     energy absorbed in each qubit's cell; peak shift df_i = K * E * frac_i.
     K (kHz per keV absorbed in a 1.15 mm cell) is the DEVICE's response,
     fixed across designs: qp_shift.K_WILLOW_KHZ_PER_KEV by default (fitted
     so Willow's median burst peaks at 2 MHz on the stock 0.381 mm kernel),
     or --k, or --fit-k-reference to refit it on the no-trap reference kernel.
     It is never refitted on the design's own (trapped) transport, which
     would cancel the traps' effect. K depends on the backend: a K fitted
     with one backend must not be reused with another.
  2. Recovery: df_i(t) = df_i / (1 + t / t_i), t_i = 1 / (r x0_i),
     x0_i = df_i / (a fq), r = 1/(88 ns), a = 0.77, fq = 6 GHz
     (recovery_google2025.py, arXiv:2506.18228).
  3. Error per round: excess detection eps(df) = 0.02 (df / 1 MHz)^1.32 WITH
     echo (2% at 1 MHz, 5% at 2 MHz, arXiv:2506.18228); per-qubit error
     p = eps * conv, conv = 0.5 nominal, bracketed 0.25 and 1.0. NO-ECHO
     variant: eps = 0.17 (df / 1 MHz)^1.32 (17% at 1 MHz), same exponent
     ASSUMED.
  4. Stim rotated_memory_z, base circuit noise 1e-3, 1 us rounds. Burst noise
     per qubit per segment: DEPOLARIZE1 on data qubits at round start and
     X_ERROR on measure qubits before measurement, evaluated at the segment's
     midpoint. Segments grow geometrically (20 rounds x 1.25^k) until every
     qubit's burst error is under 2e-4. Decoder: PyMatching on the BASE error
     model (oblivious, what ships). P_fail = (f_burst - f_base) / (1 - f_base).
  5. Energy loss (since 1.3.0; radchain.energy_loss, arXiv:2506.18228). For tens
     of microseconds after the hit each qubit also decays at a raised rate,
     G df_i exp(-t/T), at the same two places in the round as step 4. G is
     fitted to the paper's median of 9 decayed qubits on the no-trap reference,
     like K, and is never refitted on a trapped design.

Every event is given at three energy-loss strengths, "weak", "short" and
"long". Quote all three. P_loss = P(Z flip) + P(X flip), from a Z-basis and an
X-basis memory. The energy loss is nearly over after the first SHORT_ROUNDS
rounds, so it is run there, in both bases, and joined to the full-window run of
step 4:

    1 - 2 F' = (1 - 2 F) (1 - 2 E) / (1 - 2 N)

with N, E the flips over the short window without and with energy loss and F the
flips over the full window without it. Flips in the two windows are independent
and only their parity matters. The base error is removed the same way,
P(flip) = (F' - F0) / (1 - 2 F0), so a scrambled memory gives 1/2 per basis at
any base error. (Step 4's P_fail divides by 1 - F0 instead, which reads low when
the base error is large, as at d = 5.) The full window is run in the Z basis only; the
X basis is taken to have the same F. --full-window runs everything over the
full window in both bases instead (about 5 times slower), as a check.

--energy-loss off gives the 1.2.0 calculation and file format unchanged, except
that every file now records its seed and phonon count. It
leaves out the main cause of failure in a circuit with an echo.

    python -m radchain.analysis.rad_pfail_physics [--d 7] [--events 150] [--shots 1000]
                                      [--conv 0.5] [--noecho] [--workers 16]
                                      [--energy-loss off] [--full-window]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from radchain.analysis._work import work_dir

HERE = work_dir()

K_KHZ_PER_KEV = None            # set in _init: fitted, or --k
PITCH_MM = 1.15
R_RECOMB_S = 88e-9
A_COEFF = 0.77
FQ_HZ = 6.0e9
P_BASE = 1e-3
ROUND_S = 1e-6
DIE_MM = 12.0
P_STOP = 2e-4                   # burst error below which the window ends
MAX_ROUNDS = 9000               # hard cap on the window (see segments)
MARK_DATA = 0.000999            # marker values to find insertion points
MARK_MEAS = 0.000998
SHORT_ROUNDS = 300              # the energy loss is run over these first rounds
LOSS = None                     # {name: EnergyLoss}, set in _init
LOSS_ORDER = ("weak", "short", "long")


def eps_excess(df_hz: np.ndarray, echo: bool = True) -> np.ndarray:
    a = 0.02 if echo else 0.17
    return a * np.power(np.clip(df_hz, 0, None) / 1e6, 1.32)


def base_circuit(d: int, rounds: int, basis: str = "z"):
    import stim
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}", distance=d, rounds=rounds,
        after_clifford_depolarization=P_BASE,
        before_round_data_depolarization=MARK_DATA,
        before_measure_flip_probability=MARK_MEAS,
        after_reset_flip_probability=P_BASE)


def layout(d: int):
    """Qubit index -> physical (x, y) mm, from stim coordinates.

    Stim's rotated layout puts nearest neighbours sqrt(2) apart; scale so they
    are PITCH_MM apart, centred on the die."""
    c = base_circuit(d, 1)
    coords = c.get_final_qubit_coordinates()
    q = sorted(coords)
    xy = np.array([coords[i][:2] for i in q], float) * (PITCH_MM / math.sqrt(2))
    xy -= xy.mean(axis=0)
    return q, xy


def cell_fractions(hx, hy, n_ph, x0, y0, xy):
    """Fraction of phonons absorbed in each qubit's cell.

    The qubits sit on a square lattice rotated 45 deg (stim's rotated layout),
    nearest neighbours PITCH_MM apart. Each qubit's Voronoi cell is the unit
    cell of that lattice, area PITCH_MM^2, the cell K is defined on.
    A hit is assigned by rounding its rotated lattice coordinates."""
    x = hx + x0
    y = hy + y0
    h = DIE_MM / 2
    on = (np.abs(x) <= h) & (np.abs(y) <= h)
    x, y = x[on], y[on]
    s = PITCH_MM / math.sqrt(2)
    su = (xy[:, 0] + xy[:, 1]) / (2 * s)
    sv = (xy[:, 0] - xy[:, 1]) / (2 * s)
    ou, ov = su[0] - round(su[0]), sv[0] - round(sv[0])
    iu = np.rint((x + y) / (2 * s) - ou).astype(np.int64)
    iv = np.rint((x - y) / (2 * s) - ov).astype(np.int64)
    pairs, cnt = np.unique(np.stack([iu, iv], axis=1), axis=0,
                           return_counts=True)
    cells = {(int(a), int(b)): int(c) for (a, b), c in zip(pairs, cnt)}
    return np.array([cells.get((int(round(a - ou)), int(round(b - ov))), 0)
                     for a, b in zip(su, sv)], float) / n_ph


def segments(df0: np.ndarray, conv: float, echo: bool):
    """[(n_rounds, p_data_per_qubit)] until burst error < P_STOP everywhere."""
    x0 = np.clip(df0, 1.0, None) / (A_COEFF * FQ_HZ)
    tstar = 1.0 / (x0 / R_RECOMB_S)
    out = []
    t = 0.0
    n = 20
    while True:
        tm = (t + n / 2 * ROUND_S)
        df = df0 / (1.0 + tm / tstar)
        p = np.clip(eps_excess(df, echo) * conv, 0, 0.5)
        # Stop when the burst is negligible, or at MAX_ROUNDS. The cap
        # truncates the recombination tail for strong conversions (biases
        # P_fail slightly LOW) and bounds memory: 2x the rounds OOM'd 6
        # workers on 2026-10-15.
        if p.max() < P_STOP or t / ROUND_S >= MAX_ROUNDS:
            break
        out.append((n, p))
        t += n * ROUND_S
        n = int(math.ceil(n * 1.25))
    return out


def burst_circuit(d: int, segs, q_index: dict, basis: str = "z", loss=None, df0=None):
    """Base circuit over the burst's rounds with per-qubit burst noise added.

    With `loss` (an energy_loss.EnergyLoss) and `df0` (peak shifts, Hz), the
    energy loss is added as well, at the same two places in the round."""
    import stim
    if (loss is None) != (df0 is None):
        raise ValueError("loss and df0 go together")
    rounds = sum(n for n, _ in segs)
    base = base_circuit(d, rounds, basis).flattened()
    # stim opens each round with H on the X-check qubits, and only on those
    x_checks = next({t.value for t in i.targets_copy()} for i in base if i.name == "H")
    per_round = []
    for n, p in segs:
        per_round += [p] * n
    out = stim.Circuit()
    rd = rm = 0
    for inst in base:
        out.append(inst)
        if inst.name == "DEPOLARIZE1" and abs(inst.gate_args_copy()[0] - MARK_DATA) < 1e-9:
            p = per_round[min(rd, rounds - 1)]
            _append_grouped(out, "DEPOLARIZE1",
                            [t.value for t in inst.targets_copy()], p, q_index)
            if loss is not None:
                _append_loss(out, inst, loss, df0, rd, q_index, x_checks)
            rd += 1
        elif inst.name == "X_ERROR" and abs(inst.gate_args_copy()[0] - MARK_MEAS) < 1e-9:
            p = per_round[min(rm, rounds - 1)]
            _append_grouped(out, "X_ERROR",
                            [t.value for t in inst.targets_copy()], p, q_index)
            if loss is not None and rm < rounds:    # the last one is the data readout
                _append_loss(out, inst, loss, df0, rm, q_index, x_checks)
            rm += 1
    return out, rounds


def _append_loss(c, inst, loss, df0, r, q_index, x_checks):
    """Energy loss in round r on the qubits of a marker instruction."""
    from radchain import energy_loss as el
    qubits = [t.value for t in inst.targets_copy()]
    data = inst.name == "DEPOLARIZE1"
    g = loss.decay_probability(df0[[q_index[q] for q in qubits]] / 1e6, r * ROUND_S * 1e6,
                               1.0 if data else loss.measure_exposure)
    for qb, gq in zip(qubits, g):
        if gq < 1e-6:
            continue
        if data:
            c.append("PAULI_CHANNEL_1", [qb], [float(v) for v in el.data_channel(gq)])
        else:
            c.append("X_ERROR", [qb], float(el.measure_flip(gq, qb in x_checks)))


def _append_grouped(c, gate, qubits, p, q_index):
    """Add `gate` with each qubit's own probability, grouped into log bins."""
    groups = {}
    for qb in qubits:
        pq = float(p[q_index[qb]])
        if pq < 1e-5:
            continue
        key = round(math.log10(pq), 2)
        groups.setdefault(key, []).append(qb)
    for key, qs in groups.items():
        c.append(gate, qs, min(10 ** key, 0.5))


_CACHE = {}


def logical_fail(circ, base_rounds_circ, shots, seed, basis: str = "z"):
    """Share of shots whose logical flips. `basis` must name the memory both
    circuits run: the two bases have the same size but different decoders."""
    import pymatching
    key = basis, base_rounds_circ.num_detectors, base_rounds_circ.num_qubits
    if key not in _CACHE:
        dem = base_rounds_circ.detector_error_model(decompose_errors=True)
        _CACHE[key] = pymatching.Matching.from_detector_error_model(dem)
    m = _CACHE[key]
    # Batches of 100: one batch is 100 x ~3.4e5 detectors (~34 MB). Sampling
    # all shots at once with 20 workers exhausted memory (2026-10-15).
    sampler = circ.compile_detector_sampler(seed=seed)
    wrong = 0
    done = 0
    while done < shots:
        n = min(100, shots - done)
        det, obs = sampler.sample(n, separate_observables=True)
        pred = m.decode_batch(det)
        wrong += int(np.sum(pred[:, 0] != obs[:, 0]))
        done += n
    return wrong / shots


def one_event(args):
    (i, e_kev, x0, y0, d, shots, conv, echo, seed) = args
    hits = _HITS
    q, xy = _LAYOUT
    q_index = {qb: k for k, qb in enumerate(q)}
    frac = cell_fractions(hits[0], hits[1], _NPH, x0, y0, xy)
    df0 = K_KHZ_PER_KEV * 1e3 * e_kev * frac          # Hz
    segs = segments(df0, conv, echo)
    if not segs:
        return {"i": i, "e_keV": e_kev, "x0": x0, "y0": y0, "rounds": 0,
                "p_fail": 0.0, "p_fail_raw": 0.0, "p_fail_se": 0.0,
                "f_burst": None, "f_base": None,
                "peak_khz": float(df0.max() / 1e3)}
    circ, rounds = burst_circuit(d, segs, q_index)
    base = base_circuit(d, rounds)
    fb = logical_fail(circ, base, shots, seed)
    f0 = logical_fail(base, base, shots, seed + 1)
    # The burst and base runs are independent samples, so the difference carries
    # the shot noise of both. "p_fail" is clipped at 0 (kept for older readers);
    # averages must use "p_fail_raw", or they are biased upward.
    raw = (fb - f0) / (1.0 - f0) if f0 < 1 else 0.0
    # delta method: d/dfb = 1/(1-f0), d/df0 = -(1-fb)/(1-f0)^2
    se = (np.sqrt(fb * (1 - fb) / shots / (1.0 - f0) ** 2
                  + f0 * (1 - f0) / shots * (1.0 - fb) ** 2 / (1.0 - f0) ** 4)
          if f0 < 1 else 0.0)
    return {"i": i, "e_keV": e_kev, "x0": x0, "y0": y0, "rounds": rounds,
            "p_fail": max(0.0, raw), "p_fail_raw": float(raw), "p_fail_se": float(se),
            "f_burst": fb, "f_base": f0,
            "peak_khz": float(df0.max() / 1e3),
            "n_over_1MHz": int((df0 > 1e6).sum())}


def _first_rounds(segs, n, n_qubits):
    """The first n rounds of `segs`, padded with quiet rounds if it is shorter."""
    out, left = [], n
    for m, p in segs:
        if not left:
            break
        out.append((min(m, left), p))
        left -= out[-1][0]
    if left:
        out.append((left, np.zeros(n_qubits)))
    return out


def join_windows(F, N, E):
    """Flips over the full window with energy loss (see the module docstring).

    Where the shift alone already scrambles the short window there is no parity
    left to join, and F, which is then about 1/2 as well, is returned."""
    F, N, E = np.broadcast_arrays(*(np.asarray(v, float) for v in (F, N, E)))
    ok = 1 - 2 * N >= 0.1
    return np.where(ok, 0.5 * (1 - (1 - 2 * F) * (1 - 2 * E) / np.where(ok, 1 - 2 * N, 1.0)), F)


def _loss_from_flips(f, f0):
    """P(Z flip) + P(X flip) beyond the base error; the arguments are {basis: flips}.

    Flips combine by parity, f = q (1 - f0) + f0 (1 - q), so q = (f - f0) / (1 - 2 f0).
    Where the base error alone scrambles the memory (f0 near 1/2) nothing can be
    resolved; the limit on the divisor keeps the result finite there, and
    `print_loss` says so."""
    return sum((f[b] - f0[b]) / np.maximum(1 - 2 * f0[b], 0.1) for b in "zx")


def one_event_loss(args):
    """One hit at every energy-loss strength. Same arguments as `one_event`,
    plus full_window."""
    (i, e_kev, x0, y0, d, shots, conv, echo, seed, full_window) = args
    q, xy = _LAYOUT
    q_index = {qb: k for k, qb in enumerate(q)}
    df0 = K_KHZ_PER_KEV * 1e3 * e_kev * cell_fractions(_HITS[0], _HITS[1], _NPH, x0, y0, xy)
    segs = segments(df0, conv, echo)
    # A hit too weak for step 4 can still cause energy loss, so there is always
    # a short window. Without a longer one there is nothing to join.
    rounds = max(sum(n for n, _ in segs), SHORT_ROUNDS)
    n_loss = rounds if full_window else SHORT_ROUNDS
    joined = n_loss < rounds
    seeds = iter(range(seed * 100, seed * 100 + 100))

    def flips(segments_, basis, loss=None, burst=True):
        n = sum(m for m, _ in segments_)
        base = base_circuit(d, n, basis)
        circ = (burst_circuit(d, segments_, q_index, basis, loss,
                              None if loss is None else df0)[0] if burst else base)
        return logical_fail(circ, base, shots, next(seeds), basis)

    short = _first_rounds(segs, n_loss, len(q))
    N = {b: flips(short, b) for b in "zx"}
    E = {c: {b: flips(short, b, el) for b in "zx"} for c, el in LOSS.items()}
    if joined:
        F = {"z": flips(segs, "z")}
        F0 = {"z": flips(segs, "z", burst=False)}
        F["x"], F0["x"] = F["z"], F0["z"]
    else:
        F, F0 = N, {b: flips(short, b, burst=False) for b in "zx"}

    def results(F, F0, N, E):
        out = {"off": _loss_from_flips(F, F0)}
        for c in E:
            out[c] = _loss_from_flips({b: join_windows(F[b], N[b], E[c][b]) if joined
                                       else E[c][b] for b in "zx"}, F0)
        return out

    raw = results(F, F0, N, E)
    # Shot noise: redraw every measured share of flips and recompute.
    rng = np.random.default_rng(seed)

    def redraw(f):
        # (k + 1/2) / (n + 1): a count of 0 still has an uncertainty
        return {b: rng.binomial(shots, (v * shots + 0.5) / (shots + 1), 400) / shots for b, v in f.items()}

    if joined:
        Fr, F0r = redraw({"z": F["z"]}), redraw({"z": F0["z"]})
        Fr["x"], F0r["x"] = Fr["z"], F0r["z"]
        Nr = redraw(N)
    else:
        Nr = Fr = redraw(N)
        F0r = redraw(F0)
    again = results(Fr, F0r, Nr, {c: redraw(v) for c, v in E.items()})
    return {"i": i, "e_keV": e_kev, "x0": x0, "y0": y0, "rounds": rounds,
            "peak_khz": float(df0.max() / 1e3), "n_over_1MHz": int((df0 > 1e6).sum()),
            # "raw" can be negative, and averages must use it; "p" is clipped to [0, 1]
            "p_loss": {c: {"p": float(np.clip(v, 0, 1)), "raw": float(v),
                           "se": float(np.std(again[c]))} for c, v in raw.items()},
            "flips": {"window": n_loss, "full": F, "full_base": F0, "short": N, "short_loss": E}}


def transport_hits(nph, seed, backend, phonon):
    from radchain import phonon as ph
    return ph.get_backend(backend).film_hits(n_phonons=nph, seed=seed, **phonon)


def fit_k_willow(hits, nph, seed=7):
    """K such that Willow's median burst peaks at 2 MHz with THIS transport.

    Call it with the hits of Willow's REFERENCE transport (no back-side traps),
    never with a trapped design's hits: K is the device's response per keV
    absorbed, and refitting it on a trapped kernel would scale the traps'
    suppression back out.
    """
    from radchain import qubit_footprint as qf
    pool = qf.detected_mixed_pool(40_000, np.random.default_rng(seed))
    return qf.grade(qf.Geometry(), None, n_events=2000, n_phonons=nph,
                    hits=hits, deposits_keV=pool).k_khz_per_keV


def _init(d, nph, seed, backend, phonon, k, loss=None):
    global _HITS, _LAYOUT, _NPH, K_KHZ_PER_KEV, LOSS
    LOSS = loss
    _HITS = transport_hits(nph, seed, backend, phonon)
    _LAYOUT = layout(d)
    _NPH = nph
    K_KHZ_PER_KEV = k


def run_jobs(fn, jobs, workers, setup):
    """Yield fn(job) for every job, in the order they finish.

    multiprocessing.Pool waits forever when a worker is killed, which is what
    happens when memory runs out; this stops and says so."""
    most = 61 if sys.platform == "win32" else workers       # the limit Windows sets
    with ProcessPoolExecutor(min(workers, len(jobs), most), initializer=_init, initargs=setup) as p:
        try:
            for f in as_completed([p.submit(fn, j) for j in jobs]):
                yield f.result()
        except BrokenProcessPool as e:
            raise RuntimeError("a worker process died. In a script of your own, put the call under "
                               "if __name__ == \"__main__\":  Otherwise memory most likely ran out: use fewer "
                               "workers (each needs about 0.6 GB at distance 5 and 1.5 GB at distance 7)") from e
        finally:
            p.shutdown(wait=False, cancel_futures=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=7)
    ap.add_argument("--events", type=int, default=150)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--conv", type=float, default=0.5)
    ap.add_argument("--noecho", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--nph", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--backend", default=None,
                    help="phonon backend name (default: g4cmp-kernel)")
    ap.add_argument("--thickness", type=float, default=0.381)
    ap.add_argument("--trap-pitch", type=float, default=0.0)
    ap.add_argument("--trap-coverage", type=float, default=0.0)
    ap.add_argument("--trap-absorption", type=float, default=0.0)
    ap.add_argument("--trap-model", default=None,
                    choices=("tracked", "kaplanqp", "yelton"),
                    help="Cu trap islands with energy-dependent absorption "
                         "from this cascade model (needs --cu-um; replaces "
                         "--trap-absorption)")
    ap.add_argument("--cu-um", type=float, default=None,
                    help="Cu island thickness in um for --trap-model "
                         "(recorded: 1 and 10)")
    ap.add_argument("--nearest", action="store_true",
                    help="use the nearest simulated G4CMP configuration")
    ap.add_argument("--k", type=float, default=None,
                    help="kHz per keV per 1.15 mm cell; default: "
                         "qp_shift.K_WILLOW_KHZ_PER_KEV")
    ap.add_argument("--fit-k-reference", type=float, default=None,
                    metavar="THICKNESS_MM",
                    help="refit K on the no-trap reference kernel at this "
                         "thickness (the device's response is fixed; traps "
                         "in the design are NOT refitted away)")
    ap.add_argument("--energy-loss", choices=("on", "off"), default="on",
                    help="off: the frequency shift only, as before 1.3.0")
    ap.add_argument("--g", type=float, nargs=2, default=None, metavar=("G10", "G35"),
                    help="energy loss per us per MHz for a 10 us and a 35 us burst; "
                         "default: energy_loss.G_SHORT, G_LONG at the default K, "
                         "otherwise refitted on the no-trap reference")
    ap.add_argument("--measure-exposure", type=float, default=1.0, metavar="SHARE",
                    help="share of each round in which energy loss can flip a measure "
                         "qubit (default 1, an upper estimate)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace a result file made with other settings")
    ap.add_argument("--full-window", action="store_true",
                    help="run the energy loss over the full window (slow check)")
    a = ap.parse_args()
    on = a.energy_loss == "on"
    if not on and (a.g is not None or a.full_window or a.measure_exposure != 1.0):
        ap.error("--g, --full-window and --measure-exposure need the energy loss on")
    if a.g is not None and not all(math.isfinite(g) and g >= 0 for g in a.g):
        ap.error("--g must be two numbers of 0 or more")
    if not 0 <= a.measure_exposure <= 1:
        ap.error("--measure-exposure must be between 0 and 1")
    for name in ("events", "shots", "workers"):
        if getattr(a, name) < 1:
            ap.error(f"--{name} must be at least 1")
    phonon = {"thickness_mm": a.thickness, "trap_pitch_mm": a.trap_pitch,
              "trap_coverage": a.trap_coverage,
              "trap_absorption": a.trap_absorption, "nearest": a.nearest}
    if a.trap_model is not None or a.cu_um is not None:
        phonon.update(trap_model=a.trap_model, cu_um=a.cu_um)
    from radchain import qp_shift
    k = a.k
    if k is None and a.fit_k_reference is not None:
        ref = {"thickness_mm": a.fit_k_reference, "nearest": a.nearest}
        k = fit_k_willow(transport_hits(a.nph, a.seed, a.backend, ref), a.nph)
        print(f"  K fitted to Willow's 2 MHz median peak on the no-trap "
              f"reference at {a.fit_k_reference} mm: {k:.2f} kHz/keV")
    elif k is None:
        if a.backend not in (None, "g4cmp-kernel"):
            raise SystemExit("--k or --fit-k-reference is required with a "
                             "non-default backend: qp_shift's K was fitted "
                             "with g4cmp-kernel")
        k = qp_shift.K_WILLOW_KHZ_PER_KEV
        print(f"  K = qp_shift.K_WILLOW_KHZ_PER_KEV = {k:.2f} kHz/keV "
              "(fitted on the stock 0.381 mm kernel)")
    loss, g_from = None, None
    if on:
        from radchain import energy_loss as el
        if a.g is not None:
            loss, g_from = el.cases(*a.g, a.measure_exposure), "--g"
        elif a.fit_k_reference is None and a.backend in (None, "g4cmp-kernel") and k == qp_shift.K_WILLOW_KHZ_PER_KEV:
            loss, g_from = el.cases(el.G_SHORT, el.G_LONG, a.measure_exposure), "energy_loss.CASES"
        elif a.fit_k_reference is None and a.backend not in (None, "g4cmp-kernel"):
            raise SystemExit("--g or --fit-k-reference is required with --k and a "
                             "non-default backend, or use --energy-loss off")
        else:
            # K is not the one G was fitted at: refit G on the same reference
            t = a.fit_k_reference or 0.381
            print("  fitting the energy loss on the no-trap reference ...", flush=True)
            # a fixed seed: runs that differ only in --seed must share one strength
            try:
                loss = el.fit_cases(transport_hits(200_000, 1, a.backend, {"thickness_mm": t, "nearest": a.nearest}),
                                    k, n_phonons=200_000, seed=1)
            except ValueError as e:
                raise SystemExit(f"could not fit the energy loss at K = {k:g} kHz/keV: {e}. "
                                 "Set it with --g, or use --energy-loss off")
            loss = el.cases(loss["short"].g_per_us_mhz, loss["long"].g_per_us_mhz, a.measure_exposure)
            g_from = f"fitted at this K on the no-trap {t} mm reference"
        print("  energy loss (per us per MHz, duration): " + ", ".join(
            f"{c} {v.g_per_us_mhz:.3f}, {v.t_us:g} us" for c, v in loss.items()) + f"  [{g_from}]")
    xy = layout(a.d)[1]
    off = int((np.abs(xy) > DIE_MM / 2).any(axis=1).sum())
    if off:
        print(f"  WARNING: {off} of the {len(xy)} qubits of a distance-{a.d} patch lie outside the {DIE_MM:g} mm "
              "die and never feel a hit (README, Known limits)")
    rng = np.random.default_rng(a.seed)
    es = np.exp(rng.uniform(np.log(30.0), np.log(5000.0), a.events))
    h = DIE_MM / 2
    xs = rng.uniform(-h, h, a.events)
    ys = rng.uniform(-h, h, a.events)
    jobs = [(i, float(es[i]), float(xs[i]), float(ys[i]), a.d, a.shots,
             a.conv, not a.noecho, 1000 + 7 * i) for i in range(a.events)]
    if on:
        # seeds that depend on --seed, so parts run with different seeds are independent
        jobs = [j[:-1] + (int(np.random.SeedSequence([a.seed, j[0]]).generate_state(1)[0]), a.full_window)
                for j in jobs]
    # Resolve the kernel here first: an error raised inside a worker's
    # initializer would only say that the worker died.
    from radchain import phonon as ph
    ph.get_backend(a.backend).film_hits(n_phonons=1, seed=a.seed, **phonon)
    tag = a.tag or f"d{a.d}_conv{a.conv}_{'noecho' if a.noecho else 'echo'}"
    if not a.tag and a.trap_model is not None:
        tag += f"_cu{a.trap_model}{a.cu_um:g}"
    if not a.tag and not on:
        tag += "_shiftonly"         # never under the name of a run with energy loss
    out = {"d": a.d, "shots": a.shots, "conv": a.conv, "echo": not a.noecho,
           "p_base": P_BASE, "k_khz_per_keV": k,
           "backend": a.backend or "g4cmp-kernel", "phonon": phonon,
           "seed": a.seed, "nph": a.nph}
    if a.trap_model is not None and a.backend in (None, "g4cmp-kernel"):
        out["cu_face"] = "flat"     # before 1.4.0 the Cu kernels let every phonon back out
    if on:
        out["energy_loss"] = {c: {"g_per_us_mhz": v.g_per_us_mhz, "t_us": v.t_us,
                                 "measure_exposure": v.measure_exposure} for c, v in loss.items()}
        out["full_window"] = a.full_window
    path = os.path.join(HERE, "results", f"rad_pfail_{tag}.json")
    if not a.overwrite:
        refuse_other_settings(path, out, a.events)
    t0 = time.time()
    rows = []
    try:
        for r in run_jobs(one_event_loss if on else one_event, jobs, a.workers,
                          (a.d, a.nph, a.seed, a.backend, phonon, k, loss)):
            rows.append(r)
            if len(rows) % 10 == 0:
                print(f"  {len(rows)}/{a.events} events, {time.time() - t0:.0f}s",
                      flush=True)
    except RuntimeError as e:
        raise SystemExit(str(e))
    rows.sort(key=lambda r: r["i"])
    extra = {k: out.pop(k) for k in ("energy_loss", "full_window") if k in out}
    out.update(events=rows, seconds=time.time() - t0, **extra)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    # atomic: a run killed mid-write must not leave a file that looks finished
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, path)
    print(f"\n{tag}: {path}")
    (print_loss if on else print_shift_only)(rows)


def refuse_other_settings(path, settings, n_events):
    """Stop before a run would replace a result made with other settings or more
    events: the file name carries only d, conv, echo and the trap model, and
    readers go by name."""
    if not os.path.exists(path):
        return
    try:
        with open(path) as fh:
            old = json.load(fh)
    except ValueError:
        return                          # unreadable: nothing to protect
    now = json.loads(json.dumps(settings))
    keys = sorted((set(old) | set(now)) - {"events", "seconds", "merged_from"})
    differ = [k for k in keys if old.get(k) != now.get(k)]
    if len(old.get("events", [])) > n_events:
        differ.append("more events")
    if differ:
        raise SystemExit(f"{path} exists and was made with other settings ({', '.join(differ)}). "
                         "Give this run its own --tag, or pass --overwrite to replace it.")


def print_loss(rows):
    """P_loss in log-E bins at each energy-loss strength, UNCLIPPED means."""
    E = np.array([r["e_keV"] for r in rows])
    names = ["off", *LOSS_ORDER]
    P = {c: np.array([r["p_loss"][c]["raw"] for r in rows]) for c in names}
    S = {c: np.array([r["p_loss"][c]["se"] for r in rows]) for c in names}
    print("  chance that a hit destroys the logical qubit, P(Z flip) + P(X flip), mean +- SE")
    print(f"  {'deposit, keV':>15s} {'n':>4s}   {'shift only':>16s} | with energy loss:"
          + "".join(f" {c:>16s}" for c in LOSS_ORDER))
    edges = np.geomspace(30, 5000, 9)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (E >= lo) & (E < hi)
        n = int(m.sum())
        if not n:
            continue
        cell = {}
        for c in names:
            shot = float(np.sqrt(np.sum(S[c][m] ** 2)) / n)
            strike = float(P[c][m].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
            cell[c] = f"{P[c][m].mean():+.3f} +- {max(shot, strike):.3f}"
        print(f"  {lo:7.0f}-{hi:7.0f} {n:4d}   {cell['off']:>16s} |                  "
              + "".join(f" {cell[c]:>16s}" for c in LOSS_ORDER))
    print("  Quote all three: the strength is fitted to measured decays, the duration is uncertain,\n"
          "  and no measurement checks the loss per hit. A mean within about 2 SE of 0 is not resolved.")
    f0 = float(np.median([r["flips"]["full_base"]["z"] for r in rows]))
    print(f"  Base error alone flips {f0:.1%} of shots over the window (median)."
          + ("  THAT IS TOO MUCH: use a larger --d." if f0 > 0.3 else ""))


def print_shift_only(rows):
    """P_fail in log-E bins without the energy loss (the 1.2.0 summary)."""
    E = np.array([r["e_keV"] for r in rows])
    P = np.array([r["p_fail_raw"] for r in rows])
    S = np.array([r["p_fail_se"] for r in rows])
    R = np.array([r["rounds"] for r in rows])
    F0 = np.array([r["f_base"] for r in rows if r["f_base"] is not None])
    edges = np.geomspace(30, 5000, 9)
    if len(F0):
        print(f"  base error alone fails {np.median(F0):.1%} of shots over the window (median); "
              f"typical shot-noise SE per event {np.median(S[S > 0]) if (S > 0).any() else 0:.3f}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (E >= lo) & (E < hi)
        if m.any():
            n = int(m.sum())
            shot = float(np.sqrt(np.sum(S[m] ** 2)) / n)          # shot noise of the mean
            strike = float(P[m].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
            se = max(shot, strike)
            quiet = int((R[m] == 0).sum())
            extra = f"; {quiet} with no burst above threshold, P_fail 0" if quiet else ""
            print(f"  E {lo:7.0f}-{hi:7.0f} keV: n {n:3d}  mean P_fail {P[m].mean():+.3f} "
                  f"+- {se:.3f}  (unclipped; SE = larger of strike spread and shot noise{extra})")
    print("  A mean within about 2 SE of 0 is not resolved; more shots or a larger d narrow it.")
    print("  P_fail is TOO LOW: the energy loss after a hit is switched off (README, Known limits).")


if __name__ == "__main__":
    main()

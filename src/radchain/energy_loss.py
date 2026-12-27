"""energy_loss.py: the short burst of raised energy loss (T1) after a hit.

WHAT GOOGLE SAW (arXiv:2506.18228, App. D and E)
------------------------------------------------
Besides the frequency shift, which recovers over about a millisecond, qubits
hit by a burst relax from |1> to |0> at a raised rate for tens of microseconds.
In a dedicated run (142 events) every qubit was prepared in |1>, left for 1 us
and measured, with about 2 us between measurements:

- the largest number of simultaneous decays in an event has a median of 9 of
  60 qubits, over a background of 1.9 (Fig. 9);
- the decays last of order 10 us in the text of Sec. III, and 35 +/- 15 us in a
  fit, which was possible only for bursts of 12 qubits or more.

The refocusing pulse that removes most of the frequency shift does nothing for
energy loss, so in a circuit with an echo this is what the code has to survive.

THE MODEL
---------
A qubit whose peak shift is s (MHz) decays at rate G s exp(-t / T) per us, so
over one 1 us round starting t after the hit it decays with probability

    g = 1 - exp(-G s exp(-(t + 0.5) / T)).

ASSUMED, not measured:
- the decay rate follows the same map as the peak shift, with the same G and T
  for every qubit;
- qubits are only pushed down (upward errors, about half as many and over within
  about 5 us, are left out);
- a measure qubit is exposed for the whole 1 us round. That is an upper
  estimate: decay after its readout cannot change the outcome. `measure_exposure`
  sets a smaller share. It matters most for weak hits.
G is FITTED to the median of 9; T is taken from the paper.

G is a property of the device, like K in `qp_shift`: fit it on the no-trap
reference transport and keep it fixed when the design changes. Refitting it on
a trapped design would scale the traps' effect back out.

No measurement of logical failure per hit exists to check the result, so quote
all three `CASES`: "weak" and "short" last 10 us, "long" lasts 35 us. None is a
best estimate, and "long" is not an upper bound (the fit allows 50 us).

    python -m radchain.energy_loss            # repeat the fit (about a minute)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: App. D of arXiv:2506.18228.
MEDIAN_DECAYED = 9.0
BACKGROUND = 1.9
WAIT_US = 1.0
READ_EVERY_US = 2.0

#: The two durations the paper gives for the decay burst.
T_SHORT_US = 10.0
T_LONG_US = 35.0
#: "weak" keeps this share of the short-burst strength. It comes from Cogitan's
#: own transport model: G refitted there to the size of the largest bursts,
#: over G fitted to the median burst.
WEAK_SHARE = 0.61


@dataclass(frozen=True)
class EnergyLoss:
    """Decay rate per MHz of peak shift (per us per MHz) and its duration."""
    g_per_us_mhz: float
    t_us: float
    #: Share of the 1 us round in which decay can still flip a measure qubit.
    measure_exposure: float = 1.0

    def __post_init__(self):
        if not (math.isfinite(self.g_per_us_mhz) and self.g_per_us_mhz >= 0):
            raise ValueError(f"g_per_us_mhz must be finite and >= 0, got {self.g_per_us_mhz}")
        if not (math.isfinite(self.t_us) and self.t_us > 0):
            raise ValueError(f"t_us must be finite and > 0, got {self.t_us}")
        if not 0 <= self.measure_exposure <= 1:
            raise ValueError(f"measure_exposure must be between 0 and 1, got {self.measure_exposure}")

    def decay_probability(self, shift_mhz, start_us: float, exposure: float = 1.0):
        """Chance of decaying during the 1 us that starts `start_us` after the hit."""
        s = np.clip(np.asarray(shift_mhz, float), 0.0, None)
        return -np.expm1(-exposure * self.g_per_us_mhz * s * math.exp(-(start_us + 0.5) / self.t_us))


def cases(g_short: float, g_long: float, measure_exposure: float = 1.0) -> dict:
    """The three strengths every result is quoted over."""
    return {"weak": EnergyLoss(WEAK_SHARE * g_short, T_SHORT_US, measure_exposure),
            "short": EnergyLoss(g_short, T_SHORT_US, measure_exposure),
            "long": EnergyLoss(g_long, T_LONG_US, measure_exposure)}


#: Fitted by `fit_reference` at K = qp_shift.K_WILLOW_KHZ_PER_KEV on the shipped
#: no-trap 0.381 mm kernel: mean of 6 seeds x 3000 positions x 4 deposits, seed-to-seed
#: sd 0.015 and 0.010. TRANSPORT-SPECIFIC, and tied to that K.
G_SHORT = 1.134
G_LONG = 0.673
CASES = cases(G_SHORT, G_LONG)


def data_channel(g):
    """(px, py, pz) for a data qubit that decays with probability g.

    The Pauli twirl of amplitude damping."""
    g = np.asarray(g, float)
    return g / 4, g / 4, np.clip(0.5 - g / 4 - np.sqrt(1 - g) / 2, 0.0, None)


def measure_flip(g, superposed):
    """Chance that decay flips a measure qubit's outcome.

    In the circuit simulated here (CNOTs) a Z-check qubit holds |0> or |1>, and
    only |1> decays: g / 2. An X-check qubit is in superposition between its
    Hadamards and loses phase: (1 - sqrt(1-g)) / 2."""
    g = np.asarray(g, float)
    return np.where(superposed, (1 - np.sqrt(1 - g)) / 2, g / 2)


def largest_decay_count(shift_mhz: np.ndarray, loss: EnergyLoss, seed: int = 0) -> np.ndarray:
    """Per event, the largest number of decayed qubits in one reading, taken the
    way App. D took it. `shift_mhz` is (n_events, n_qubits) of peak shifts."""
    rng = np.random.default_rng(seed)
    n = len(shift_mhz)
    first = rng.uniform(0, READ_EVERY_US, n)          # hits fall anywhere between readings
    best = np.zeros(n, int)
    for r in range(int(math.ceil(3.4 * loss.t_us / READ_EVERY_US)) + 8):
        fade = np.exp(-(first + r * READ_EVERY_US + WAIT_US / 2) / loss.t_us)[:, None]
        p = -np.expm1(-loss.g_per_us_mhz * WAIT_US * shift_mhz * fade)
        best = np.maximum(best, (rng.random(shift_mhz.shape) < p).sum(1) + rng.poisson(BACKGROUND, n))
    return best


def fit_g(shift_mhz: np.ndarray, t_us: float, target: float = MEDIAN_DECAYED, seed: int = 7) -> float:
    """G at which the median largest decay count is `target`.

    Counts are whole numbers, so a range of G gives the same median; this is the
    geometric middle of that range. Raises if the target cannot be reached."""
    shift_mhz = np.asarray(shift_mhz, float)
    if shift_mhz.ndim != 2 or not len(shift_mhz):
        raise ValueError("fit_g needs a non-empty (n_events, n_qubits) array of shifts")

    def median(g):
        return float(np.median(largest_decay_count(shift_mhz, EnergyLoss(g, t_us), seed)))

    lo, hi = 1e-3, 1e3
    if not median(lo) < target < median(hi):
        raise ValueError(f"no G between {lo} and {hi} gives a median of {target} decayed qubits "
                         "on these events; the bursts are too small or too large")

    def edge(below):
        a, b = lo, hi
        for _ in range(18):
            c = math.sqrt(a * b)
            a, b = (c, b) if below(median(c)) else (a, c)
        return math.sqrt(a * b)

    return math.sqrt(edge(lambda m: m < target) * edge(lambda m: m <= target))


def detected_shifts(hits: tuple, k_khz_per_keV: float, *, n_phonons: int, seed: int = 0,
                    n_positions: int = 3000, env=None) -> np.ndarray:
    """Peak shifts (MHz) of the events Google's Ramsey filter would have kept."""
    from radchain import detection, qubit_footprint as qf
    patterns = qf.event_patterns(qf.Geometry(), n_positions, n_phonons, seed=seed, hits=hits)
    E, dep = qf.environment_energies(patterns, env or qf.Environment(), seed=seed)
    kept = detection.detected(E, k_khz_per_keV, "ramsey-mf", dep)
    return k_khz_per_keV * E[kept] / 1e3


def fit_cases(hits: tuple, k_khz_per_keV: float, *, n_phonons: int, seed: int = 0, **kw) -> dict:
    """`cases` fitted on a REFERENCE (no-trap) transport's hits at this K."""
    D = detected_shifts(hits, k_khz_per_keV, n_phonons=n_phonons, seed=seed, **kw)
    if len(D) < 200:
        raise ValueError(f"only {len(D)} detected events to fit the energy loss on; "
                         "K is too small for this transport, or n_positions is")
    return cases(fit_g(D, T_SHORT_US), fit_g(D, T_LONG_US))


def fit_reference(seed: int, n_phonons: int = 200_000, thickness_mm: float = 0.381,
                  n_positions: int = 3000) -> tuple:
    """(G_short, G_long) on the shipped no-trap kernel at the default K."""
    from radchain import phonon, qp_shift
    hits = phonon.get_backend().film_hits(n_phonons=n_phonons, seed=seed, thickness_mm=thickness_mm)
    c = fit_cases(hits, qp_shift.K_WILLOW_KHZ_PER_KEV, n_phonons=n_phonons, seed=seed,
                  n_positions=n_positions)
    return c["short"].g_per_us_mhz, c["long"].g_per_us_mhz


def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Repeat the fit behind G_SHORT and G_LONG.")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    if a.seeds < 1:
        ap.error("--seeds must be at least 1")
    r = np.array([fit_reference(s) for s in range(1, a.seeds + 1)])
    for nm, col, ship in (("10 us", r[:, 0], G_SHORT), ("35 us", r[:, 1], G_LONG)):
        print(f"T = {nm}: G = {col.mean():.3f} per us per MHz (seeds {np.round(col, 3).tolist()}), shipped {ship}")


if __name__ == "__main__":
    _main()

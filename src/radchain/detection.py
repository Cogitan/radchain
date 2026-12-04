"""detection.py: which strikes Google would have SEEN, and k solved with that.

WHY
---
Until 1.0.3 the footprint counted every strike depositing at least 180 keV
(`qubit_footprint.DETECTION_CUT_KEV`) and fitted `k` so that the median peak
shift over those strikes was 2 MHz. Google never cut on deposited energy. They
cut on the number of Ramsey errors, so what they see depends on how the energy
is SPREAD over the qubits, and on `k` itself. A strike that concentrates
150 keV in two cells can be missed while a 90 keV strike spread over fifteen
cells is seen. Their Appendix C says it in words: "there are many impact
events with small frequency shifts (<~1 MHz) which we do not observe due to
the insufficient measurement resolution" (arXiv:2506.18228, PDF). So the
measured median of 15 qubits is a median over DETECTED events, and a fair
comparison has to model detection.

GOOGLE'S DETECTION, FROM APPENDIX B OF arXiv:2506.18228 (PDF NUMBERING)
----------------------------------------------------------------------
- The signal is the number of qubits found in |0> after a Ramsey sequence with
  a free evolution of tau = 750 ns (Sec. III, Fig. 2(a)), summed over the array
  each sample. With no shift the outcome is 1 (no error).
- A qubit shifted by df errs with probability [1 - cos(2 pi df tau)] / 2, so the
  expected number of simultaneous errors is

        N_err = sum_q [1 - cos(2 pi df_q tau)] / 2.

  App. B quotes this for a uniform shift ("N_q [1 - cos(2 pi df_q tau)]/2") and
  says it "equals four if df_q = 230 kHz" with N_q ~ 15 (the typical burst),
  which is "~75 keV" in the QP system at the detection threshold.
- After subtracting a +/-25 ms moving average, they apply a matched filter with
  the exponential template of Eq. (B1),
        Template(t) = (2 / tau_MF) exp(-t / tau_MF) theta(t),  tau_MF = 1.5 ms,
  normalised so a perfectly matched exponential of amplitude A returns A, and
  call an event when the filtered signal reaches 4 "qubits"
  ("MF[...]_th = 4"). Lower thresholds give too many false positives.

THE THREE RULES THIS MODULE OFFERS
----------------------------------
``"ramsey"`` (default)
    Google's own threshold estimate: detected when N_err at the burst peak
    (t = 0, df_q = df_q(0)) is at least 4. This is the rule App. B uses to turn
    the threshold into 230 kHz on 15 qubits.
``"ramsey-mf"``
    The time-resolved version: each qubit recovers by their Eq. (3),
    df_q(t) = df_q(0) / (1 + t / t_rec,q), t_rec,q = (1/r) a f_q / df_q(0),
    with r = 1/(88 ns), a = 0.77, f_q = 6 GHz (`recovery_google2025`), the
    error count N_err(t) is filtered with Eq. (B1), and the event is detected
    when the filter's maximum over start offsets reaches 4. Because the filter
    is linear, the response of each qubit depends only on its own df_q(0), so
    it is tabulated once (`mf_response_table`). Stricter than "ramsey": small
    shifts decay before the filter has integrated them.
``"deposit-cut"``
    The old rule (deposit >= 180 keV), kept so old results stay comparable.

Neither Ramsey rule models the background noise (mean 2.8, s.d. 1.6 errors per
sample in App. B), false positives, or the tomography sequence's own timing;
they are expectations, not a simulation of the detector.

K IS NOW SOLVED, NOT FITTED IN CLOSED FORM
-----------------------------------------
Detection depends on k (bigger k, more strikes cross the threshold), and k is
fitted to the median peak shift of detected strikes. So k is a fixed point of

        k = 2 MHz / median_{e detected at k} ( max_q E_eq ).

Writing phi(k) = median over strikes detected at k of the peak shift k max_q E,
the fit is a root of phi(k) = 2 MHz. `solve_k` scans k on a log grid, finds
every crossing, refines each by bisection, and reports whether the crossing is
unique. It also runs the plain iteration above and says where it ends.

A WARNING THE ALGEBRA GIVES FOR FREE
------------------------------------
Detection and burst size depend only on the shift pattern k E. If the deposit
spectrum is a pure power law with no cut inside the window that matters, then
scaling k is the same as scaling energy, the population of detected strikes is
the same at every k, and phi(k) is FLAT: the 2 MHz median then says nothing
about k (no root, or a continuum of them), and size and share do not depend on
k at all. A fixed point exists only where the spectrum has a scale (lines,
edges, cuts). `solve_k` reports a flat phi rather than inventing a root.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from radchain import recovery_google2025 as rg

# ------------------------------------------------------------------ MEASURED
#: Ramsey free evolution, Sec. III and App. B of arXiv:2506.18228.
RAMSEY_TAU_S = 750e-9
#: Matched-filter threshold, "MF[...]_th = 4" (App. B).
MF_THRESHOLD_ERRORS = 4.0
#: Matched-filter time constant in Eq. (B1).
MF_TAU_S = 1.5e-3
#: App. B's worked number: a uniform 230 kHz shift on ~15 qubits is ~4 errors.
APPB_UNIFORM_SHIFT_KHZ = 230.0
APPB_N_QUBITS = 15
#: Burst size threshold, App. C (|df_q(0)| > 3 sigma_f ~ 200 kHz).
SIZE_THRESHOLD_KHZ = 200.0
#: The fit target: median peak shift of detected bursts, App. C and Fig. 8.
MEDIAN_PEAK_SHIFT_KHZ = 2000.0
#: The old rule, App. C: rate "consistent with ... all energy depositions
#: >= 0.18 MeV".
DEPOSIT_CUT_KEV = 180.0

RULES = ("ramsey", "ramsey-mf", "deposit-cut")


def ramsey_error_prob(df_khz, tau_s: float = RAMSEY_TAU_S):
    """Error probability of one Ramsey shot on a qubit shifted by ``df_khz``."""
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * np.asarray(df_khz) * 1e3 * tau_s))


def ramsey_errors(df_khz, tau_s: float = RAMSEY_TAU_S):
    """Expected simultaneous Ramsey errors, summed over the last axis."""
    return ramsey_error_prob(df_khz, tau_s).sum(axis=-1)


# --------------------------------------------------------- MATCHED FILTER
#: Start offsets (s) at which the filter is evaluated; its maximum over these
#: is the event's filtered peak. The burst starts at t = 0; the filter at a
#: negative offset is exp(t0/tau_MF) times its value at 0, so only t0 >= 0
#: can be larger.
MF_OFFSETS_S = np.array([0.0, 25e-6, 50e-6, 100e-6, 200e-6, 400e-6, 700e-6,
                         1.0e-3])


@dataclass(frozen=True)
class MFTable:
    """Per-qubit filtered response g(df0, t0), tabulated on a log grid in df0."""
    log_df_khz: np.ndarray       # (n_df,)
    response: np.ndarray         # (n_offsets, n_df)
    offsets_s: np.ndarray

    def filtered_peak(self, df_khz: np.ndarray) -> np.ndarray:
        """Max over offsets of sum_q g(|df_q|, t0); df_khz is (..., n_q)."""
        a = np.abs(np.asarray(df_khz, dtype=float))
        lg = np.log10(np.clip(a, 10 ** self.log_df_khz[0], None))
        out = None
        for row in self.response:
            v = np.interp(lg, self.log_df_khz, row, left=0.0, right=row[-1])
            v = np.where(a < 10 ** self.log_df_khz[0], 0.0, v).sum(axis=-1)
            out = v if out is None else np.maximum(out, v)
        return out


def mf_response_table(tau_s: float = RAMSEY_TAU_S, tau_mf_s: float = MF_TAU_S,
                      r_s: float = rg.R_RECOMB_S, a: float = rg.A_COEFF,
                      fq_hz: float = rg.F_Q_HZ,
                      offsets_s: np.ndarray = MF_OFFSETS_S,
                      df_range_khz: tuple = (1.0, 1e6), n_df: int = 1201,
                      t_max_s: float = 15e-3, dt_s: float = 0.5e-6) -> MFTable:
    """Tabulate one qubit's matched-filter output against its peak shift.

    MF(t0) = int_0^inf (2/tau_MF) exp(-t/tau_MF) p(t0 + t) dt, where
    p(t) = [1 - cos(2 pi df(t) tau)]/2 and df(t) = df0 / (1 + t df0 / C),
    C = r a f_q (their Eq. (3)). The step ``dt_s`` resolves the fastest phase
    sweep in the table (df0 = 1 GHz); the integral to 15 ms = 10 tau_MF misses
    exp(-10) of the weight.
    """
    C = r_s * a * fq_hz                       # Hz s
    lg = np.linspace(np.log10(df_range_khz[0]), np.log10(df_range_khz[1]), n_df)
    df0 = 10 ** lg * 1e3                      # Hz
    t = np.arange(0.0, t_max_s + offsets_s.max(), dt_s)
    resp = np.zeros((len(offsets_s), n_df))
    w_full = (2.0 / tau_mf_s) * np.exp(-t / tau_mf_s) * dt_s
    for j in range(0, n_df, 64):
        d = df0[j:j + 64, None]
        p = 0.5 * (1.0 - np.cos(2.0 * np.pi * tau_s * d / (1.0 + t * d / C)))
        for i, t0 in enumerate(offsets_s):
            s = int(round(t0 / dt_s))
            n = len(t) - s
            resp[i, j:j + 64] = p[:, s:s + n] @ w_full[:n]
    return MFTable(lg, resp, np.asarray(offsets_s, dtype=float))


_MF_CACHE: dict = {}


def default_mf_table() -> MFTable:
    if "t" not in _MF_CACHE:
        _MF_CACHE["t"] = mf_response_table()
    return _MF_CACHE["t"]


# -------------------------------------------------------------- DETECTION
def detected(E: np.ndarray, k: float, rule: str = "ramsey",
             deposits_keV: np.ndarray | None = None,
             threshold: float = MF_THRESHOLD_ERRORS,
             tau_s: float = RAMSEY_TAU_S,
             mf_table: MFTable | None = None) -> np.ndarray:
    """Boolean mask of detected strikes. ``E`` is (n_events, n_qubits) keV."""
    if rule == "deposit-cut":
        if deposits_keV is None:
            raise ValueError("the deposit-cut rule needs deposits_keV")
        return np.asarray(deposits_keV) >= DEPOSIT_CUT_KEV
    df = k * E
    if rule == "ramsey":
        return ramsey_errors(df, tau_s) >= threshold
    if rule == "ramsey-mf":
        t = mf_table if mf_table is not None else default_mf_table()
        return t.filtered_peak(df) >= threshold
    raise ValueError(f"unknown detection rule {rule!r}; one of {RULES}")


def median_peak_khz(E: np.ndarray, k: float, mask: np.ndarray) -> float:
    """phi(k): median peak shift over the detected strikes (nan if none)."""
    if not mask.any():
        return float("nan")
    return float(k * np.median(E[mask].max(axis=1)))


@dataclass
class KSolution:
    """Every root of phi(k) = target in the scanned range, and how we know."""
    rule: str
    roots: list = field(default_factory=list)
    k_grid: np.ndarray | None = None
    phi_grid: np.ndarray | None = None
    iteration_k: float | None = None
    iteration_converged: bool = False
    iteration_steps: int = 0
    note: str = ""

    @property
    def unique(self) -> bool:
        """One root, or several within 10% of each other (sampling noise)."""
        if not self.roots:
            return False
        return max(self.roots) <= 1.10 * min(self.roots)

    @property
    def k(self) -> float | None:
        """The geometric mean of the roots when unique, else None."""
        if not self.unique:
            return None
        return float(np.exp(np.mean(np.log(self.roots))))


def solve_k(E: np.ndarray, rule: str = "ramsey",
            deposits_keV: np.ndarray | None = None,
            target_khz: float = MEDIAN_PEAK_SHIFT_KHZ,
            k_range: tuple = (2.0, 5000.0), n_grid: int = 97,
            min_detected: int = 50, rtol: float = 1e-4,
            k_start: float | None = None, max_iter: int = 200,
            **kw) -> KSolution:
    """Solve phi(k) = target self-consistently; see the module docstring."""
    sol = KSolution(rule=rule)
    if rule == "deposit-cut":
        mask = detected(E, 1.0, rule, deposits_keV)
        m = float(np.median(E[mask].max(axis=1)))
        sol.roots = [target_khz / m]
        sol.iteration_k, sol.iteration_converged = sol.roots[0], True
        sol.note = "closed form: the detected set does not depend on k"
        return sol

    def phi(k):
        mask = detected(E, k, rule, deposits_keV, **kw)
        if mask.sum() < min_detected:
            return float("nan")
        return median_peak_khz(E, k, mask)

    ks = np.geomspace(k_range[0], k_range[1], n_grid)
    ph = np.array([phi(k) for k in ks])
    sol.k_grid, sol.phi_grid = ks, ph
    f = ph - target_khz
    for i in range(n_grid - 1):
        if not (np.isfinite(f[i]) and np.isfinite(f[i + 1])):
            continue
        if f[i] == 0.0:
            sol.roots.append(float(ks[i]))
        elif f[i] * f[i + 1] < 0:
            lo, hi, flo = ks[i], ks[i + 1], f[i]
            while hi / lo - 1.0 > rtol:
                mid = np.sqrt(lo * hi)
                fm = phi(mid) - target_khz
                if not np.isfinite(fm):
                    break
                if fm * flo <= 0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            sol.roots.append(float(np.sqrt(lo * hi)))
    fin = ph[np.isfinite(ph)]
    if not sol.roots:
        if fin.size == 0:
            sol.note = "no strike detected anywhere in the k range"
        elif fin.max() < target_khz:
            sol.note = ("phi(k) stays below the target over the k range "
                        f"(max {fin.max():.0f} kHz): no fixed point")
        else:
            sol.note = ("phi(k) stays above the target over the k range "
                        f"(min {fin.min():.0f} kHz): no fixed point")
    # The plain iteration k <- target / median(max E over detected at k).
    k = k_start if k_start is not None else float(np.sqrt(ks[0] * ks[-1]))
    for step in range(1, max_iter + 1):
        mask = detected(E, k, rule, deposits_keV, **kw)
        if mask.sum() < min_detected:
            break
        k_new = target_khz / float(np.median(E[mask].max(axis=1)))
        sol.iteration_steps = step
        if abs(k_new / k - 1.0) < rtol:
            k = k_new
            sol.iteration_converged = True
            break
        k = k_new
    sol.iteration_k = float(k)
    # A converged iteration IS a root (phi(k) = target to rtol), and phi is a
    # step function of k, so it can sit in a dip between two grid points the
    # scan never sees. Record it unless the scan already has a root there.
    if sol.iteration_converged and not any(
            abs(sol.iteration_k / r - 1.0) < 0.10 for r in sol.roots):
        scan_found = bool(sol.roots)
        sol.roots.append(sol.iteration_k)
        sol.roots.sort()
        sol.note = ("root found by the iteration between grid points" +
                    ("" if scan_found else
                     " (the grid scan alone found none: " + sol.note + ")"))
    return sol


@dataclass
class DetectedGrade:
    """Burst statistics over detected strikes at one k."""
    rule: str
    k_khz_per_keV: float
    n_events: int
    n_detected: int
    median_size: float
    large_share: float
    median_peak_khz: float

    @property
    def detected_fraction(self) -> float:
        return self.n_detected / self.n_events if self.n_events else 0.0


def grade_at(E: np.ndarray, k: float, rule: str = "ramsey",
             deposits_keV: np.ndarray | None = None,
             size_threshold_khz: float = SIZE_THRESHOLD_KHZ,
             **kw) -> DetectedGrade:
    mask = detected(E, k, rule, deposits_keV, **kw)
    s = (k * E[mask] > size_threshold_khz).sum(axis=1)
    n_q = E.shape[1]
    return DetectedGrade(
        rule=rule, k_khz_per_keV=float(k), n_events=len(E),
        n_detected=int(mask.sum()),
        median_size=float(np.median(s)) if s.size else float("nan"),
        large_share=float(np.mean(s > n_q / 2)) if s.size else float("nan"),
        median_peak_khz=median_peak_khz(E, k, mask))

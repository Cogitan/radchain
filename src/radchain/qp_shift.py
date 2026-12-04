"""qp_shift.py -- kHz of qubit shift per keV absorbed in its cell, per device.

WHY
---
Re-fitting `k` for every chip so that the median burst peaks at exactly
2 MHz, Willow's measured value (arXiv:2506.18228, Fig. 8), forces Willow's
peak shift onto every chip, whatever its frequency, gap, film coverage or
pitch. This module scales Willow's `k` by the physics that differs.

THE PHYSICS, AND WHAT IT CANNOT PIN
-----------------------------------
    dfq / fq = -a * x_qp                                    Google Eq. (1)

    a = 1/4 + (1/4pi) [ sqrt(2 Delta / (dDelta - h fq))
                      + sqrt(2 Delta / (dDelta + h fq)) ]   Google Eq. (G1),
                                                            gap-engineered,
                                                            dDelta > h fq
    a = 1/2 + (1/2pi) sqrt(2 Delta / h fq)                  Catelani et al.,
                                                            PRB 84, 064517
                                                            (2011) Eq. (73) at
                                                            phi_0 = 0, omega_p
                                                            = omega_10: a
                                                            single symmetric
                                                            junction

    x_qp = n_qp / n_cp,  n_qp = eta E / Delta per film volume,  n_cp = 2 N0 Delta

A cell's absorbed energy is spread over the film in that cell, coverage x
A_cell x t_film, so

    k  proportional to  a fq / (Delta^2 * coverage * A_cell)  x  eta / t_film

The last factor is NOT published for Willow (film thickness, pair-breaking
efficiency, and how much of the film is the low-gap side), so an absolute,
unfitted k cannot be tested on the one device graded. It is borrowed as ONE
scalar: Willow's fitted k (K_WILLOW_KHZ_PER_KEV). Everything else is a physics
ratio to Willow:

    k_dev = K_WILLOW * [a_dev fq_dev / (a_W fq_W)] * (Delta_W / Delta_dev)^2
                     * (cov_W A_W) / (cov_dev A_dev)

On Willow every ratio is 1, so its graded answer is unchanged by construction.
That is a regression property, not a validation; whether the ratios transfer
to another chip is a separate test.

WHAT IS REFUSED
---------------
0 < dDelta < h fq: QPs populate both sides of the junction in proportions
this module does not model. And within 1 GHz of dDelta = h fq, Eq. (G1)
diverges (a resonance it does not resolve). The 1 GHz margin is a stated
choice, not a derived one. Both refuse in words; neither is clamped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- WILLOW
#: Google's own parameters for Eq. (G1), arXiv:2506.18228: Delta/h = 52 GHz,
#: dDelta/h = 12 GHz, fq ~= 6 GHz, giving their a ~= 0.77.
WILLOW_FQ_GHZ = 6.0
WILLOW_GAP_GHZ = 52.0
WILLOW_GAP_DIFF_GHZ = 12.0
#: Willow's 3 sigma_f burst threshold (their Appendix C, ~200 kHz).
WILLOW_THRESHOLD_KHZ = 200.0
WILLOW_CELL_MM = 1.15

#: k fitted so Willow's median peak shift is 2 MHz, with the shipped
#: `g4cmp-kernel` phonon backend (stock geometry, 0.381 mm Si): 60-site grid at
#: 1.15 mm on a 10.2 mm die, gamma-lines spectrum at 0.3 mm, mean of 8 seeds x
#: 3000 strikes: 44.89, seed-to-seed sd 0.64, standard error 0.23.
#:
#: TRANSPORT-SPECIFIC. `k` absorbs the transport's overall normalisation, so a
#: `k` fitted with one backend or geometry must not be used with another. Refit
#: it with `qubit_footprint.fit_k` on your backend's hits
#: on the no-trap reference, never on a trapped design. The qubit and gap ratios
#: in `k_for_device` are transport-independent; the film-area ratio assumes the
#: absorbed energy scales with film area, which the G4CMP kernels (one film
#: pattern per family) do not test.
K_WILLOW_KHZ_PER_KEV = 44.89

#: Eq. (G1) diverges at dDelta = h fq. Inside this margin it is refused.
RESONANCE_MARGIN_GHZ = 1.0


@dataclass(frozen=True)
class ShiftCoefficient:
    a: float | None
    regime: str
    refused: str | None = None


def a_coefficient(fq_ghz: float, gap_ghz: float,
                  gap_diff_ghz: float) -> ShiftCoefficient:
    """dfq/fq = -a x_qp. Frequencies in GHz (energies over h)."""
    if fq_ghz <= 0 or gap_ghz <= 0 or gap_diff_ghz < 0:
        return ShiftCoefficient(None, "invalid", (
            "qubit frequency and gap must be positive and the gap difference "
            "non-negative"))
    if gap_diff_ghz == 0:
        a = 0.5 + np.sqrt(2.0 * gap_ghz / fq_ghz) / (2.0 * np.pi)
        return ShiftCoefficient(float(a), "symmetric junction, Catelani "
                                "2011 Eq. 73")
    if gap_diff_ghz - fq_ghz < RESONANCE_MARGIN_GHZ:
        if gap_diff_ghz > fq_ghz - RESONANCE_MARGIN_GHZ:
            why = ("the gap difference ({:g} GHz) is within {:g} GHz of the "
                   "qubit frequency ({:g} GHz), where Google's Eq. G1 "
                   "diverges; this resonance is not modelled".format(
                       gap_diff_ghz, RESONANCE_MARGIN_GHZ, fq_ghz))
        else:
            why = ("a gap difference ({:g} GHz) below the qubit frequency "
                   "({:g} GHz) puts quasiparticles on both sides of the "
                   "junction in proportions this model does not compute. "
                   "Modelled: 0 (no gap engineering) or more than {:g} GHz "
                   "above the qubit frequency".format(
                       gap_diff_ghz, fq_ghz, RESONANCE_MARGIN_GHZ))
        return ShiftCoefficient(None, "not modelled", why)
    a = 0.25 + (np.sqrt(2.0 * gap_ghz / (gap_diff_ghz - fq_ghz)) +
                np.sqrt(2.0 * gap_ghz / (gap_diff_ghz + fq_ghz))) / (4.0 * np.pi)
    return ShiftCoefficient(float(a), "gap-engineered, Google Eq. G1")


def k_for_device(*, fq_ghz: float = WILLOW_FQ_GHZ,
                 gap_ghz: float = WILLOW_GAP_GHZ,
                 gap_diff_ghz: float = WILLOW_GAP_DIFF_GHZ,
                 f_film: float | None = None,
                 ref_f_film: float | None = None,
                 cell_mm: float = WILLOW_CELL_MM,
                 film_nm: float | None = None,
                 ref_film_nm: float | None = None) -> dict:
    """k (kHz per keV absorbed in a cell) and every factor that made it.

    The film-area factor scales k by (ref_f_film * Willow cell area) /
    (f_film * cell area). Willow's film coverage is not published, so the
    coverage ratio is applied only when you give both ``f_film`` (this device)
    and ``ref_f_film`` (Willow's, as you estimate it); otherwise only the cell
    areas enter.

    The film-thickness factor is ref_film_nm / film_nm: the same QPs in a
    thicker film are a lower density (n_cp volume). Willow's Al thickness is
    not published either, so it is applied only when you give both
    ``film_nm`` (this device) and ``ref_film_nm`` (Willow's, as you estimate
    it). This is the ONLY place film thickness enters the shift; it does not
    change where the phonons land (see `phonon.KERNEL_FILM_NM`).

    Returns {"refused": reason} when `a` cannot be computed.
    """
    c = a_coefficient(fq_ghz, gap_ghz, gap_diff_ghz)
    if c.a is None:
        return {"refused": c.refused}
    w = a_coefficient(WILLOW_FQ_GHZ, WILLOW_GAP_GHZ, WILLOW_GAP_DIFF_GHZ)
    factors = {
        "qubit": (c.a * fq_ghz) / (w.a * WILLOW_FQ_GHZ),
        "gap": (WILLOW_GAP_GHZ / gap_ghz) ** 2,
        "film_area": (WILLOW_CELL_MM ** 2 / cell_mm ** 2) *
                     ((ref_f_film / f_film)
                      if f_film is not None and ref_f_film is not None
                      else 1.0),
        "film_thickness": ((ref_film_nm / film_nm)
                           if film_nm is not None and ref_film_nm is not None
                           else 1.0),
    }
    k = K_WILLOW_KHZ_PER_KEV * float(np.prod(list(factors.values())))
    return {"k_khz_per_keV": k, "a": c.a, "a_regime": c.regime,
            "a_willow": w.a, "factors_vs_willow": factors,
            "k_willow_khz_per_keV": K_WILLOW_KHZ_PER_KEV}


# ------------------------------------------------------- ABSOLUTE RESPONSE
# The same physics with nothing borrowed from Willow, for a CONSISTENCY check
# on a fitted k, never to replace it. Film thickness t and coverage c of the
# cell by low-gap film enter only as their product here:
#
#     N_qp = E / Delta_count            (the G4CMP backend charges each QP
#                                        birth Delta_count = phonon.DELTA_FILM_EV)
#     x_qp = N_qp / (2 N0 Delta_film * c * A_cell * t)
#     df   = a fq x_qp                  Google Eq. (1)
#
# so k = a fq / (Delta_count * 2 N0 Delta_film * c A_cell t). It assumes the
# QPs from one cell spread evenly over that cell's film before the peak is
# read, which is the same static assumption as the fitted k.

#: Al density of states at the Fermi level, per spin (states / eV / um^3).
N0_AL_PER_EV_UM3 = 1.72e10
#: h in eV s, to turn GHz into eV.
H_EV_S = 4.135667696e-15


def k_absolute(*, film_nm: float, coverage: float,
               cell_mm: float = WILLOW_CELL_MM,
               fq_ghz: float = WILLOW_FQ_GHZ, gap_ghz: float = WILLOW_GAP_GHZ,
               gap_diff_ghz: float = WILLOW_GAP_DIFF_GHZ,
               delta_count_eV: float | None = None) -> float:
    """Unfitted k (kHz per keV absorbed in a cell) for a film of this
    thickness and coverage. Raises ValueError when `a` is refused."""
    from radchain import phonon as ph
    if film_nm <= 0 or not 0 < coverage <= 1:
        raise ValueError("film_nm must be positive and coverage in (0, 1]")
    c = a_coefficient(fq_ghz, gap_ghz, gap_diff_ghz)
    if c.a is None:
        raise ValueError(c.refused)
    d_count = ph.DELTA_FILM_EV if delta_count_eV is None else delta_count_eV
    d_film = gap_ghz * 1e9 * H_EV_S
    n_cp = 2.0 * N0_AL_PER_EV_UM3 * d_film                # per um^3
    vol = coverage * (cell_mm * 1e3) ** 2 * film_nm * 1e-3  # um^3
    qps_per_keV = 1e3 / d_count
    return c.a * fq_ghz * 1e6 * qps_per_keV / (n_cp * vol)


def implied_film_coverage_nm(k_khz_per_keV: float, **kw) -> float:
    """Film thickness x coverage (nm) that a fitted k implies, via k_absolute."""
    return k_absolute(film_nm=1.0, coverage=1.0, **kw) / k_khz_per_keV

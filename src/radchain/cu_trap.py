"""Back-side Cu trap absorption from Cu island thickness and phonon energy.

radchain's G4CMP kernels model a back-side trap island as an absorbing boundary:
a phonon that reaches it is absorbed with a fixed probability (``trap_absorption``
in `phonon`, simulated at 0.2, 0.5 and 1.0) or reflected with its energy
unchanged. That probability was hand-set. This module computes it for a normal-
metal (Cu) island of a given thickness, for a phonon of a given energy, from
three cascade models of what happens to the phonon inside the metal.

The quantity
------------
A phonon of energy ``E`` crosses from the Si into the Cu with probability
``P_SI_CU = 0.795`` and otherwise reflects. Inside the Cu it breaks electron
pairs, the excitations emit lower-energy phonons, and some of those come back
into the Si. Only phonons at or above ``cut`` (twice the
qubit film's gap) can still break pairs in the film, so

    p_energy = P_SI_CU * (1 - (energy of phonons >= cut that come back) / E)
    p_number = P_SI_CU * (chance that no phonon >= cut comes back)

``p_energy`` is the share of the phonon's pair-breaking energy the island
removes, which is what an absorb-or-reflect boundary with probability ``p``
removes. Both are at most ``P_SI_CU``, so a trap kernel at absorption 1.0
overstates a Cu island in these models.

The Si/Cu face
--------------
``face="flat"`` (default) uses one flat, perfectly bonded face for both
directions, with the constants of La Magna and Catelani (arXiv:2607.13870,
Table 1). For phonons spread as in equilibrium, 0.795 enter the Cu and 0.164
leave it per try, by angle and type (``data/cu_face.csv``). The rate each model
ends up with depends on the angles it uses: ``kaplanqp`` draws its angle evenly in
[0, 1.47) rad, which favours steep paths, and gets out 0.25 to 0.49 of the time
per try (0.5 to 36.9 meV, 1 and 10 um). A refused phonon stays in the Cu and can
be absorbed before it tries again. In ``tracked`` it bounces like a mirror;
``kaplanqp`` and ``yelton`` hold no positions, so it makes one more round trip by
the model's own path rule, which is our reading and not in either source. Left
out: a type change on reflection, grains and a rough face. Nothing here shows
that real Cu has such a face.

``face="open"`` is the behaviour of radchain 1.2.0 to 1.3.0: 0.736 enter (Yelton
et al. 2024, Table I) and every phonon that reaches the face from inside leaves.
The two directions did not balance, and the trap came out too weak.

The three models
----------------
None is validated against measured data (the
agreement below is code against code), so :func:`trap_absorption_range`
reports all three.

``tracked``
    Depth-resolved model of G4CMP's own tracked quasiparticles in a Cu island with
    a 1 ueV gap: phonons travel in 3D, pair breaks happen at depth, and the
    excitations keep their birth depth (G4CMP moves them only in the plane).
    With ``face="open"`` it agreed with G4CMP g4cmp-V10-05-00 runs to within 0.02
    in ``p_energy`` at 1 and 10 um, 0.4 to 10 meV, at a 0.382 meV cut (Cogitan
    Y1b stage, private).
``kaplanqp``
    Stock ``G4CMPKaplanQP`` escape rule at gap -> 0: emission spectrum
    ~ Omega^2; an emitted phonon escapes with probability
    ``exp(-f d / lambda(E))``, f = (0.5 or 1.5) / cos(theta), theta uniform
    in [0, 1.47).
``yelton``
    Yelton et al., Phys. Rev. B 110, 024519 (2024), equations as printed:
    emission ~ x (E - x)^2 (their Eq. 7); an emitted phonon escapes with
    probability ``exp(-2 l / lambda(E))``, l = d/2 or 3d/2 with equal odds
    (their Eq. 6), so ``exp(-f d / lambda(E))`` with f = 1 or 3 in the code.

All three start with the incident escape ``exp(-4 d / lambda(E))`` (escape-rule
models) or the 3D flight (tracked), split each pair break uniformly, and drop
excitations that can no longer make a phonon at or above ``cut``. With
``face="open"`` the same seed gives the same numbers as 1.2.0 to 1.3.0.

Limits
------
- Python models of a 1 ueV-gap Cu island, not a measurement. Only ``tracked`` with
  ``face="open"`` was compared with G4CMP's own quasiparticles, at 1 and 10 um and
  0.4 to 10 meV. The flat face was checked only against the C++ copy of this code.
  Other thicknesses and energies run but were not compared.
- ``tracked`` assumes a cosine-weighted launch. With ``face="open"`` that choice
  moved its values by up to about 0.06 (0.4 meV, 1 um); it was not measured again
  for the flat face.
- The returned spectrum is reported here, not tracked back through the chip.
  `phonon` has G4CMP kernels with the same three models built into the trap
  boundary (``trap_model``, ``cu_um``; 1 and 10 um only), which do track the
  phonons at or above ``cut`` that come back.
- The way in is an average over angle and type, applied once. The way out goes by
  angle and type in ``tracked`` and for phonons born in the Cu in ``kaplanqp``;
  ``yelton``, and the incident phonon in both escape-rule models, have no angle
  and use the average for the type.
  In ``tracked``, a phonon entering through the flat face is bent toward the
  vertical.
- `phonon` does not interpolate between simulated kernels.
  :func:`kernel_absorptions` says which simulated values fall in the range; it
  never picks a kernel for you.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from radchain._data import CU_FACE
from radchain.phonon import DELTA_FILM_EV

#: How the Si/Cu face is treated. ``"flat"``: one flat, perfectly bonded face for
#: both directions. ``"open"``: the 1.2.0 to 1.3.0 behaviour, where every phonon
#: that reaches the face from inside the Cu leaves.
FACES = ("flat", "open")

#: Si -> Cu phonon transmission of the flat face, averaged over angle and type
#: (La Magna and Catelani, arXiv:2607.13870, Table 3, acoustic mismatch).
P_SI_CU = 0.795

#: The same with ``face="open"``: Yelton et al. 2024, Table I (p_abs).
P_SI_CU_OPEN = 0.736

_P_IN = {"flat": P_SI_CU, "open": P_SI_CU_OPEN}

#: Default cut: twice radchain's qubit-film gap (Al, 180 ueV), in meV.
DEFAULT_CUT_MEV = 2.0 * DELTA_FILM_EV * 1e3

#: The cut the Cu-trap kernels (`phonon`, tags ``c_*``) used, just below
#: 2 Delta(Teff) of the G4CMP example's Al film (Delta0 176 ueV), in meV. Pass it as
#: ``cut_meV`` to compare this module with those kernels.
KERNEL_CUT_MEV = 0.3503131

#: Trap absorptions with recorded G4CMP kernels (tags ``g_*``).
SIMULATED_TRAP_ABSORPTIONS = (0.2, 0.5, 1.0)

MODELS = ("tracked", "kaplanqp", "yelton")

_T0 = 0.432            # ns*meV: phonon lifetime 1/Gamma(E) = T0/E in Cu
_VS = 2.61             # um/ns, single speed of the escape-rule models
_DELTA_CU = 1e-3       # meV (1 ueV), the gap that stands in for a normal metal
_SI_DOS = (0.093, 0.531, 0.376)          # L, ST, FT mode shares (G4CMP Si)
_CU_DOS = (0.0565, 0.47175, 0.47175)     # Debye 1/v^3 weights for Cu
_V_MODE = (4.828, 2.38, 2.38)            # um/ns, Cu L and T (Yelton Table I)
_V_SI = (8.997, 5.366, 5.366)            # um/ns, Si L and T behind the face table
_KQP_MAX_ANGLE = 1.47                    # rad, KaplanQP's own angle range
_N_SPEC_BINS = 10


@lru_cache(maxsize=1)
def _face_table():
    """Cu -> Si chance per try on the flat face: cos(angle), L, T, and the two
    means over evenly spread arrivals (weight 2 cos)."""
    t = np.loadtxt(CU_FACE, delimiter=",")
    c = np.linspace(0.0, 1.0, len(t))
    mean = [float((t[:-1, k] * c[:-1] + t[1:, k] * c[1:]).sum() / (len(t) - 1))
            for k in (1, 2)]
    return c, t[:, 1], t[:, 2], mean


def _leaves(rng, mode, cos):
    """One try at the flat face from inside the Cu: True where the phonon
    leaves. ``mode`` 0 is L. ``cos`` None means the model has no angle."""
    c, tl, tt, mean = _face_table()
    if cos is None:
        p = np.where(mode == 0, mean[0], mean[1])
    else:
        p = np.where(mode == 0, np.interp(cos, c, tl), np.interp(cos, c, tt))
    return rng.random(mode.size) < p


@dataclass(frozen=True)
class TrapAbsorption:
    """One model's answer for one phonon energy and Cu island thickness."""
    model: str
    energy_meV: float
    cu_um: float
    cut_meV: float
    n: int
    seed: int
    p_energy: float
    se_energy: float
    p_number: float
    se_number: float
    #: Mean energy of phonons >= cut that come back after a pair break in the
    #: Cu (phonons that cross the Cu without one are not counted), meV.
    returned_mean_meV: float | None
    #: Log-spaced bin edges from ``cut_meV`` to ``energy_meV``.
    spectrum_edges_meV: tuple = field(repr=False)
    #: Share of the incident energy that comes back in each bin.
    spectrum_energy_fraction: tuple = field(repr=False)
    #: One of :data:`FACES`.
    face: str = "flat"


@dataclass(frozen=True)
class TrapRange:
    """``p_energy`` from every model, and the spread across them."""
    cu_um: float
    cut_meV: float
    values: dict
    low: float
    high: float
    ceiling: float = P_SI_CU


def _check(energy_meV: float, cu_um: float, cut_meV: float, n: int) -> None:
    for name, v in (("energy_meV", energy_meV), ("cu_um", cu_um),
                    ("cut_meV", cut_meV)):
        if not (isinstance(v, (int, float, np.floating, np.integer))
                and math.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be a finite positive number, got {v!r}")
    if energy_meV <= cut_meV:
        raise ValueError(
            f"a {energy_meV:g} meV phonon is at or below the cut ({cut_meV:g} meV, "
            "twice the film gap): it cannot break a pair in the qubit film, so "
            "whether the trap absorbs it does not change the chain")
    if int(n) != n or n < 100:
        raise ValueError(f"n must be an integer >= 100, got {n!r}")


class _Tally:
    def __init__(self, n, E, cut):
        self.n, self.E, self.cut = n, E, cut
        self.ret_E = np.zeros(n)
        self.ret_N = np.zeros(n, int)
        self.casc_E = np.zeros(n)
        self.casc_N = np.zeros(n, int)
        self.edges = np.geomspace(cut, E, _N_SPEC_BINS + 1)
        self.spec = np.zeros(_N_SPEC_BINS)

    def add(self, idx, en, cascade):
        m = en >= self.cut
        idx, en = idx[m], en[m]
        np.add.at(self.ret_E, idx, en)
        np.add.at(self.ret_N, idx, 1)
        h, _ = np.histogram(np.minimum(en, self.E), bins=self.edges, weights=en)
        self.spec += h
        if cascade:
            np.add.at(self.casc_E, idx, en)
            np.add.at(self.casc_N, idx, 1)

    def result(self, model, d, seed, face):
        p_in = _P_IN[face]
        K = 1.0 - self.ret_E / self.E
        KN = 1.0 - (self.ret_N > 0)
        se = lambda x: float(x.std(ddof=1) / math.sqrt(self.n))
        return TrapAbsorption(
            model=model, energy_meV=float(self.E), cu_um=float(d),
            cut_meV=float(self.cut), n=int(self.n), seed=int(seed),
            p_energy=p_in * float(K.mean()), se_energy=p_in * se(K),
            p_number=p_in * float(KN.mean()), se_number=p_in * se(KN),
            returned_mean_meV=(float(self.casc_E.sum() / self.casc_N.sum())
                               if self.casc_N.sum() else None),
            spectrum_edges_meV=tuple(float(x) for x in self.edges),
            spectrum_energy_fraction=tuple(float(x) for x in
                                           self.spec / self.n / self.E),
            face=face)


# Emission spectra (energy of the phonon an excitation of energy Ee emits).
def _emit_sq(rng, Ee):
    return Ee * rng.random(Ee.shape) ** (1.0 / 3.0)


def _emit_beta(a, b):
    return lambda rng, Ee: Ee * rng.beta(a, b, size=Ee.shape)


# Path-length factors (in units of d) for a phonon emitted inside the Cu.
def _path_yelton(rng, n):
    return np.where(rng.random(n) < 0.5, 1.0, 3.0)


def _path_kqp(rng, n):
    return np.where(rng.random(n) < 0.5, 0.5, 1.5) / np.cos(rng.random(n) * 1.47)


_ESCAPE_MODELS = {"kaplanqp": (_emit_sq, _path_kqp),
                  "yelton": (_emit_beta(2, 3), _path_yelton)}


def _pick_mode(rng, n, dos):
    return rng.choice(3, size=n, p=np.array(dos) / sum(dos))


def _try_leave(rng, model, en, d, lam0, mode, cos):
    """Flat face, escape-rule models: phonons already at the face. True where
    the phonon gets out. A refused one makes one more round trip by the model's
    own path rule, may be absorbed on it, and tries again."""
    out = np.zeros(en.size, bool)
    left = np.arange(en.size)
    while left.size:
        go = _leaves(rng, mode[left], None if cos is None else cos[left])
        out[left[go]] = True
        left = left[~go]
        if model == "yelton":
            trip = 4.0
        else:
            new = np.cos(rng.random(left.size) * _KQP_MAX_ANGLE)
            trip = 1.0 / (new if cos is None else cos[left]) + 1.0 / new
            if cos is None:
                cos = np.ones(en.size)
            cos[left] = new
        left = left[rng.random(left.size) < np.exp(-trip * d * en[left] / lam0)]
    return out


def _run_escape_flat(model, E, d, n, cut, seed):
    """:func:`_run_escape` with the flat face on the way out."""
    emit = _ESCAPE_MODELS[model][0]
    rng = np.random.default_rng(seed)
    tl = _Tally(n, E, cut)
    lam0 = _VS * _T0
    idx = np.arange(n)
    en = np.full(n, float(E))
    es = rng.random(n) < np.exp(-4.0 * d * en / lam0)
    at = np.flatnonzero(es)
    es[at] = _try_leave(rng, model, en[at], d, lam0,
                        _pick_mode(rng, at.size, _SI_DOS), None)
    tl.add(idx[es], en[es], False)
    idx, en = idx[~es], en[~es]
    while idx.size:
        pi, pe = _break_and_emit(rng, emit, idx, en, cut)
        if not pi.size:
            break
        if model == "yelton":
            cos, f = None, _path_yelton(rng, pi.size)
        else:
            half = np.where(rng.random(pi.size) < 0.5, 0.5, 1.5)
            cos = np.cos(rng.random(pi.size) * _KQP_MAX_ANGLE)
            f = half / cos
        es = rng.random(pi.size) < np.exp(-f * d * pe / lam0)
        at = np.flatnonzero(es)
        es[at] = _try_leave(rng, model, pe[at], d, lam0,
                            _pick_mode(rng, at.size, _CU_DOS),
                            None if cos is None else cos[at])
        tl.add(pi[es], pe[es], True)
        idx, en = pi[~es], pe[~es]
    return tl.result(model, d, seed, "flat")


def _break_and_emit(rng, emit, idx, en, cut):
    """Each phonon breaks one pair; the excitations emit until below the cut."""
    u = rng.random(idx.size)
    ex_i = np.concatenate([idx, idx])
    ex_e = np.concatenate([u * en, (1 - u) * en])
    pis, pes = [np.zeros(0, int)], [np.zeros(0)]
    while ex_i.size:
        k = ex_e >= cut
        ex_i, ex_e = ex_i[k], ex_e[k]
        ph = emit(rng, ex_e)
        ex_e = ex_e - ph
        m = ph >= cut
        pis.append(ex_i[m])
        pes.append(ph[m])
    return np.concatenate(pis), np.concatenate(pes)


def _run_escape(model, E, d, n, cut, seed):
    emit, path = _ESCAPE_MODELS[model]
    rng = np.random.default_rng(seed)
    tl = _Tally(n, E, cut)
    lam0 = _VS * _T0
    idx = np.arange(n)
    en = np.full(n, float(E))
    es = rng.random(n) < np.exp(-4.0 * d * en / lam0)
    tl.add(idx[es], en[es], False)
    idx, en = idx[~es], en[~es]
    while idx.size:
        pi, pe = _break_and_emit(rng, emit, idx, en, cut)
        if not pi.size:
            break
        f = path(rng, pi.size)
        es = rng.random(pi.size) < np.exp(-f * d * pe / lam0)
        tl.add(pi[es], pe[es], True)
        idx, en = pi[~es], pe[~es]
    return tl.result(model, d, seed, "open")


def _run_tracked(E, d, n, cut, seed, face):
    flat = face == "flat"
    rng = np.random.default_rng(seed)
    tl = _Tally(n, E, cut)
    idx = np.arange(n)
    en = np.full(n, float(E))
    z = np.zeros(n)
    mu = np.maximum(np.sqrt(rng.random(n)), 1e-12)       # cosine-weighted launch
    mode = _pick_mode(rng, n, _SI_DOS)
    v = np.array(_V_MODE)[mode]
    if flat:                                  # bent toward the vertical on the way in
        mu = np.sqrt(1.0 - (1.0 - mu ** 2) * (v / np.array(_V_SI)[mode]) ** 2)
    first = np.ones(n, bool)
    while idx.size:
        bz_i, bz_z, bz_e = [], [], []
        while idx.size:
            lam = v * _T0 / en
            s = rng.exponential(lam)
            dist = np.where(mu > 0, (d - z) / mu, z / (-mu))
            brk = s < dist
            bz_i.append(idx[brk])
            bz_z.append(z[brk] + mu[brk] * s[brk])
            bz_e.append(en[brk])
            hit = ~brk
            back = hit & (mu > 0)
            ret = hit & (mu < 0)
            bounce = np.zeros(idx.size, bool)
            if flat:                          # refused at the face: mirror bounce, type kept
                at = np.flatnonzero(ret)
                bounce[at] = ~_leaves(rng, mode[at], -mu[at])
                ret &= ~bounce
            tl.add(idx[ret & first], en[ret & first], False)
            tl.add(idx[ret & ~first], en[ret & ~first], True)
            # back face: diffuse (Lambertian), mode kept
            z = np.where(back, d, z)
            mu = np.where(back, -np.maximum(np.sqrt(rng.random(idx.size)), 1e-12), mu)
            z = np.where(bounce, 0.0, z)
            mu = np.where(bounce, -mu, mu)
            keep = back | bounce
            idx, en, z, mu, v, first, mode = (idx[keep], en[keep], z[keep], mu[keep],
                                              v[keep], first[keep], mode[keep])
        bi = np.concatenate(bz_i)
        bzz = np.concatenate(bz_z)
        be = np.concatenate(bz_e)
        if not bi.size:
            break
        # pair break: excitations uniform on [delta, E - delta], fixed depth
        u = rng.random(bi.size)
        q1 = _DELTA_CU + u * (be - 2 * _DELTA_CU)
        q_i = np.concatenate([bi, bi])
        q_z = np.concatenate([bzz, bzz])
        q_e = np.concatenate([q1, be - q1])
        ni, nz, ne = [], [], []
        while q_i.size:
            k = q_e >= cut + _DELTA_CU
            q_i, q_z, q_e = q_i[k], q_z[k], q_e[k]
            if not q_i.size:
                break
            om = _emit_sq(rng, q_e - _DELTA_CU)
            q_e = q_e - om
            m = om >= cut
            ni.append(q_i[m])
            nz.append(q_z[m])
            ne.append(om[m])
        if not ni:
            break
        idx = np.concatenate(ni)
        z = np.concatenate(nz)
        en = np.concatenate(ne)
        mu = rng.uniform(-1, 1, idx.size)
        mu = np.where(np.abs(mu) < 1e-12, 1e-12, mu)
        mode = _pick_mode(rng, idx.size, _CU_DOS)
        v = np.array(_V_MODE)[mode]
        first = np.zeros(idx.size, bool)
    return tl.result("tracked", d, seed, face)


def trap_absorption(energy_meV: float, cu_um: float, *, model: str = "tracked",
                    cut_meV: float = DEFAULT_CUT_MEV, n: int = 20_000,
                    seed: int = 1, face: str = "flat") -> TrapAbsorption:
    """Absorption of one phonon energy by a Cu island ``cu_um`` thick.

    ``model`` is one of :data:`MODELS`. ``n`` phonons are simulated; the
    standard errors in the result shrink as 1/sqrt(n) (about 0.001 at the
    default). The same arguments always give the same answer. ``face="open"``
    gives the numbers of radchain 1.2.0 to 1.3.0, which overstate what comes back.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if face not in FACES:
        raise ValueError(f"face must be one of {FACES}, got {face!r}")
    _check(energy_meV, cu_um, cut_meV, n)
    if model == "tracked":
        return _run_tracked(float(energy_meV), float(cu_um), int(n),
                            float(cut_meV), seed, face)
    run = _run_escape_flat if face == "flat" else _run_escape
    return run(model, float(energy_meV), float(cu_um), int(n),
               float(cut_meV), seed)


def spectrum_absorption(energies_meV, weights, cu_um: float, *,
                        model: str = "tracked", cut_meV: float = DEFAULT_CUT_MEV,
                        n: int = 20_000, seed: int = 1,
                        face: str = "flat") -> float:
    """Energy-weighted ``p_energy`` for a spectrum of incident phonons.

    ``weights`` are relative phonon counts at ``energies_meV``. The result is
    ``sum(w E p(E)) / sum(w E)``: the share of the incident pair-breaking energy
    the island removes. Every energy must be above ``cut_meV``; drop sub-cut
    phonons first (they cannot break pairs in the film anyway).
    """
    e = np.atleast_1d(np.asarray(energies_meV, dtype=float))
    w = np.atleast_1d(np.asarray(weights, dtype=float))
    if e.shape != w.shape or e.ndim != 1 or e.size == 0:
        raise ValueError("energies_meV and weights must be 1-D and the same length")
    if np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    p = np.array([trap_absorption(float(x), cu_um, model=model, cut_meV=cut_meV,
                                  n=n, seed=seed, face=face).p_energy for x in e])
    return float((w * e * p).sum() / (w * e).sum())


def trap_absorption_range(energy_meV, cu_um: float, *, weights=None,
                          cut_meV: float = DEFAULT_CUT_MEV, n: int = 20_000,
                          seed: int = 1, face: str = "flat") -> TrapRange:
    """``p_energy`` from all three models, for one energy or a weighted spectrum.

    Pass a single energy, or an array of energies with ``weights`` (relative
    phonon counts). The spread from ``low`` to ``high`` is the spread
    across the three models, not a bound on the true value. Quote it, not one
    model's value.
    """
    if weights is None:
        if np.ndim(energy_meV) != 0:
            raise ValueError("pass weights with an array of energies, or a "
                             "single energy without weights")
        vals = {m: trap_absorption(float(energy_meV), cu_um, model=m,
                                   cut_meV=cut_meV, n=n, seed=seed,
                                   face=face).p_energy
                for m in MODELS}
    else:
        vals = {m: spectrum_absorption(energy_meV, weights, cu_um, model=m,
                                       cut_meV=cut_meV, n=n, seed=seed, face=face)
                for m in MODELS}
    return TrapRange(cu_um=float(cu_um), cut_meV=float(cut_meV), values=vals,
                     low=min(vals.values()), high=max(vals.values()),
                     ceiling=_P_IN[face])


def kernel_absorptions(trap_range: TrapRange,
                       simulated=SIMULATED_TRAP_ABSORPTIONS) -> dict:
    """How a model range maps onto the trap absorptions that have kernels.

    Returns ``inside`` (simulated values within [low, high]), ``nearest`` (the
    simulated value closest to each model), and ``above_ceiling`` (simulated
    values above :data:`P_SI_CU`, which none of the three models exceeds on
    average). Choosing a
    kernel is left to the caller: `phonon` does not interpolate.
    """
    sim = sorted(float(s) for s in simulated)
    return {
        "inside": [s for s in sim if trap_range.low <= s <= trap_range.high],
        "nearest": {m: min(sim, key=lambda s: (abs(s - p), s))
                    for m, p in trap_range.values.items()},
        "above_ceiling": [s for s in sim if s > trap_range.ceiling],
    }

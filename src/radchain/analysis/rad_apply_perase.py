"""Apply the physics erasure curve P_erase(E) to the correlated-erasure studies.

P_loss(E) comes from rad_pfail_physics.py (results/rad_pfail_<tag>.json):
binned, UNCLIPPED mean over strike positions; negative or unresolved bins -> 0;
made monotone; log-log interpolation; above the last bin, extrapolated on the
last two bins' slope, capped at 1.

A file made since 1.3.0 gives P_loss at three energy-loss strengths, and every
script here runs all three: quote low to high as a range. A file made before
that, or with --energy-loss off (the first version of the paper's data among
them), holds P_flip from the frequency shift alone. It is still read, with a
warning, because it leaves out the main cause of failure and is too low. It is
also read with the old base-error formula, (f - f0)/(1 - f0), so that it gives
what it gave before 1.3.0.

Version 3 of the paper's data uses the same file format, one strength per
folder, with the energy loss in f_burst and f_burst already scaled so that the
old formula returns the corrected value. Those files are told apart by their
f_burst_raw field. `fetch_data` puts them in results/paper_v3/<strength>/, and
they are read, all three strengths together, for any tag with no result of your
own in results/.

LOSS = 2 x FLIP, for those older files (added 2026-10-16). The Stim runs measure the probability the
Z-memory logical FLIPS. A fully scrambled logical flips only half the time, and
a Z-basis memory sees X-type logical errors but not Z-type, which a depolarizing
burst causes at a similar rate. So the probability the chip's logical state is
LOST is ~2 x P_flip in both limits: P_loss = min(1, 2 P_flip). The no-echo run,
which saturates at P_flip ~ 0.5, is what exposed it.

Two readings of "a chip is erased" (they differ by orders of magnitude, and the
E* proxy sat between them):
  CORRUPTED  the inner d=7 code actually failed: each chip independently with
             P_erase(E_chip). Conditional independence given the deposits holds
             because the two chips' noise realisations are independent.
  FLAGGED    a burst is detected and the outer code writes the chip off:
             E_chip >= 180 keV (Willow's quoted detection threshold).

Outputs per layout: lam (per chip, /h), p2 = P(>= 2 erased | >= 1), p3, and
Xu's [[4,1,2]] / [[7,1,3]] suppression claimed vs achieved (tau 1 ms).

    python -m radchain.analysis.rad_apply_perase [--tag d7_conv0.5_echo]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from radchain.analysis import rad_chip_erasure as ce
from radchain.analysis._work import work_dir

HERE = work_dir()
E_FLAG_KEV = 180.0
TAU = 1e-3
LAYOUTS = ("A1", "A3", "B3", "V1", "S1")


PAPER_STRENGTHS = ("low", "c35", "high")


def _path(tag: str) -> str:
    return os.path.join(HERE, "results", f"rad_pfail_{tag}.json")


def _read(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _load(tag: str) -> dict:
    path = _path(tag)
    if not os.path.exists(path):
        raise SystemExit(
            f"no loss curve at {path}. Make one with\n"
            "  python -m radchain.analysis.rad_pfail_physics  (the README, 'Data not in git', gives the arguments)\n"
            "or fetch the paper's (1.5 MB) with\n"
            "  python -m radchain.analysis.fetch_data --curves-only  (doi:10.5281/zenodo.24412856; they were\n"
            "  made with a transport model not in this repository).")
    return _read(path)


def _paper_curves(tag: str) -> dict:
    """The fetched version 3 curves for `tag`, {strength: file}; {} if any is missing."""
    files = {c: os.path.join(HERE, "results", "paper_v3", c, f"rad_pfail_{tag}.json") for c in PAPER_STRENGTHS}
    return {c: _read(f) for c, f in files.items()} if all(map(os.path.exists, files.values())) else {}


def is_paper_v3(r: dict) -> bool:
    """True for a result file from version 3 of the paper's data."""
    return "energy_loss" not in r and any("f_burst_raw" in e for e in r["events"])


def _flip_curve(r: dict):
    """P_flip(E) from a file in the format used before 1.3.0."""
    ev = r["events"]
    E = np.array([e["e_keV"] for e in ev])
    fb = np.array([e["f_burst"] if e["f_burst"] is not None else 0.0 for e in ev])
    f0 = np.array([e["f_base"] if e["f_base"] is not None else 0.0 for e in ev])
    return _curve(E, np.where(f0 < 1, (fb - f0) / np.clip(1 - f0, 1e-9, None), 0.0))


def perase_curve(tag: str):
    """(P_flip(E), its table) from a file in the format used before 1.3.0."""
    r = _load(tag)
    if "energy_loss" in r:
        raise SystemExit(f"rad_pfail_{tag}.json includes the energy loss and holds P_loss, not "
                         "P_flip: use loss_curves")
    return _flip_curve(r)


def _doubled(P):
    return lambda e: np.minimum(1.0, 2.0 * P(e))


def loss_curves(tag: str) -> dict:
    """{label: (P_loss(E), its table, complete)} for one result file.

    `complete` is False for shift-only files, whose losses below 180 keV the
    policy scripts have always left out."""
    paper = {} if os.path.exists(_path(tag)) else _paper_curves(tag)
    if paper:
        print(f"  note: {tag} is the paper's (version 3), made with a transport model not in this "
              f"repository, at its three energy-loss strengths: {', '.join(paper)}")
        out = {}
        for c, r in paper.items():
            P, table = _flip_curve(r)
            out[f"{tag} [paper version 3, {c}]"] = (_doubled(P), table, True)
        return out
    r = _load(tag)
    if is_paper_v3(r):
        print(f"  note: rad_pfail_{tag}.json is from version 3 of the paper: one energy-loss strength, "
              "named by the folder it came from ('shift' has none), on the paper's transport model")
        P, table = _flip_curve(r)
        return {f"{tag} [paper version 3]": (_doubled(P), table, True)}
    if "energy_loss" not in r:
        print(f"  WARNING: rad_pfail_{tag}.json leaves out the energy loss after a hit, so its "
              "losses are too low (README, Known limits). It is read with the old base-error formula, "
              "which reads lower still at small distance")
        P, table = _flip_curve(r)
        return {f"{tag} [no energy loss]": (_doubled(P), table, False)}
    E = np.array([e["e_keV"] for e in r["events"]])
    out = {}
    for c in r["energy_loss"]:
        fn, table = _curve(E, np.array([e["p_loss"][c]["raw"] for e in r["events"]]))
        se = np.array([e["p_loss"][c]["se"] for e in r["events"]])
        weak = []
        for lo, hi, p in zip(EDGES[:-1], EDGES[1:], _binned(E, table["p"])):
            m = (E >= lo) & (E < hi)
            if m.any() and p < 2 * np.sqrt(np.sum(se[m] ** 2)) / m.sum():
                weak.append(f"{lo:.0f}-{hi:.0f}")
        if weak:
            print(f"  note: {tag} [{c}] is within 2 standard errors of zero at {', '.join(weak)} keV. "
                  "Many hits fall there, so more shots matter for the totals (means below zero count as 0).")
        out[f"{tag} [{c}]"] = (fn, table, True)
    return out


EDGES = np.geomspace(30, 5000, 9)


def _binned(E, p):
    """The table's values back on all bins of EDGES (nan where a bin is empty)."""
    left = iter(p)
    return [next(left) if ((E >= lo) & (E < hi)).any() else float("nan")
            for lo, hi in zip(EDGES[:-1], EDGES[1:])]


def _curve(E, d):
    """Monotone log-log curve through the binned means of d."""
    xc, yc = [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (E >= lo) & (E < hi)
        if m.any():
            xc.append(math.sqrt(lo * hi))
            yc.append(max(0.0, float(d[m].mean())))
    xc, yc = np.array(xc), np.maximum.accumulate(np.array(yc))
    pos = yc > 0
    if not pos.any():
        return (lambda e_keV: np.zeros_like(np.asarray(e_keV, float)),
                {"centres_keV": xc.tolist(), "p": yc.tolist(), "slope_hi": 0.0})
    lx, ly = np.log(xc[pos]), np.log(yc[pos])
    slope = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2]) if len(lx) >= 2 else 1.0
    x_first = xc[pos][0]

    def P(e_keV):
        e = np.asarray(e_keV, float)
        out = np.zeros_like(e)
        le = np.log(np.clip(e, 1e-9, None))
        inside = (e >= x_first) & (e <= xc[-1])
        out[inside] = np.exp(np.interp(le[inside], lx, ly))
        above = e > xc[-1]
        out[above] = np.exp(ly[-1] + slope * (le[above] - lx[-1]))
        # below the first resolved bin: linear ramp to 0 at half that energy
        ramp = (e >= x_first / 2) & (e < x_first)
        out[ramp] = yc[pos][0] * (e[ramp] - x_first / 2) / (x_first / 2)
        return np.clip(out, 0.0, 1.0)

    return P, {"centres_keV": xc.tolist(), "p": yc.tolist(), "slope_hi": slope}


#: The readings the several-chips scripts run unless you name your own.
PAPER_TAGS = ("d7_conv0.25_echo", "d7_conv0.5_echo", "d7_conv1.0_echo", "d7_conv0.5_noecho")


def tags_option(ap) -> None:
    ap.add_argument("--tags", nargs="+", metavar="TAG", help="loss curves to use, by the --tag you gave "
                    "rad_pfail_physics (default: the paper's four readings at distance 7). The output "
                    "file name then ends in _own")


def count_probs(P: np.ndarray, kmax: int = 3) -> np.ndarray:
    """Poisson-binomial P(at least k erased) for k = 1..kmax, per event row."""
    n = P.shape[0]
    dist = np.zeros((n, kmax + 1))
    dist[:, 0] = 1.0
    for j in range(P.shape[1]):
        p = P[:, j][:, None]
        shifted = np.zeros_like(dist)
        shifted[:, 1:] = dist[:, :-1]
        shifted[:, kmax] += dist[:, kmax]          # absorb >= kmax
        dist = dist * (1 - p) + shifted * p
        dist[:, kmax] = dist[:, kmax]              # (kept as ">= kmax")
    at_least = np.zeros((n, kmax + 1))
    for k in range(1, kmax + 1):
        at_least[:, k] = 1.0 - dist[:, :k].sum(axis=1)
    return at_least


def rates(data, gamma_src, gflux, chip_prob):
    """lam per chip (/s), R1, R2, R3 (/s) with chip_prob(E array) -> probs."""
    out = {"lam": 0.0, "R1": 0.0, "R2": 0.0, "R3": 0.0}
    for src, flux in ((gamma_src, gflux), ("muon", ce.MUON_FLUX)):
        if src not in data:
            continue
        ev, n, area, nc = data[src]
        if len(ev) == 0:
            continue
        P = chip_prob(ev[:, :nc])
        w = flux * area / n
        al = count_probs(P)
        out["lam"] += P.sum() * w / nc
        out["R1"] += al[:, 1].sum() * w
        out["R2"] += al[:, 2].sum() * w
        out["R3"] += al[:, 3].sum() * w
    out["p2"] = out["R2"] / out["R1"] if out["R1"] else float("nan")
    out["p3"] = out["R3"] / out["R1"] if out["R1"] else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="d7_conv0.5_echo")
    ap.add_argument("--gflux", type=float, default=1.7)
    a = ap.parse_args()
    readings, curves = {}, {}
    for label, (fn, curve, _) in loss_curves(a.tag).items():
        what = "P_flip" if "[no energy" in label or "[paper" in label else "P_loss"
        print(f"{what}({label}): " + ", ".join(
            f"{c / 1000:.2f} MeV -> {p:.4f}" for c, p in zip(curve["centres_keV"], curve["p"])))
        case = label[label.index("["):]
        readings[f"CORRUPTED {case}"] = fn
        curves[case[1:-1]] = curve
    readings["FLAGGED"] = lambda E: (E >= E_FLAG_KEV).astype(float)
    rows = []
    for L in LAYOUTS:
        data = ce.load(L)
        if not data:
            continue
        for gsrc in ("gamma-lines", "gamma-scatter"):
            for name, fn in readings.items():
                r = rates(data, gsrc, a.gflux, fn)
                x2 = ce.xu(r["lam"], r["p2"], r["p3"], 4, 2, TAU)
                x3 = ce.xu(r["lam"], r["p2"], r["p3"], 7, 3, TAU)
                rows.append({"layout": L, "gamma": gsrc, "reading": name,
                             **r, "xu412": x2, "xu713": x3})
                if gsrc == "gamma-lines":
                    print(f"{L} {name:26s}: lam {r['lam'] * 3600:8.3f}/h/chip  "
                          f"p2 {100 * r['p2']:.3f}%  p3 {100 * r['p3']:.4f}%  "
                          f"[[4,1,2]] claimed {x2['suppression_claimed']:.3g} "
                          f"achieved {x2['suppression_achieved']:.3g} | "
                          f"[[7,1,3]] claimed {x3['suppression_claimed']:.3g} "
                          f"achieved {x3['suppression_achieved']:.3g}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump({"tag": a.tag, "curves": curves, "rows": rows},
              open(os.path.join(HERE, "results", f"rad_apply_perase_{a.tag}.json"),
                   "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

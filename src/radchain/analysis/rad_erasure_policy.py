"""Erasure policy for a cross-chip [[4,1,2]] block: flag-all vs oracle vs soft.

Data: code-block Geant4 events (rad_data/block, rad_code_block.load) and
physics loss curves (rad_apply_perase.loss_curves).

Per event (5 chips, deposits E_i): flagged F_i = [E_i >= 180 keV]; lost with
probability P_i = P_loss(E_i). With the energy loss included, chips are also lost
to hits below 180 keV that nobody flags, and every policy but the oracle then
fails (rad_policy_threshold.per_event). Result files that leave out the energy
loss keep the old assumption that only flagged chips are lost; it is not safe.
  FLAG-ALL     fail if sum F_i >= 2
  ORACLE       fail with P(>= 2 lost)
  SOFT-RANKED  fail with P(>= 2 lost) + sum_j P(only j lost) [j != argmax P]
  SOFT-RANDOM  fail with P(>= 2 lost) + sum_j P(only j lost) (1 - 1/n_flag)

    python -m radchain.analysis.rad_erasure_policy
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from radchain.analysis import rad_apply_perase as ap
from radchain.analysis import rad_code_block as cb
from radchain.analysis import rad_policy_threshold as pt
from radchain.analysis._work import work_dir

HERE = work_dir()
E_FLAG = 180.0
TAU = 1e-3
N = 4


def per_event(E, Pfn):
    F = (E >= E_FLAG)
    P = np.where(F, Pfn(E), 0.0)
    nflag = F.sum(axis=1)
    q = 1.0 - P
    prod_q = np.prod(q, axis=1)
    # P(only j lost) = P_j prod_{k != j} q_k
    with np.errstate(divide="ignore", invalid="ignore"):
        only = np.where(q > 0, P * (prod_q[:, None] / q), 0.0)
    # exact handling when some q_k == 0 (P_k == 1)
    zero = (q == 0)
    if zero.any():
        for r in np.where(zero.any(axis=1))[0]:
            for j in range(E.shape[1]):
                only[r, j] = P[r, j] * np.prod(np.delete(q[r], j))
    p_any = 1.0 - prod_q
    p_one = only.sum(axis=1)
    p_ge2 = np.clip(p_any - p_one, 0.0, 1.0)
    top = np.argmax(P, axis=1)
    wrong_ranked = p_one - only[np.arange(len(P)), top]
    wrong_random = p_one * np.where(nflag > 0, 1.0 - 1.0 / np.maximum(nflag, 1), 0.0)
    return {"flag2": (nflag >= 2).astype(float), "oracle": p_ge2,
            "ranked": p_ge2 + wrong_ranked, "random": p_ge2 + wrong_random,
            "lost_per_chip": P.sum(axis=1), "flag_per_chip": F.sum(axis=1)}


def per_event_all(E, Pfn):
    """`per_event` with losses on unflagged chips counted."""
    r = pt.per_event(E, Pfn, E_FLAG)
    return {"flag2": r["FLAG-ALL"], "oracle": r["ORACLE"], "ranked": r["SOFT-RANKED"],
            "random": r["SOFT-RANDOM"], "lost_per_chip": r["lost"], "flag_per_chip": r["flag"]}


def layout_rates(L, Pfn, unflagged_losses=False):
    tot = {k: 0.0 for k in ("flag2", "oracle", "ranked", "random",
                            "lost_per_chip", "flag_per_chip")}
    for src, flux in (("muon", cb.MUON_FLUX), ("gamma-lines", cb.GFLUX)):
        ev, n, area = cb.load(L, src)
        if n == 0 or len(ev) == 0:
            continue
        w = flux * area / n * 3600.0          # per hour
        r = (per_event_all if unflagged_losses else per_event)(ev, Pfn)
        for k in tot:
            tot[k] += r[k].sum() * w
    lam_loss = tot["lost_per_chip"] / 5
    lam_flag = tot["flag_per_chip"] / 5
    h = TAU / 3600.0                           # tau in hours
    ind_loss = N * lam_loss * (N + 1) * lam_loss * h
    ind_flag = N * lam_flag * (N + 1) * lam_flag * h
    misattr = N * lam_loss * N * lam_flag * h
    fail = {"FLAG-ALL": tot["flag2"] + ind_flag,
            "ORACLE": tot["oracle"] + ind_loss,
            "SOFT-RANKED": tot["ranked"] + ind_loss + misattr,
            "SOFT-RANDOM": tot["random"] + ind_loss + misattr}
    return lam_loss, lam_flag, fail


def main():
    args = argparse.ArgumentParser()
    ap.tags_option(args)
    args = args.parse_args()
    out = {}
    for tag in args.tags or ap.PAPER_TAGS:
        for label, (Pfn, _, complete) in ap.loss_curves(tag).items():
            print(f"\n{label}")
            for L in ("X1", "XQ50", "XQ100"):
                lam_loss, lam_flag, fail = layout_rates(L, Pfn, unflagged_losses=complete)
                line = f"  {L:6s} lam_loss {lam_loss:.3f}/h lam_flag {lam_flag:.1f}/h |"
                for k, v in fail.items():
                    line += f" {k} {lam_loss / v if v else float('inf'):9.3g}x"
                print(line + ("   [XQ100: muons only]" if L == "XQ100" else ""))
                out.setdefault(label, {})[L] = {"lam_loss_h": lam_loss,
                                                "lam_flag_h": lam_flag,
                                                "fail_per_h": fail}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "rad_erasure_policy_own.json" if args.tags else "rad_erasure_policy.json"),
                        "w"), indent=1)


if __name__ == "__main__":
    main()

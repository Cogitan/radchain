"""Merge chunked rad_pfail_physics outputs (results/rad_pfail_<tag>_partNN.json,
e.g. from runs with different --seed and --tag <tag>_partNN) into one
results/rad_pfail_<tag>.json that rad_apply_perase.loss_curves can read.
Parts must agree on d, shots, conv, echo, K, backend, phonon geometry and count,
and energy loss, and no two may hold the same hits (the same --seed). A result
that was not merged from these parts is replaced only with --overwrite.

    python -m radchain.analysis.rad_pfail_merge d11_conv0.5_echo [d5_conv0.5_echo ...] [--overwrite]
"""
from __future__ import annotations

import glob
import json
import os
import sys

from radchain.analysis._work import work_dir

HERE = work_dir()


def merge(tag, overwrite=False):
    parts = sorted(glob.glob(os.path.join(HERE, "results", f"rad_pfail_{tag}_part*.json")))
    if not parts:
        raise SystemExit(f"no parts for {tag}")
    rows, secs, head, seeds, seen = [], 0.0, None, [], {}
    for p in parts:
        r = json.load(open(p))
        keys = ("d", "shots", "conv", "echo", "p_base", "k_khz_per_keV",
                "backend", "phonon", "nph", "energy_loss", "full_window", "cu_face")
        head = head or {k: r.get(k) for k in keys}
        for k in keys:
            if r.get(k) != head[k]:
                raise SystemExit(f"{p}: {k} differs ({r.get(k)} vs {head[k]})"
                                 + ("; a Cu-trap part without it is from before 1.4.0, when the traps were too weak: rerun it" if k == "cu_face" else "")
                                 + ("; pass the same --k and --g to every part" if k in ("k_khz_per_keV", "energy_loss") else ""))
        seeds.append(r.get("seed"))
        for e in r["events"]:
            # deposits are drawn from the seed, so an equal one means an equal seed
            if seen.setdefault(e["e_keV"], p) != p:
                raise SystemExit(f"{p} and {seen[e['e_keV']]} hold the same hits: give every part its own --seed")
            e = dict(e)
            e["i"] = len(rows)
            e["part"] = os.path.basename(p)
            rows.append(e)
        secs += r.get("seconds", 0.0)
    head = {k: v for k, v in head.items() if v is not None}   # files without energy loss have no such key
    out = dict(head, events=rows, seconds=secs, merged_from=[os.path.basename(p) for p in parts])
    if None not in seeds:
        out["seeds"] = seeds
    path = os.path.join(HERE, "results", f"rad_pfail_{tag}.json")
    if not overwrite:
        refuse_other_result(path, out["merged_from"])
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, path)
    print(f"{tag}: {len(parts)} parts, {len(rows)} events -> {path}")


def refuse_other_result(path, parts):
    """Stop before replacing anything but an earlier merge of these same parts."""
    if not os.path.exists(path):
        return
    try:
        with open(path) as fh:
            old = json.load(fh)
    except ValueError:
        return                          # unreadable: nothing to protect
    if not old.get("merged_from") or set(old["merged_from"]) - set(parts):
        raise SystemExit(f"{path} exists and was not merged from these parts. "
                         "Move it, or pass --overwrite to replace it.")


if __name__ == "__main__":
    args = sys.argv[1:]
    for t in args:
        if t != "--overwrite":
            merge(t, overwrite="--overwrite" in args)

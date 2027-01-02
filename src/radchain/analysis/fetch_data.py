"""Fetch the paper's per-event Geant4 deposits and its loss curves, which the
erasure and code-block scripts read, from version 3 of its data record on Zenodo
(doi:10.5281/zenodo.24412856, CC BY 4.0).

    python -m radchain.analysis.fetch_data                 # everything: 281 MB to download, 1.3 GB unpacked
    python -m radchain.analysis.fetch_data --curves-only   # only the loss curves: 1.5 MB

The deposits go to rad_data/ and the curves to results/paper_v3/<strength>/, in
the folder the scripts use: analysis/ in a clone, radchain-work/ in the current
folder otherwise, or RADCHAIN_WORK. The scripts read the curves for any tag you
have no results of your own for, at the paper's three energy-loss strengths.
They were made with Cogitan's own transport model, which is not in this
repository, so runs on the shipped backend will not match them.

radchain before 1.5.0 fetched the curves of version 1 of the record instead,
which leave out the energy loss after a hit and are far too low. Any of
those are moved to results/paper_v1/, where nothing reads them.
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile

from radchain.analysis._work import work_dir

HERE = work_dir()
RECORD = "25645094"            # version 3.0 of doi:10.5281/zenodo.24412856
#: file: (bytes, md5)
FILES = {"energy-loss-v3.zip": (1_503_300, "f12ffc8e1f1942d654235895309d3ffe"),
         "cross-chip-radiation-erasures-data.zip": (279_556_487, "1166c79247123ec1de11dbb46f82c291")}
CURVES, DEPOSITS = FILES
TOP = "cross-chip-radiation-erasures-data/"
#: The paper's range: 0.44, 0.75 (central) and 1.2 times its fitted strength.
STRENGTHS = ("low", "c35", "high")


def url(name: str) -> str:
    return f"https://zenodo.org/api/records/{RECORD}/files/{name}/content"


def md5sum(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, dest: str) -> None:
    size = FILES[name][0]
    print(f"downloading {name} ({size / 1e6:.3g} MB) from Zenodo ...")
    tmp = dest + ".part"
    with urllib.request.urlopen(url(name)) as r, open(tmp, "wb") as out:
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            out.write(block)
            done += len(block)
            print(f"\r  {done / 1e6:6.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    os.replace(tmp, dest)


def _write(z: zipfile.ZipFile, info, dest: str, *parts: str) -> None:
    target = os.path.join(dest, *parts)
    if os.path.commonpath([os.path.abspath(target), os.path.abspath(dest)]) != os.path.abspath(dest):
        raise SystemExit(f"refusing to write outside {dest}: {info.filename}")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with z.open(info) as src, open(target, "wb") as out:
        shutil.copyfileobj(src, out)


def unpack_curves(zip_path: str, dest: str) -> int:
    """The version 3 loss curves, into results/paper_v3/<strength>/."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            for c in STRENGTHS:
                name = info.filename.removeprefix(f"{TOP}v3/curves/{c}/results/")
                if name != info.filename and name.startswith("rad_pfail_") and name.endswith(".json"):
                    _write(z, info, dest, "results", "paper_v3", c, name)
                    n += 1
    return n


def set_version_1_aside(dest: str) -> int:
    """Move the curves that radchain before 1.5.0 fetched to results/paper_v1/.

    A version 1 curve is known by its run time in seconds and its deposits, which
    version 3 kept, and by not having version 3's f_burst_raw."""
    n = 0
    res = os.path.join(dest, "results")
    for new in glob.glob(os.path.join(res, "paper_v3", STRENGTHS[0], "rad_pfail_*.json")):
        old = os.path.join(res, os.path.basename(new))
        try:
            with open(old) as f, open(new) as g:
                a, b = json.load(f), json.load(g)
            same = (a.get("seconds") == b.get("seconds") and not any("f_burst_raw" in e for e in a["events"])
                    and [e["e_keV"] for e in a["events"]] == [e["e_keV"] for e in b["events"]])
        except (OSError, ValueError, KeyError):        # not there, or not a result file
            continue
        if same:
            os.makedirs(os.path.join(res, "paper_v1"), exist_ok=True)
            os.replace(old, os.path.join(res, "paper_v1", os.path.basename(old)))
            n += 1
    return n


def unpack_deposits(zip_path: str, dest: str) -> int:
    """The Geant4 deposits, into rad_data/."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            rel = info.filename.removeprefix(TOP)
            if info.is_dir() or rel == info.filename:
                continue
            if rel.startswith("bench/rad_data/"):
                _write(z, info, dest, "rad_data", *rel[len("bench/rad_data/"):].split("/"))
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curves-only", action="store_true", help="fetch only the loss curves (1.5 MB)")
    ap.add_argument("--zip", help="an already downloaded copy of " + DEPOSITS)
    ap.add_argument("--curves-zip", help="an already downloaded copy of " + CURVES)
    ap.add_argument("--dest", default=HERE, help=f"folder to unpack into (default: {HERE})".replace("%", "%%"))
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded files")
    a = ap.parse_args()
    if a.curves_only and a.zip:
        ap.error("--curves-only does not use --zip")
    os.makedirs(a.dest, exist_ok=True)
    for name, given in ((CURVES, a.curves_zip), (DEPOSITS, a.zip)):
        if name == DEPOSITS and a.curves_only:
            continue
        path = given or os.path.join(a.dest, name)
        if not given and not os.path.exists(path):
            download(name, path)
        print(f"checking the md5 checksum of {name} ...")
        got = md5sum(path)
        if got != FILES[name][1]:
            raise SystemExit(f"checksum mismatch for {path}: {got}, expected {FILES[name][1]}. "
                             "Delete it and run again.")
        if name == CURVES:
            n = unpack_curves(path, a.dest)
            print(f"unpacked {n} loss curves (strengths {', '.join(STRENGTHS)}) into "
                  f"{os.path.join(a.dest, 'results', 'paper_v3')}")
            aside = set_version_1_aside(a.dest)
            if aside:
                print(f"moved {aside} curves of version 1, which leave out the energy loss, to "
                      f"{os.path.join(a.dest, 'results', 'paper_v1')}")
        else:
            n = unpack_deposits(path, a.dest)
            print(f"unpacked {n} deposit files into {os.path.join(a.dest, 'rad_data')}")
        if not given and not a.keep_zip:
            os.remove(path)


if __name__ == "__main__":
    sys.exit(main())

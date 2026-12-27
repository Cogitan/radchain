"""Fetch the per-event Geant4 deposits and the paper's P_fail results that the
erasure and code-block scripts read, from the paper's data record on Zenodo
(doi:10.5281/zenodo.24412856, CC BY 4.0, about 280 MB to download, 1.3 GB unpacked).

    python analysis/fetch_data.py                 # download, check, unpack
    python analysis/fetch_data.py --zip FILE      # use a zip you already have

Unpacks the record's bench/rad_data/ into analysis/rad_data/ and its
bench/results/rad_pfail_*.json into analysis/results/, where the scripts look.
The paper's P_fail results were made with Cogitan's own transport model, which
is not in this repository, so runs on the shipped backend will not match them.
They also leave out the energy loss after a hit (README, Known limits), so a
result of your own that includes it is never overwritten.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = "24412857"            # version 1.0 of doi:10.5281/zenodo.24412856
NAME = "cross-chip-radiation-erasures-data.zip"
URL = f"https://zenodo.org/api/records/{RECORD}/files/{NAME}/content"
MD5 = "1166c79247123ec1de11dbb46f82c291"
SIZE = 279_556_487
TOP = "cross-chip-radiation-erasures-data/"


def md5sum(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(dest: str) -> None:
    print(f"downloading {NAME} ({SIZE / 1e6:.0f} MB) from Zenodo ...")
    tmp = dest + ".part"
    with urllib.request.urlopen(URL) as r, open(tmp, "wb") as out:
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            out.write(block)
            done += len(block)
            print(f"\r  {done / 1e6:6.0f} / {SIZE / 1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, dest)


def has_energy_loss(path: str) -> bool:
    """True for an existing result file made with the energy loss on, or taken
    from version 3 of the paper's data."""
    if not os.path.exists(path):
        return False
    try:
        with open(path) as fh:
            r = json.load(fh)
        return "energy_loss" in r or any("f_burst_raw" in e for e in r.get("events", []))
    except ValueError:              # half-written or damaged: nothing to keep
        return False


def unpack(zip_path: str, dest: str) -> tuple:
    n_data = n_res = kept = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if not name.startswith(TOP) or info.is_dir():
                continue
            rel = name[len(TOP):]
            is_result = rel.startswith("bench/results/")
            if rel.startswith("bench/rad_data/"):
                target = os.path.join(dest, "rad_data", *rel[len("bench/rad_data/"):].split("/"))
                n_data += 1
            elif (rel.startswith("bench/results/rad_pfail_") and rel.endswith(".json")
                  and "_part" not in rel):
                target = os.path.join(dest, "results", rel.split("/")[-1])
                n_res += 1
            else:
                continue
            if os.path.commonpath([os.path.abspath(target), os.path.abspath(dest)]) != os.path.abspath(dest):
                raise SystemExit(f"refusing to write outside {dest}: {name}")
            if is_result and has_energy_loss(target):
                print(f"keeping your {target}: it is newer than the record's, which leaves out the energy loss")
                kept += 1
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    return n_data, n_res - kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--zip", help="an already downloaded copy of the record's zip")
    ap.add_argument("--dest", default=HERE, help="folder to unpack into (default: analysis/)")
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded zip")
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    path = a.zip or os.path.join(a.dest, NAME)
    if not a.zip and not os.path.exists(path):
        download(path)
    print("checking the md5 checksum ...")
    got = md5sum(path)
    if got != MD5:
        raise SystemExit(f"checksum mismatch for {path}: {got}, expected {MD5}. "
                         "Delete it and run again.")
    n_data, n_res = unpack(path, a.dest)
    print(f"unpacked {n_data} deposit files into {os.path.join(a.dest, 'rad_data')} and "
          f"{n_res} P_fail results into {os.path.join(a.dest, 'results')}")
    print("note: these P_fail results leave out the energy loss after a hit, so they are too "
          "low (README, Known limits); version 3 of the paper replaces them")
    if not a.zip and not a.keep_zip:
        os.remove(path)


if __name__ == "__main__":
    sys.exit(main())

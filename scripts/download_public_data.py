"""Download the public benchmark datasets that allow automatic download, verify them, and unpack them.

Usage: python scripts/download_public_data.py [--only NAME ...]
DiLiGenT and NFH-SEM must be downloaded by hand (see data/README.md).
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
import zipfile
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[1] / "data" / "public"
SEM2SURFACE = "https://raw.githubusercontent.com/vyastreb/sem2surface/master/examples/Vickers_imprint/"
VICKERS = "Indent_20230912_7kV_spot4.5_FOV100um_multiBSE_{}_05.tif"

# name: list of (url, destination relative to data/public, sha256, archive type or None)
DATASETS = {
    "nist_5kev": [
        (
            "https://data.nist.gov/od/ds/mds2-2853/5keV_Analysis_Spectrum_Archive.zip",
            "nist_eds_5keV_mds2-2853/raw/5keV_Analysis_Spectrum_Archive.zip",
            "451c4c7a9df0b2bb04e92e81c17b886eaea8800184cfbc256b2d370976d3aef9",
            "zip",
        )
    ],
    "nist_famatinite": [
        (
            "https://data.nist.gov/od/ds/mds2-2469/Famatinite.tar.gz",
            "nist_sem_eds_famatinite_mds2-2469/raw/Famatinite.tar.gz",
            "b2ea406dd37bb61fc87e05f9d5684f07e731aaaa6630cc5bd48a45aa8f678ac4",
            "tar",
        )
    ],
    "bam_tm002": [
        (
            "https://raw.githubusercontent.com/hyperspy/exspy/main/exspy/data/EDS_SEM_TM002.hspy",
            "exspy_eds_examples/EDS_SEM_TM002.hspy",
            "b5a5828dc694c7ed6e33745b7022594f48457e33140fb8d7371472fe18b6b359",
            None,
        )
    ],
    "vickers": [
        (
            SEM2SURFACE + VICKERS.format(segment),
            "sem2surface/examples/Vickers_imprint/" + VICKERS.format(segment),
            sha,
            None,
        )
        for segment, sha in (
            ("A", "7a00b089c7c5d992c89f88363fb4af8b8da937f2fed9087bb5ef9c4c33d6e708"),
            ("B", "4a62493174983d4239f0f849a2898303a676da473194ab8863076cd87c3b2d9a"),
            ("C", "337b748a7b5f4c21558211830fb98548bc6487d86a8110c0b4bfbbadb032d31a"),
        )
    ],
    "dkl_beps": [
        (
            "https://raw.githubusercontent.com/rbulanadi/DeepKernelPairwiseLearning/main/PTO/PTO_BEPS_3um.npz",
            "dkl_beps_pto/PTO_BEPS_3um.npz",
            "67be73450dbc2519f728efe3f7b96dbf4aef5518a66850053dbdc9f42578baa9",
            None,
        )
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, destination: Path, expected: str) -> None:
    if destination.exists() and sha256(destination) == expected:
        print(f"ok        {destination.relative_to(PUBLIC)}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"download  {url}")
    urllib.request.urlretrieve(url, destination)
    found = sha256(destination)
    if found != expected:
        destination.unlink()
        raise SystemExit(f"checksum mismatch for {destination.name}: expected {expected}, got {found}")


def unpack(archive: Path, kind: str) -> None:
    target = archive.parent.parent / "extracted"
    target.mkdir(parents=True, exist_ok=True)
    if kind == "zip":
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(target)
    else:
        with tarfile.open(archive) as handle:
            handle.extractall(target, filter="data")
    print(f"unpacked  {archive.name} -> {target.relative_to(PUBLIC)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", choices=sorted(DATASETS), help="datasets to fetch (default: all)")
    names = parser.parse_args().only or sorted(DATASETS)
    for name in names:
        for url, relative, expected, kind in DATASETS[name]:
            destination = PUBLIC / relative
            fetch(url, destination, expected)
            if kind:
                unpack(destination, kind)
    print("DiLiGenT and NFH-SEM are not fetched automatically; see data/README.md.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fetch pinned model tooling/vocabulary without installing NVIDIA packages."""
import argparse
import pathlib
import shutil
import subprocess
ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGES = {
    "ffs": ("https://github.com/NVlabs/Fast-FoundationStereo.git", "476f4249561f7c79ca707326954f9255643412a6", "Fast-FoundationStereo"),
    "vocabulary": ("https://github.com/stella-cv/FBoW_orb_vocab.git", "708407ae4cd59219b996eda7ed1f4562c7ae106a", "FBoW_orb_vocab"),
}
def fetch(package):
    url, revision, directory = PACKAGES[package]
    target = ROOT / "build" / "upstream" / directory
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", url, str(target)], check=True)
    actual = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        subprocess.run(["git", "-C", str(target), "fetch", "origin", revision], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "--detach", revision], check=True)
    return target
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocabulary", action="store_true")
    parser.add_argument("--ffs", action="store_true")
    args = parser.parse_args()
    if not (args.ffs or args.vocabulary): parser.error("Select --vocabulary and/or --ffs")
    if args.ffs: print(fetch("ffs"))
    if args.vocabulary:
        source = fetch("vocabulary")
        destination = ROOT / "models"
        destination.mkdir(exist_ok=True)
        shutil.copy2(source / "orb_vocab.fbow", destination)
        shutil.copy2(source / "LICENSE", destination / "FBoW-LICENSE")
        print(destination / "orb_vocab.fbow")

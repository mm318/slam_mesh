#!/usr/bin/env python3
"""Fetch pinned model tooling without installing NVIDIA packages."""
import argparse
import pathlib
import subprocess
ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGES = {
    "ffs": ("https://github.com/NVlabs/Fast-FoundationStereo.git", "476f4249561f7c79ca707326954f9255643412a6", "Fast-FoundationStereo"),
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
    parser.add_argument("--ffs", action="store_true")
    args = parser.parse_args()
    if not args.ffs: parser.error("Select --ffs")
    print(fetch("ffs"))

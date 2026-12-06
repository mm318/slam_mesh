#!/usr/bin/env python3
"""Stage AMD ORT 1.23.2 / MIGraphX 2.16 for an existing ROCm 7.14.1 installation.

Only native runtime files are extracted from the official AMD wheels. Python
bindings are not installed. Compatible ORT 1.23 C++ headers must already exist.
"""
import argparse
import hashlib
import pathlib
import shutil
import subprocess
import urllib.request
import zipfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGES = [
    ("onnxruntime_migraphx.whl", "https://rocm.frameworks.amd.com/whl-multi-arch/onnxruntime-migraphx/onnxruntime_migraphx-1.23.2%2Brocm7.14.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl", "b43ac39c6124b4239d4627d63d66bb5b61d941b4c484b38179aff90b7c4c10ba", "onnxruntime/capi/"),
    ("migraphx_libs.whl", "https://rocm.frameworks.amd.com/whl-multi-arch/migraphx/migraphx_libs-2.16.0%2Brocm7.14.1-py3-none-manylinux_2_28_x86_64.whl", "72c2eb5d80844ff730fc45139e27a578859690a3d2defee6c5fda6c2130aed96", "migraphx_libs/"),
]
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=pathlib.Path, default=ROOT / "build/amd-sdk")
    parser.add_argument("--headers", type=pathlib.Path, default=pathlib.Path("/usr/include/onnxruntime"))
    args = parser.parse_args()
    if not shutil.which("patchelf"):
        parser.error("patchelf is required to make AMD's provider find adjacent MIGraphX libraries")
    api = args.headers / "onnxruntime_c_api.h"
    if not api.is_file() or "#define ORT_API_VERSION 23" not in api.read_text():
        parser.error("ORT 1.23 headers are required (e.g. Ubuntu 26.04 libonnxruntime-dev)")
    prefix = args.prefix.resolve()
    lib = prefix / "lib"
    lib.mkdir(parents=True, exist_ok=True)
    shutil.copytree(args.headers, prefix / "include", dirs_exist_ok=True)
    cache = ROOT / "build/upstream"
    cache.mkdir(parents=True, exist_ok=True)
    for filename, url, digest, source_prefix in PACKAGES:
        wheel = cache / filename
        if not wheel.exists(): urllib.request.urlretrieve(url, wheel)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Checksum mismatch: {wheel}; remove it and retry")
        with zipfile.ZipFile(wheel) as z:
            for item in z.infolist():
                name = pathlib.PurePosixPath(item.filename).name
                if item.filename.startswith(source_prefix) and name.startswith("lib") and ".so" in name:
                    (lib / name).write_bytes(z.read(item))
                elif "license" in item.filename.lower() or "notice" in item.filename.lower():
                    destination = prefix / "share/licenses" / filename / name
                    if not item.is_dir():
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(z.read(item))
    for name in ("libonnxruntime.so", "libonnxruntime.so.1"):
        link = lib / name
        if link.is_symlink() or link.exists(): link.unlink()
        link.symlink_to("libonnxruntime.so.1.23.2")
    subprocess.run(["patchelf", "--set-rpath", "$ORIGIN:/opt/rocm/lib",
                    str(lib / "libonnxruntime_providers_migraphx.so")], check=True)
    print(f"AMD C++ SDK staged at {prefix}")
    print(f"cmake -S . -B build -DONNXRUNTIME_ROOT={prefix}")
if __name__ == "__main__": main()

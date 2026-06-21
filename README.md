# Kimera-VIO Build Notes

This workspace contains a local source build of Kimera-VIO and the requested
source dependencies.  The build was done on Ubuntu 26.04 with GCC 15.2.0,
CMake 4.2.3, OpenCV 4.10.0 from apt, Boost 1.90.0 from apt, and Eigen 3.4.0
from apt.

## Layout

- `src/` - cloned source trees
- `build/` - CMake build trees
- `install/` - local install prefix for source-built libraries and headers

Set this before running binaries that need the locally installed libraries:

```bash
export LD_LIBRARY_PATH="$PWD/install/lib:${LD_LIBRARY_PATH:-}"
```

For downstream CMake projects, use:

```bash
-DCMAKE_PREFIX_PATH="$PWD/install"
```

## Source Trees

| Project | Path | Version used |
| --- | --- | --- |
| [MIT-SPARK/kimera-vio](https://github.com/MIT-SPARK/kimera-vio) | `src/kimera-vio` | latest cloned HEAD `ce8c59b7b273ab5ac29db7e5572e1623760e19c7` |
| [borglab/gtsam](https://github.com/borglab/gtsam) | `src/gtsam` | release/tag `4.2.1`, commit `0a070c2700fcf6fc7b960da8d734bbd02043c89a` |
| [MIT-SPARK/Kimera-RPGO](https://github.com/MIT-SPARK/Kimera-RPGO) | `src/Kimera-RPGO` | latest cloned HEAD `d28b4df0570d642a2bb00e511344ce1110f87519` |
| [dorian3d/DBoW2](https://github.com/dorian3d/DBoW2) | `src/DBoW2` | latest cloned HEAD `3924753db6145f12618e7de09b7e6b258db93c6e` |
| [laurentkneip/opengv](https://github.com/laurentkneip/opengv) | `src/opengv` | latest cloned HEAD `91f4b19c73450833a40e463ad3648aae80b3a7f3` |

## Apt Dependencies

The non-source dependencies were installed through apt with:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  apt-utils \
  cmake \
  build-essential \
  unzip \
  pkg-config \
  libjpeg-dev \
  libpng-dev \
  libtiff-dev \
  libvtk9-dev \
  libgtk-3-dev \
  gfortran \
  libboost-all-dev \
  libtbb-dev \
  libopencv-dev \
  libopencv-contrib-dev \
  libgflags-dev \
  libgoogle-glog-dev \
  libeigen3-dev
```

Top-level apt package versions recorded after installation:

| Package | Version |
| --- | --- |
| `apt-utils` | `3.2.0` |
| `build-essential` | `12.12ubuntu2` |
| `cmake` | `4.2.3-2ubuntu2` |
| `gfortran` | `4:15.2.0-5ubuntu1` |
| `libboost-all-dev` | `1.90.0.1ubuntu3` |
| `libeigen3-dev` | `3.4.0-5` |
| `libgflags-dev` | `2.2.2-3` |
| `libgoogle-glog-dev` | `0.6.0-3` |
| `libgtk-3-dev` | `3.24.52-0ubuntu1` |
| `libjpeg-dev` | `8c-2ubuntu12` |
| `libopencv-contrib-dev` | `4.10.0+dfsg-7ubuntu5` |
| `libopencv-dev` | `4.10.0+dfsg-7ubuntu5` |
| `libpng-dev` | `1.6.57-1` |
| `libtbb-dev` | `2022.3.0-2` |
| `libtiff-dev` | `4.7.0-3ubuntu4` |
| `libvtk9-dev` | `9.5.2+dfsg4-3ubuntu1` |
| `pkg-config` | `2.5.1-4` |
| `unzip` | `6.0-29ubuntu1` |

`libparmetis-dev` and `libatlas-base-dev` were not available from this apt
environment. They were not required for this build because OpenCV was installed
from apt rather than built from source.

## Build Commands

All source-built projects were installed into the local `install/` prefix.

### GTSAM 4.2.1

```bash
cmake -S src/gtsam -B build/gtsam \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DGTSAM_USE_SYSTEM_EIGEN=ON \
  -DGTSAM_POSE3_EXPMAP=ON \
  -DGTSAM_ROT3_EXPMAP=ON \
  -DGTSAM_TANGENT_PREINTEGRATION=OFF \
  -DGTSAM_BUILD_TESTS=OFF \
  -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
  -DGTSAM_BUILD_TIMING_ALWAYS=OFF \
  -DGTSAM_BUILD_PYTHON=OFF \
  -DGTSAM_BUILD_UNSTABLE=ON
cmake --build build/gtsam --parallel 8
cmake --install build/gtsam
```

### OpenGV

```bash
cmake -S src/opengv -B build/opengv \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DBUILD_TESTS=OFF \
  -DBUILD_PYTHON=OFF \
  -DOPENGV_BUILD_WITH_MARCH_NATIVE=OFF
cmake --build build/opengv --parallel 8
cmake --install build/opengv
```

### DBoW2

```bash
cmake -S src/DBoW2 -B build/DBoW2 \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DBUILD_Demo=OFF
cmake --build build/DBoW2 --parallel 8
cmake --install build/DBoW2
```

### Kimera-RPGO

```bash
cmake -S src/Kimera-RPGO -B build/Kimera-RPGO \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_PREFIX_PATH="$PWD/install" \
  -DGTSAM_BUILD_TESTS=OFF
cmake --build build/Kimera-RPGO --parallel 8
cmake --install build/Kimera-RPGO
```

### Kimera-VIO

```bash
cmake -S src/kimera-vio -B build/kimera-vio \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_PREFIX_PATH="$PWD/install" \
  -DKIMERA_BUILD_TESTS=OFF \
  -DKIMERA_DOWNLOAD_VOCABULARY=OFF
cmake --build build/kimera-vio --parallel 8
cmake --install build/kimera-vio
```

The ORB vocabulary download was disabled to keep dependencies under the apt and
requested-source constraints. For loop-closure runtime use, provide an
`ORBvoc.yml` manually or reconfigure Kimera-VIO with
`-DKIMERA_DOWNLOAD_VOCABULARY=ON` if downloading the vocabulary is acceptable.

## Local Source Patches

The requested upstream source trees needed small compatibility patches for this
toolchain:

- `src/opengv/CMakeLists.txt`: added `OPENGV_BUILD_WITH_MARCH_NATIVE` and built
  with it off so OpenGV does not use `-march=native` while GTSAM is built without
  native architecture flags.
- `src/Kimera-RPGO/CMakeLists.txt`: changed the C++ standard from 11 to 14
  because Boost 1.90's Boost.Math headers require C++14.
- `src/kimera-vio/CMakeLists.txt`: added `KIMERA_DOWNLOAD_VOCABULARY` so the
  Dropbox vocabulary download can be disabled during configure.
- `src/kimera-vio/src/frontend/RgbdCamera.cpp`: added the OpenCV viz header
  needed for `cv::viz::Color`.
- `src/kimera-vio/include/kimera-vio/mesh/MeshOptimization.h`: added the OpenCV
  viz header needed for `cv::viz::Viz3d`.
- `src/kimera-vio/include/kimera-vio/utils/UtilsNumerical.h`: added standard
  library includes required by newer compilers.

## Verification

The source builds completed and installed these primary artifacts:

- `install/lib/libgtsam.so`
- `install/lib/libgtsam_unstable.so`
- `install/lib/libopengv.a`
- `install/lib/libDBoW2.so`
- `install/lib/libKimeraRPGO.so`
- `install/lib/libkimera_vio.so`
- `build/kimera-vio/stereoVIOEuroc`

Smoke checks run:

```bash
env LD_LIBRARY_PATH="$PWD/install/lib" ldd build/kimera-vio/stereoVIOEuroc
env LD_LIBRARY_PATH="$PWD/install/lib" ./build/kimera-vio/stereoVIOEuroc --help
```

`ldd` resolves the local Kimera, GTSAM, Kimera-RPGO, and DBoW2 libraries from
`install/lib`. The `--help` command loads the executable and prints the gflags
help text, then exits with gflags' normal nonzero help status. Project test
suites were not run; GTSAM tests and Kimera-VIO tests were disabled in the
build configuration.

# Kimera-VIO Build Notes

This workspace contains a local source build of Kimera-VIO and the requested
source dependencies.  The build was done on Ubuntu 26.04 with GCC 15.2.0,
CMake 4.2.3, OpenCV 4.10.0 from apt, Boost 1.90.0 from apt, and Eigen 3.4.0
from apt.

## Layout

- `src/` - cloned source trees
- `build/` - CMake build trees
- `install/` - local install prefix for source-built libraries, headers, and
  runtime assets
- `install/bin/stereoVIOEuroc` - installed EuRoC stereo VIO executable
- `install/params/` - installed Kimera-VIO parameter files
- `install/datasets/Euroc/V1_01_easy` - target location for the downloaded and
  yamelized EuRoC example dataset

The installed `install/bin/stereoVIOEuroc` executable has an install RPATH that
points at `install/lib`, so it can be run directly. Its default asset paths are
also resolved relative to the executable location:

| Flag | Default path |
| --- | --- |
| `--params_folder_path` | `install/params/Euroc` |
| `--vocabulary_path` | `install/vocabulary/ORBvoc.yml` |
| `--dataset_path` | `install/datasets/Euroc/V1_01_easy` |

```bash
./install/bin/stereoVIOEuroc --help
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
  imagemagick \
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
  libeigen3-dev \
  qtbase5-dev \
  libqt5opengl5-dev \
  libogre-1.12-dev
```

Top-level apt package versions recorded after installation:

| Package | Version |
| --- | --- |
| `apt-utils` | `3.2.0` |
| `build-essential` | `12.12ubuntu2` |
| `cmake` | `4.2.3-2ubuntu2` |
| `gfortran` | `4:15.2.0-5ubuntu1` |
| `imagemagick` | `8:7.1.2.18+dfsg1-1` |
| `libboost-all-dev` | `1.90.0.1ubuntu3` |
| `libeigen3-dev` | `3.4.0-5` |
| `libgflags-dev` | `2.2.2-3` |
| `libgoogle-glog-dev` | `0.6.0-3` |
| `libgtk-3-dev` | `3.24.52-0ubuntu1` |
| `libjpeg-dev` | `8c-2ubuntu12` |
| `libopencv-contrib-dev` | `4.10.0+dfsg-7ubuntu5` |
| `libopencv-dev` | `4.10.0+dfsg-7ubuntu5` |
| `libogre-1.12-dev` | `1.12.10+dfsg2-9` |
| `libpng-dev` | `1.6.57-1` |
| `libqt5opengl5-dev` | `5.15.18+dfsg-1ubuntu1` |
| `libtbb-dev` | `2022.3.0-2` |
| `libtiff-dev` | `4.7.0-3ubuntu4` |
| `libvtk9-dev` | `9.5.2+dfsg4-3ubuntu1` |
| `qtbase5-dev` | `5.15.18+dfsg-1ubuntu1` |
| `pkg-config` | `2.5.1-4` |
| `unzip` | `6.0-29ubuntu1` |

`libparmetis-dev` and `libatlas-base-dev` were not available from this apt
environment. They were not required for this build because OpenCV was installed
from apt rather than built from source.

## Build Commands

The top-level CMake build drives every source dependency and installs artifacts
into the local `install/` prefix. Only build type and per-project parallelism
are intended to be set here:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DKIMERA_BUILD_PARALLEL=8
cmake --build build
```

The project-specific commands below are the commands driven by the top-level
build.

### GTSAM 4.2.1

```bash
cmake -S src/gtsam -B build/gtsam \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DCMAKE_BUILD_TYPE=Release \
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
  -DBUILD_Demo=OFF
cmake --build build/DBoW2 --parallel 8
cmake --install build/DBoW2
```

### Kimera-RPGO

```bash
cmake -S src/Kimera-RPGO -B build/Kimera-RPGO \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DCMAKE_BUILD_TYPE=Release \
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
  -DCMAKE_PREFIX_PATH="$PWD/install" \
  -DKIMERA_BUILD_TESTS=OFF \
  -DKIMERA_DOWNLOAD_VOCABULARY=OFF
cmake --build build/kimera-vio --parallel 8
cmake --install build/kimera-vio
```

The top-level build installs Kimera-VIO runtime assets into `install/`: the
`params/` tree is copied from `src/kimera-vio/params`, and the EuRoC Vicon Room
1 bundle is downloaded from ETH Research Collection, verified, and extracted so
`V1_01_easy` lands at `install/datasets/Euroc/V1_01_easy`. The extracted
dataset is yamelized by the `kimera_runtime_assets` target. The ORB vocabulary
download was disabled to keep Kimera-VIO's own configure step offline, so
`install/vocabulary/ORBvoc.yml` is only copied if that file already exists in
`src/kimera-vio/vocabulary`.

## Running stereoVIOEuroc

After the top-level build has completed, the installed executable can be run
directly from this workspace. It opens the `MinimalRvizDisplay` Ogre viewer,
loads the installed EuRoC flagfiles automatically, and runs against the
installed `V1_01_easy` dataset:

```bash
./install/bin/stereoVIOEuroc --logtostderr=1 --log_prefix=0
```

That command uses the installed defaults:

- `--params_folder_path=install/params/Euroc`
- `--dataset_path=install/datasets/Euroc/V1_01_easy`
- `--vocabulary_path=install/vocabulary/ORBvoc.yml`

The viewer selection is in `install/params/Euroc/PipelineParams.yaml`:

```yaml
display_type: 2
```

`display_type: 2` selects `MinimalRvizDisplay`, a non-ROS Ogre backend inspired
by the RViz mesh display style. It renders the camera trajectory, current camera
frustum and pose axes, green landmark cloud, grayscale textured mesh with dark
wireframe, `z=0` grid plane, origin axes, and a lower-right camera inset with the
green 2D mesh wireframe overlaid on the camera image. If any `--flagfile` is
passed explicitly, the executable does not auto-load the installed EuRoC
flagfiles; pass the flagfiles you want in that case.

For a bounded smoke run with the same visualization path:

```bash
./install/bin/stereoVIOEuroc --logtostderr=1 --log_prefix=0 --final_k=120
```

For a headless run without any visualization window:

```bash
./install/bin/stereoVIOEuroc \
  --visualize=0 \
  --visualize_feature_tracks=0 \
  --visualize_frontend_images=0 \
  --save_frontend_images=0 \
  --use_lcd=0 \
  --logtostderr=1 \
  --log_prefix=0
```

To run a different EuRoC dataset or parameter set, override the paths:

```bash
./install/bin/stereoVIOEuroc \
  --dataset_path=/path/to/V1_02_medium \
  --params_folder_path="$PWD/install/params/Euroc" \
  --use_lcd=0
```

## Verification

The source builds completed and installed these primary artifacts:

- `install/lib/libgtsam.so`
- `install/lib/libgtsam_unstable.so`
- `install/lib/libopengv.a`
- `install/lib/libDBoW2.so`
- `install/lib/libKimeraRPGO.so`
- `install/lib/libkimera_vio.so`
- `install/bin/stereoVIOEuroc`
- `install/params/Euroc/PipelineParams.yaml`
- `install/datasets/Euroc/V1_01_easy/mav0/imu0/data.csv`

Smoke checks run:

```bash
ldd install/bin/stereoVIOEuroc
readelf -d install/bin/stereoVIOEuroc | grep -E 'RPATH|RUNPATH'
./install/bin/stereoVIOEuroc --help
xvfb-run -a ./install/bin/stereoVIOEuroc \
  --logtostderr=1 --log_prefix=0 --final_k=120
xvfb-run -a ./install/bin/stereoVIOEuroc \
  --logtostderr=1 --log_prefix=0 --final_k=900
```

`ldd` resolves the local Kimera, GTSAM, Kimera-RPGO, and DBoW2 libraries from
`install/lib`. The installed executable has `RUNPATH` set to
`$ORIGIN:$ORIGIN/../lib`, so no `LD_LIBRARY_PATH` is required. The `--help`
command loads the executable and prints the gflags help text, then exits with
gflags' normal nonzero help status. Running the executable without arguments
loads `install/params/Euroc` and expects
`install/datasets/Euroc/V1_01_easy`. The bounded `stereoVIOEuroc` smoke runs
completed successfully under Xvfb with the `MinimalRvizDisplay` Ogre backend.
Project test suites were not run; GTSAM tests and Kimera-VIO tests were
disabled in the build configuration.

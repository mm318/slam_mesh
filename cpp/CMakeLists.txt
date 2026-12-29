cmake_minimum_required(VERSION 3.20)

project(slam_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The companion C++20 reconstruction pipeline, a submodule. README.md builds the
# parts used here in its own ignored folders; its sources compile unmodified.
set(SLAM_MESH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../slam_mesh" CACHE PATH "Companion pipeline checkout")
option(WITH_SLAM "Build Basalt tracking and neural depth in addition to the TSDF volume" ON)
get_filename_component(SLAM_MESH_ROOT "${SLAM_MESH_ROOT}" ABSOLUTE)
set(VDBFUSION_SOURCE_DIR "${SLAM_MESH_ROOT}/build/upstream/vdbfusion" CACHE PATH "Pinned VDBFusion sources")

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)
find_package(Eigen3 REQUIRED)

list(APPEND CMAKE_MODULE_PATH "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/cmake/OpenVDB" "/usr/lib/cmake/OpenVDB")
find_package(OpenVDB REQUIRED)

set(USE_SYSTEM_EIGEN3 ON)
set(USE_SYSTEM_OPENVDB ON)
add_subdirectory("${VDBFUSION_SOURCE_DIR}/src/vdbfusion/vdbfusion" "${CMAKE_CURRENT_BINARY_DIR}/vdbfusion")

pybind11_add_module(_slam_bridge tsdf_volume.cpp module.cpp)
target_link_libraries(_slam_bridge PRIVATE Eigen3::Eigen VDBFusion::vdbfusion)

if(WITH_SLAM)
  find_package(Threads REQUIRED)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc)
  find_package(yaml-cpp REQUIRED)
  find_package(Basalt REQUIRED PATHS "${SLAM_MESH_ROOT}/install/lib/cmake/Basalt" NO_DEFAULT_PATH)

  # Only AMD's distribution provides the MIGraphX execution provider.
  set(ONNXRUNTIME_ROOT "${SLAM_MESH_ROOT}/build/amd-sdk" CACHE PATH "MIGraphX-enabled ONNX Runtime")
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" PATH_SUFFIXES onnxruntime NO_DEFAULT_PATH REQUIRED)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

  set(RUNTIME_DIR "${SLAM_MESH_ROOT}/src/runtime")
  target_sources(_slam_bridge PRIVATE slam_session.cpp "${RUNTIME_DIR}/Config.cpp" "${RUNTIME_DIR}/Depth.cpp" "${RUNTIME_DIR}/BasaltTracker.cpp")
  target_include_directories(_slam_bridge PRIVATE "${RUNTIME_DIR}" "${ONNXRUNTIME_INCLUDE_DIR}" ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(_slam_bridge PRIVATE yaml-cpp opencv_core opencv_imgproc "${ONNXRUNTIME_LIBRARY}" basalt::basalt Threads::Threads)
  target_compile_definitions(_slam_bridge PRIVATE WITH_SLAM=1)
  set_target_properties(_slam_bridge PROPERTIES BUILD_RPATH "${SLAM_MESH_ROOT}/install/lib;${ONNXRUNTIME_ROOT}/lib")
endif()

# The package loads the module from its own directory.
set_target_properties(_slam_bridge PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../src/adapters")

cmake_minimum_required(VERSION 3.18)

project(stereo_mesh_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(OpenGL_GL_PREFERENCE GLVND)

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(yaml-cpp REQUIRED)
find_package(Basalt REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(OGRE REQUIRED IMPORTED_TARGET OGRE)
pkg_check_modules(GLOG REQUIRED IMPORTED_TARGET libglog)
pkg_get_variable(OGRE_PLUGIN_DIR OGRE plugindir)
find_package(gflags REQUIRED)
find_package(X11 QUIET)

# AMD's C++ distribution can be selected with -DONNXRUNTIME_ROOT=... .
if(ONNXRUNTIME_ROOT)
  # A switch from a CPU SDK to an AMD SDK must not reuse cached library paths.
  unset(ONNXRUNTIME_INCLUDE_DIR CACHE)
  unset(ONNXRUNTIME_LIBRARY CACHE)
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" PATH_SUFFIXES onnxruntime NO_DEFAULT_PATH)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
else()
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime)
endif()

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "ONNX Runtime C++ headers/library missing; set ONNXRUNTIME_ROOT to a MIGraphX-enabled distribution")
endif()

add_library(onnxruntime_external UNKNOWN IMPORTED)
set_target_properties(onnxruntime_external PROPERTIES IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}" INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")

list(APPEND CMAKE_MODULE_PATH "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/cmake/OpenVDB" "/usr/lib/cmake/OpenVDB" "${CMAKE_INSTALL_PREFIX}/lib/cmake/OpenVDB")
find_package(OpenVDB REQUIRED)

# Build the pinned C++ mapper only; do not download Open3D or Python bindings.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(USE_SYSTEM_EIGEN3 ON)
set(USE_SYSTEM_OPENVDB ON)
add_subdirectory("${VDBFUSION_SOURCE_DIR}/src/vdbfusion/vdbfusion" "${CMAKE_CURRENT_BINARY_DIR}/vdbfusion")

add_library(stereo_mesh_core STATIC Config.cpp Depth.cpp Pipeline.cpp BasaltTracker.cpp)
target_include_directories(stereo_mesh_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(stereo_mesh_core PUBLIC Eigen3::Eigen yaml-cpp opencv_core opencv_imgproc opencv_imgcodecs onnxruntime_external basalt::basalt VDBFusion::vdbfusion PkgConfig::GLOG Threads::Threads)

add_library(ogre_viewer STATIC viewer/OgreViewer.cpp)
target_include_directories(ogre_viewer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ogre_viewer PUBLIC PkgConfig::OGRE OgreBites opencv_core opencv_imgproc PkgConfig::GLOG)
target_compile_definitions(ogre_viewer PRIVATE SLAM_MESH_OGRE_PLUGIN_DIR="${OGRE_PLUGIN_DIR}")
if(X11_FOUND)
  target_link_libraries(ogre_viewer PRIVATE ${X11_LIBRARIES})
  target_include_directories(ogre_viewer PRIVATE ${X11_INCLUDE_DIR})
  target_compile_definitions(ogre_viewer PRIVATE SLAM_MESH_HAVE_X11=1)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/Habitat.cmake")

add_executable(stereoMeshHabitatViewer HabitatViewer.cpp HabitatStaticPlugins.cpp)
target_include_directories(stereoMeshHabitatViewer PRIVATE ${HABITAT_SIM_INCLUDE_DIRS})
target_compile_definitions(stereoMeshHabitatViewer PRIVATE BT_DISABLE_CONVEX_CONCAVE_EARLY_OUT=1 BT_ENABLE_PROFILE=1 BASISD_SUPPORT_BC7_MODE6_OPAQUE_ONLY=0 BASISD_SUPPORT_ATC=0 BASISD_SUPPORT_FXT1=0 BASISD_SUPPORT_PVRTC2=0)
target_link_libraries(stereoMeshHabitatViewer PRIVATE stereo_mesh_core ogre_viewer gflags ${HABITAT_SIM_LINK_LIBS})
set_target_properties(stereoMeshHabitatViewer PROPERTIES INSTALL_RPATH "$ORIGIN/../lib;${CMAKE_INSTALL_PREFIX}/lib")

install(TARGETS stereoMeshHabitatViewer RUNTIME DESTINATION bin)
if(ONNXRUNTIME_ROOT)
  install(DIRECTORY "${ONNXRUNTIME_ROOT}/lib/" DESTINATION lib FILES_MATCHING PATTERN "*.so*")
  install(DIRECTORY "${ONNXRUNTIME_ROOT}/share/licenses/" DESTINATION share/licenses/amd-runtime OPTIONAL)
endif()

include(CTest)

if(BUILD_TESTING)
  add_executable(pipeline_checks ../../tests/pipeline_checks.cpp)
  target_link_libraries(pipeline_checks PRIVATE stereo_mesh_core)
  add_test(NAME pipeline_checks COMMAND pipeline_checks)

  add_executable(tracking_display_checks ../../tests/tracking_display_checks.cpp)
  target_link_libraries(tracking_display_checks PRIVATE stereo_mesh_core)
  add_test(NAME tracking_display_checks COMMAND tracking_display_checks)
  set_tests_properties(tracking_display_checks PROPERTIES TIMEOUT 90)

  add_executable(depth_probe DepthProbe.cpp)
  target_link_libraries(depth_probe PRIVATE stereo_mesh_core)

  add_executable(scene_motion_checks ../../tests/scene_motion_checks.cpp)
  target_include_directories(scene_motion_checks PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${HABITAT_SIM_INCLUDE_DIRS})
  target_link_libraries(scene_motion_checks PRIVATE
    "${HABITAT_SIM_LIB_DIR}/libBulletCollision.a"
    "${HABITAT_SIM_LIB_DIR}/libLinearMath.a"
    "${HABITAT_SIM_LIB_DIR}/libMagnum.a"
    "${HABITAT_SIM_LIB_DIR}/libCorradeUtility.a")
  add_test(NAME scene_motion_checks COMMAND scene_motion_checks)
endif()

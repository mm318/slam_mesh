cmake_minimum_required(VERSION 3.18)

project(stereo_mesh_stack LANGUAGES NONE)

include(ExternalProject)
include(CTest)

set(CMAKE_POLICY_DEFAULT_CMP0072 NEW)

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT OR CMAKE_INSTALL_PREFIX STREQUAL "/usr/local")
  set(CMAKE_INSTALL_PREFIX "${CMAKE_SOURCE_DIR}/install" CACHE PATH "Local runtime prefix" FORCE)
endif()

set(ONNXRUNTIME_ROOT "" CACHE PATH "MIGraphX-enabled ONNX Runtime C++ distribution")
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")

set(_prefix "${CMAKE_INSTALL_PREFIX}")
set(_upstream "${CMAKE_BINARY_DIR}/upstream")

set(_common
  "-DCMAKE_INSTALL_PREFIX=${_prefix}"
  "-DCMAKE_PREFIX_PATH=${_prefix}"
  "-DCMAKE_INSTALL_LIBDIR=lib"
  "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
  "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
  "-DCMAKE_INSTALL_RPATH=${_prefix}/lib"
  "-DCMAKE_POLICY_DEFAULT_CMP0072=NEW"
)

function(stack_project name)
  cmake_parse_arguments(ARG "" "SOURCE;REPOSITORY;REVISION;PATCH" "DEPENDS;ARGS" ${ARGN})

  if(ARG_REPOSITORY)
    set(_download
      GIT_REPOSITORY "${ARG_REPOSITORY}"
      GIT_TAG "${ARG_REVISION}"
      UPDATE_DISCONNECTED TRUE
    )
  else()
    set(_download DOWNLOAD_COMMAND "" UPDATE_COMMAND "")
  endif()

  if(ARG_PATCH)
    set(_patch
      PATCH_COMMAND ${CMAKE_COMMAND}
        "-DSOURCE_DIR=<SOURCE_DIR>"
        -P "${ARG_PATCH}"
    )
  else()
    set(_patch PATCH_COMMAND "")
  endif()

  ExternalProject_Add(${name}
    SOURCE_DIR "${ARG_SOURCE}"
    BINARY_DIR "${CMAKE_BINARY_DIR}/${name}"
    ${_download}
    ${_patch}
    CMAKE_ARGS ${_common} ${ARG_ARGS}
    INSTALL_COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR>
    BUILD_ALWAYS TRUE
    DEPENDS ${ARG_DEPENDS}
    USES_TERMINAL_DOWNLOAD TRUE
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    USES_TERMINAL_INSTALL TRUE
  )
endfunction()

stack_project(g2o_ep
  SOURCE "${_upstream}/g2o"
  REPOSITORY https://github.com/RainerKuemmerle/g2o.git
  REVISION fd65627348213d56866b24c0b7d054bcf105f0a5
  ARGS
    -DG2O_BUILD_APPS=OFF
    -DG2O_BUILD_EXAMPLES=OFF
    -DG2O_BUILD_SLAM2D_TYPES=OFF
    -DG2O_BUILD_SLAM3D_ADDON_TYPES=OFF
    -DG2O_BUILD_ICP_TYPES=OFF
    -DG2O_USE_OPENGL=OFF
    -DG2O_USE_CHOLMOD=OFF
    -DBUILD_UNITTESTS=OFF
    -DBUILD_WITH_MARCH_NATIVE=OFF
)

stack_project(stella_ep
  SOURCE "${_upstream}/stella_vslam"
  REPOSITORY https://github.com/stella-cv/stella_vslam.git
  REVISION e445b5452535e781fdf6777ec33a06f5f8f5e416
  DEPENDS g2o_ep
  PATCH "${CMAKE_SOURCE_DIR}/cmake/PatchStella.cmake"
  ARGS
    -DUSE_GTSAM=OFF
    -DBOW_FRAMEWORK=FBoW
    -DUSE_CUDA_EFFICIENT_DESCRIPTORS=OFF
    -DUSE_ARUCO=OFF
    -DBUILD_TESTS=OFF
    -DBUILD_WITH_MARCH_NATIVE=OFF
)

ExternalProject_Add(vdbfusion_source
  SOURCE_DIR "${_upstream}/vdbfusion"
  GIT_REPOSITORY https://github.com/PRBonn/vdbfusion.git
  GIT_TAG 1b22ae8d38db2faab00e9036bef497ddd5f3e377
  UPDATE_DISCONNECTED TRUE
  CONFIGURE_COMMAND ""
  BUILD_COMMAND ""
  INSTALL_COMMAND ""
)

stack_project(habitat_ep
  SOURCE "${CMAKE_SOURCE_DIR}/src/habitat-sim"
  ARGS
    "-DHABITAT_RUNTIME_DATA_DIR=${CMAKE_SOURCE_DIR}/assets/habitat-sim/data"
    -DCMAKE_BUILD_TYPE=RelWithDebInfo
    -DBUILD_ASSIMP_SUPPORT=OFF
    -DBUILD_PYTHON_BINDINGS=OFF
    -DBUILD_GUI_VIEWERS=OFF
    -DBUILD_STEREO_MESH_SUPPORT=ON
    -DBUILD_WITH_CUDA=OFF
    -DUSE_SYSTEM_OPENEXR=ON
)

stack_project(runtime_ep
  SOURCE "${CMAKE_SOURCE_DIR}/src/runtime"
  DEPENDS stella_ep habitat_ep vdbfusion_source
  ARGS
    "-DHABITAT_SIM_BUILD_DIR=${CMAKE_BINARY_DIR}/habitat_ep"
    "-DVDBFUSION_SOURCE_DIR=${_upstream}/vdbfusion"
    "-DONNXRUNTIME_ROOT=${ONNXRUNTIME_ROOT}"
    "-DBUILD_TESTING=${BUILD_TESTING}"
)

add_custom_target(runtime_assets ALL
  COMMAND ${CMAKE_COMMAND} "-DINSTALL_PREFIX=${_prefix}"
    "-DRUNTIME_PARAMS_DIR=${CMAKE_SOURCE_DIR}/params/habitat-sim"
    "-DHABITAT_RUNTIME_ROOT=${CMAKE_SOURCE_DIR}/assets/habitat-sim"
    -P "${CMAKE_SOURCE_DIR}/cmake/InstallRuntimeAssets.cmake"
  VERBATIM
)

if(BUILD_TESTING)
  add_test(NAME pipeline_checks COMMAND "${CMAKE_BINARY_DIR}/runtime_ep/pipeline_checks")
  add_test(NAME tracking_display_checks
    COMMAND "${CMAKE_BINARY_DIR}/runtime_ep/tracking_display_checks" "${_prefix}/models/orb_vocab.fbow")
  set_tests_properties(tracking_display_checks PROPERTIES TIMEOUT 90)
  add_test(NAME scene_motion_checks COMMAND "${CMAKE_BINARY_DIR}/runtime_ep/scene_motion_checks")
endif()

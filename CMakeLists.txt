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
      GIT_SUBMODULES ""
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

# Basalt's VIO core only: no upstream GUI, ROS bags, or offline mapper tools.
function(stack_source name repository revision)
  ExternalProject_Add(${name}_source
    SOURCE_DIR "${_upstream}/${name}"
    GIT_REPOSITORY "${repository}"
    GIT_TAG "${revision}"
    GIT_SUBMODULES ""
    UPDATE_DISCONNECTED TRUE
    CONFIGURE_COMMAND "" BUILD_COMMAND "" INSTALL_COMMAND "")
endfunction()

stack_source(basalt https://gitlab.com/VladyslavUsenko/basalt.git
  0f3b2b52c807f70ff4e2973ce253c73329eea7bc)

stack_source(basalt-headers https://gitlab.com/VladyslavUsenko/basalt-headers.git
  b7f915b195c87c8373bf93f97a0710bcdaffd718)

stack_source(sophus https://github.com/strasdat/Sophus.git
  de0f8d3d92bf776271e16de56d1803940ebccab9)

stack_source(cereal https://github.com/USCiLab/cereal.git
  ebef1e929807629befafbb2918ea1a08c7194554)

stack_source(magic_enum https://github.com/Neargye/magic_enum.git
  e046b69a3736d314fad813e159b1c192eaef92cd)

stack_project(opengv_ep
  SOURCE "${_upstream}/opengv"
  REPOSITORY https://github.com/laurentkneip/opengv.git
  REVISION 91f4b19c73450833a40e463ad3648aae80b3a7f3
  ARGS -DBUILD_TESTS=OFF -DBUILD_PYTHON=OFF -DBUILD_SHARED_LIBS=OFF)

stack_project(basalt_ep
  SOURCE "${CMAKE_SOURCE_DIR}/cmake/basalt"
  DEPENDS basalt_source basalt-headers_source sophus_source cereal_source magic_enum_source opengv_ep
  ARGS "-DUPSTREAM_ROOT=${_upstream}")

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
  DEPENDS basalt_ep habitat_ep vdbfusion_source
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
    COMMAND "${CMAKE_BINARY_DIR}/runtime_ep/tracking_display_checks")
  set_tests_properties(tracking_display_checks PROPERTIES TIMEOUT 90)

  add_test(NAME scene_motion_checks COMMAND "${CMAKE_BINARY_DIR}/runtime_ep/scene_motion_checks")
endif()

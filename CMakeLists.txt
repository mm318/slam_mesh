cmake_minimum_required(VERSION 3.10)

if(POLICY CMP0072)
  cmake_policy(SET CMP0072 NEW)
endif()

set(CMAKE_POLICY_DEFAULT_CMP0072 NEW)
set(OpenGL_GL_PREFERENCE GLVND CACHE STRING
  "Prefer GLVND over legacy OpenGL libraries" FORCE)

project(kimera_vio_stack LANGUAGES NONE)

include(ExternalProject)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
  Release Debug RelWithDebInfo MinSizeRel)

set(KIMERA_BUILD_PARALLEL "8" CACHE STRING "Parallel jobs for each source build")
if(NOT KIMERA_BUILD_PARALLEL MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "KIMERA_BUILD_PARALLEL must be a positive integer")
endif()

set(_stack_install_prefix "${CMAKE_SOURCE_DIR}/install")
set(CMAKE_INSTALL_PREFIX "${_stack_install_prefix}" CACHE PATH
  "Local install prefix for the Kimera-VIO stack" FORCE)
set(_habitat_source_dir "${CMAKE_SOURCE_DIR}/src/habitat-sim")
set(_habitat_runtime_root "${CMAKE_SOURCE_DIR}/assets/habitat-sim")
set(_habitat_runtime_data_dir "${_habitat_runtime_root}/data")
set(_kimera_runtime_params_dir "${CMAKE_SOURCE_DIR}/params/habitat-sim")

set(_stack_rpath "$ORIGIN|$ORIGIN/../lib")
set(_stack_common_cmake_args
  "-DCMAKE_INSTALL_PREFIX=${_stack_install_prefix}"
  "-DCMAKE_PREFIX_PATH=${_stack_install_prefix}"
  "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
  "-DCMAKE_INSTALL_RPATH:STRING=${_stack_rpath}"
  "-DCMAKE_SKIP_INSTALL_RPATH=OFF"
  "-DCMAKE_POLICY_DEFAULT_CMP0072=${CMAKE_POLICY_DEFAULT_CMP0072}"
)

add_custom_target(kimera_runtime_assets
  COMMAND
    ${CMAKE_COMMAND}
      "-DINSTALL_PREFIX=${_stack_install_prefix}"
      "-DKIMERA_VIO_SOURCE_DIR=${CMAKE_SOURCE_DIR}/src/kimera-vio"
      "-DKIMERA_RUNTIME_PARAMS_DIR=${_kimera_runtime_params_dir}"
      "-DHABITAT_RUNTIME_ROOT=${_habitat_runtime_root}"
      -P "${CMAKE_SOURCE_DIR}/cmake/InstallKimeraRuntimeAssets.cmake"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/cmake/InstallKimeraRuntimeAssets.cmake"
  COMMENT "Installing Kimera-VIO runtime assets"
  VERBATIM
  USES_TERMINAL
)

function(add_stack_project target source_dir binary_dir)
  cmake_parse_arguments(ARG "" "" "DEPENDS;CMAKE_ARGS" ${ARGN})

  ExternalProject_Add(${target}
    EXCLUDE_FROM_ALL TRUE
    SOURCE_DIR "${source_dir}"
    BINARY_DIR "${binary_dir}"
    DOWNLOAD_COMMAND ""
    UPDATE_COMMAND ""
    LIST_SEPARATOR "|"
    CMAKE_ARGS
      ${_stack_common_cmake_args}
      ${ARG_CMAKE_ARGS}
    BUILD_COMMAND
      ${CMAKE_COMMAND} --build <BINARY_DIR> --parallel ${KIMERA_BUILD_PARALLEL}
    INSTALL_COMMAND
      ${CMAKE_COMMAND} --install <BINARY_DIR>
    BUILD_ALWAYS TRUE
    DEPENDS
      ${ARG_DEPENDS}
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    USES_TERMINAL_INSTALL TRUE
  )
endfunction()

add_stack_project(gtsam_ep
  "${CMAKE_SOURCE_DIR}/src/gtsam"
  "${CMAKE_BINARY_DIR}/gtsam"
  CMAKE_ARGS
    "-DGTSAM_POSE3_EXPMAP=ON"
    "-DGTSAM_ROT3_EXPMAP=ON"
    "-DGTSAM_TANGENT_PREINTEGRATION=OFF"
    "-DGTSAM_BUILD_TESTS=OFF"
    "-DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF"
    "-DGTSAM_BUILD_TIMING_ALWAYS=OFF"
    "-DGTSAM_BUILD_PYTHON=OFF"
    "-DGTSAM_BUILD_UNSTABLE=ON"
)

add_stack_project(opengv_ep
  "${CMAKE_SOURCE_DIR}/src/opengv"
  "${CMAKE_BINARY_DIR}/opengv"
  DEPENDS
    gtsam_ep
  CMAKE_ARGS
    "-DBUILD_TESTS=OFF"
    "-DBUILD_PYTHON=OFF"
    "-DOPENGV_BUILD_WITH_MARCH_NATIVE=OFF"
)

add_stack_project(dbow2_ep
  "${CMAKE_SOURCE_DIR}/src/DBoW2"
  "${CMAKE_BINARY_DIR}/DBoW2"
  DEPENDS
    opengv_ep
  CMAKE_ARGS
    "-DBUILD_Demo=OFF"
)

add_stack_project(kimera_rpgo_ep
  "${CMAKE_SOURCE_DIR}/src/Kimera-RPGO"
  "${CMAKE_BINARY_DIR}/Kimera-RPGO"
  DEPENDS
    dbow2_ep
  CMAKE_ARGS
    "-DGTSAM_BUILD_TESTS=OFF"
)

add_stack_project(habitat_sim_ep
  "${_habitat_source_dir}"
  "${CMAKE_BINARY_DIR}/habitat-sim"
  CMAKE_ARGS
    "-DCMAKE_BUILD_TYPE=RelWithDebInfo"
    "-DOpenGL_GL_PREFERENCE=${OpenGL_GL_PREFERENCE}"
    "-DHABITAT_RUNTIME_DATA_DIR=${_habitat_runtime_data_dir}"
    "-DBUILD_ASSIMP_SUPPORT=OFF"
    "-DBUILD_PYTHON_BINDINGS=OFF"
    "-DBUILD_GUI_VIEWERS=OFF"
    "-DBUILD_KIMERA_VIEWER_SUPPORT=ON"
    "-DUSE_SYSTEM_OPENEXR=ON"
)

add_stack_project(kimera_vio_ep
  "${CMAKE_SOURCE_DIR}/src/kimera-vio"
  "${CMAKE_BINARY_DIR}/kimera-vio"
  DEPENDS
    kimera_rpgo_ep
    habitat_sim_ep
  CMAKE_ARGS
    "-DKIMERA_BUILD_TESTS=OFF"
    "-DKIMERA_DOWNLOAD_VOCABULARY=OFF"
    "-DKIMERA_BUILD_LEGACY_EXAMPLES=OFF"
    "-DHABITAT_SIM_ROOT=${_habitat_source_dir}"
    "-DHABITAT_SIM_BUILD_DIR=${CMAKE_BINARY_DIR}/habitat-sim"
    "-DHABITAT_SIM_LIB_DIR=${CMAKE_BINARY_DIR}/habitat-sim/RelWithDebInfo/lib"
)

add_custom_target(kimera-vio-stack ALL
  DEPENDS
    kimera_vio_ep
    kimera_runtime_assets)

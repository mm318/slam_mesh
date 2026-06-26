foreach(required_var INSTALL_PREFIX KIMERA_VIO_SOURCE_DIR HABITAT_SIM_SOURCE_DIR)
  if(NOT DEFINED ${required_var} OR "${${required_var}}" STREQUAL "")
    message(FATAL_ERROR "${required_var} is required")
  endif()
endforeach()

set(habitat_install_root "${INSTALL_PREFIX}/habitat-sim")
set(habitat_scene_source_dir
  "${HABITAT_SIM_SOURCE_DIR}/data/scene_datasets/habitat-test-scenes")
set(habitat_scene_install_dir
  "${habitat_install_root}/data/scene_datasets/habitat-test-scenes")
set(habitat_tools_source_dir "${HABITAT_SIM_SOURCE_DIR}/tools")
set(habitat_tools_install_dir "${habitat_install_root}/tools")
set(installed_shared_params
  "${INSTALL_PREFIX}/params/HabitatA2/SharedParams.yaml")

function(run_checked)
  execute_process(COMMAND ${ARGV} RESULT_VARIABLE command_result)
  if(NOT command_result EQUAL 0)
    message(FATAL_ERROR "Command failed with exit code ${command_result}: ${ARGV}")
  endif()
endfunction()

message(STATUS "Installing Habitat viewer params to ${INSTALL_PREFIX}/params/HabitatA2")
run_checked("${CMAKE_COMMAND}" -E make_directory "${INSTALL_PREFIX}/params")
file(REMOVE_RECURSE "${INSTALL_PREFIX}/params/HabitatA2")
run_checked(
  "${CMAKE_COMMAND}" -E copy_directory
  "${KIMERA_VIO_SOURCE_DIR}/params/HabitatA2"
  "${INSTALL_PREFIX}/params/HabitatA2")

if(EXISTS "${KIMERA_VIO_SOURCE_DIR}/vocabulary/ORBvoc.yml")
  message(STATUS "Installing Kimera-VIO ORB vocabulary to ${INSTALL_PREFIX}/vocabulary")
  run_checked("${CMAKE_COMMAND}" -E make_directory "${INSTALL_PREFIX}/vocabulary")
  run_checked(
    "${CMAKE_COMMAND}" -E copy
    "${KIMERA_VIO_SOURCE_DIR}/vocabulary/ORBvoc.yml"
    "${INSTALL_PREFIX}/vocabulary/ORBvoc.yml")
endif()

message(STATUS "Installing Habitat runtime assets to ${habitat_install_root}")
run_checked("${CMAKE_COMMAND}" -E make_directory "${habitat_install_root}")
run_checked("${CMAKE_COMMAND}" -E make_directory "${habitat_install_root}/data")
file(REMOVE_RECURSE "${habitat_install_root}/data/pbr")
file(REMOVE "${habitat_install_root}/data/default.pbr_config.json")
file(REMOVE "${habitat_install_root}/data/default.physics_config.json")
run_checked(
  "${CMAKE_COMMAND}" -E copy
  "${HABITAT_SIM_SOURCE_DIR}/data/default.pbr_config.json"
  "${habitat_install_root}/data/default.pbr_config.json")
run_checked(
  "${CMAKE_COMMAND}" -E copy
  "${HABITAT_SIM_SOURCE_DIR}/data/default.physics_config.json"
  "${habitat_install_root}/data/default.physics_config.json")
run_checked(
  "${CMAKE_COMMAND}" -E copy_directory
  "${HABITAT_SIM_SOURCE_DIR}/data/pbr"
  "${habitat_install_root}/data/pbr")
if(EXISTS "${habitat_scene_source_dir}")
  file(REMOVE_RECURSE "${habitat_scene_install_dir}")
  run_checked(
    "${CMAKE_COMMAND}" -E make_directory
    "${habitat_install_root}/data/scene_datasets")
  run_checked(
    "${CMAKE_COMMAND}" -E copy_directory
    "${habitat_scene_source_dir}"
    "${habitat_scene_install_dir}")
elseif(EXISTS "${habitat_scene_install_dir}")
  message(WARNING
    "Habitat test scenes are not present under ${habitat_scene_source_dir}; "
    "keeping the existing installed copy at ${habitat_scene_install_dir}.")
else()
  message(WARNING
    "Habitat test scenes are not present under ${habitat_scene_source_dir}. "
    "Run src/habitat-sim/tools/download_habitat_test_scenes.sh or "
    "python src/habitat-sim/tools/datasets_download.py --uids habitat_test_scenes "
    "--data-path src/habitat-sim/data before trying to run the viewer.")
endif()

if(EXISTS "${habitat_tools_source_dir}")
  file(REMOVE_RECURSE "${habitat_tools_install_dir}")
  run_checked(
    "${CMAKE_COMMAND}" -E copy_directory
    "${habitat_tools_source_dir}"
    "${habitat_tools_install_dir}")
endif()

if(EXISTS "${installed_shared_params}")
  file(READ "${installed_shared_params}" shared_params_contents)
  string(REPLACE
    "habitat_root: ../../../habitat-sim"
    "habitat_root: ../../habitat-sim"
    shared_params_contents
    "${shared_params_contents}")
  file(WRITE "${installed_shared_params}" "${shared_params_contents}")
endif()

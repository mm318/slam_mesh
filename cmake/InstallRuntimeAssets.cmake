foreach(required_var
    INSTALL_PREFIX
    RUNTIME_PARAMS_DIR
    HABITAT_RUNTIME_ROOT)
  if(NOT DEFINED ${required_var} OR "${${required_var}}" STREQUAL "")
    message(FATAL_ERROR "${required_var} is required")
  endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/RemoveLegacyInstall.cmake")

set(habitat_install_root "${INSTALL_PREFIX}/habitat-sim")
set(habitat_data_source_dir "${HABITAT_RUNTIME_ROOT}/data")
set(habitat_scene_source_dir
  "${habitat_data_source_dir}/scene_datasets/habitat-test-scenes")
set(habitat_scene_install_dir
  "${habitat_install_root}/data/scene_datasets/habitat-test-scenes")
set(habitat_tools_source_dir "${HABITAT_RUNTIME_ROOT}/tools")
set(habitat_tools_install_dir "${habitat_install_root}/tools")
set(installed_shared_params
  "${INSTALL_PREFIX}/params/habitat-sim/pipeline.yaml")

function(run_checked)
  execute_process(COMMAND ${ARGV} RESULT_VARIABLE command_result)
  if(NOT command_result EQUAL 0)
    message(FATAL_ERROR "Command failed with exit code ${command_result}: ${ARGV}")
  endif()
endfunction()

message(STATUS "Installing stereo mesh params to ${INSTALL_PREFIX}/params/habitat-sim")
run_checked("${CMAKE_COMMAND}" -E make_directory "${INSTALL_PREFIX}/params")
file(REMOVE_RECURSE "${INSTALL_PREFIX}/params/habitat-sim")
run_checked(
  "${CMAKE_COMMAND}" -E copy_directory
  "${RUNTIME_PARAMS_DIR}"
  "${INSTALL_PREFIX}/params/habitat-sim")

message(STATUS "Installing Habitat runtime assets to ${habitat_install_root}")
run_checked("${CMAKE_COMMAND}" -E make_directory "${habitat_install_root}")
run_checked("${CMAKE_COMMAND}" -E make_directory "${habitat_install_root}/data")
file(REMOVE_RECURSE "${habitat_install_root}/data/pbr")
file(REMOVE "${habitat_install_root}/data/default.pbr_config.json")
file(REMOVE "${habitat_install_root}/data/default.physics_config.json")
run_checked(
  "${CMAKE_COMMAND}" -E copy
  "${habitat_data_source_dir}/default.pbr_config.json"
  "${habitat_install_root}/data/default.pbr_config.json")
run_checked(
  "${CMAKE_COMMAND}" -E copy
  "${habitat_data_source_dir}/default.physics_config.json"
  "${habitat_install_root}/data/default.physics_config.json")
run_checked(
  "${CMAKE_COMMAND}" -E copy_directory
  "${habitat_data_source_dir}/pbr"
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
    "Run assets/habitat-sim/tools/download_habitat_test_scenes.sh or "
    "python assets/habitat-sim/tools/datasets_download.py --uids habitat_test_scenes "
    "--data-path assets/habitat-sim/data before trying to run the viewer.")
endif()

# Camera motion only uses collision geometry; do not ship navigation sidecars.
file(GLOB_RECURSE navigation_assets "${habitat_scene_install_dir}/*.navmesh")
if(navigation_assets)
  file(REMOVE ${navigation_assets})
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
    "habitat_root: ../../assets/habitat-sim"
    "habitat_root: ../../habitat-sim"
    shared_params_contents
    "${shared_params_contents}")
  file(WRITE "${installed_shared_params}" "${shared_params_contents}")
endif()

# Models remain separate from source control and are copied only when prepared.
get_filename_component(project_root "${RUNTIME_PARAMS_DIR}/../.." ABSOLUTE)
if(EXISTS "${project_root}/models")
  file(MAKE_DIRECTORY "${INSTALL_PREFIX}/models")
  file(GLOB model_artifacts "${project_root}/models/*.onnx" "${project_root}/models/*.onnx.data" "${project_root}/models/*.fbow" "${project_root}/models/*LICENSE*")
  foreach(artifact IN LISTS model_artifacts)
    file(COPY "${artifact}" DESTINATION "${INSTALL_PREFIX}/models")
  endforeach()
endif()

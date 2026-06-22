foreach(required_var INSTALL_PREFIX KIMERA_VIO_SOURCE_DIR DOWNLOAD_DIR)
  if(NOT DEFINED ${required_var} OR "${${required_var}}" STREQUAL "")
    message(FATAL_ERROR "${required_var} is required")
  endif()
endforeach()

set(euroc_dataset_name "V1_01_easy")
set(euroc_bundle_name "vicon_room1.zip")
set(euroc_bundle_url
  "https://www.research-collection.ethz.ch/server/api/core/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/content")
set(euroc_bundle_md5 "5ce06b405827e453a82523d3ca9c2fd0")
set(euroc_root "${INSTALL_PREFIX}/datasets/Euroc")
set(euroc_dataset_dir "${euroc_root}/${euroc_dataset_name}")
set(euroc_bundle_zip "${DOWNLOAD_DIR}/${euroc_bundle_name}")
set(euroc_dataset_zip "${DOWNLOAD_DIR}/${euroc_dataset_name}.zip")
set(euroc_extract_dir "${DOWNLOAD_DIR}/vicon_room1_extract")

function(run_checked)
  execute_process(COMMAND ${ARGV} RESULT_VARIABLE command_result)
  if(NOT command_result EQUAL 0)
    message(FATAL_ERROR "Command failed with exit code ${command_result}: ${ARGV}")
  endif()
endfunction()

message(STATUS "Installing Kimera-VIO params to ${INSTALL_PREFIX}/params")
run_checked(
  "${CMAKE_COMMAND}" -E copy_directory
  "${KIMERA_VIO_SOURCE_DIR}/params"
  "${INSTALL_PREFIX}/params")

if(EXISTS "${KIMERA_VIO_SOURCE_DIR}/vocabulary/ORBvoc.yml")
  message(STATUS "Installing Kimera-VIO ORB vocabulary to ${INSTALL_PREFIX}/vocabulary")
  run_checked("${CMAKE_COMMAND}" -E make_directory "${INSTALL_PREFIX}/vocabulary")
  run_checked(
    "${CMAKE_COMMAND}" -E copy
    "${KIMERA_VIO_SOURCE_DIR}/vocabulary/ORBvoc.yml"
    "${INSTALL_PREFIX}/vocabulary/ORBvoc.yml")
endif()

if(NOT EXISTS "${euroc_dataset_dir}/mav0/imu0/data.csv")
  run_checked("${CMAKE_COMMAND}" -E make_directory "${DOWNLOAD_DIR}")
  run_checked("${CMAKE_COMMAND}" -E make_directory "${euroc_root}")

  if(NOT EXISTS "${euroc_bundle_zip}")
    set(euroc_zip_tmp "${euroc_bundle_zip}.tmp")
    file(REMOVE "${euroc_zip_tmp}")
    message(STATUS "Downloading ${euroc_bundle_name} to ${euroc_bundle_zip}")
    file(DOWNLOAD
      "${euroc_bundle_url}"
      "${euroc_zip_tmp}"
      STATUS download_status
      INACTIVITY_TIMEOUT 300)
    list(GET download_status 0 download_code)
    list(GET download_status 1 download_message)
    if(NOT download_code EQUAL 0)
      file(REMOVE "${euroc_zip_tmp}")
      message(FATAL_ERROR
        "Failed to download ${euroc_bundle_url}: ${download_message}")
    endif()
    file(MD5 "${euroc_zip_tmp}" euroc_download_md5)
    if(NOT euroc_download_md5 STREQUAL euroc_bundle_md5)
      file(REMOVE "${euroc_zip_tmp}")
      message(FATAL_ERROR
        "Downloaded ${euroc_bundle_name} has MD5 ${euroc_download_md5}; "
        "expected ${euroc_bundle_md5}")
    endif()
    file(RENAME "${euroc_zip_tmp}" "${euroc_bundle_zip}")
  endif()

  find_program(UNZIP_EXECUTABLE unzip REQUIRED)
  file(REMOVE "${euroc_dataset_zip}")

  execute_process(
    COMMAND
      "${UNZIP_EXECUTABLE}" -q -o -j
      "${euroc_bundle_zip}"
      "${euroc_dataset_name}.zip"
      "*/${euroc_dataset_name}.zip"
      -d "${DOWNLOAD_DIR}"
    RESULT_VARIABLE extract_dataset_zip_result)

  if(EXISTS "${euroc_dataset_zip}")
    message(STATUS "Extracting ${euroc_dataset_zip} to ${euroc_dataset_dir}")
    run_checked("${CMAKE_COMMAND}" -E make_directory "${euroc_dataset_dir}")
    run_checked(
      "${UNZIP_EXECUTABLE}" -q -o
      "${euroc_dataset_zip}"
      -d "${euroc_dataset_dir}")
  else()
    message(STATUS "Extracting ${euroc_dataset_name} from ${euroc_bundle_zip}")
    execute_process(
      COMMAND
        "${UNZIP_EXECUTABLE}" -q -o
        "${euroc_bundle_zip}"
        "${euroc_dataset_name}/*"
        -d "${euroc_root}"
      RESULT_VARIABLE extract_top_level_dataset_result)

    if(NOT EXISTS "${euroc_dataset_dir}/mav0/imu0/data.csv")
      file(REMOVE_RECURSE "${euroc_extract_dir}")
      run_checked("${CMAKE_COMMAND}" -E make_directory "${euroc_extract_dir}")
      execute_process(
        COMMAND
          "${UNZIP_EXECUTABLE}" -q -o
          "${euroc_bundle_zip}"
          "*/${euroc_dataset_name}/*"
          -d "${euroc_extract_dir}"
        RESULT_VARIABLE extract_nested_dataset_result)

      file(GLOB_RECURSE dataset_markers
        "${euroc_extract_dir}/*/${euroc_dataset_name}/mav0/imu0/data.csv")
      if(dataset_markers)
        list(GET dataset_markers 0 dataset_marker)
        get_filename_component(dataset_imu0_dir "${dataset_marker}" DIRECTORY)
        get_filename_component(dataset_mav0_dir "${dataset_imu0_dir}" DIRECTORY)
        get_filename_component(dataset_candidate "${dataset_mav0_dir}" DIRECTORY)
        run_checked(
          "${CMAKE_COMMAND}" -E copy_directory
          "${dataset_candidate}"
          "${euroc_dataset_dir}")
      endif()
    endif()
  endif()
endif()

if(NOT EXISTS "${euroc_dataset_dir}/mav0/imu0/data.csv")
  message(FATAL_ERROR
    "Expected EuRoC dataset file is missing: "
    "${euroc_dataset_dir}/mav0/imu0/data.csv")
endif()

file(REMOVE_RECURSE
  "${euroc_dataset_dir}/__MACOSX"
  "${euroc_root}/__MACOSX"
  "${euroc_extract_dir}")

file(GLOB_RECURSE euroc_yaml_files "${euroc_dataset_dir}/*.yaml")
foreach(yaml_file IN LISTS euroc_yaml_files)
  file(READ "${yaml_file}" yaml_contents)
  if(NOT yaml_contents MATCHES "^%YAML:1\\.0")
    message(STATUS "Yamelizing ${yaml_file}")
    file(WRITE "${yaml_file}" "%YAML:1.0\n${yaml_contents}")
  endif()
endforeach()

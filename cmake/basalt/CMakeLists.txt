cmake_minimum_required(VERSION 3.18)

project(basalt_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(TBB REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d features2d imgcodecs)
find_package(fmt REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(opengv REQUIRED)

set(upstream "${UPSTREAM_ROOT}/basalt")
set(BASALT_SOURCE_DIR "${upstream}")
include("${CMAKE_CURRENT_SOURCE_DIR}/../PatchBasalt.cmake")

set(sources
  optical_flow/optical_flow.cpp
  utils/keypoints.cpp utils/system_utils.cpp utils/time_utils.cpp utils/vio_config.cpp
  linearization/landmark_block.cpp linearization/linearization_abs_qr.cpp
  linearization/linearization_abs_sc.cpp linearization/linearization_base.cpp
  linearization/linearization_rel_sc.cpp
  vi_estimator/ba_base.cpp vi_estimator/landmark_database.cpp vi_estimator/marg_helper.cpp
  vi_estimator/sc_ba_base.cpp vi_estimator/sqrt_ba_base.cpp
  vi_estimator/sqrt_keypoint_vio.cpp vi_estimator/sqrt_keypoint_vo.cpp
  vi_estimator/vio_estimator.cpp)
list(TRANSFORM sources PREPEND "${upstream}/src/")

add_library(basalt SHARED ${sources})
add_library(basalt::basalt ALIAS basalt)
target_include_directories(basalt PUBLIC
  $<BUILD_INTERFACE:${upstream}/include>
  $<BUILD_INTERFACE:${UPSTREAM_ROOT}/basalt-headers/include>
  $<BUILD_INTERFACE:${UPSTREAM_ROOT}/sophus>
  $<BUILD_INTERFACE:${UPSTREAM_ROOT}/cereal/include>
  $<INSTALL_INTERFACE:include>
  PRIVATE "${UPSTREAM_ROOT}/magic_enum/include")
target_include_directories(basalt SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_compile_definitions(basalt PUBLIC EIGEN_DONT_PARALLELIZE PRIVATE BASALT_INSTANTIATIONS_DOUBLE)
target_compile_options(basalt PRIVATE -O2 -g0)
target_link_libraries(basalt PUBLIC Eigen3::Eigen TBB::tbb Threads::Threads ${OpenCV_LIBS} fmt::fmt
  PRIVATE opengv nlohmann_json::nlohmann_json)
target_link_options(basalt PRIVATE "LINKER:--no-undefined")

install(TARGETS basalt EXPORT BasaltTargets LIBRARY DESTINATION lib)
install(EXPORT BasaltTargets FILE BasaltTargets.cmake NAMESPACE basalt:: DESTINATION lib/cmake/Basalt)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/BasaltConfig.cmake" DESTINATION lib/cmake/Basalt)
install(DIRECTORY "${upstream}/include/basalt" "${UPSTREAM_ROOT}/basalt-headers/include/basalt"
  DESTINATION include)
install(DIRECTORY "${UPSTREAM_ROOT}/sophus/sophus" "${UPSTREAM_ROOT}/cereal/include/cereal" DESTINATION include)

foreach(package basalt basalt-headers sophus cereal magic_enum opengv)
  if(EXISTS "${UPSTREAM_ROOT}/${package}/LICENSE")
    install(FILES "${UPSTREAM_ROOT}/${package}/LICENSE" DESTINATION "share/licenses/${package}")
  elseif(EXISTS "${UPSTREAM_ROOT}/${package}/LICENSE.txt")
    install(FILES "${UPSTREAM_ROOT}/${package}/LICENSE.txt" DESTINATION "share/licenses/${package}")
  elseif(EXISTS "${UPSTREAM_ROOT}/${package}/License.txt")
    install(FILES "${UPSTREAM_ROOT}/${package}/License.txt" DESTINATION "share/licenses/${package}")
  endif()
endforeach()

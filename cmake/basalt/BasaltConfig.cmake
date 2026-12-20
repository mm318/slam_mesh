include(CMakeFindDependencyMacro)

find_dependency(Eigen3)
find_dependency(TBB)
find_dependency(Threads)
find_dependency(OpenCV COMPONENTS core imgproc calib3d features2d imgcodecs)
find_dependency(fmt)

include("${CMAKE_CURRENT_LIST_DIR}/BasaltTargets.cmake")

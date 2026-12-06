set(HABITAT_SIM_ROOT "${CMAKE_CURRENT_LIST_DIR}/../src/habitat-sim")
set(HABITAT_SIM_LIB_DIR "${HABITAT_SIM_BUILD_DIR}/RelWithDebInfo/lib")
find_library(HABITAT_EGL_LIBRARY EGL REQUIRED)
find_library(HABITAT_OPENGL_LIBRARY OpenGL REQUIRED)
find_library(HABITAT_RT_LIBRARY rt REQUIRED)
set(HABITAT_ZSTD_LIBRARY "${HABITAT_SIM_LIB_DIR}/libzstd.a")

set(HABITAT_SIM_INCLUDE_DIRS
  "${HABITAT_SIM_ROOT}"
  "${HABITAT_SIM_BUILD_DIR}"
  "${HABITAT_SIM_ROOT}/deps/magnum/src"
  "${HABITAT_SIM_BUILD_DIR}/deps/magnum/src"
  "${HABITAT_SIM_ROOT}/deps/corrade/src"
  "${HABITAT_SIM_BUILD_DIR}/deps/corrade/src"
  "${HABITAT_SIM_ROOT}/deps/magnum-plugins/src"
  "${HABITAT_SIM_BUILD_DIR}/deps/magnum-plugins/src"
  "${HABITAT_SIM_ROOT}/deps/magnum-integration/src"
  "${HABITAT_SIM_BUILD_DIR}/deps/magnum-integration/src"
  "${HABITAT_SIM_ROOT}/deps/glfw/include"
  "${HABITAT_SIM_ROOT}/deps/atomic_wait"
  "${HABITAT_SIM_ROOT}/deps/tinyxml2"
  "${HABITAT_SIM_ROOT}/deps/rapidjson/include"
  "${HABITAT_SIM_ROOT}/deps/bullet3/src")

set(HABITAT_SIM_LINK_LIBS
  "${HABITAT_SIM_LIB_DIR}/libhabitat_sim.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumDebugTools.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumGlfwApplication.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumText.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libBasisImporter.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libGltfImporter.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libKtxImporter.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libStanfordImporter.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libStbImageImporter.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/imageconverters/libStbImageConverter.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/fonts/libStbTrueTypeFont.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libUfbxImporter.a"
  "${HABITAT_SIM_LIB_DIR}/libCorradeTestSuite.a"
  "${HABITAT_SIM_LIB_DIR}/libgfx_batch.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libAnySceneImporter.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumMaterialTools.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumSceneTools.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libPrimitiveImporter.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumPrimitives.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/imageconverters/libAnyImageConverter.a"
  "${HABITAT_SIM_LIB_DIR}/libtinyxml2.a"
  "${HABITAT_SIM_LIB_DIR}/libDetour.a"
  "${HABITAT_SIM_LIB_DIR}/libRecast.a"
  "${HABITAT_SIM_LIB_DIR}/libatomic_wait.a"
  OpenMP::OpenMP_CXX
  "${HABITAT_SIM_LIB_DIR}/libMagnumWindowlessEglApplication.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumBulletIntegration.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumSceneGraph.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumShaders.a"
  "${HABITAT_SIM_LIB_DIR}/libBulletDynamics.a"
  "${HABITAT_SIM_LIB_DIR}/libBulletCollision.a"
  "${HABITAT_SIM_LIB_DIR}/libLinearMath.a"
  "${HABITAT_SIM_LIB_DIR}/libglfw3.a"
  "${HABITAT_RT_LIBRARY}"
  m
  "${HABITAT_EGL_LIBRARY}"
  "${HABITAT_ZSTD_LIBRARY}"
  "${HABITAT_SIM_LIB_DIR}/libMagnumText.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumTextureTools.a"
  "${HABITAT_SIM_LIB_DIR}/magnum/importers/libAnyImageImporter.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumMeshTools.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnumGL.a"
  "${HABITAT_OPENGL_LIBRARY}"
  "${HABITAT_SIM_LIB_DIR}/libMagnumTrade.a"
  "${HABITAT_SIM_LIB_DIR}/libMagnum.a"
  "${HABITAT_SIM_LIB_DIR}/libCorradePluginManager.a"
  "${HABITAT_SIM_LIB_DIR}/libCorradeUtility.a"
  ${CMAKE_DL_LIBS}
  Threads::Threads)


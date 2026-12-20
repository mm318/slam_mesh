# Remove only named artifacts of the retired local stack. Never touch system prefixes.
if(NOT DEFINED INSTALL_PREFIX OR INSTALL_PREFIX STREQUAL "/" OR INSTALL_PREFIX STREQUAL "/usr" OR INSTALL_PREFIX STREQUAL "/usr/local")
  message(FATAL_ERROR "Legacy cleanup requires a dedicated local INSTALL_PREFIX")
endif()

foreach(name kimera-vio gtsam gtsam_unstable KimeraRPGO DBoW2 CppUnitLite recastnavigation stella_vslam g2o fbow)
  file(REMOVE_RECURSE "${INSTALL_PREFIX}/include/${name}")
endforeach()

foreach(name kimera_vio GTSAM GTSAM_UNSTABLE GTSAMCMakeTools KimeraRPGO DBoW2 stella_vslam g2o fbow)
  file(REMOVE_RECURSE "${INSTALL_PREFIX}/lib/cmake/${name}")
endforeach()

foreach(stem kimera_vio gtsam gtsam_unstable KimeraRPGO DBoW2 triangle metis-gtsam CppUnitLite Recast Detour stella_vslam fbow)
  file(GLOB obsolete_libraries "${INSTALL_PREFIX}/lib/lib${stem}.*")
  if(obsolete_libraries)
    file(REMOVE ${obsolete_libraries})
  endif()
endforeach()

file(REMOVE "${INSTALL_PREFIX}/bin/stereoVIOHabitatViewer")
file(REMOVE_RECURSE "${INSTALL_PREFIX}/vocabulary")
file(REMOVE "${INSTALL_PREFIX}/habitat-sim/data/test_assets/test_navmeshsettings.json")

file(GLOB tracking_libraries "${INSTALL_PREFIX}/lib/libg2o_*")
if(tracking_libraries)
  file(REMOVE ${tracking_libraries})
endif()
file(REMOVE "${INSTALL_PREFIX}/models/orb_vocab.fbow" "${INSTALL_PREFIX}/models/FBoW-LICENSE")

file(GLOB ZSTD_COMMON_SOURCES "${LIBRARY_DIR}/common/*.c")
file(GLOB ZSTD_COMPRESS_SOURCES "${LIBRARY_DIR}/compress/*.c")
file(GLOB ZSTD_DECOMPRESS_SOURCES "${LIBRARY_DIR}/decompress/*.c")
file(GLOB ZSTD_DICTBUILDER_SOURCES "${LIBRARY_DIR}/dictBuilder/*.c")
file(GLOB ZSTD_DEPRECATED_SOURCES "${LIBRARY_DIR}/deprecated/*.c")

set(ZSTD_SOURCES ${ZSTD_COMMON_SOURCES})
if(ZSTD_BUILD_COMPRESSION)
  list(APPEND ZSTD_SOURCES ${ZSTD_COMPRESS_SOURCES})
endif()
if(ZSTD_BUILD_DECOMPRESSION)
  list(APPEND ZSTD_SOURCES ${ZSTD_DECOMPRESS_SOURCES})
endif()
if(ZSTD_BUILD_DICTBUILDER)
  list(APPEND ZSTD_SOURCES ${ZSTD_DICTBUILDER_SOURCES})
endif()
if(ZSTD_BUILD_DEPRECATED)
  list(APPEND ZSTD_SOURCES ${ZSTD_DEPRECATED_SOURCES})
endif()
if(ZSTD_LEGACY_SUPPORT)
  list(
    APPEND
    ZSTD_SOURCES
    "${LIBRARY_DIR}/legacy/zstd_v01.c"
    "${LIBRARY_DIR}/legacy/zstd_v02.c"
    "${LIBRARY_DIR}/legacy/zstd_v03.c"
    "${LIBRARY_DIR}/legacy/zstd_v04.c"
    "${LIBRARY_DIR}/legacy/zstd_v05.c"
    "${LIBRARY_DIR}/legacy/zstd_v06.c"
    "${LIBRARY_DIR}/legacy/zstd_v07.c"
  )
endif()

add_library(libzstd_static STATIC ${ZSTD_SOURCES})
target_include_directories(libzstd_static PUBLIC "${LIBRARY_DIR}")
set_target_properties(libzstd_static PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  OUTPUT_NAME zstd)

if(ZSTD_MULTITHREAD_SUPPORT AND UNIX)
  target_compile_definitions(libzstd_static PRIVATE ZSTD_MULTITHREAD)
  target_link_libraries(libzstd_static PUBLIC ${THREADS_LIBS})
endif()

add_library(libzstd INTERFACE)
target_link_libraries(libzstd INTERFACE libzstd_static)

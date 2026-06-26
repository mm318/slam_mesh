cmake_minimum_required(VERSION 3.10)

project(zstd LANGUAGES C)

set(ZSTD_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(LIBRARY_DIR "${ZSTD_SOURCE_DIR}/lib")

option(ZSTD_BUILD_STATIC "Build the vendored zstd static library" ON)
option(ZSTD_BUILD_SHARED "Build the vendored zstd shared library" OFF)
option(ZSTD_BUILD_COMPRESSION "Build zstd compression support" ON)
option(ZSTD_BUILD_DECOMPRESSION "Build zstd decompression support" ON)
option(ZSTD_BUILD_DICTBUILDER "Build zstd dictionary builder support" ON)
option(ZSTD_BUILD_DEPRECATED "Build deprecated zstd APIs" OFF)
option(ZSTD_MULTITHREAD_SUPPORT "Build zstd with multithreading support" OFF)
option(ZSTD_LEGACY_SUPPORT "Build zstd legacy decoders" OFF)

if(NOT ZSTD_BUILD_STATIC)
  message(FATAL_ERROR "This vendored zstd wrapper only supports static builds.")
endif()

if(ZSTD_BUILD_SHARED)
  message(FATAL_ERROR "This vendored zstd wrapper does not support shared builds.")
endif()

# Basis only needs the library; skip assembly and use the portable C path.
add_compile_definitions(XXH_NAMESPACE=ZSTD_ ZSTD_DISABLE_ASM)

if(ZSTD_LEGACY_SUPPORT)
  set(ZSTD_LEGACY_LEVEL 5 CACHE STRING "Legacy zstd decoder support level")
  add_compile_definitions(ZSTD_LEGACY_SUPPORT=${ZSTD_LEGACY_LEVEL})
else()
  add_compile_definitions(ZSTD_LEGACY_SUPPORT=0)
endif()

if(ZSTD_MULTITHREAD_SUPPORT AND UNIX)
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  if(CMAKE_USE_PTHREADS_INIT)
    set(THREADS_LIBS "${CMAKE_THREAD_LIBS_INIT}")
  else()
    message(FATAL_ERROR "Vendored zstd only supports pthreads on UNIX.")
  endif()
endif()

add_subdirectory(lib)

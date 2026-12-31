# Wrapper so USE_TCMALLOC is OFF before DiskANN's option() runs. DiskANN's
# FetchContent(tcmalloc) pulls protobuf/re2/fuzztest and fails on Linux CI when
# Abseil CMake targets are missing (e.g. ubuntu arm64 with apt protobuf only).
cmake_minimum_required(VERSION 3.24)
project(leann_backend_diskann_wrapper NONE)

set(USE_TCMALLOC OFF CACHE BOOL "Use tcmalloc from gperftools" FORCE)

# DiskANN links oneMKL on Linux as `mkl_rt`, which dlopen()s its core, threading layer and CPU
# kernels at run time. auditwheel cannot see those, so the wheel shipped libmkl_rt alone (#448).
# A target named mkl_rt takes precedence over the library name, so DiskANN's targets link the
# static archives instead, with the Intel threading layer on DiskANN's existing iomp5 runtime.
set(_MKL_LIB_DIR "/opt/intel/oneapi/mkl/latest/lib/intel64")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${_MKL_LIB_DIR}/libmkl_core.a"
   AND EXISTS "${_MKL_LIB_DIR}/libmkl_intel_ilp64.a" AND EXISTS "${_MKL_LIB_DIR}/libmkl_intel_thread.a")
  message(STATUS "Linking static oneMKL from ${_MKL_LIB_DIR} in place of mkl_rt")
  add_library(mkl_rt INTERFACE)
  target_link_libraries(mkl_rt INTERFACE
    "-Wl,--start-group,${_MKL_LIB_DIR}/libmkl_intel_ilp64.a,${_MKL_LIB_DIR}/libmkl_intel_thread.a,${_MKL_LIB_DIR}/libmkl_core.a,--end-group")
endif()

add_subdirectory(third_party/DiskANN)

# `leann build` partitions DiskANN indexes built for recompute (the CLI default) with two tools
# from the submodule, which graph_partition.py runs from leann_backend_diskann/bin (#448).
# DiskANN builds index_relayout but skips partitioner in Python builds, so it is built here.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  enable_language(CXX)
  set(Boost_USE_STATIC_LIBS ON)
  find_package(Boost REQUIRED CONFIG COMPONENTS program_options)
  find_package(OpenMP REQUIRED)
  set(_GRAPH_PARTITION_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/DiskANN/graph_partition")
  add_executable(partitioner "${_GRAPH_PARTITION_DIR}/src/partitioner.cpp")
  target_include_directories(partitioner PRIVATE "${_GRAPH_PARTITION_DIR}/include")
  target_compile_features(partitioner PRIVATE cxx_std_17)
  target_link_libraries(partitioner PRIVATE Boost::program_options OpenMP::OpenMP_CXX)
  install(TARGETS partitioner index_relayout RUNTIME DESTINATION leann_backend_diskann/bin)
endif()

# Modified for SG-Seek, 2026.
# refer to the root source directory of the project as ${<PRJNAME>_SOURCE_DIR} and to the root binary directory of the
# project as ${<PRJNAME>_BINARY_DIR}.
cmake_minimum_required (VERSION 3.9)
project(SGSEEK LANGUAGES CXX CUDA C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# every object goes into libsgseek.so, a shared library: position-independent, Foldseek's and the bundled ones too
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

find_package(OpenMP)
if (OPENMP_FOUND)
  if(MSVC)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /openmp:experimental")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /openmp:experimental")
    set (CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")
  else()
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set (CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
  endif()
endif()

# # set build configuration
set(CMAKE_BUILD_TYPE Debug)
set(CMAKE_BUILD_TYPE Release)

if(WIN32)
  add_compile_definitions(_CRT_SECURE_CPP_OVERLOAD_STANDARD_NAMES=1)
endif()

# # tile_dp's block and cell counters in each sgseek_align call's report (libmycu/cudp/tile_dp_counters.h): a #
# diagnostic build, off in every configured one
option(TILE_DP_COUNTERS "count tile_dp's thread blocks and cells" OFF)
if(TILE_DP_COUNTERS)
  add_compile_definitions(TILE_DP_COUNTERS)
endif()
# FragmentBasedDPAlignmentRefinement's cycles by phase at each nomination and alignments ledger
# (libmycu/curefine/fbr_clocks.h): a diagnostic build, off in every configured one
option(FBR_PHASE_CLOCKS "time FragmentBasedDPAlignmentRefinement's phases" OFF)
if(FBR_PHASE_CLOCKS)
  add_compile_definitions(FBR_PHASE_CLOCKS)
endif()

# # set definitions for configuration DEBUG, required when this # configuration is in use
set_property(DIRECTORY APPEND PROPERTY COMPILE_DEFINITIONS $<$<CONFIG:Debug>:__DEBUG__>)


if(CMAKE_COMPILER_IS_GNUCC OR CMAKE_COMPILER_IS_GNUCXX)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall -Xcompiler -Wextra -Xptxas -v")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
  if(FASTMATH)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffast-math")
  endif()
elseif(MSVC)
  if(FASTMATH)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /fp:fast")
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  if(FASTMATH)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffast-math")
  endif()
endif()



FOREACH(LANG C CXX CUDA CUDACXX)
  # # source file extension is replaced when producing object files
  set(CMAKE_${LANG}_OUTPUT_EXTENSION_REPLACE 1)
ENDFOREACH()

# # set local directories (state)
set(LOCALSTATEDIR var)

# Recurse into the subdirectories.
set(SGSEEK_FOLDSEEK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/foldseek" CACHE PATH
    "Foldseek source tree built into sgseek as library code")
set(FOLDSEEK_FRAMEWORK_ONLY 1 CACHE BOOL "" FORCE)
set(ENABLE_PROSTT5 0 CACHE BOOL "" FORCE)
set(ENABLE_STRUCTTY 0 CACHE BOOL "" FORCE)
set(ENABLE_CUDA 1 CACHE BOOL "" FORCE)
add_subdirectory (${SGSEEK_FOLDSEEK_SOURCE} third_party/foldseek EXCLUDE_FROM_ALL)
# Foldseek's generated headers land under its own binary directory here, not the top-level one its standalone build
# assumes; that directory is not foldseek/, which sgseek's own foldseek/ builds into.
target_include_directories(foldseek-framework PUBLIC ${CMAKE_BINARY_DIR}/third_party/foldseek/generated)
add_subdirectory (libutil)
add_subdirectory (libgenp)
add_subdirectory (libmympbase)
add_subdirectory (libmycu)
add_subdirectory (foldseek)
add_subdirectory (prefilter)
add_subdirectory (coarse)
add_subdirectory (polish)
add_subdirectory (sgseek)


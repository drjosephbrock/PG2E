cmake_minimum_required(VERSION 3.16)
project(pg2equil CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Mutation++: point CMake at its install, e.g.
#   cmake -B build -Dmutation++_DIR=$MPP_DIRECTORY/install/lib/cmake/mutation++
find_package(mutation++ REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C)

add_executable(pg2equil src/pg2equil.cpp)
target_link_libraries(pg2equil PRIVATE mutation++::mutation++ ${HDF5_C_LIBRARIES})
target_include_directories(pg2equil PRIVATE ${HDF5_C_INCLUDE_DIRS})
target_compile_definitions(pg2equil PRIVATE ${HDF5_C_DEFINITIONS})
# Mutation++ data tree (mechanisms/ mixtures/ thermo/ transfer/ transport/).
# Baked into the binary so runs don't need those folders in the cwd.
# Override with -DMPP_DATA_DIR=..., or at run time with --mpp-data / MPP_DATA_DIRECTORY.
if(NOT MPP_DATA_DIR)
  if(DEFINED ENV{MPP_DATA_DIRECTORY})
    set(_mpp_guess "$ENV{MPP_DATA_DIRECTORY}")
  elseif(DEFINED ENV{MPP_DIRECTORY})
    set(_mpp_guess "$ENV{MPP_DIRECTORY}/data")
  else()
    # <src>/install/lib/cmake/mutation++  ->  <src>/data
    get_filename_component(_mpp_guess "${mutation++_DIR}/../../../../data" ABSOLUTE)
  endif()
  if(EXISTS "${_mpp_guess}/mixtures")
    set(MPP_DATA_DIR "${_mpp_guess}")
  endif()
endif()
set(MPP_DATA_DIR "${MPP_DATA_DIR}" CACHE PATH "Mutation++ data directory")
if(MPP_DATA_DIR)
  message(STATUS "Mutation++ data directory: ${MPP_DATA_DIR}")
  target_compile_definitions(pg2equil PRIVATE MPP_DATA_DIR="${MPP_DATA_DIR}")
else()
  message(WARNING "Mutation++ data directory not found; pass -DMPP_DATA_DIR=<mutation++>/data "
                  "or use --mpp-data / MPP_DATA_DIRECTORY at run time")
endif()

# Parallelism uses forked worker processes (POSIX); no OpenMP needed.

cmake_minimum_required(VERSION 3.21)
project(Battlemage LANGUAGES CXX)

set(BATTLEMAGE_VERSION "0.1.0")
set(BATTLEMAGE_TARGET_GPU "intel_battlemage" CACHE STRING "Target Intel GPU architecture")
set(BATTLEMAGE_USE_SYCL OFF CACHE BOOL "Enable SYCL/Level Zero GPU backend (requires oneAPI)")
set(BATTLEMAGE_USE_OPENCL OFF CACHE BOOL "Enable OpenCL fallback backend")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
    add_compile_options(/W4 /WX /O2 /arch:AVX2)
else()
    add_compile_options(-Wall -Wextra -Werror -O2 -march=native)
endif()

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Subdirectories
add_subdirectory(battlemage-core)
add_subdirectory(battlemage-gguf)
add_subdirectory(battlemage-quant)
add_subdirectory(battlemage-kernels)
add_subdirectory(battlemage-cpu)
add_subdirectory(battlemage-runtime)
add_subdirectory(tools)

if(BATTLEMAGE_USE_SYCL)
    find_package(SYCL REQUIRED)
    add_compile_options(-fsycl)
endif()

if(BATTLEMAGE_USE_OPENCL)
    find_package(OpenCL REQUIRED)
endif()

# Tests
enable_testing()
add_subdirectory(tests)

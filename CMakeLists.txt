cmake_minimum_required(VERSION 3.18)
project(oct-engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA is required: oct-engine targets the NVIDIA Jetson AGX Orin only.
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  message(FATAL_ERROR
    "oct-engine requires the CUDA toolchain and targets the NVIDIA Jetson "
    "AGX Orin. No CUDA compiler was found; install the JetPack CUDA toolkit "
    "or set CMAKE_CUDA_COMPILER to the nvcc path.")
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 87) # Jetson AGX Orin
endif()

# Host C++ translation units include public headers that need
# <cuda_runtime.h> (via oct/cuda_helpers.hpp), so the toolkit include
# directories must reach ordinary CXX compiles as well.
find_package(CUDAToolkit REQUIRED)

add_library(oct_warnings INTERFACE)
target_compile_options(oct_warnings INTERFACE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_library(oct_core STATIC
  src/acquisition/file_frame_source.cpp
  src/common/raw_frame.cpp
  src/processing/background_subtraction.cpp
  src/processing/k_linearization.cpp
  src/processing/spectral_window.cpp
  src/processing/dispersion.cpp
  src/storage/calibration_csv.cpp
  src/storage/background_file.cpp
  src/storage/image_writer.cpp
  src/processing/gpu_smoke.cu
  src/processing/background_subtraction_cuda.cu
  src/processing/device_frame_buffer_cuda.cu
  src/processing/device_complex_frame_buffer_cuda.cu
  src/processing/k_linearization_cuda.cu
  src/processing/spectral_window_cuda.cu
  src/processing/real_to_complex_cuda.cu
  src/processing/batched_fft_cuda.cu
  src/processing/device_image_buffer_cuda.cu
  src/processing/image_formation_cuda.cu
  src/processing/oct_pipeline_cuda.cu
)
target_include_directories(oct_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# CUDA::cudart and CUDA::cufft are PUBLIC so their include directories
# propagate to every consumer of the public headers (tests, oct_cli).
# <cufft.h> is needed publicly because DeviceComplexFrameBuffer exposes
# cufftComplex and CudaBatchedComplexFft owns a cufftHandle.
target_link_libraries(oct_core PUBLIC CUDA::cudart CUDA::cufft PRIVATE oct_warnings)

add_executable(oct_cli apps/oct_cli.cpp)
target_link_libraries(oct_cli PRIVATE oct_core oct_warnings)

enable_testing()
add_executable(oct_smoke_test tests/test_smoke.cpp)
target_link_libraries(oct_smoke_test PRIVATE oct_core oct_warnings)
add_test(NAME smoke COMMAND oct_smoke_test)
add_test(NAME cli_runs COMMAND oct_cli)

add_executable(oct_frame_test tests/test_frame_loading.cpp)
target_link_libraries(oct_frame_test PRIVATE oct_core oct_warnings)
add_test(NAME frame_loading COMMAND oct_frame_test)

add_executable(oct_background_test tests/test_background_subtraction.cpp)
target_link_libraries(oct_background_test PRIVATE oct_core oct_warnings)
add_test(NAME background_subtraction COMMAND oct_background_test)

add_executable(oct_window_test tests/test_spectral_window.cpp)
target_link_libraries(oct_window_test PRIVATE oct_core oct_warnings)
add_test(NAME spectral_window COMMAND oct_window_test)

# The calibration tests read the CSV file shipped in calibration/, so they
# need the source-tree path.
add_executable(oct_calibration_test tests/test_calibration_csv.cpp)
target_link_libraries(oct_calibration_test PRIVATE oct_core oct_warnings)
target_compile_definitions(oct_calibration_test
  PRIVATE OCT_CALIBRATION_DIR="${CMAKE_CURRENT_SOURCE_DIR}/calibration")
add_test(NAME calibration_csv COMMAND oct_calibration_test)

add_executable(oct_klinearization_test tests/test_k_linearization.cpp)
target_link_libraries(oct_klinearization_test PRIVATE oct_core oct_warnings)
target_compile_definitions(oct_klinearization_test
  PRIVATE OCT_CALIBRATION_DIR="${CMAKE_CURRENT_SOURCE_DIR}/calibration")
add_test(NAME k_linearization COMMAND oct_klinearization_test)

add_executable(oct_real_to_complex_test tests/test_real_to_complex.cpp)
target_link_libraries(oct_real_to_complex_test PRIVATE oct_core oct_warnings)
add_test(NAME real_to_complex COMMAND oct_real_to_complex_test)

add_executable(oct_fft_test tests/test_batched_fft.cpp)
target_link_libraries(oct_fft_test PRIVATE oct_core oct_warnings)
add_test(NAME batched_fft COMMAND oct_fft_test)

add_executable(oct_image_formation_test tests/test_image_formation.cpp)
target_link_libraries(oct_image_formation_test PRIVATE oct_core oct_warnings)
add_test(NAME image_formation COMMAND oct_image_formation_test)

add_executable(oct_dispersion_test tests/test_dispersion.cpp)
target_link_libraries(oct_dispersion_test PRIVATE oct_core oct_warnings)
add_test(NAME dispersion COMMAND oct_dispersion_test)

add_executable(oct_pipeline_test tests/test_oct_pipeline.cpp)
target_link_libraries(oct_pipeline_test PRIVATE oct_core oct_warnings)
add_test(NAME oct_pipeline COMMAND oct_pipeline_test)

# The CLI test runs the built oct_cli executable, so it needs its path.
add_executable(oct_cli_process_test tests/test_cli_process.cpp)
target_link_libraries(oct_cli_process_test PRIVATE oct_core oct_warnings)
target_compile_definitions(oct_cli_process_test
  PRIVATE OCT_CLI_PATH="$<TARGET_FILE:oct_cli>")
add_dependencies(oct_cli_process_test oct_cli)
add_test(NAME cli_process COMMAND oct_cli_process_test)

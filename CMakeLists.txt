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

# BitFlow live acquisition is Jetson-only hardware support. With it OFF the
# core library and its hardware-independent tests still build; oct_cli is not
# built because it is now purely a live-hardware application.
option(OCT_ENABLE_BITFLOW "Enable BitFlow live acquisition" OFF)

# MCC USB-2627 galvo scan output. Independent of BitFlow so either can be
# built alone; the scan waveform code itself is hardware-free and always in
# oct_core.
option(OCT_ENABLE_MCC "Enable MCC USB-2627 scan output" OFF)

if(OCT_ENABLE_MCC)
  find_path(ULDAQ_INCLUDE_DIR NAMES uldaq.h)
  find_library(ULDAQ_LIBRARY NAMES uldaq)
  if(NOT ULDAQ_INCLUDE_DIR OR NOT ULDAQ_LIBRARY)
    message(FATAL_ERROR
      "OCT_ENABLE_MCC=ON requires the MCC UL for Linux SDK (uldaq.h and "
      "libuldaq). Install it, or pass -DULDAQ_INCLUDE_DIR=... and "
      "-DULDAQ_LIBRARY=...")
  endif()
  message(STATUS "uldaq include: ${ULDAQ_INCLUDE_DIR}")
  message(STATUS "uldaq library: ${ULDAQ_LIBRARY}")
endif()

if(OCT_ENABLE_BITFLOW)
  if(NOT DEFINED BITFLOW_SDK_ROOT)
    message(FATAL_ERROR
      "OCT_ENABLE_BITFLOW=ON requires BITFLOW_SDK_ROOT, for example "
      "-DBITFLOW_SDK_ROOT=/home/octlab/bitflow/sdk")
  endif()

  set(BITFLOW_INCLUDE_DIR
    "${BITFLOW_SDK_ROOT}/inc")

  set(BITFLOW_GPUD_INCLUDE_DIR
    "${BITFLOW_SDK_ROOT}/src")

  set(BITFLOW_CI_LIBRARY
    "${BITFLOW_SDK_ROOT}/64b/lib/libBFciLib.a")

  if(NOT EXISTS "${BITFLOW_INCLUDE_DIR}/BFciLib.h")
    message(FATAL_ERROR
      "BitFlow header not found: "
      "${BITFLOW_INCLUDE_DIR}/BFciLib.h")
  endif()

  if(NOT EXISTS "${BITFLOW_GPUD_INCLUDE_DIR}/BFPCI2PCI.h")
    message(FATAL_ERROR
      "BitFlow GPUD header not found: "
      "${BITFLOW_GPUD_INCLUDE_DIR}/BFPCI2PCI.h")
  endif()

  if(NOT EXISTS "${BITFLOW_CI_LIBRARY}")
    message(FATAL_ERROR
      "BitFlow library not found: "
      "${BITFLOW_CI_LIBRARY}")
  endif()

  message(STATUS "BitFlow SDK root: ${BITFLOW_SDK_ROOT}")
  message(STATUS "BitFlow include: ${BITFLOW_INCLUDE_DIR}")
  message(STATUS "BitFlow GPUD include: ${BITFLOW_GPUD_INCLUDE_DIR}")
  message(STATUS "BitFlow library: ${BITFLOW_CI_LIBRARY}")
endif()

add_library(oct_warnings INTERFACE)
target_compile_options(oct_warnings INTERFACE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_library(oct_core STATIC
  src/acquisition/bitflow_geometry.cpp
  src/hardware/scan_waveform.cpp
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

# oct_bitflow is the live acquisition support library. It can be built on its
# own, without MCC scan control.
if(OCT_ENABLE_BITFLOW)
  add_library(oct_bitflow STATIC
    src/acquisition/bitflow_frame_source.cpp
  )

  target_include_directories(oct_bitflow
    PUBLIC
      "${BITFLOW_INCLUDE_DIR}"
    PRIVATE
      "${BITFLOW_GPUD_INCLUDE_DIR}"
  )

  target_link_libraries(oct_bitflow
    PUBLIC
      oct_core
      "${BITFLOW_CI_LIBRARY}"
      CUDA::cuda_driver
      CUDA::cudart
    PRIVATE
      oct_warnings
  )
endif()

# oct_mcc is the galvo scan-output support library. It can be built on its
# own, without BitFlow acquisition.
if(OCT_ENABLE_MCC)
  add_library(oct_mcc STATIC
    src/hardware/mcc_scan_controller.cpp
  )

  target_include_directories(oct_mcc
    PUBLIC
      "${ULDAQ_INCLUDE_DIR}"
  )

  target_link_libraries(oct_mcc
    PUBLIC
      oct_core
      "${ULDAQ_LIBRARY}"
    PRIVATE
      oct_warnings
  )
endif()

# oct_cli is the complete live OCT application. It requires both BitFlow
# acquisition and MCC scan control, and uses both unconditionally, so it is
# built only when both subsystems are enabled.
#
# OpenCV is needed only by this application for the live B-scan display, so it
# is searched for here rather than in either library's setup: oct_core,
# oct_bitflow, and oct_mcc all stay free of any display/UI dependency.
if(OCT_ENABLE_BITFLOW AND OCT_ENABLE_MCC)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)

  message(STATUS "OpenCV version: ${OpenCV_VERSION}")

  # oct_cli runs its OpenCV display on a separate std::thread, which needs
  # pthreads on Linux. Only this application is threaded; the libraries are not.
  find_package(Threads REQUIRED)

  add_executable(oct_cli
    apps/oct_cli.cpp
  )

  target_link_libraries(oct_cli
    PRIVATE
      oct_bitflow
      oct_mcc
      oct_core
      oct_warnings
      Threads::Threads
      ${OpenCV_LIBS}
  )

  target_include_directories(oct_cli
    PRIVATE
      ${OpenCV_INCLUDE_DIRS}
  )
endif()

enable_testing()

# Test-only helpers (for example tests/cuda_raw_test_frame.hpp) live under
# tests/ and are never part of oct_core.
set(OCT_TEST_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests")

add_executable(oct_smoke_test tests/test_smoke.cpp)
target_link_libraries(oct_smoke_test PRIVATE oct_core oct_warnings)
add_test(NAME smoke COMMAND oct_smoke_test)

add_executable(oct_frame_test tests/test_frame_loading.cpp)
target_link_libraries(oct_frame_test PRIVATE oct_core oct_warnings)
add_test(NAME frame_loading COMMAND oct_frame_test)

add_executable(oct_background_test tests/test_background_subtraction.cpp)
target_link_libraries(oct_background_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_background_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME background_subtraction COMMAND oct_background_test)

add_executable(oct_window_test tests/test_spectral_window.cpp)
target_link_libraries(oct_window_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_window_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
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
target_include_directories(oct_klinearization_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
target_compile_definitions(oct_klinearization_test
  PRIVATE OCT_CALIBRATION_DIR="${CMAKE_CURRENT_SOURCE_DIR}/calibration")
add_test(NAME k_linearization COMMAND oct_klinearization_test)

add_executable(oct_real_to_complex_test tests/test_real_to_complex.cpp)
target_link_libraries(oct_real_to_complex_test PRIVATE oct_core oct_warnings)
add_test(NAME real_to_complex COMMAND oct_real_to_complex_test)

add_executable(oct_fft_test tests/test_batched_fft.cpp)
target_link_libraries(oct_fft_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_fft_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME batched_fft COMMAND oct_fft_test)

add_executable(oct_image_formation_test tests/test_image_formation.cpp)
target_link_libraries(oct_image_formation_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_image_formation_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME image_formation COMMAND oct_image_formation_test)

add_executable(oct_scan_waveform_test tests/test_scan_waveform.cpp)
target_link_libraries(oct_scan_waveform_test PRIVATE oct_core oct_warnings)
add_test(NAME scan_waveform COMMAND oct_scan_waveform_test)

add_executable(oct_bitflow_geometry_test tests/test_bitflow_geometry.cpp)
target_link_libraries(oct_bitflow_geometry_test PRIVATE oct_core oct_warnings)
add_test(NAME bitflow_geometry COMMAND oct_bitflow_geometry_test)

add_executable(oct_dispersion_test tests/test_dispersion.cpp)
target_link_libraries(oct_dispersion_test PRIVATE oct_core oct_warnings)
add_test(NAME dispersion COMMAND oct_dispersion_test)

add_executable(oct_pipeline_test tests/test_oct_pipeline.cpp)
target_link_libraries(oct_pipeline_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_pipeline_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME oct_pipeline COMMAND oct_pipeline_test)


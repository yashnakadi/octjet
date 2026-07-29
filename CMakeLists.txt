cmake_minimum_required(VERSION 3.18)
project(oct-engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA is required on the Jetson target but absent on macOS/x86 dev machines,
# so detect it instead of demanding it.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87) # Jetson AGX Orin
  endif()
  message(STATUS "CUDA enabled: ${CMAKE_CUDA_COMPILER}")
else()
  message(STATUS "CUDA compiler not found: building CPU-only")
endif()

add_library(oct_warnings INTERFACE)
target_compile_options(oct_warnings INTERFACE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_library(oct_core STATIC
  src/acquisition/file_frame_source.cpp
  src/common/raw_frame.cpp
  src/processing/background_subtraction.cpp
)
target_include_directories(oct_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(oct_core PRIVATE oct_warnings)

if(CMAKE_CUDA_COMPILER)
  target_sources(oct_core PRIVATE
    src/processing/gpu_smoke.cu
    src/processing/background_subtraction_cuda.cu
  )
  target_compile_definitions(oct_core PUBLIC OCT_HAS_CUDA=1)
else()
  target_sources(oct_core PRIVATE
    src/processing/gpu_smoke_cpu.cpp
    src/processing/background_subtraction_nocuda.cpp
  )
endif()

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

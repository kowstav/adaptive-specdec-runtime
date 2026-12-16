cmake_minimum_required(VERSION 3.22)
project(specdec_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SPECDEC_BUILD_CUDA "Build CUDA kernels in addition to C++20 reference engine" OFF)

add_library(specdec_engine STATIC
  cpp/src/cpu_reference.cpp
  cpp/src/engine_c_api.cpp
)

target_include_directories(specdec_engine PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)

target_compile_options(specdec_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Werror>
)

if(SPECDEC_BUILD_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;89;90")
  endif()

  add_library(specdec_cuda_kernels OBJECT
    cpp/src/kernels/paged_kv_attention.cu
    cpp/src/kernels/fused_w4a16_gemv.cu
    cpp/src/kernels/speculative_verify.cu
  )
  target_include_directories(specdec_cuda_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
  )
  target_compile_options(specdec_cuda_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-Xptxas=-v>
  )

  add_executable(specdec_cuda_bench
    cpp/tests/test_cuda_kernels.cu
  )
  target_link_libraries(specdec_cuda_bench PRIVATE specdec_cuda_kernels specdec_engine)
  target_compile_options(specdec_cuda_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math>
  )
endif()

enable_testing()

add_executable(specdec_cpp_tests
  cpp/tests/test_engine.cpp
)
target_link_libraries(specdec_cpp_tests PRIVATE specdec_engine)
target_compile_options(specdec_cpp_tests PRIVATE -O3 -Wall -Wextra -Werror)
add_test(NAME specdec_cpp_tests COMMAND specdec_cpp_tests)

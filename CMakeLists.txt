cmake_minimum_required(VERSION 3.18)
project(DiceRNN LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(DICERNN_AVX512      "Enable AVX-512F/BW/FMA/F16C SIMD kernels (Zen 4 / Skylake-X+)" ON)
option(DICERNN_AVX2        "Enable AVX2/FMA/F16C SIMD kernels" ON)
option(DICERNN_ENABLE_CUDA "Build native CUDA + cuBLAS GPU training backend (kernels/train_gpu.cu)" OFF)
option(DICERNN_ENABLE_HIP  "Build native ROCm HIP + rocBLAS GPU training backend" OFF)

add_library(dicernn_core STATIC
    src/ops.c
    src/tokenizer.cpp
    src/alu_expert.cpp
    src/vm_expert.cpp
    src/model.cpp
    src/server.cpp
    src/train_cpu.cpp
)

target_include_directories(dicernn_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(dicernn_core PRIVATE /W3 /O2 /Oi /Ot)
    if(DICERNN_AVX512)
        target_compile_options(dicernn_core PRIVATE /arch:AVX512)
    elseif(DICERNN_AVX2)
        target_compile_options(dicernn_core PRIVATE /arch:AVX2)
    endif()
    target_compile_definitions(dicernn_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_link_libraries(dicernn_core PUBLIC ws2_32)
else()
    target_compile_options(dicernn_core PRIVATE -O3 -Wall -Wextra -march=native)
    target_link_libraries(dicernn_core PUBLIC pthread m)
endif()

if(DICERNN_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89")
    endif()
    add_library(dicernn_gpu STATIC kernels/train_gpu.cu)
    target_include_directories(dicernn_gpu PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    )
    set_target_properties(dicernn_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(dicernn_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>)
    target_compile_definitions(dicernn_gpu PUBLIC DICERNN_HAS_CUDA=1)
    target_compile_definitions(dicernn_core PUBLIC DICERNN_HAS_CUDA=1)
    target_link_libraries(dicernn_gpu PUBLIC CUDA::cudart CUDA::cublas)
    target_link_libraries(dicernn_core PUBLIC dicernn_gpu)
endif()

add_executable(dicernn-cli src/cli_main.cpp)
target_link_libraries(dicernn-cli PRIVATE dicernn_core)

add_executable(dicernn-server src/server_main.cpp)
target_link_libraries(dicernn-server PRIVATE dicernn_core)

add_executable(dicernn-train src/train_main.cpp)
target_link_libraries(dicernn-train PRIVATE dicernn_core)

add_executable(dicernn-tests tests/test_dicernn.cpp)
target_link_libraries(dicernn-tests PRIVATE dicernn_core)

if(MSVC)
    foreach(tgt dicernn-cli dicernn-server dicernn-train dicernn-tests)
        target_compile_options(${tgt} PRIVATE /W3 /O2)
        target_compile_definitions(${tgt} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    endforeach()
endif()

enable_testing()
add_test(NAME dicernn_unit_and_e2e COMMAND dicernn-tests WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

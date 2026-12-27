cmake_minimum_required(VERSION 3.24)
project(t-rex-engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Static C runtime: the exe then runs on PCs without the Visual C++ redistributable.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# NVIDIA targets: RTX 30 = sm_86, RTX 40 = sm_89, RTX 50 = sm_120 (plus sm_80 and sm_90 for data-center cards).
# The extra sm_120 PTX lets newer GPUs JIT-compile the kernels.
# Override with -DTREX_CUDA_ARCHS=86 for a single-arch development build.
if(NOT DEFINED TREX_CUDA_ARCHS)
    set(TREX_CUDA_ARCHS "80-real;86-real;89-real;90-real;120-real;120-virtual")
endif()
set(CMAKE_CUDA_ARCHITECTURES "${TREX_CUDA_ARCHS}")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>
        $<$<COMPILE_LANGUAGE:CXX>:/MP>
        $<$<COMPILE_LANGUAGE:CXX>:/DNOMINMAX>
        $<$<COMPILE_LANGUAGE:CXX>:/D_CRT_SECURE_NO_WARNINGS>
        $<$<COMPILE_LANGUAGE:CXX>:/W3>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    )
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2,/arch:AVX2,/utf-8,/DNOMINMAX,/D_CRT_SECURE_NO_WARNINGS>
    )
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-mavx2>
        $<$<COMPILE_LANGUAGE:CXX>:-mfma>
        $<$<COMPILE_LANGUAGE:CXX>:-mf16c>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-mavx2,-mfma,-mf16c>
    )
endif()

add_library(trex_core STATIC
    src/core/tekken.cpp
    src/chat/chat_format.cpp
    src/chat/json_grammar.cpp
    src/core/ncq_loader.cpp
    src/kernels/df11_int8_ops.cu
    src/kernels/gdp_dsa_ops.cu
    src/kernels/mkcp_moe_ops.cu
    src/kernels/cptc16_moe_ops.cu
    src/kernels/cptc16_dense_ops.cu
    src/kernels/moe_handoff.cu
    src/kernels/drafter_ops.cu
    src/runtime/drafter.cpp
    src/runtime/speculation.cpp
    src/cpu/moe_pool.cpp
    src/cpu/moe_cpu.cpp
    src/cpu/moe_cpu_avx512.cpp
    src/runtime/cpu_moe_hybrid.cpp
    src/runtime/moe_cache.cpp
    src/runtime/trex_engine.cpp
    src/runtime/sampler.cpp
    src/runtime/doctor.cpp
    src/vision/image_prep.cpp
    src/vision/image_encoder.cpp
    src/vision/vision_kernels.cu
    src/server/http_server.cpp
    src/server/generation.cpp
    src/server/api_common.cpp
    src/server/api_openai.cpp
    src/server/api_anthropic.cpp
    src/server/api_responses.cpp
)
target_include_directories(trex_core PUBLIC src)
if(WIN32)
    target_link_libraries(trex_core PUBLIC CUDA::cudart_static ws2_32 Synchronization windowscodecs ole32)
else()
    target_link_libraries(trex_core PUBLIC CUDA::cudart_static Threads::Threads dl)
endif()
if(MSVC)
    # AVX-512 VBMI/VNNI CPTC16 decode path lives in one TU; runtime CPUID-gated.
    set_source_files_properties(src/cpu/moe_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(src/cpu/moe_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx2;-mfma")
endif()

add_executable(t-rex-engine
    src/main.cpp
)
target_link_libraries(t-rex-engine PRIVATE trex_core CUDA::cudart_static)
if(WIN32)
    target_link_libraries(t-rex-engine PRIVATE ws2_32)
endif()

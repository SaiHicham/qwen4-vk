cmake_minimum_required(VERSION 3.24)
project(qwen4_vk VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)
find_program(GLSLC_EXECUTABLE
    NAMES glslc glslc.exe
    HINTS "$ENV{VULKAN_SDK}/Bin" "${Vulkan_INCLUDE_DIRS}/../Bin"
    REQUIRED
)

add_library(qwen4_core STATIC
    src/gguf.cpp
    src/quant.cpp
    src/tokenizer.cpp
    src/model.cpp
    src/vram_budget.cpp
    src/vk_probe.cpp
    src/vk_ctx.cpp
    src/vk_alloc.cpp
    src/vk_iq_luts.cpp
    src/cpu_moe_pool.cpp
    src/vk_expert_cache.cpp
    src/vk_model.cpp
)

target_include_directories(qwen4_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(qwen4_core
    PUBLIC
        Vulkan::Vulkan
)

if(MSVC)
    target_compile_options(qwen4_core PRIVATE
        /W4
        /EHsc
        /utf-8
        /fp:precise
        $<$<CONFIG:Release>:/O2;/arch:AVX2>
    )
    target_compile_definitions(qwen4_core PUBLIC
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
else()
    target_compile_options(qwen4_core PRIVATE -Wall -Wextra)
endif()

add_executable(qwen4_inspect
    src/inspect_main.cpp
)
target_link_libraries(qwen4_inspect PRIVATE qwen4_core)
if(MSVC)
    target_compile_options(qwen4_inspect PRIVATE /W4 /EHsc /utf-8 /fp:precise $<$<CONFIG:Release>:/O2;/arch:AVX2>)
endif()

add_executable(qwen4_ref
    src/ref_main.cpp
)
target_link_libraries(qwen4_ref PRIVATE qwen4_core)
if(MSVC)
    target_compile_options(qwen4_ref PRIVATE /W4 /EHsc /utf-8 /fp:precise $<$<CONFIG:Release>:/O2;/arch:AVX2>)
endif()

set(QWEN4_SHADER_NAMES
    f32_gemv.comp
    bf16_gemv.comp
    q8_0_gemv.comp
    q4_k_gemv.comp
    q5_k_gemv.comp
    q6_k_gemv.comp
    iq4_xs_gemv.comp
    iq1_m_moe.comp
    iq2_xxs_moe.comp
    iq2_xs_moe.comp
    iq2_s_moe.comp
    iq3_xxs_moe.comp
    iq3_s_moe.comp
    rms_norm.comp
    hc_mix_gate.comp
    hc_write.comp
    ple_layer1.comp
    silu_mul.comp
    softmax_topk8.comp
    gdn_step.comp
    qsa_decode.comp
    qsa_index.comp
    f32_to_f16.comp
    dequant_dense_f16.comp
    dequant_iq_f16.comp
    coop_gemm.comp
    moe_batch_ops.comp
    gdn_prefill.comp
    qsa_prefill.comp
)

set(QWEN4_SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
set(QWEN4_SPV_FILES "")
foreach(SHADER_NAME IN LISTS QWEN4_SHADER_NAMES)
    get_filename_component(SHADER_STEM "${SHADER_NAME}" NAME_WE)
    set(SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_NAME}")
    set(SHADER_DST "${QWEN4_SHADER_OUTPUT_DIR}/${SHADER_STEM}.spv")
    add_custom_command(
        OUTPUT "${SHADER_DST}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QWEN4_SHADER_OUTPUT_DIR}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O "${SHADER_SRC}" -o "${SHADER_DST}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling SPIR-V shader ${SHADER_NAME}"
        VERBATIM
    )
    list(APPEND QWEN4_SPV_FILES "${SHADER_DST}")
endforeach()

add_custom_target(qwen4_shaders ALL DEPENDS ${QWEN4_SPV_FILES})

add_executable(qwen4_vk_bench
    src/vk_bench_main.cpp
)
add_dependencies(qwen4_vk_bench qwen4_shaders)
target_link_libraries(qwen4_vk_bench PRIVATE qwen4_core Vulkan::Vulkan)
target_compile_definitions(qwen4_vk_bench PRIVATE
    QWEN4_DEFAULT_SHADER_DIR="${QWEN4_SHADER_OUTPUT_DIR}"
)
if(MSVC)
    target_compile_options(qwen4_vk_bench PRIVATE /W4 /EHsc /utf-8 /fp:precise $<$<CONFIG:Release>:/O2;/arch:AVX2>)
endif()

add_executable(qwen4_vk_ref
    src/vk_ref_main.cpp
)
add_dependencies(qwen4_vk_ref qwen4_shaders)
target_link_libraries(qwen4_vk_ref PRIVATE qwen4_core Vulkan::Vulkan)
target_compile_definitions(qwen4_vk_ref PRIVATE
    QWEN4_DEFAULT_SHADER_DIR="${QWEN4_SHADER_OUTPUT_DIR}"
)
if(MSVC)
    target_compile_options(qwen4_vk_ref PRIVATE /W4 /EHsc /utf-8 /fp:precise $<$<CONFIG:Release>:/O2;/arch:AVX2>)
endif()

add_executable(qwen4_vk_server
    src/server_main.cpp
)
add_dependencies(qwen4_vk_server qwen4_shaders)
target_include_directories(qwen4_vk_server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(qwen4_vk_server PRIVATE qwen4_core Vulkan::Vulkan ws2_32)
target_compile_definitions(qwen4_vk_server PRIVATE
    QWEN4_DEFAULT_SHADER_DIR="${QWEN4_SHADER_OUTPUT_DIR}"
)
if(MSVC)
    target_compile_options(qwen4_vk_server PRIVATE /W4 /EHsc /utf-8 /fp:precise $<$<CONFIG:Release>:/O2;/arch:AVX2>)
endif()

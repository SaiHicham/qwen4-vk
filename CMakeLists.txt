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
    f32_gemv_pack2.comp
    bf16_gemv.comp
    bf16_gemv_pack4.comp
    q8_0_gemv.comp
    q8_0_gate_up_silu.comp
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
    q4_k_moe.comp
    rms_norm.comp
    hc_mix_gate.comp
    hc_prefill_ops.comp
    hc_write.comp
    hc_write_rms_norm.comp
    hc_down_silu.comp
    hc_up_mix.comp
    ple_layer1.comp
    silu_mul.comp
    softmax_topk8.comp
    argmax_f32.comp
    emb_lookup_bf16.comp
    gdn_step.comp
    qsa_decode.comp
    qsa_index.comp
    kv_promote.comp
    kv_int4_asym_encode.comp
    qsa_decode_int4_aux.comp
    qsa_decode_int4_c64.comp
    qsa_prefill_int4_c64.comp
    qsa_prefill_fa_int4_c64.comp
    kv_promote_int4_c64.comp
    f32_to_f16.comp
    dequant_dense_f16.comp
    dequant_iq_f16.comp
    coop_gemm.comp
    coop_gemm_dense.comp
    moe_batch_ops.comp
    verify_moe_group.comp
    gdn_prefill.comp
    qsa_prefill.comp
    qsa_prefill_fa.comp
    emb_bcast.comp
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

set(COOP_GEMM_DENSE_BM64_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/coop_gemm_dense.comp")
foreach(DVARIANT IN ITEMS
    "bm64:-DCOOP_BM64"
    "bm128:-DCOOP_BM128"
    "bm128_bn128:-DCOOP_BM128_BN128"
    "bm64_bn128:-DCOOP_BM64_BN128"
)
    string(REPLACE ":" ";" DVPAIR "${DVARIANT}")
    list(GET DVPAIR 0 DVNAME)
    list(GET DVPAIR 1 DVFLAGS_STR)
    string(REPLACE ";" ";" DVFLAGS "${DVFLAGS_STR}")
    set(DV_DST "${QWEN4_SHADER_OUTPUT_DIR}/coop_gemm_dense_${DVNAME}.spv")
    add_custom_command(
        OUTPUT "${DV_DST}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QWEN4_SHADER_OUTPUT_DIR}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O ${DVFLAGS} "${COOP_GEMM_DENSE_BM64_SRC}" -o "${DV_DST}"
        DEPENDS "${COOP_GEMM_DENSE_BM64_SRC}"
        COMMENT "Compiling SPIR-V shader coop_gemm_dense_${DVNAME}.comp"
        VERBATIM
    )
    list(APPEND QWEN4_SPV_FILES "${DV_DST}")
endforeach()

set(COOP_GEMM_IQ_VARIANTS
    "iq3_s:IQ_QTYPE_IQ3_S:"
    "iq3_xxs:IQ_QTYPE_IQ3_XXS:"
    "iq2_xxs:IQ_QTYPE_IQ2_XXS:"
    "iq2_xs:IQ_QTYPE_IQ2_XS:"
    "iq2_s:IQ_QTYPE_IQ2_S:-DNO_LDS_LUT"
    "iq1_m:IQ_QTYPE_IQ1_M:-DNO_LDS_LUT"
)
foreach(VARIANT IN LISTS COOP_GEMM_IQ_VARIANTS)
    string(REPLACE ":" ";" VPAIR "${VARIANT}")
    list(GET VPAIR 0 VNAME)
    list(GET VPAIR 1 VDEF)
    list(GET VPAIR 2 VEXTRA)
    set(SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/coop_gemm_iq.comp")
    set(SHADER_DST "${QWEN4_SHADER_OUTPUT_DIR}/coop_gemm_${VNAME}.spv")
    add_custom_command(
        OUTPUT "${SHADER_DST}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QWEN4_SHADER_OUTPUT_DIR}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O "-D${VDEF}" ${VEXTRA} "${SHADER_SRC}" -o "${SHADER_DST}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling SPIR-V shader coop_gemm_${VNAME}.comp"
        VERBATIM
    )
    list(APPEND QWEN4_SPV_FILES "${SHADER_DST}")
    set(SHADER_DST_64 "${QWEN4_SHADER_OUTPUT_DIR}/coop_gemm_${VNAME}_bm64.spv")
    add_custom_command(
        OUTPUT "${SHADER_DST_64}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QWEN4_SHADER_OUTPUT_DIR}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O "-D${VDEF}" ${VEXTRA} -DCOOP_BM64 "${SHADER_SRC}" -o "${SHADER_DST_64}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling SPIR-V shader coop_gemm_${VNAME}_bm64.comp"
        VERBATIM
    )
    list(APPEND QWEN4_SPV_FILES "${SHADER_DST_64}")
    set(SHADER_DST_128 "${QWEN4_SHADER_OUTPUT_DIR}/coop_gemm_${VNAME}_bm128.spv")
    add_custom_command(
        OUTPUT "${SHADER_DST_128}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QWEN4_SHADER_OUTPUT_DIR}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O "-D${VDEF}" ${VEXTRA} -DCOOP_BM128 "${SHADER_SRC}" -o "${SHADER_DST_128}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling SPIR-V shader coop_gemm_${VNAME}_bm128.comp"
        VERBATIM
    )
    list(APPEND QWEN4_SPV_FILES "${SHADER_DST_128}")
endforeach()

add_custom_command(
    OUTPUT "${QWEN4_SHADER_OUTPUT_DIR}/gdn_prefill_zbar_c4.spv"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${QWEN4_SHADER_OUTPUT_DIR}"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -DGDN_COLS_PER_SG_4 "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gdn_prefill_zbar.comp" -o "${QWEN4_SHADER_OUTPUT_DIR}/gdn_prefill_zbar_c4.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gdn_prefill_zbar.comp"
    COMMENT "Compiling SPIR-V shader gdn_prefill_zbar_c4.comp"
    VERBATIM
)
list(APPEND QWEN4_SPV_FILES
    "${QWEN4_SHADER_OUTPUT_DIR}/gdn_prefill_zbar_c4.spv"
)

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

cmake_minimum_required(VERSION 3.24)
project(ramyainference LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|amd64")
    message(FATAL_ERROR "ramyainference needs an x86-64 CPU (the hot kernels are x86 JIT code).")
endif()

if(WIN32)
    add_compile_definitions(
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
    )
else()
    # Linux (Colab / cloud GPUs): Win32-on-POSIX shim + native I/O, futex parking and System V JIT thunks.
    # x86-64-v3 = AVX2/FMA/F16C/BMI2, the floor every intrinsic path assumes; wider ISAs are picked by the JIT.
    find_package(Threads REQUIRED)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
    add_compile_options(-march=x86-64-v3 -mtune=generic -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function
                        -Wno-unused-variable -Wno-unused-but-set-variable -Wno-sign-compare)
endif()

# Base binary stays SSE4.2-compatible; hot paths use CPUID + runtime Xbyak JIT (AVX2/VNNI/AVX-512).
if(MSVC)
    add_compile_options(/W4 /permissive- /EHsc /utf-8 /bigobj)
    add_compile_options($<$<CONFIG:Release>:/Oi> $<$<CONFIG:Release>:/Ot>)
endif()

add_library(xxhash STATIC third_party/xxhash/xxhash.c)
target_include_directories(xxhash PUBLIC third_party/xxhash)

add_library(winfer_core STATIC
    src/core/types.cpp
    src/core/sha256.cpp
    src/core/gguf.cpp
    src/core/json_min.cpp
    src/core/safetensors.cpp
    src/core/thread_pool.cpp
    src/core/sampling.cpp
    src/core/grammar.cpp
    src/core/packed_format.cpp
    $<IF:$<BOOL:${WIN32}>,src/win32_io/io_engine.cpp,src/win32_io/io_engine_posix.cpp>
    $<$<NOT:$<BOOL:${WIN32}>>:src/platform/posix_win32.cpp>
    src/memory_gov/memory_gov.cpp
    src/jit_x86/cpu_probe.cpp
    src/jit_x86/jit_arena.cpp
    src/jit_x86/jit_kernels.cpp
    src/jit_x86/kv_quant.cpp
    src/kernels/ref_kernels.cpp
    src/kernels/bf16.cpp
    src/kernels/iq4.cpp
    src/kernels/kquant.cpp
    src/core/moe_cache.cpp
    src/kernels/nvfp4.cpp
    src/tokenizer/tokenizer.cpp
    src/models/qwen3.cpp
    src/models/qwen35.cpp
    src/models/vision.cpp
    src/models/inkling2.cpp
    src/models/looped_adapter.cpp
    src/models/lora.cpp
    src/speculative/suffix_decoder.cpp
    src/gpu_vk/vk_backend.cpp
    src/gpu_cuda/cuda_driver.cpp
    src/gpu_cuda/cuda_backend.cpp
    src/gpu_cuda/cuda_decoder.cpp src/gpu_cuda/qwen35_decoder.cpp
)
target_compile_definitions(winfer_core PUBLIC XXH_STATIC_LINKING_ONLY)
target_include_directories(winfer_core PUBLIC src)
target_include_directories(winfer_core SYSTEM PUBLIC
    third_party/xbyak
    third_party/xxhash
)
if(WIN32)
    target_link_libraries(winfer_core PUBLIC
        xxhash
        kernel32
        advapi32
        bcrypt
        dxgi
        synchronization
        psapi
    )
else()
    target_link_libraries(winfer_core PUBLIC xxhash Threads::Threads ${CMAKE_DL_LIBS})
endif()

# The chat web page is embedded in the executable: src/app/webui/index.html -> webui_html.inc (byte array).
set(WEBUI_SRC ${CMAKE_SOURCE_DIR}/src/app/webui/index.html)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${WEBUI_SRC})
file(READ ${WEBUI_SRC} WEBUI_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," WEBUI_BYTES "${WEBUI_HEX}")
file(WRITE ${CMAKE_BINARY_DIR}/generated/webui_html.inc
     "static const unsigned char kWebUiHtml[] = {${WEBUI_BYTES}0x00};
")

# llama.cpp's chat web UI (MIT, prebuilt, see third_party/llama-ui/README.md), gzipped into the executable.
set(LLAMA_UI_ARCHIVE ${CMAKE_SOURCE_DIR}/third_party/llama-ui/llama-ui-b12669.tar.gz)
set(LLAMA_UI_CPP ${CMAKE_BINARY_DIR}/generated/llama_ui_assets.cpp)
add_custom_command(
    OUTPUT ${LLAMA_UI_CPP}
    COMMAND ${CMAKE_COMMAND} -DARCHIVE=${LLAMA_UI_ARCHIVE} -DOUT=${LLAMA_UI_CPP}
            -DWORK=${CMAKE_BINARY_DIR}/llama_ui_work -DEXTRA_JS=${CMAKE_SOURCE_DIR}/src/app/webui/models_panel.js
            -P ${CMAKE_SOURCE_DIR}/cmake/embed_llama_ui.cmake
    DEPENDS ${LLAMA_UI_ARCHIVE} ${CMAKE_SOURCE_DIR}/cmake/embed_llama_ui.cmake ${CMAKE_SOURCE_DIR}/src/app/webui/models_panel.js
    COMMENT "Embedding the llama.cpp web UI"
    VERBATIM)

add_executable(ramyainfer src/app/main.cpp src/app/server.cpp src/app/api_compat.cpp src/app/engine.cpp src/app/chat_cli.cpp src/app/model_store.cpp
               ${LLAMA_UI_CPP})
target_include_directories(ramyainfer PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_include_directories(ramyainfer PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(ramyainfer PRIVATE winfer_core)
if(WIN32)
    target_link_libraries(ramyainfer PRIVATE ws2_32 shell32 ole32)
endif()

add_executable(test_slice1 tests/test_slice1.cpp)
target_link_libraries(test_slice1 PRIVATE winfer_core)

add_executable(test_slice2_kernels tests/test_slice2_kernels.cpp)
target_link_libraries(test_slice2_kernels PRIVATE winfer_core)

add_executable(test_slice2 tests/test_slice2.cpp)
target_link_libraries(test_slice2 PRIVATE winfer_core)

add_executable(test_slice3_kernels tests/test_slice3_kernels.cpp)
target_link_libraries(test_slice3_kernels PRIVATE winfer_core)

add_executable(test_slice3 tests/test_slice3.cpp)
target_link_libraries(test_slice3 PRIVATE winfer_core)

add_executable(test_inkling2 tests/test_inkling2.cpp)
target_link_libraries(test_inkling2 PRIVATE winfer_core)

add_executable(test_slice4 tests/test_slice4.cpp)
target_link_libraries(test_slice4 PRIVATE winfer_core)

add_executable(test_cuda tests/test_cuda.cpp)
target_link_libraries(test_cuda PRIVATE winfer_core)

add_executable(test_features tests/test_features.cpp)
target_link_libraries(test_features PRIVATE winfer_core)

add_executable(test_chat tests/test_chat.cpp src/app/engine.cpp)
target_include_directories(test_chat PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test_chat PRIVATE winfer_core)

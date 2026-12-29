# Tests
add_executable(battlemage-test-device
    test_device.cpp
)
target_link_libraries(battlemage-test-device PRIVATE battlemage-core)
add_test(NAME battlemage-test-device COMMAND battlemage-test-device)

add_executable(battlemage-test-memory
    test_memory.cpp
)
target_link_libraries(battlemage-test-memory PRIVATE battlemage-core)
add_test(NAME battlemage-test-memory COMMAND battlemage-test-memory)

add_executable(battlemage-test-tokenizer
    test_tokenizer.cpp
)
target_link_libraries(battlemage-test-tokenizer PRIVATE battlemage-core)
add_test(NAME battlemage-test-tokenizer COMMAND battlemage-test-tokenizer)

add_executable(battlemage-test-sampling
    test_sampling.cpp
)
target_link_libraries(battlemage-test-sampling PRIVATE battlemage-core)
add_test(NAME battlemage-test-sampling COMMAND battlemage-test-sampling)

add_executable(battlemage-test-json
    test_json.cpp
)
target_link_libraries(battlemage-test-json PRIVATE battlemage-core)
add_test(NAME battlemage-test-json COMMAND battlemage-test-json)

add_executable(battlemage-test-nemochonk-config
    test_nemochonk_config.cpp
)
target_link_libraries(battlemage-test-nemochonk-config PRIVATE battlemage-core)
add_test(NAME battlemage-test-nemochonk-config
    COMMAND battlemage-test-nemochonk-config
            "${CMAKE_SOURCE_DIR}/docs/fixtures/nemochonk-params.json")

add_executable(battlemage-test-nemochonk-cpu
    test_nemochonk_cpu.cpp
)
target_link_libraries(battlemage-test-nemochonk-cpu PRIVATE battlemage-cpu)
target_include_directories(battlemage-test-nemochonk-cpu PRIVATE
    ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
)
add_test(NAME battlemage-test-nemochonk-cpu COMMAND battlemage-test-nemochonk-cpu)

add_executable(battlemage-test-quant
    test_quant.cpp
)
target_link_libraries(battlemage-test-quant PRIVATE battlemage-core battlemage-quant battlemage-gguf)
target_include_directories(battlemage-test-quant PRIVATE
    ${CMAKE_SOURCE_DIR}/battlemage-quant/include
    ${CMAKE_SOURCE_DIR}/battlemage-gguf/include
)
add_test(NAME battlemage-test-quant COMMAND battlemage-test-quant)

if(BATTLEMAGE_USE_SYCL)
    add_executable(battlemage-test-sycl-kernels
        test_sycl_kernels.cpp
    )
    target_link_libraries(battlemage-test-sycl-kernels PRIVATE
        battlemage-core
        battlemage-kernels
        battlemage-cpu
    )
    target_include_directories(battlemage-test-sycl-kernels PRIVATE
        ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
        ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
    )
    add_test(NAME battlemage-test-sycl-kernels COMMAND battlemage-test-sycl-kernels)

    add_executable(battlemage-test-quant-sycl
        test_quant_sycl.cpp
    )
    target_link_libraries(battlemage-test-quant-sycl PRIVATE
        battlemage-core
        battlemage-kernels
        battlemage-quant
        battlemage-cpu
    )
    target_include_directories(battlemage-test-quant-sycl PRIVATE
        ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
        ${CMAKE_SOURCE_DIR}/battlemage-quant/include
        ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
    )
    add_test(NAME battlemage-test-quant-sycl COMMAND battlemage-test-quant-sycl)
endif()

add_executable(battlemage-test-gpu-inference
    test_gpu_inference.cpp
)
target_link_libraries(battlemage-test-gpu-inference PRIVATE
    battlemage-core
    battlemage-runtime
    battlemage-gguf
    battlemage-cpu
    battlemage-kernels
)
target_include_directories(battlemage-test-gpu-inference PRIVATE
    ${CMAKE_SOURCE_DIR}/battlemage-runtime/include
    ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
    ${CMAKE_SOURCE_DIR}/battlemage-gguf/include
    ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
)
add_test(NAME battlemage-test-gpu-inference COMMAND battlemage-test-gpu-inference)

add_executable(battlemage-test-paged-kv
    test_paged_kv.cpp
)
target_link_libraries(battlemage-test-paged-kv PRIVATE
    battlemage-core
    battlemage-runtime
    battlemage-gguf
    battlemage-cpu
    battlemage-kernels
)
target_include_directories(battlemage-test-paged-kv PRIVATE
    ${CMAKE_SOURCE_DIR}/battlemage-runtime/include
    ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
    ${CMAKE_SOURCE_DIR}/battlemage-gguf/include
    ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
)
add_test(NAME battlemage-test-paged-kv COMMAND battlemage-test-paged-kv)

add_executable(battlemage-test-qwen4
    test_qwen4.cpp
)
target_link_libraries(battlemage-test-qwen4 PRIVATE
    battlemage-core
    battlemage-runtime
    battlemage-gguf
    battlemage-quant
    battlemage-kernels
    battlemage-cpu
)
target_include_directories(battlemage-test-qwen4 PRIVATE
    ${CMAKE_SOURCE_DIR}/battlemage-runtime/include
    ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
    ${CMAKE_SOURCE_DIR}/battlemage-gguf/include
    ${CMAKE_SOURCE_DIR}/battlemage-quant/include
    ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
)
add_test(NAME battlemage-test-qwen4 COMMAND battlemage-test-qwen4)

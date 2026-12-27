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

add_executable(battlemage-test-quant
    test_quant.cpp
)
target_link_libraries(battlemage-test-quant PRIVATE battlemage-core battlemage-quant battlemage-gguf)
target_include_directories(battlemage-test-quant PRIVATE
    ${CMAKE_SOURCE_DIR}/../battlemage-quant/include
    ${CMAKE_SOURCE_DIR}/../battlemage-gguf/include
)
add_test(NAME battlemage-test-quant COMMAND battlemage-test-quant)

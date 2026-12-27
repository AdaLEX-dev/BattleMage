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

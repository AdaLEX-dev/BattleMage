# battlemage-cpu
# CPU reference inference kernels (baseline correctness for M2)

add_library(battlemage-cpu STATIC
    src/cpu_kernels.cpp
    src/nemochonk_cpu.cpp
    src/qwen4_cpu.cpp
)

target_include_directories(battlemage-cpu PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
    ${CMAKE_SOURCE_DIR}/battlemage-gguf/include
    ${CMAKE_SOURCE_DIR}/battlemage-quant/include
)

target_link_libraries(battlemage-cpu PUBLIC
    battlemage-core
    battlemage-gguf
    battlemage-quant
)

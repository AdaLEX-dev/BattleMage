# battlemage-quant
# Quantization / dequantization kernels: INT4, INT3, INT2, FP8, BF16

add_library(battlemage-quant STATIC
    src/quant.cpp
)

target_include_directories(battlemage-quant PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-quant/include
    ${CMAKE_SOURCE_DIR}/battlemage-gguf/include
)

target_link_libraries(battlemage-quant PRIVATE battlemage-core)

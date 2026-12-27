# battlemage-runtime
# Inference loop, paged KV cache, sampling, model runner

add_library(battlemage-runtime STATIC
    src/runtime.cpp
    src/batch_scheduler.cpp
)

target_include_directories(battlemage-runtime PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-runtime/include
    ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
    ${CMAKE_SOURCE_DIR}/battlemage-core/include
    ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
    ${CMAKE_SOURCE_DIR}/battlemage-quant/include
)

target_link_libraries(battlemage-runtime PRIVATE
    battlemage-core
    battlemage-gguf
    battlemage-quant
    battlemage-kernels
    battlemage-cpu
)

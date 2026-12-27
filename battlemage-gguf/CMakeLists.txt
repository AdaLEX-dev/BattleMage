# battlemage-gguf
# GGUF model format reader / loader (read support for compatibility with llama.cpp models)

add_library(battlemage-gguf STATIC
    src/gguf_reader.cpp
)

target_include_directories(battlemage-gguf PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-gguf/include
)

target_link_libraries(battlemage-gguf PRIVATE battlemage-core)

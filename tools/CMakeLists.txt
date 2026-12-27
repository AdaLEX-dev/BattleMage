# tools
add_executable(battlemage
    main.cpp
)

target_include_directories(battlemage PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-core/include
    ${CMAKE_SOURCE_DIR}/battlemage-runtime/include
    ${CMAKE_SOURCE_DIR}/battlemage-cpu/include
)

target_link_libraries(battlemage PRIVATE
    battlemage-core
    battlemage-runtime
)

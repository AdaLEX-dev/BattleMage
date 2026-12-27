# tools
add_executable(battlemage
    main.cpp
)

target_include_directories(battlemage PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-core/include
)

target_link_libraries(battlemage PRIVATE battlemage-core)

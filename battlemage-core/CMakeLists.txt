# battlemage-core
# Core engine: scheduler, memory manager, device abstraction, tensor types

add_library(battlemage-core STATIC
    src/device.cpp
    src/json.cpp
    src/memory.cpp
    src/nemochonk_config.cpp
    src/scheduler.cpp
    src/tensor.cpp
    src/tokenizer.cpp
)

target_include_directories(battlemage-core PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-core/include
)

if(BATTLEMAGE_USE_SYCL)
    target_sources(battlemage-core PRIVATE
        src/device_sycl.cpp
    )
    target_compile_definitions(battlemage-core PUBLIC BATTLEMAGE_USE_SYCL)
elseif(BATTLEMAGE_USE_OPENCL)
    target_sources(battlemage-core PRIVATE
        src/device_opencl.cpp
    )
    target_compile_definitions(battlemage-core PRIVATE BATTLEMAGE_USE_OPENCL)
    target_link_libraries(battlemage-core PRIVATE OpenCL::OpenCL)
endif()

target_compile_definitions(battlemage-core PUBLIC
    BATTLEMAGE_VERSION="${BATTLEMAGE_VERSION}"
    BATTLEMAGE_TARGET_GPU="${BATTLEMAGE_TARGET_GPU}"
)

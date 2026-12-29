# battlemage-kernels
# Xe2-HPG XMX compute kernels (SYCL/Level Zero primary, OpenCL fallback)

if(BATTLEMAGE_USE_SYCL)
    add_library(battlemage-kernels STATIC
        src/kernels_sycl.cpp
        src/kernels_exl3_wpack.cpp
    )
    target_compile_definitions(battlemage-kernels PUBLIC BATTLEMAGE_KERNELS_SYCL)
else()
    add_library(battlemage-kernels STATIC
        src/kernels.cpp
    )
endif()

target_include_directories(battlemage-kernels PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
)

target_link_libraries(battlemage-kernels PUBLIC battlemage-core)

if(BATTLEMAGE_USE_OPENCL AND NOT BATTLEMAGE_USE_SYCL)
    target_link_libraries(battlemage-kernels PRIVATE OpenCL::OpenCL)
    target_compile_definitions(battlemage-kernels PRIVATE BATTLEMAGE_KERNELS_OPENCL)
endif()

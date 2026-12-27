# battlemage-kernels
# Xe HPG XMX compute kernels (SYCL/Level Zero primary, OpenCL fallback)

add_library(battlemage-kernels STATIC
    src/kernels.cpp
)

target_include_directories(battlemage-kernels PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/battlemage-kernels/include
)

target_link_libraries(battlemage-kernels PRIVATE battlemage-core)

if(BATTLEMAGE_USE_SYCL)
    target_compile_definitions(battlemage-kernels PRIVATE BATTLEMAGE_KERNELS_SYCL)
elseif(BATTLEMAGE_USE_OPENCL)
    target_link_libraries(battlemage-kernels PRIVATE OpenCL::OpenCL)
    target_compile_definitions(battlemage-kernels PRIVATE BATTLEMAGE_KERNELS_OPENCL)
endif()

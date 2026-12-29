if(NOT TARGET mojo_swa)
    add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../swa" "${CMAKE_CURRENT_BINARY_DIR}/swa")
endif()
set(_swa_backward_source_dir "${CMAKE_CURRENT_LIST_DIR}")
mojo_native_asc_library(mojo_swa_backward
    "${_swa_backward_source_dir}/host.asc"
    "${_swa_backward_source_dir}/kernel_d256.asc"
    TORCH
    INCLUDES "${_swa_backward_source_dir}/../.." "${_swa_backward_source_dir}"
)
target_compile_definitions(_native PRIVATE MOJO_NATIVE_WITH_SWA_BACKWARD=1)
target_link_libraries(_native PRIVATE mojo_swa_backward)

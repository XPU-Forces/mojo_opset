if(TARGET mojo_swa)
    return()
endif()
set(_swa_source_dir "${CMAKE_CURRENT_LIST_DIR}")
mojo_native_asc_library(mojo_swa "${_swa_source_dir}/host.asc"
    TORCH
    INCLUDES "${_swa_source_dir}/../.." "${_swa_source_dir}"
)
target_compile_definitions(_native PRIVATE MOJO_NATIVE_WITH_SWA=1)
target_link_libraries(_native PRIVATE mojo_swa)

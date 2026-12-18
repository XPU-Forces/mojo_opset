if(MOJO_NATIVE_PROVIDER STREQUAL "npu_a2")
    set(_default_soc Ascend910B1)
    set(_default_asc_arch "dav-2201")
elseif(MOJO_NATIVE_PROVIDER STREQUAL "npu_a5")
    # Architecture-wide ASC kernels select DAV_3510 and query SKU resources at runtime.
    set(_default_soc "")
    set(_default_asc_arch "dav-3510")
elseif(MOJO_NATIVE_PROVIDER STREQUAL "npu_a5/sku_950pr")
    set(_default_soc Ascend950PR_9579)
    set(_default_asc_arch "dav-3510")
else()
    message(FATAL_ERROR "Unsupported NPU provider: '${MOJO_NATIVE_PROVIDER}'")
endif()
set(SOC_VERSION "${_default_soc}" CACHE STRING "CANN SoC name")
if(MOJO_NATIVE_PROVIDER STREQUAL "npu_a5/sku_950pr" AND NOT SOC_VERSION MATCHES "^Ascend950PR(_|$)")
    message(FATAL_ERROR "sku_950pr requires an Ascend950PR SoC, got '${SOC_VERSION}'")
endif()
set(CATLASS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/catlass" CACHE PATH "External CATLASS checkout")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit")
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ENV{ASCEND_HOME_PATH} "${ASCEND_CANN_PACKAGE_PATH}")

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
        "import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec('torch_npu').origin).parent)"
    RESULT_VARIABLE _query_status
    OUTPUT_VARIABLE TORCH_NPU_ROOT
    ERROR_VARIABLE _query_error
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT _query_status EQUAL 0)
    message(FATAL_ERROR "Cannot locate torch_npu with ${Python3_EXECUTABLE}: ${_query_error}")
endif()
set(TORCH_NPU_LIB_DIR "${TORCH_NPU_ROOT}/lib")
set(_cann_arch_dir "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux")
set(CMAKE_ASC_ARCHITECTURES "${_default_asc_arch}")
find_package(ASC REQUIRED HINTS "${_cann_arch_dir}/lib64/cmake")
enable_language(ASC)
if(NOT DEFINED CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG)
    set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG "${CMAKE_SHARED_LIBRARY_RUNTIME_CXX_FLAG}")
endif()
if(NOT DEFINED CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG_SEP)
    set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG_SEP "${CMAKE_SHARED_LIBRARY_RUNTIME_CXX_FLAG_SEP}")
endif()
# CANN changes this directory setting while loading its helpers. Restore it
# before creating operator libraries so their runtime dependencies retain RPATH.
set(CMAKE_SKIP_RPATH FALSE)
set(MOJO_ASCEND_INCLUDE_DIRS
    "${ASCEND_CANN_PACKAGE_PATH}/include"
    "${_cann_arch_dir}/include"
    "${_cann_arch_dir}/include/ascendc"
    "${_cann_arch_dir}/include/ascendc/basic_api"
    "${_cann_arch_dir}/asc"
    "${_cann_arch_dir}/asc/include"
    "${_cann_arch_dir}/asc/include/basic_api"
    "${_cann_arch_dir}/asc/include/interface"
    "${_cann_arch_dir}/ascendc/include"
    "${_cann_arch_dir}/ascendc/include/highlevel_api"
    "${_cann_arch_dir}/ascendc/include/basic_api"
    "${_cann_arch_dir}/ascendc/include/highlevel_api/impl"
    "${_cann_arch_dir}/ascendc/include/basic_api/impl"
    "${_cann_arch_dir}/ascendc/include/basic_api/interface"
)
set(_npu_link_dirs
    "${ASCEND_CANN_PACKAGE_PATH}/lib64"
    "${_cann_arch_dir}/lib64"
    "${_cann_arch_dir}/devlib"
    "${ASCEND_CANN_PACKAGE_PATH}/fwkacllib/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/driver/lib64"
    "/usr/local/Ascend/driver/lib64"
    "/usr/local/Ascend/driver/lib64/driver"
    "${TORCH_LIB_DIR}"
    "${TORCH_NPU_LIB_DIR}"
)
if(NOT DEFINED MOJO_EXTENSION_TARGET)
    set(MOJO_EXTENSION_TARGET _native)
endif()
# Also inherited by CANN's generated host-stub projects.
link_directories(${_npu_link_dirs})
target_link_directories(${MOJO_EXTENSION_TARGET} PRIVATE ${_npu_link_dirs})
target_include_directories(${MOJO_EXTENSION_TARGET} PRIVATE ${MOJO_ASCEND_INCLUDE_DIRS} "${TORCH_NPU_ROOT}/include")
target_link_libraries(${MOJO_EXTENSION_TARGET} PRIVATE torch_npu ascendcl dl)
set_property(TARGET ${MOJO_EXTENSION_TARGET} APPEND PROPERTY INSTALL_RPATH
    "${TORCH_NPU_LIB_DIR}" "${ASCEND_CANN_PACKAGE_PATH}/lib64")

# Triton links a device function into its own kernel. There is no host stub.
function(mojo_triton_bitcode name arch)
    find_program(_cce_compiler bisheng HINTS "${ASCEND_CANN_PACKAGE_PATH}/bin" REQUIRED)
    set(_source "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp")
    set(_bitcode "${CMAKE_CURRENT_BINARY_DIR}/${name}.bc")
    add_custom_command(OUTPUT "${_bitcode}"
        COMMAND "${_cce_compiler}" -x cce "--cce-aicore-arch=${arch}" --cce-aicore-only
            -O2 -ffp-contract=off ${ARGN} -c -emit-llvm "${_source}" -o "${_bitcode}"
        DEPENDS "${_source}" VERBATIM)
    add_custom_target(${name}_bitcode
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_bitcode}" "${MOJO_NATIVE_OUTPUT_DIR}/"
        DEPENDS "${_bitcode}" VERBATIM)
    add_dependencies(mojo_native ${name}_bitcode)
    set_property(GLOBAL APPEND PROPERTY MOJO_NATIVE_LIBRARIES "${name}.bc")
endfunction()

function(mojo_native_asc_library target)
    cmake_parse_arguments(ASC "CATLASS;TORCH" ""
        "SOURCES;INCLUDES;DEFINITIONS;COMPILE_OPTIONS;LIBRARIES;LINK_OPTIONS" ${ARGN})
    set(_sources ${ASC_SOURCES} ${ASC_UNPARSED_ARGUMENTS})
    if(NOT _sources)
        message(FATAL_ERROR "mojo_native_asc_library(${target}) requires at least one source file")
    endif()
    set(_includes "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/kernel"
        "${CMAKE_CURRENT_BINARY_DIR}" ${ASC_INCLUDES} ${MOJO_ASCEND_INCLUDE_DIRS})
    set(_rpath "$ORIGIN" "${ASCEND_CANN_PACKAGE_PATH}/lib64")
    if(ASC_CATLASS)
        if(NOT EXISTS "${CATLASS_ROOT}/include/catlass/catlass.hpp")
            message(FATAL_ERROR "CATLASS headers missing. Run git submodule update --init native/third_party/catlass or set CATLASS_ROOT.")
        endif()
        list(APPEND _includes "${CATLASS_ROOT}/include")
        configure_file("${CATLASS_ROOT}/LICENSE" "${MOJO_NATIVE_OUTPUT_DIR}/CATLASS_LICENSE.txt" COPYONLY)
        set_property(GLOBAL APPEND PROPERTY MOJO_NATIVE_NOTICES "CATLASS_LICENSE.txt")
    endif()
    if(ASC_TORCH)
        list(APPEND _includes ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_ROOT}/include")
        list(INSERT _rpath 1 "${TORCH_LIB_DIR}" "${TORCH_NPU_LIB_DIR}")
    endif()
    add_library(${target} SHARED ${_sources})
    target_include_directories(${target} PRIVATE ${_includes})
    if(ASC_TORCH)
        target_compile_options(${target} PRIVATE ${_torch_flags})
        target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES} torch_npu)
    endif()
    if(ASC_COMPILE_OPTIONS)
        target_compile_options(${target} PRIVATE ${ASC_COMPILE_OPTIONS})
    endif()
    if(ASC_DEFINITIONS)
        target_compile_definitions(${target} PRIVATE ${ASC_DEFINITIONS})
    endif()
    target_link_libraries(${target} PRIVATE ascendcl ${ASC_LIBRARIES})
    if(ASC_LINK_OPTIONS)
        target_link_options(${target} PRIVATE ${ASC_LINK_OPTIONS})
    endif()
    set_target_properties(${target} PROPERTIES
        LINKER_LANGUAGE ASC
        LIBRARY_OUTPUT_DIRECTORY "${MOJO_NATIVE_OUTPUT_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${MOJO_NATIVE_OUTPUT_DIR}"
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "${_rpath}"
    )
    set_property(GLOBAL APPEND PROPERTY MOJO_NATIVE_LIBRARIES "$<TARGET_FILE_NAME:${target}>")
endfunction()

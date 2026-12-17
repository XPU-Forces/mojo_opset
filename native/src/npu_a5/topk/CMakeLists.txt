mojo_native_asc_library(mojo_topk
    kernel/deepselect_bf16.asc
    kernel/deepselect_fp32.asc
    kernel/topk_rescan_fp32.asc
    COMPILE_OPTIONS -O2 -std=c++20
        -U__cpp_concepts -U__cpp_impl_three_way_comparison
        -mllvm -cce-aicore-dcpreload-args=false
    LIBRARIES "${_cann_arch_dir}/lib64/libascendc_runtime.a"
    LINK_OPTIONS -Wl,-Bsymbolic-functions
)

mojo_native_operator(topk mojo_topk)

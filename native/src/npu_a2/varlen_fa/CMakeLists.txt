mojo_native_asc_library(mojo_a2_varlen_fa kernel/varlen_fa.asc
    CATLASS
    DEFINITIONS CUSTOM_FA_ENABLE_SOFTMAX_FLASH_V2=0
)
mojo_native_operator(varlen_fa mojo_a2_varlen_fa)

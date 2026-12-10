#include "host.h"
#include "kernel/launch.h"
#include "common/npu.h"

#include <c10/core/DeviceGuard.h>
#include <limits>
#include <unordered_map>
#include <utility>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace mojo::native::a5 {
namespace {
uint32_t AivCores(int device) {
    static thread_local std::unordered_map<int, uint32_t> cache;
    auto& cores = cache[device];
    if (!cores) {
        int64_t count = 0;
        CheckAcl(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &count), "query AIV core count");
        TORCH_CHECK(count > 0, "AIV core count must be positive");
        cores = static_cast<uint32_t>(count);
    }
    return cores;
}
}  // namespace

std::tuple<std::optional<at::Tensor>, at::Tensor> TopKForward(
    const at::Tensor& input, int64_t k, bool sorted, const std::optional<at::Tensor>& end,
    at::ScalarType indices_type, bool sorted_index, const std::optional<at::Tensor>& output_idx,
    const std::optional<at::Tensor>& output_idx_offset, int64_t idx_fill,
    double value_fill, bool return_value, bool abort_when_nan_found) {
    const bool fp32 = input.scalar_type() == at::kFloat;
    TORCH_CHECK(is_npu(input) && (input.scalar_type() == at::kBFloat16 || fp32) && input.dim() == 2,
                "native topk_infer requires a 2D BF16 or FP32 NPU tensor");
    const c10::DeviceGuard guard(input.device());
    const auto batch = input.size(0), width = input.size(1);
    TORCH_CHECK(batch <= std::numeric_limits<uint32_t>::max() && width < MAX_VOCAB_SIZE,
                "native topk_infer requires B <= 2^32-1 and N < 2^21");
    TORCH_CHECK(k > 0 && k <= 4096, "topk must be in [1,4096]");
    TORCH_CHECK(!(sorted && sorted_index), "sorted and sorted_index cannot both be true");
    TORCH_CHECK(!(sorted && !return_value), "return_value must be true when sorted is true");
    if (fp32) {
        TORCH_CHECK(indices_type == at::kInt || indices_type == at::kLong,
                    "FP32 topk_infer requires int32 or int64 indices");
    } else {
        TORCH_CHECK(!sorted && indices_type == at::kInt,
                    "BF16 topk_infer requires sorted=False and int32 indices");
    }

    // Preserve the specialized warp-rescan fast path for small-axis FP32 routing workloads
    // (N <= 1024, K <= min(N, 32)) where it is 4.7-8.1x faster than DeepSelect and does not
    // require 32-byte input row-stride alignment.
    const bool use_rescan = fp32 && width >= 1 && width <= 1024 && k <= width && k <= 32 &&
                            sorted && !sorted_index && indices_type == at::kLong &&
                            return_value && !end && !output_idx_offset;
    TORCH_CHECK(input.stride(1) == 1 && (use_rescan || input.stride(0) * input.element_size() % 32 == 0),
                "input must have stride(1)=1; BF16 and large/general FP32 row strides must be aligned to 32 bytes");
    TORCH_CHECK(idx_fill >= INT32_MIN && idx_fill <= INT32_MAX, "idx_oob_fill_value must fit int32");
    auto check_vector = [&](const std::optional<at::Tensor>& t, const char* name) {
        if (t) TORCH_CHECK(t->device() == input.device() && t->scalar_type() == at::kInt &&
                          t->dim() == 1 && t->size(0) == batch && t->is_contiguous(),
                          name, " must be contiguous int32 [B] on the input NPU");
    };
    check_vector(end, "end");
    check_vector(output_idx_offset, "output_idx_offset");

    const bool out_idx_int64 = indices_type == at::kLong;
    auto aligned_output = [&](at::ScalarType dtype, int64_t elements_per_block) {
        const auto stride = (k + elements_per_block - 1) / elements_per_block * elements_per_block;
        return at::empty_strided({batch, k}, {stride, 1}, input.options().dtype(dtype));
    };
    auto indices = output_idx ? *output_idx : aligned_output(indices_type, out_idx_int64 ? 4 : 8);
    TORCH_CHECK(indices.device() == input.device() && indices.scalar_type() == indices_type &&
                indices.sizes() == at::IntArrayRef({batch, k}) && indices.stride(1) == 1 &&
                indices.stride(0) >= k && indices.stride(0) * indices.element_size() % 32 == 0,
                "output_idx must match the index dtype and [B,K] shape with a non-overlapping 32-byte row stride");
    for (const auto& t : {input, indices}) {
        const auto format = at_npu::native::get_npu_format(t);
        TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW, "topk_infer requires ND storage");
    }
    std::optional<at::Tensor> values;
    if (return_value) values = aligned_output(input.scalar_type(), 32 / input.element_size());
    if (batch == 0) return {values, indices};

    auto stream = c10_npu::getCurrentNPUStream(input.device().index());
    auto kernel_stream = stream.stream(false);
    const auto cores = use_rescan ? AivCores(input.device().index()) : 0;
    TopkSelectArgs args{
        static_cast<uint32_t>(batch), static_cast<uint32_t>(width), static_cast<uint32_t>(k),
        input.data_ptr(), values ? values->data_ptr() : nullptr, indices.data_ptr(), nullptr,
        end ? end->data_ptr<int32_t>() : nullptr,
        output_idx_offset ? output_idx_offset->data_ptr<int32_t>() : nullptr,
        static_cast<uint64_t>(input.stride(0)), values ? static_cast<uint64_t>(values->stride(0)) : 0,
        static_cast<uint64_t>(indices.stride(0)), sorted, sorted_index, return_value,
        static_cast<int32_t>(idx_fill), static_cast<float>(value_fill), abort_when_nan_found,
        c10::BFloat16(static_cast<float>(value_fill)).x, kernel_stream};
    auto storages = mojo::native::retain_storages({&input, &indices});
    mojo::native::append_storage(storages, end);
    mojo::native::append_storage(storages, output_idx_offset);
    mojo::native::append_storage(storages, values);
    mojo::native::submit(
        "mojo_a5_topk", input.device().index(), std::move(storages),
        [args, use_rescan, fp32, out_idx_int64, cores]() {
            const auto err = use_rescan
                                 ? LaunchRescanTopK(args, cores)
                                 : (fp32 ? LaunchDeepSelectFp32TopK(args, out_idx_int64) : LaunchTopK(args));
            CheckAcl(err, "DeepSelect TopK launch");
        });
    return {values, indices};
}
}  // namespace mojo::native::a5

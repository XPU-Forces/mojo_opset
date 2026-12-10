import torch

from ._extension import _LIBRARY
from ._extension import define
from ._extension import register_lazy

define(
    "topk_infer(Tensor input, int topk, bool sorted, Tensor? end, ScalarType indices_type, "
    "bool sorted_index, Tensor? output_idx_offset, int idx_oob_fill_value, "
    "float value_oob_fill_value, bool return_value, bool abort_when_nan_found) "
    "-> (Tensor?, Tensor)"
)
_LIBRARY.define(
    "topk_forward(Tensor input, int k, bool sorted, Tensor? end, ScalarType indices_type, "
    "bool sorted_index, Tensor(a!)? output_idx, Tensor? output_idx_offset, int idx_fill, "
    "float value_fill, bool return_value, bool abort_when_nan_found) -> (Tensor?, Tensor(a!))"
)


@torch.library.register_fake("mojo_npu_native_a5::topk_infer")
def _topk_fake(
    input,
    topk,
    sorted,
    end,
    indices_type,
    sorted_index,
    output_idx_offset,
    idx_oob_fill_value,
    value_oob_fill_value,
    return_value,
    abort_when_nan_found,
):
    def output(dtype, elements_per_block):
        stride = (topk + elements_per_block - 1) // elements_per_block * elements_per_block
        return input.new_empty_strided((input.shape[0], topk), (stride, 1), dtype=dtype)

    indices = output(indices_type, 4 if indices_type == torch.int64 else 8)
    values = output(input.dtype, 32 // input.element_size()) if return_value else None
    return values, indices


_topk = register_lazy("topk_infer")
_topk_forward = register_lazy("topk_forward")


def topk_infer_fwd(
    input,
    topk,
    sorted,
    end,
    indices_type,
    sorted_index,
    output_idx,
    output_idx_offset,
    idx_oob_fill_value,
    value_oob_fill_value,
    return_value,
    abort_when_nan_found,
):
    if output_idx is None:
        return _topk(
            input,
            topk,
            sorted,
            end,
            indices_type,
            sorted_index,
            output_idx_offset,
            idx_oob_fill_value,
            value_oob_fill_value,
            return_value,
            abort_when_nan_found,
        )
    return _topk_forward(
        input,
        topk,
        sorted,
        end,
        indices_type,
        sorted_index,
        output_idx,
        output_idx_offset,
        idx_oob_fill_value,
        value_oob_fill_value,
        return_value,
        abort_when_nan_found,
    )

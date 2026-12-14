#include <stdint.h>

// Triton passes local tensors through the ranked MLIR memref ABI.
template <typename T> struct VectorRef {
    T *allocated;
    T *aligned;
    long long offset, sizes[1], strides[1];
};

// Coefficients are finite. Round ties to even before multiplying the BF16 table.
__aicore__ __attribute__((always_inline)) unsigned coefficient_bits(float value) {
    union {
        float f;
        unsigned bits;
    } word;
    word.f = value;
    return (word.bits + 32767 + ((word.bits >> 16) & 1)) >> 16;
}

extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_mojo_vision_pos_embed_a5(VectorRef<__ubuf__ __bf16> *top, VectorRef<__ubuf__ __bf16> *bottom,
                                      float dh, int col0, int base, float ws, int columns, int maxcol,
                                      VectorRef<__ubuf__ __bf16> *y) {
    auto upper = top->aligned + top->offset;
    auto lower = bottom->aligned + bottom->offset;
    auto output = y->aligned + y->offset;
    unsigned hidden = y->sizes[0] / columns;
    for (int j = 0; j < columns; j++) {
        float coord = float(col0 + j) * ws;
        int left = int(coord);
        float dw = coord - float(left);
        float q3 = dh * dw, q2 = dh - q3, q1 = dw - q3, q0 = (1.f - dh) - q1;
        // Duplicate each BF16 coefficient in both halves of a 32-bit lane.
        unsigned b0 = coefficient_bits(q0) * 65537u, b1 = coefficient_bits(q1) * 65537u,
                 b2 = coefficient_bits(q2) * 65537u, b3 = coefficient_bits(q3) * 65537u;
        int lo_col = left - base, hi_col = (left < maxcol ? left + 1 : maxcol) - base;
        auto a = upper + lo_col * hidden;
        auto b = upper + hi_col * hidden;
        auto c = lower + lo_col * hidden;
        auto d = lower + hi_col * hidden;
        auto out = output + j * hidden;
        __VEC_SCOPE__ {
            vector_bool all = pset_b16(PAT_ALL);
            vector_u32 t0, t1, t2, t3;
            vbr(t0, b0);
            vbr(t1, b1);
            vbr(t2, b2);
            vbr(t3, b3);

            // One vector covers 128 features. Each intrinsic rounds separately.
#pragma unroll 3
            for (uint16_t i = 0; i < hidden / 128; i++) {
                vector_bf16 top_left, top_right, bottom_left, bottom_right;
                vlds(top_left, a, i * 128, NORM);
                vlds(top_right, b, i * 128, NORM);
                vlds(bottom_left, c, i * 128, NORM);
                vlds(bottom_right, d, i * 128, NORM);
                vmul(top_left, top_left, (vector_bf16 &)t0, all, MODE_ZEROING);
                vmul(top_right, top_right, (vector_bf16 &)t1, all, MODE_ZEROING);
                vmul(bottom_left, bottom_left, (vector_bf16 &)t2, all, MODE_ZEROING);
                vmul(bottom_right, bottom_right, (vector_bf16 &)t3, all, MODE_ZEROING);
                vadd(top_left, top_left, top_right, all, MODE_ZEROING);
                vadd(top_left, top_left, bottom_left, all, MODE_ZEROING);
                vadd(top_left, top_left, bottom_right, all, MODE_ZEROING);
                vsts(top_left, out, i * 128, NORM_B16, all);
            }
        }
    }
}

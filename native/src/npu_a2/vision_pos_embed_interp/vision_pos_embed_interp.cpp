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

__aicore__ __attribute__((always_inline)) float coefficient(float value) {
    union {
        float f;
        unsigned bits;
    } word;
    word.bits = coefficient_bits(value) << 16;
    return word.f;
}

// Exact fallback: four BF16 products and left-associated BF16 sums.
__aicore__ __attribute__((always_inline)) void
recompute(int height, int width, int grid, int hidden, int cores, float row_scale, float col_scale, int pid,
          __gm__ __bf16 *x, __gm__ __bf16 *y, __ubuf__ float *workspace, __ubuf__ __bf16 *rounded) {
    for (int task = pid; task < (height / 2) * (width / 10); task += cores) {
        int row0 = task / (width / 10) * 2, col0 = task % (width / 10) * 10;
        for (int local_row = 0; local_row < 2; local_row++) {
            for (int local_col = 0; local_col < 10; local_col++) {
                int row = row0 + local_row, col = col0 + local_col;
                float hr = float(row) * row_scale, wr = float(col) * col_scale;
                int hf = int(hr), wf = int(wr), hc = hf < (grid - 1) ? hf + 1 : (grid - 1),
                    wc = wf < (grid - 1) ? wf + 1 : (grid - 1);
                float dh = hr - float(hf), dw = wr - float(wf), q3 = dh * dw, q2 = dh - q3, q1 = dw - q3,
                      q0 = (1.0f - dh) - q1;
                float weights[4] = {q0, q1, q2, q3};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    int index = (k < 2 ? hf : hc) * grid + (k % 2 ? wc : wf);
                    copy_gm_to_ubuf((__ubuf__ __bf16 *)(workspace + k * hidden) + hidden, x + index * hidden,
                                    0, 1, hidden / 16, 0, 0);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                set_mask_count();
                set_vector_mask(0, hidden);
#pragma unroll
                for (int k = 0; k < 4; k++)
                    vconv_bf162f32(workspace + k * hidden,
                                   (__ubuf__ __bf16 *)(workspace + k * hidden) + hidden, 1, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
#pragma unroll
                for (int k = 0; k < 4; k++)
                    vmuls(workspace + k * hidden, workspace + k * hidden,
                          coefficient(weights[k]), 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0, 4 * hidden);
                vconv_f322bf16r(rounded, workspace, 1, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                vconv_bf162f32(workspace, rounded, 1, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                set_vector_mask(0, hidden);
#pragma unroll
                for (int k = 1; k < 4; k++) {
                    vadd(workspace, workspace, workspace + k * hidden, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vconv_f322bf16r(rounded, workspace, 1, 1, 1, 4, 8);
                    pipe_barrier(PIPE_V);
                    if (k < 3) {
                        vconv_bf162f32(workspace, rounded, 1, 1, 1, 8, 4);
                        pipe_barrier(PIPE_V);
                    }
                }
                set_mask_norm();
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                int pixel = (row / 2 * (width / 2) + col / 2) * 4 + local_row * 2 + col % 2;
                copy_ubuf_to_gm(y + pixel * hidden, rounded, 0, 1, hidden / 16, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }
        }
    }
}

// Each core owns disjoint 2 x 10 tiles in 2 x 2 merge order. A horizontal
// step of at most 3/5 keeps the ten pixels within eight source columns.
extern "C" __aicore__ void _mlir_ciface_mojo_vision_pos_embed_a2(unsigned long long xaddr,
                                                                 unsigned long long yaddr, int pid, int height,
                                                                 int width, int grid, int hidden, int cores,
                                                                 float row_scale, float col_scale,
                                                                 VectorRef<__ubuf__ float> *scratch,
                                                                 VectorRef<__ubuf__ __bf16> *buffers) {
    constexpr int cols = 10, span = 8;
    constexpr unsigned long long saturation_bit = 1ULL << 48;
    auto saved_ctrl = get_ctrl();
    set_ctrl(saved_ctrl | saturation_bit);
    clear_overflow_status();
    auto x = (__gm__ __bf16 *)xaddr;
    auto y = (__gm__ __bf16 *)yaddr;
    auto workspace = scratch->aligned + scratch->offset;
    auto tiles = buffers->aligned + buffers->offset;
    int groups = width / cols, total = (height / 2) * groups;
    // Each pair of output rows needs either two or three adjacent input rows.
    int window = span * hidden, stride = window + 64;
    auto products = workspace + 2 * stride;
    for (int task = pid; task < total; task += cores) {
        int row = task / groups * 2, col0 = task % groups * cols;
        float hr0 = float(row) * row_scale, hr1 = float(row + 1) * row_scale;
        int hf0 = int(hr0), hf1 = int(hr1);
        float dh0 = hr0 - float(hf0), dh1 = hr1 - float(hf1);
        int base = int(float(col0) * col_scale), count = (grid - base < span ? grid - base : span) * hidden;
        // Since row_scale <= 1, hf1 equals hf0 or hf0 + 1. Slot 1 holds
        // hf0 + 1 throughout. For distinct rows, refill slot 0 with hf1 + 1
        // after the first row's top-right product has consumed hf0.
        bool distinct = hf0 != hf1;
#pragma unroll
        for (int stage = 0; stage < 4; stage++) {
            if (stage == 0 || stage == 2) {
                if (stage == 0 && task == pid) {
                    for (int local_row = 0; local_row < 2; local_row++) {
                        int hf = hf0 + local_row;
                        if (hf >= grid)
                            hf = grid - 1;
                        copy_gm_to_ubuf((__ubuf__ __bf16 *)(workspace + local_row * stride) + window,
                                        x + (hf * grid + base) * hidden, 0, 1, count / 16, 0, 0);
                    }
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                set_mask_count();
                set_vector_mask(0, count);
                for (int local_row = 0; local_row < 2; local_row++) {
                    if (stage == 2 && (local_row || !distinct))
                        continue;
                    auto src = workspace + local_row * stride;
                    // As FP16 bits every BF16 magnitude >= 0x7c00 is Inf or NaN.
                    // Multiplication by zero flags these lanes before a saturating
                    // atomic add can hide BF16 overflow. The products are discarded.
                    vmuls((__ubuf__ half *)products, (__ubuf__ half *)src + window, (half)0.0f, 1, 1, 1, 8, 8);
                    vconv_bf162f32(src, (__ubuf__ __bf16 *)src + window, 1, 1, 1, 8, 4);
                }
                pipe_barrier(PIPE_V);
            }

            auto out = tiles + (stage % 2) * (2 * cols * hidden);
#pragma unroll
            for (int local_row = 0; local_row < 2; local_row++) {
                int source_slot = stage < 2 ? (local_row && distinct) : !(local_row && distinct);
                set_mask_norm();
                set_vector_mask(-1ULL, -1ULL);
#pragma unroll
                for (int j = 0; j < cols; j++) {
                    float wr = float(col0 + j) * col_scale;
                    int wf = int(wr);
                    float dw = wr - float(wf), dh = local_row ? dh1 : dh0, q3 = dh * dw;
                    float weights[4] = {(1.0f - dh) - (dw - q3), dw - q3, dh - q3, q3};
                    int index = ((stage % 2 && wf < grid - 1) ? wf + 1 : wf) - base;
                    // Borrow the unused second row of each merge group for
                    // the last four FP32 products. Narrow in reverse below.
                    auto target =
                        j < 6 ? products + j * hidden : (__ubuf__ float *)(out + ((j - 6) * 4 + 2) * hidden);
                    // The first six products stay in scratch. Wait for the
                    // previous DMA only when writing the output buffer itself.
                    if (j == 6 && !local_row && (stage >= 2 || task != pid))
                        wait_flag(PIPE_MTE3, PIPE_V, stage % 2 ? EVENT_ID2 : EVENT_ID1);
                    vmuls(target, workspace + source_slot * stride + index * hidden,
                          coefficient(weights[stage]), hidden / 64, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                if ((stage == 1 && !local_row && distinct) || (stage == 3 && task + cores < total)) {
                    int next = stage == 1 ? task : task + cores;
                    int next_base = stage == 1 ? base : int(float(next % groups * cols) * col_scale);
                    int next_count = (grid - next_base < span ? grid - next_base : span) * hidden;
                    // Prefetch into the consumed slot. If both rows use slot 1,
                    // fill slot 0 first and defer slot 1 to the second row.
                    int slot = stage == 3 && distinct ? 1 - local_row : local_row;
                    int hf = stage == 1 ? hf1 + 1 : int(float(next / groups * 2) * row_scale) + slot;
                    hf = hf < grid ? hf : grid - 1;
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    copy_gm_to_ubuf((__ubuf__ __bf16 *)(workspace + slot * stride) + window,
                                    x + (hf * grid + next_base) * hidden, 0, 1, next_count / 16, 0, 0);
                }
#pragma unroll
                for (int j = 9; j >= 6; j--) {
                    vconv_f322bf16r(out + (j / 2 * 4 + local_row * 2 + j % 2) * hidden,
                                    (__ubuf__ float *)(out + ((j - 6) * 4 + 2) * hidden), hidden / 64, 1, 1, 4,
                                    8);
                }

#pragma unroll
                for (int pair = 0; pair < 3; pair++) {
                    vconv_f322bf16r(out + (pair * 4 + local_row * 2) * hidden, products + pair * 2 * hidden,
                                    hidden / 32, 1, 1, 4, 8);
                }
                pipe_barrier(PIPE_V);
            }
            set_mask_norm();
            // Atomic writes target the same output. Serialize them to keep
            // left-associated BF16 rounding, even when the DMA buffers differ.
            if (stage >= 2) {
                pipe_barrier(PIPE_MTE3);
            } else {
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            }
            if (stage == 0) {
                set_atomic_none();
            } else if (stage == 1) {
                set_atomic_add();
                set_atomic_bf16();
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(y + (row / 2 * (width / 2) + col0 / 2) * 4 * hidden, out, 0, 1,
                            2 * cols * hidden / 16, 0, 0);
            if (stage < 2 || task + cores < total) {
                set_flag(PIPE_MTE3, PIPE_V, stage % 2 ? EVENT_ID2 : EVENT_ID1);
            }
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_atomic_none();
    // Replay only affected cores with explicit, ordered BF16 casts.
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (get_status() != 0) {
        recompute(height, width, grid, hidden, cores, row_scale, col_scale, pid, x, y, workspace, tiles);
    }
    clear_overflow_status();
    set_ctrl(saved_ctrl);
}

// Convert a four-column window once and round each neighbor plane together.
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_mojo_vision_pos_embed_bf16_span4(VectorRef<__ubuf__ __bf16> *a, VectorRef<__ubuf__ __bf16> *b,
                                              float dh, int col0, int base, float ws, int pad, int maxcol,
                                              VectorRef<__ubuf__ __bf16> *y, VectorRef<__ubuf__ float> *f,
                                              VectorRef<__ubuf__ __bf16> *h) {
    const int channels = y->sizes[0] / 4;
    const int plane = channels * 4;
    const int stride = plane + pad;
    auto products = f->aligned + f->offset;
    auto rounded = h->aligned + h->offset;
    auto output = y->aligned + y->offset;
    auto top = a->aligned + a->offset;
    auto bottom = b->aligned + b->offset;
    auto source = (__ubuf__ float *)rounded;
    const int window = a->sizes[0];
    set_mask_count();
    if (pad) {
        set_vector_mask(0, pad);
        for (int k = 0; k < 4; ++k)
            vector_dup(products + k * stride + plane, 0.0f, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0, window);
    vconv_bf162f32(source, top, 1, 1, 1, 8, 4);
    vconv_bf162f32(source + window, bottom, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, channels);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float wr = float(col0 + i) * ws;
        int wf = int(wr);
        float dw = wr - float(wf);
        float q3 = dh * dw, q2 = dh - q3, q1 = dw - q3, q0 = (1.f - dh) - q1;
        int lo = wf - base, hi = (wf < maxcol ? wf + 1 : maxcol) - base;
        vmuls(products + i * channels, source + lo * channels, coefficient(q0), 1, 1, 1, 8, 8);
        vmuls(products + stride + i * channels, source + hi * channels, coefficient(q1), 1, 1, 1, 8, 8);
        vmuls(products + 2 * stride + i * channels, source + window + lo * channels, coefficient(q2), 1, 1, 1,
              8, 8);
        vmuls(products + 3 * stride + i * channels, source + window + hi * channels, coefficient(q3), 1, 1, 1,
              8, 8);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 4 * stride);
    vconv_f322bf16r(rounded, products, 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_bf162f32(products, rounded, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, plane);
#pragma unroll
    for (int neighbor = 1; neighbor < 4; ++neighbor) {
        vadd(products, products, products + neighbor * stride, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322bf16r(neighbor == 3 ? output : rounded, products, 1, 1, 1, 4, 8);
        if (neighbor < 3) {
            pipe_barrier(PIPE_V);
            vconv_bf162f32(products, rounded, 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        }
    }
    set_mask_norm();
}

// AXPY is used only for exact zero products; all nonzero products retain
// their separate BF16 round points and additions remain left-associated.
extern "C" __aicore__ __attribute__((always_inline)) void _mlir_ciface_mojo_vision_pos_embed_bf16_integral8(
    VectorRef<__ubuf__ __bf16> *top, VectorRef<__ubuf__ __bf16> *bottom, float q0, float q2, int width,
    int edge, VectorRef<__ubuf__ __bf16> *y, VectorRef<__ubuf__ float> *f) {
    const int elements = y->sizes[0];
    const int pad = 32;
    auto upper = top->aligned + top->offset;
    auto lower = bottom->aligned + bottom->offset;
    auto accumulator = f->aligned + f->offset;
    auto product = accumulator + elements + pad;
    auto source = product + elements + pad;
    auto out = y->aligned + y->offset;
    set_mask_count();
    set_vector_mask(0, elements + width);
    vconv_bf162f32(source, upper, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, elements);
    vmuls(accumulator, source, q0, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(out, accumulator, 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_bf162f32(accumulator, out, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    if (edge) {
        set_vector_mask(0, width);
        vconv_bf162f32(source + elements, upper + elements - width, 1, 1, 1, 8, 4);
        set_vector_mask(0, elements);
        pipe_barrier(PIPE_V);
    }
    vaxpy(accumulator, source + width, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, elements + width);
    vconv_bf162f32(source, lower, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, elements);
    vmuls(product, source, q2, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(out, product, 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_bf162f32(product, out, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vadd(accumulator, accumulator, product, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (edge) {
        set_vector_mask(0, width);
        vconv_bf162f32(source + elements, lower + elements - width, 1, 1, 1, 8, 4);
        set_vector_mask(0, elements);
        pipe_barrier(PIPE_V);
    }
    vaxpy(accumulator, source + width, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(out, accumulator, 1, 1, 1, 4, 8);
    set_mask_norm();
}

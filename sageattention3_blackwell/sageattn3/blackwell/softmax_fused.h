/*
 * Copyright (c) 2025 by SageAttention team.
 * 
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <cmath>
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "utils.h"
#include <cuda_bf16.h>

namespace flash {

using namespace cute;

__forceinline__ __device__ float softmax_exp2_bf16(float x) {
    float result;
    asm volatile(
        "{ .reg .b16 input, output;\n"
        "  cvt.rn.bf16.f32 input, %1;\n"
        "  ex2.approx.ftz.bf16 output, input;\n"
        "  cvt.f32.bf16 %0, output; }"
        : "=f"(result) : "f"(x));
    return result;
}

// CUDA scalar TF32 emulation: round the binary32 representation to TF32.
__forceinline__ __device__ float round_tf32(float x) {
    unsigned int bits;
    asm volatile("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return __uint_as_float(bits);
}

__forceinline__ __device__ float softmax_exp2_tf32(float x) {
    return round_tf32(flash::ptx_exp2(round_tf32(x)));
}

template <int Rows, bool LowPrecisionRowSum = false>
struct SoftmaxFused{

    using TensorT = decltype(make_fragment_like<float>(Shape<Int<Rows>>{}));
    TensorT row_sum, row_max, scores_scale, group_sum;
    static constexpr float fp8_scalexfp4_scale = 1.f / (448 * 6);
    static constexpr float fp8_scalexfp4_scale_log2 = -11.392317422778762f; //log2f(fp8_scalexfp4_scale)
    static constexpr float fp4_scale_log2 = -2.584962500721156f; // log2f(fp4_scale)
    static constexpr int RowReductionThr = 4;

    const bool tf32_exp;
    const bool tf32_row_sum;
    const bool tile_row_sum;
    const int row_sum_group_tiles;
    int tiles_in_group = 0;

    CUTLASS_DEVICE SoftmaxFused(bool tf32_exp = false, bool tf32_row_sum = false,
                              bool tile_row_sum = false, int row_sum_group_tiles = 1)
        : tf32_exp(tf32_exp), tf32_row_sum(tf32_row_sum), tile_row_sum(tile_row_sum),
          row_sum_group_tiles(row_sum_group_tiles) {}

    CUTLASS_DEVICE float exp2(float x) const {
        return tf32_exp ? flash::softmax_exp2_tf32(x) : flash::softmax_exp2_bf16(x);
    }

    CUTLASS_DEVICE float add_row_sum(float a, float b) const {
        if constexpr (LowPrecisionRowSum) {
            if (tf32_row_sum) {
                return round_tf32(round_tf32(a) + round_tf32(b));
            }
            return __bfloat162float(__hadd(__float2bfloat16_rn(a), __float2bfloat16_rn(b)));
        }
        return a + b;
    }

    CUTLASS_DEVICE void accumulate_row_sum(int row, float increment) {
        row_sum(row) = add_row_sum(row_sum(row), increment);
    }

    CUTLASS_DEVICE bool grouped_row_sum() const {
        return LowPrecisionRowSum && tile_row_sum && row_sum_group_tiles > 1;
    }

    CUTLASS_DEVICE float multiply_row_sum(float a, float b) const {
        if constexpr (LowPrecisionRowSum) {
            if (tf32_row_sum) {
                return round_tf32(round_tf32(a) * round_tf32(b));
            }
            return __bfloat162float(__hmul(__float2bfloat16_rn(a), __float2bfloat16_rn(b)));
        }
        return a * b;
    }

    CUTLASS_DEVICE void rescale_row_sum(int row) {
        // Align both accumulators to the current online-softmax maximum.
        row_sum(row) = multiply_row_sum(row_sum(row), scores_scale(row));
        if (grouped_row_sum()) {
            group_sum(row) = multiply_row_sum(group_sum(row), scores_scale(row));
        }
    }

    // Keep FP32 and historical sequential low-precision accumulation available.
    // For tile mode, add each probability into a short-lived local sum instead.
    CUTLASS_DEVICE void accumulate_probability(int row, float increment, float& tile_sum) {
        if (LowPrecisionRowSum && tile_row_sum) {
            tile_sum = add_row_sum(tile_sum, increment);
        } else {
            accumulate_row_sum(row, increment);
        }
    }

    CUTLASS_DEVICE void finish_tile_sum(int row, float tile_sum) {
        if (LowPrecisionRowSum && tile_row_sum) {
            if (grouped_row_sum()) {
                group_sum(row) = add_row_sum(group_sum(row), tile_sum);
                if (tiles_in_group == row_sum_group_tiles) {
                    accumulate_row_sum(row, group_sum(row));
                    group_sum(row) = 0.f;
                }
            } else {
                accumulate_row_sum(row, tile_sum);
            }
        }
    }

    template<bool FirstTile, bool InfCheck = false,
             typename TensorAcc, typename TensorMax>
    CUTLASS_DEVICE auto online_softmax_with_quant(
        TensorAcc& acc, 
        TensorMax& AbsMaxP,
        const float softmax_scale_log2,
        bool p_normalization
    ) {
        Tensor acc_reduction_view = make_tensor(acc.data(), flash::convert_to_reduction_layout(acc.layout()));
        Tensor acc_conversion_view = make_tensor(acc.data(), flash::convert_to_conversion_layout(acc.layout()));
        Tensor acc_conversion_flatten = group_modes<1, 5>(group_modes<0, 2>(flatten(acc_conversion_view)));
        
        if (grouped_row_sum()) {
            if constexpr (FirstTile) {
                clear(group_sum);
                tiles_in_group = 0;
            }
            ++tiles_in_group;
        }

        if constexpr (FirstTile) {
            fill(row_max, -INFINITY);
            clear(row_sum);
            fill(scores_scale, 1.f);

            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size<0>(acc_reduction_view); mi++) {
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1, 1>(acc_reduction_view); ni++) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int ei = 0; ei < size<1, 0>(acc_reduction_view); ei++) {
                        AbsMaxP(mi, ni) = fmaxf(AbsMaxP(mi, ni), acc_reduction_view(mi, make_coord(ei, ni)));
                    }
                    float max_recv = __shfl_xor_sync(int32_t(-1), AbsMaxP(mi, ni), 1); // exchange max with neighbour thread of 8 elements
                    AbsMaxP(mi, ni) = fmaxf(AbsMaxP(mi, ni), max_recv);
                    row_max(mi) = fmaxf(row_max(mi), AbsMaxP(mi, ni));
                }
                
                float max_recv = __shfl_xor_sync(int32_t(-1), row_max(mi), 2); // exchange max in a quad in a row
                row_max(mi) = fmaxf(row_max(mi), max_recv);

                const float max_scaled = InfCheck
                                        ? (row_max(mi) == -INFINITY ? 0.f : (row_max(mi) * softmax_scale_log2 + fp8_scalexfp4_scale_log2))
                                        : (row_max(mi) * softmax_scale_log2 + fp8_scalexfp4_scale_log2);
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1>(acc_reduction_view); ni++) {
                    acc_reduction_view(mi, ni) = exp2(acc_reduction_view(mi, ni) * softmax_scale_log2 - max_scaled);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int sfi = 0; sfi < size<1>(AbsMaxP); sfi++) {
                    AbsMaxP(mi, sfi) = exp2(AbsMaxP(mi, sfi) * softmax_scale_log2 - max_scaled + fp4_scale_log2);
                }
            }
            if (!p_normalization) {
                CUTLASS_PRAGMA_UNROLL
                for (int mi = 0; mi < size<0>(acc_reduction_view); mi++) {
                    float tile_sum = 0.f;
                    CUTLASS_PRAGMA_UNROLL
                    for (int ni = 0; ni < size<1>(acc_reduction_view); ni++) {
                        accumulate_probability(mi, acc_reduction_view(mi, ni), tile_sum);
                    }
                    finish_tile_sum(mi, tile_sum);
                }
            }
        }
        else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size<0>(acc_reduction_view); mi++) {
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1, 1>(acc_reduction_view); ni++) {
                    float local_max = -INFINITY;
                    CUTLASS_PRAGMA_UNROLL
                    for (int ei = 0; ei < size<1, 0>(acc_reduction_view); ei++) {
                        local_max = fmaxf(local_max, acc_reduction_view(mi, make_coord(ei, ni)));
                    }
                    float max_recv = __shfl_xor_sync(int32_t(-1), local_max, 1); // exchange max with neighbour thread of 8 elements
                    AbsMaxP(mi, ni) = fmaxf(local_max, max_recv);
                    row_max(mi) = fmaxf(row_max(mi), AbsMaxP(mi, ni));
                }
                
                float max_recv = __shfl_xor_sync(int32_t(-1), row_max(mi), 2); // exchange max in a quad in a row
                row_max(mi) = fmaxf(row_max(mi), max_recv);

                float scores_max_cur = !InfCheck
                                        ? row_max(mi)
                                        : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
                scores_scale(mi) = exp2((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);

                const float max_scaled = InfCheck
                                        ? (row_max(mi) == -INFINITY ? 0.f : (row_max(mi) * softmax_scale_log2 + fp8_scalexfp4_scale_log2))
                                        : (row_max(mi) * softmax_scale_log2 + fp8_scalexfp4_scale_log2);
                rescale_row_sum(mi);
                float tile_sum = 0.f;
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1>(acc_reduction_view); ni++) {
                    acc_reduction_view(mi, ni) = exp2(acc_reduction_view(mi, ni) * softmax_scale_log2 - max_scaled);
                    if (!p_normalization) {
                        accumulate_probability(mi, acc_reduction_view(mi, ni), tile_sum);
                    }
                }
                if (!p_normalization) finish_tile_sum(mi, tile_sum);
                CUTLASS_PRAGMA_UNROLL
                for (int sfi = 0; sfi < size<1>(AbsMaxP); sfi++) {
                    AbsMaxP(mi, sfi) = exp2(AbsMaxP(mi, sfi) * softmax_scale_log2 - max_scaled + fp4_scale_log2);
                }
                // scores_scale(mi) = max_scaled;
            }
        }
        if (grouped_row_sum() && tiles_in_group == row_sum_group_tiles) {
            tiles_in_group = 0;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(AbsMaxP); ++i) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < size<0>(acc_conversion_flatten); ++j)
                acc_conversion_flatten(j, i) /= AbsMaxP(i);
        }
    }

    template<typename TensorAcc>
    CUTLASS_DEVICE void finalize(TensorAcc& o_store) {
        Tensor o_store_reduction_view = make_tensor(o_store.data(), flash::convert_to_reduction_layout(o_store.layout()));
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size(row_max); ++mi) {
            // Flush the last, potentially incomplete group before the four-thread reduction.
            if (grouped_row_sum() && tiles_in_group != 0) {
                accumulate_row_sum(mi, group_sum(mi));
            }
            CUTLASS_PRAGMA_UNROLL
            for (int i = 1; i < RowReductionThr; i <<= 1) {
                float sum_recv = __shfl_xor_sync(int32_t(-1), row_sum(mi), i);
                accumulate_row_sum(mi, sum_recv);
            }
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1 / sum;
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < size<1>(o_store_reduction_view); ++ni) { 
                o_store_reduction_view(mi, ni) *= inv_sum;
             }
        }
    }

    template<typename TensorAcc>
    CUTLASS_DEVICE void rescale_o(TensorAcc& o_store, TensorAcc const& o_tmp) {
        Tensor o_store_reduction_view = make_tensor(o_store.data(), flash::convert_to_reduction_layout(o_store.layout()));
        Tensor o_tmp_reduction_view = make_tensor(o_tmp.data(), flash::convert_to_reduction_layout(o_tmp.layout()));
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size(row_max); ++mi) {
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < size<1>(o_store_reduction_view); ++ni) { 
                o_store_reduction_view(mi, ni) = o_store_reduction_view(mi, ni) * scores_scale(mi) + o_tmp_reduction_view(mi, ni);
             }
        }

    }


};
} // namespace flash

#include "kq-mask.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

#define CUDA_KQ_MASK_BLOCK_SIZE 256

static __device__ __forceinline__ bool is_masked_swa_cuda(
        const int32_t n_swa,
        const int32_t swa_type,
        const int32_t p0,
        const int32_t p1) {
    switch (swa_type) {
        case 0: // LLAMA_SWA_TYPE_NONE
            return false;
        case 1: // LLAMA_SWA_TYPE_STANDARD
            return p1 - p0 >= n_swa;
        case 2: // LLAMA_SWA_TYPE_CHUNKED
            return p0 < (p1 / n_swa) * n_swa;
        case 3: // LLAMA_SWA_TYPE_SYMMETRIC
            {
                const int32_t half_n_swa = n_swa / 2;
                const int32_t pos_diff   = p1 - p0;
                return pos_diff < -half_n_swa || pos_diff > half_n_swa;
            }
        default:
            return false;
    }
}

template <typename T>
static __global__ void kq_mask_kernel(
        const int32_t  * __restrict__ cell_pos,
        const uint32_t * __restrict__ cell_seq,
        const int32_t  * __restrict__ q_meta,
        const int32_t  * __restrict__ cell_ext,
        const int32_t  * __restrict__ rows,
        char           * __restrict__ dst,
        const int64_t kv_size,
        const int64_t n_kv,
        const int64_t n_tps,
        const int64_t n_tokens,
        const int64_t nb1,
        const int64_t nb3,
        const int32_t n_swa,
        const int32_t swa_type,
        const int32_t flags) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_kv) {
        return;
    }

    const bool causal   = (flags & GGML_KQ_MASK_FLAG_CAUSAL)   != 0;
    const bool is_2d    = (flags & GGML_KQ_MASK_FLAG_IS_2D)    != 0;
    const bool alibi    = (flags & GGML_KQ_MASK_FLAG_ALIBI)    != 0;
    const bool swa_full = (flags & GGML_KQ_MASK_FLAG_SWA_FULL) != 0;

    const T mask_keep = ggml_cuda_cast<T>(0.0f);
    const T mask_drop = ggml_cuda_cast<T>(-INFINITY);

    for (int64_t i = blockIdx.y; i < n_tokens; i += gridDim.y) {
        const int64_t s  = i / n_tps;
        const int64_t ii = i % n_tps;

        const int32_t seq_id      = q_meta[i * 6 + 0];
        const int32_t p1          = q_meta[i * 6 + 1];
        const int32_t p1_x        = q_meta[i * 6 + 2];
        const int32_t p1_y        = q_meta[i * 6 + 3];
        const int32_t seq_pos_min = q_meta[i * 6 + 4];
        const int32_t strm        = q_meta[i * 6 + 5];

        const int32_t j = rows ? rows[s * n_kv + c] : (int32_t) c;
        bool drop = (j < 0);
        int32_t p0 = -1;

        if (!drop) {
            p0 = cell_pos[(int64_t) strm * kv_size + j];
            const uint32_t seq_word = cell_seq[((int64_t) strm * 8 + (seq_id >> 5)) * kv_size + j];
            const uint32_t sbit = 1u << (seq_id & 31);
            if (p0 < 0 || (seq_word & sbit) == 0) {
                drop = true;
            }
        }

        if (!drop && causal) {
            if (p0 > p1) {
                drop = true;
            } else if (is_2d && p0 == p1) {
                const int32_t p0_x = cell_ext[(int64_t) strm * 2 * kv_size + j];
                const int32_t p0_y = cell_ext[((int64_t) strm * 2 + 1) * kv_size + j];
                if (p0_y > p1_y || (p0_y == p1_y && p0_x > p1_x)) {
                    drop = true;
                }
            }
        }

        if (!drop && swa_type != 0) {
            const bool in_span = swa_full && (p0 >= seq_pos_min);
            if (!in_span && is_masked_swa_cuda(n_swa, swa_type, p0, p1)) {
                drop = true;
            }
        }

        T * dst_row = (T *) (dst + ii * nb1 + s * nb3);
        if (drop) {
            dst_row[c] = mask_drop;
        } else if (alibi) {
            const int32_t diff = p0 - p1;
            dst_row[c] = ggml_cuda_cast<T>((float) (diff < 0 ? diff : -diff));
        } else {
            dst_row[c] = mask_keep;
        }
    }
}

template <typename T>
static __global__ void pool_mask_kernel(
        const int32_t * __restrict__ ranges,
        char          * __restrict__ dst,
        const int64_t n_pool,
        const int64_t n_tokens,
        const int64_t nb1) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_pool) {
        return;
    }

    const T mask_keep = ggml_cuda_cast<T>(0.0f);
    const T mask_drop = ggml_cuda_cast<T>(-INFINITY);

    for (int64_t i = blockIdx.y; i < n_tokens; i += gridDim.y) {
        const int32_t start = ranges[i * 2 + 0];
        const int32_t end   = ranges[i * 2 + 1];

        T * dst_row = (T *) (dst + i * nb1);
        dst_row[c] = (c >= start && c < end) ? mask_keep : mask_drop;
    }
}

void ggml_cuda_op_kq_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cell_pos = dst->src[0];
    const ggml_tensor * cell_seq = dst->src[1];
    const ggml_tensor * q_meta   = dst->src[2];

    const int32_t n_swa    = ggml_get_op_params_i32(dst, 0);
    const int32_t swa_type = ggml_get_op_params_i32(dst, 1);
    const int32_t flags    = ggml_get_op_params_i32(dst, 2);

    const bool is_2d = (flags & GGML_KQ_MASK_FLAG_IS_2D) != 0;
    const ggml_tensor * cell_ext = is_2d ? dst->src[3] : nullptr;
    const ggml_tensor * rows     = is_2d ? dst->src[4] : dst->src[3];

    const int64_t kv_size  = cell_pos->ne[0];
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tps    = dst->ne[1];
    const int64_t n_stream = dst->ne[3];
    const int64_t n_tokens = n_tps * n_stream;

    const int32_t  * pos_d  = (const int32_t  *) cell_pos->data;
    const uint32_t * seq_d  = (const uint32_t *) cell_seq->data;
    const int32_t  * qm_d   = (const int32_t  *) q_meta->data;
    const int32_t  * ext_d  = cell_ext ? (const int32_t *) cell_ext->data : nullptr;
    const int32_t  * rows_d = rows     ? (const int32_t *) rows->data     : nullptr;

    const dim3 block(CUDA_KQ_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid((n_kv + CUDA_KQ_MASK_BLOCK_SIZE - 1) / CUDA_KQ_MASK_BLOCK_SIZE,
                    std::min<int64_t>(n_tokens, 65535), 1);

    cudaStream_t stream = ctx.stream();

    if (dst->type == GGML_TYPE_F16) {
        kq_mask_kernel<half><<<grid, block, 0, stream>>>(
            pos_d, seq_d, qm_d, ext_d, rows_d, (char *) dst->data,
            kv_size, n_kv, n_tps, n_tokens, dst->nb[1], dst->nb[3],
            n_swa, swa_type, flags);
    } else if (dst->type == GGML_TYPE_F32) {
        kq_mask_kernel<float><<<grid, block, 0, stream>>>(
            pos_d, seq_d, qm_d, ext_d, rows_d, (char *) dst->data,
            kv_size, n_kv, n_tps, n_tokens, dst->nb[1], dst->nb[3],
            n_swa, swa_type, flags);
    } else {
        GGML_ABORT("unsupported type for GGML_OP_KQ_MASK");
    }
}

void ggml_cuda_op_pool_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ranges = dst->src[0];

    const int64_t n_pool   = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];

    const int32_t * ranges_d = (const int32_t *) ranges->data;

    const dim3 block(CUDA_KQ_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid((n_pool + CUDA_KQ_MASK_BLOCK_SIZE - 1) / CUDA_KQ_MASK_BLOCK_SIZE,
                    std::min<int64_t>(n_tokens, 65535), 1);

    cudaStream_t stream = ctx.stream();

    if (dst->type == GGML_TYPE_F16) {
        pool_mask_kernel<half><<<grid, block, 0, stream>>>(
            ranges_d, (char *) dst->data, n_pool, n_tokens, dst->nb[1]);
    } else if (dst->type == GGML_TYPE_F32) {
        pool_mask_kernel<float><<<grid, block, 0, stream>>>(
            ranges_d, (char *) dst->data, n_pool, n_tokens, dst->nb[1]);
    } else {
        GGML_ABORT("unsupported type for GGML_OP_POOL_MASK");
    }
}

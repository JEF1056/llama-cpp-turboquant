#pragma once

#include "common.cuh"

void ggml_cuda_op_kq_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_pool_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#pragma once

#include "common.cuh"

#include <cstdint>

// Recurrent Gated DeltaNet fast path (scalar decay, no snapshots or replay), FP32 on CUDA cores.
// S_v is 16, 32, 64 or 128. Strides are in floats. Prefill and decode (n_tokens == 1) share this entry.
struct ggml_cuda_gdn_recurrent_args {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    const float * state;
    float *       dst;
    float *       state_out;

    int64_t S_v;
    int64_t H;
    int64_t H_k;
    int64_t n_tokens;
    int64_t n_seqs;
    int64_t rq3;
    int64_t sq1;
    int64_t sq2;
    int64_t sq3;
    int64_t sv1;
    int64_t sv2;
    int64_t sv3;
    int64_t sb1;
    int64_t sb2;
    int64_t sb3;
};

// false when the shape, alignment or indexing limits are not met; the caller falls back to the generic kernel
bool ggml_cuda_gdn_recurrent_launch(const ggml_cuda_gdn_recurrent_args & args, cudaStream_t stream);

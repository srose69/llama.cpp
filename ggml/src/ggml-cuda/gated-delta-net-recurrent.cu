#include "gated-delta-net-recurrent.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Recurrent Gated DeltaNet (scalar decay, plain state) on CUDA cores, FP32.
// Prefill: one producer warp feeds q/k/v/g/beta through a double buffer to warps owning state columns.
// Decode (n_tokens == 1): each warp owns a few state columns. State layout is [D, D, H, n_seqs], Dk contiguous.
// delta = beta * (v - exp(g) * S^T k); S = exp(g) * S + k delta^T; o = S^T q / sqrt(D)

constexpr int gdn_decode_cols_per_warp = 8;
constexpr int gdn_prefill_warps        = 16;
constexpr int gdn_prefill_key_lanes    = 8;

struct gdn_rec_args {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    const float * state;
    float *       output;
    float *       state_out;
    int32_t       dim, heads, key_heads, tokens, sequences;
    int32_t       sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3;
};

// Aligned global loads and stores.
__device__ __forceinline__ float4 gdn_load4(const float * p) {
    float4 x;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w)
                 : "l"(p)
                 : "memory");
    return x;
}

__device__ __forceinline__ void gdn_store4(float * p, float4 x) {
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w)
                 : "memory");
}

__device__ __forceinline__ float gdn_component(float4 x, int i) {
    return i == 0 ? x.x : i == 1 ? x.y : i == 2 ? x.z : x.w;
}

// Read-only coefficients may use L1.
__device__ __forceinline__ float4 gdn_load4_cached(const float * p) {
    float4 x;
    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "l"(p));
    return x;
}

namespace gdn_reduction {
constexpr unsigned MASK = 0xffffffffu;

template <int WIDTH> __device__ __forceinline__ float sum_all(float x) {
#    pragma unroll
    for (int delta = WIDTH / 2; delta > 0; delta >>= 1) {
        x += __shfl_xor_sync(MASK, x, delta, WIDTH);
    }
    return x;
}

template <int WIDTH> __device__ __forceinline__ float sum_leader(float x) {
#    pragma unroll
    for (int delta = WIDTH / 2; delta > 0; delta >>= 1) {
        x += __shfl_down_sync(MASK, x, delta, WIDTH);
    }
    return x;
}

template <int WIDTH> __device__ __forceinline__ void store_groups4(float * p, float x) {
    const int   base = (threadIdx.x & 31) / (WIDTH * 4) * (WIDTH * 4);
    const float a    = __shfl_sync(MASK, x, base);
    const float b    = __shfl_sync(MASK, x, base + WIDTH);
    const float c    = __shfl_sync(MASK, x, base + 2 * WIDTH);
    const float d    = __shfl_sync(MASK, x, base + 3 * WIDTH);
    if (((threadIdx.x & 31) % (WIDTH * 4)) == 0) {
        gdn_store4(p, make_float4(a, b, c, d));
    }
}

}  // namespace gdn_reduction

namespace {

template <int LANES> static __device__ __forceinline__ void store_output(float * p, float y) {
    const int lane = threadIdx.x & 31;
    if constexpr (LANES <= 8) {
        gdn_reduction::store_groups4<LANES>(p + ((lane / LANES) & ~3), y);
    } else if constexpr (LANES == 16) {
        const float lo = __shfl_sync(0xffffffff, y, 0);
        const float hi = __shfl_sync(0xffffffff, y, 16);
        if (lane == 0) {
            *reinterpret_cast<float2 *>(p) = make_float2(lo, hi);
        }
    } else {
        if (lane == 0) {
            *p = y;
        }
    }
}

// decode: one token for each sequence.

template <int D, int COLS, int WARPS>
static __global__ __launch_bounds__(WARPS * 32,
                                    (COLS <= 8  ? 32 :
                                     COLS == 16 ? 16 :
                                                  8) /
                                        WARPS) void
gated_delta_net_decode(gdn_rec_args a) {
    constexpr int LANES = 32 / COLS, R = D / LANES;
    const int     tid = threadIdx.x, lane = tid % LANES;
    const int     local_col = tid / LANES;
    const int     h = blockIdx.x, seq = blockIdx.y;
    const int     v0 = blockIdx.z * (COLS * WARPS), col = v0 + local_col;
    const int     state_base = (seq * a.heads + h) * D * D + col * D;
    const int     qb         = seq * a.sq3 + (h % a.key_heads) * a.sq1;
    const int     vb         = seq * a.sv3 + h * a.sv1;
    const int     gb         = seq * a.sb3 + h * a.sb1;
    float         state[R];
#    pragma unroll
    for (int r = 0; r < R; r += 4) {
        const float4 x = gdn_load4(a.state + state_base + r * LANES + 4 * lane);
        state[r]       = x.x;
        state[r + 1]   = x.y;
        state[r + 2]   = x.z;
        state[r + 3]   = x.w;
    }
    float4 dot = make_float4(0, 0, 0, 0);
#    pragma unroll
    for (int r = 0; r < R; r += 4) {
        const float4 k = gdn_load4_cached(a.k + qb + r * LANES + 4 * lane);
        dot.x += state[r] * k.x;
        dot.y += state[r + 1] * k.y;
        dot.z += state[r + 2] * k.z;
        dot.w += state[r + 3] * k.w;
    }
    const float kv    = gdn_reduction::sum_all<LANES>((dot.x + dot.y) + (dot.z + dot.w));
    const float decay = __expf(a.g[gb]), beta = a.beta[gb];
    const float value = gdn_component(gdn_load4(a.v + vb + (col & ~3)), col & 3);
    const float delta = beta * (value - decay * kv);
    dot               = make_float4(0, 0, 0, 0);
#    pragma unroll
    for (int r = 0; r < R; r += 4) {
        const int    d = r * LANES + 4 * lane;
        const float4 k = gdn_load4_cached(a.k + qb + d);
        const float4 q = gdn_load4_cached(a.q + qb + d);
        const float4 x = make_float4(decay * state[r] + k.x * delta, decay * state[r + 1] + k.y * delta,
                                     decay * state[r + 2] + k.z * delta, decay * state[r + 3] + k.w * delta);
        gdn_store4(a.state_out + state_base + d, x);
        dot.x += x.x * q.x;
        dot.y += x.y * q.y;
        dot.z += x.z * q.z;
        dot.w += x.w * q.w;
    }
    const float y        = gdn_reduction::sum_leader<LANES>((dot.x + dot.y) + (dot.z + dot.w)) * rsqrtf(float(D));
    const int   warp_col = v0 + (tid / 32) * COLS;
    store_output<LANES>(a.output + (seq * a.heads + h) * D + warp_col, y);
}

// prefill: one producer warp and independent state shards.

template <int COUNT> static __device__ __forceinline__ void gdn_arrive(int id) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "n"(COUNT) : "memory");
}

template <int COUNT> static __device__ __forceinline__ void gdn_wait(int id) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(COUNT) : "memory");
}

template <int D, int WARPS, int LANES>
static __global__ __launch_bounds__((WARPS + 1) * 32, 2) void gated_delta_net_prefill(gdn_rec_args a) {
    constexpr int COLS = WARPS * (32 / LANES), R = D / LANES;
    constexpr int THREADS = (WARPS + 1) * 32;

    struct alignas(16) Input {
        float q[D], k[D], v[COLS], decay, beta;
    };

    __shared__ Input buffers[2];
    const int        tid = threadIdx.x, h = blockIdx.x, seq = blockIdx.y, v0 = blockIdx.z * COLS;
    if (tid < 32) {
        const int qb = seq * a.sq3 + (h % a.key_heads) * a.sq1;
        const int vb = seq * a.sv3 + h * a.sv1 + v0;
        const int gb = seq * a.sb3 + h * a.sb1;
        for (int t = 0; t < a.tokens; ++t) {
            if (t >= 2) {
                gdn_wait<THREADS>(2 + (t & 1));
            }
            auto & in = buffers[t & 1];
            float4 q = {}, k = {};
            if (tid < D / 4) {
                q = gdn_load4(a.q + qb + t * a.sq2 + 4 * tid);
                k = gdn_load4(a.k + qb + t * a.sq2 + 4 * tid);
            }
            float4 v     = make_float4(0, 0, 0, 0);
            float  decay = 0, beta = 0;
            if (tid < COLS / 4) {
                v = gdn_load4(a.v + vb + t * a.sv2 + 4 * tid);
            }
            if (tid == 0) {
                decay = __expf(a.g[gb + t * a.sb2]);
                beta  = a.beta[gb + t * a.sb2];
            }
            if (tid < D / 4) {
                *reinterpret_cast<float4 *>(in.q + 4 * tid) = q;
                *reinterpret_cast<float4 *>(in.k + 4 * tid) = k;
            }
            if (tid < COLS / 4) {
                *reinterpret_cast<float4 *>(in.v + 4 * tid) = v;
            }
            if (tid == 0) {
                in.decay = decay;
                in.beta  = beta;
            }
            gdn_arrive<THREADS>(t & 1);
        }
        return;
    }
    const int ctid = tid - 32, lane = ctid % LANES, col = ctid / LANES;
    const int state_base = (seq * a.heads + h) * D * D + (v0 + col) * D;
    float     state[R];
#    pragma unroll
    for (int r = 0; r < R; r += 4) {
        const float4 x = gdn_load4(a.state + state_base + r * LANES + 4 * lane);
        state[r]       = x.x;
        state[r + 1]   = x.y;
        state[r + 2]   = x.z;
        state[r + 3]   = x.w;
    }
    for (int t = 0; t < a.tokens; ++t) {
        gdn_wait<THREADS>(t & 1);
        const auto & in  = buffers[t & 1];
        float4       dot = make_float4(0, 0, 0, 0);
#    pragma unroll
        for (int r = 0; r < R; r += 4) {
            const float4 k = *reinterpret_cast<const float4 *>(in.k + r * LANES + 4 * lane);
            dot.x += state[r] * k.x;
            dot.y += state[r + 1] * k.y;
            dot.z += state[r + 2] * k.z;
            dot.w += state[r + 3] * k.w;
        }
        const float kv    = gdn_reduction::sum_all<LANES>((dot.x + dot.y) + (dot.z + dot.w));
        const float decay = in.decay, delta = in.beta * (in.v[col] - decay * kv);
        dot = make_float4(0, 0, 0, 0);
#    pragma unroll
        for (int r = 0; r < R; r += 4) {
            const int    d = r * LANES + 4 * lane;
            const float4 k = *reinterpret_cast<const float4 *>(in.k + d);
            const float4 q = *reinterpret_cast<const float4 *>(in.q + d);
            state[r]       = decay * state[r] + k.x * delta;
            state[r + 1]   = decay * state[r + 1] + k.y * delta;
            state[r + 2]   = decay * state[r + 2] + k.z * delta;
            state[r + 3]   = decay * state[r + 3] + k.w * delta;
            dot.x += state[r] * q.x;
            dot.y += state[r + 1] * q.y;
            dot.z += state[r + 2] * q.z;
            dot.w += state[r + 3] * q.w;
        }
        const float y        = gdn_reduction::sum_leader<LANES>((dot.x + dot.y) + (dot.z + dot.w)) * rsqrtf(float(D));
        const int   warp_col = v0 + (ctid / 32) * (32 / LANES);
        const int   off      = ((seq * a.tokens + t) * a.heads + h) * D + warp_col;
        store_output<LANES>(a.output + off, y);
        if (t + 2 < a.tokens) {
            gdn_arrive<THREADS>(2 + (t & 1));
        }
    }
#    pragma unroll
    for (int r = 0; r < R; r += 4) {
        gdn_store4(a.state_out + state_base + r * LANES + 4 * lane,
                   make_float4(state[r], state[r + 1], state[r + 2], state[r + 3]));
    }
}

// launch

template <int D> static void launch_recurrent_dim(const gdn_rec_args & a, cudaStream_t stream) {
    constexpr int min_cols      = 128 / D;
    constexpr int requested     = gdn_decode_cols_per_warp > min_cols ? gdn_decode_cols_per_warp : min_cols;
    constexpr int cols          = requested < D ? requested : D;
    constexpr int decode_warps  = D / cols < 4 ? D / cols : 4;
    constexpr int lanes         = gdn_prefill_key_lanes < D / 4 ? gdn_prefill_key_lanes : D / 4;
    constexpr int cols_per_warp = 32 / lanes;
    constexpr int prefill_warps = gdn_prefill_warps < D / cols_per_warp ? gdn_prefill_warps : D / cols_per_warp;
    if (a.tokens == 1) {
        const dim3 grid(a.heads, a.sequences, D / (cols * decode_warps)), block(decode_warps * 32);
        gated_delta_net_decode<D, cols, decode_warps><<<grid, block, 0, stream>>>(a);
    } else {
        const dim3 grid(a.heads, a.sequences, D / (cols_per_warp * prefill_warps)), block((prefill_warps + 1) * 32);
        gated_delta_net_prefill<D, prefill_warps, lanes><<<grid, block, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

static bool gdn_recurrent_fits(const ggml_cuda_gdn_recurrent_args & a, const gdn_rec_args & r) {
    const int64_t limit = INT32_MAX;
    if (r.heads <= 0 || r.key_heads <= 0 || r.heads % r.key_heads || r.tokens <= 0 || r.sequences <= 0 ||
        a.n_seqs > 65535 || a.rq3 != 1) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a.q) | reinterpret_cast<uintptr_t>(a.k) | reinterpret_cast<uintptr_t>(a.v) |
         reinterpret_cast<uintptr_t>(a.state) | reinterpret_cast<uintptr_t>(a.state_out) |
         reinterpret_cast<uintptr_t>(a.dst)) &
        15) {
        return false;
    }
    if ((a.sq1 | a.sq2 | a.sq3 | a.sv1 | a.sv2 | a.sv3) & 3) {
        return false;
    }
    // every tensor span must be addressable with int32 indices
    auto span_ok = [&](int64_t last, int64_t heads, int64_t s1, int64_t s2, int64_t s3) {
        const int64_t counts[]  = { heads, a.n_tokens, a.n_seqs };
        const int64_t strides[] = { s1, s2, s3 };
        for (int i = 0; i < 3; ++i) {
            if (strides[i] <= 0 || counts[i] - 1 > (limit - last) / strides[i]) {
                return false;
            }
            last += (counts[i] - 1) * strides[i];
        }
        return true;
    };
    const int64_t D = r.dim;
    return span_ok(D - 1, a.H_k, a.sq1, a.sq2, a.sq3) && span_ok(D - 1, a.H, a.sv1, a.sv2, a.sv3) &&
           span_ok(0, a.H, a.sb1, a.sb2, a.sb3) && a.n_seqs * a.H * D * D <= limit &&
           a.n_seqs * a.n_tokens * a.H * D <= limit;
}

#endif  // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_gdn_recurrent_launch(const ggml_cuda_gdn_recurrent_args & a, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (a.state_out == nullptr || a.state == a.state_out) {
        return false;
    }
    const gdn_rec_args r{
        a.q,
        a.k,
        a.v,
        a.g,
        a.beta,
        a.state,
        a.dst,
        a.state_out,
        (int32_t) a.S_v,
        (int32_t) a.H,
        (int32_t) a.H_k,
        (int32_t) a.n_tokens,
        (int32_t) a.n_seqs,
        (int32_t) a.sq1,
        (int32_t) a.sq2,
        (int32_t) a.sq3,
        (int32_t) a.sv1,
        (int32_t) a.sv2,
        (int32_t) a.sv3,
        (int32_t) a.sb1,
        (int32_t) a.sb2,
        (int32_t) a.sb3,
    };
    if (!gdn_recurrent_fits(a, r)) {
        return false;
    }
    switch (a.S_v) {
        case 16:
            launch_recurrent_dim<16>(r, stream);
            return true;
        case 32:
            launch_recurrent_dim<32>(r, stream);
            return true;
        case 64:
            launch_recurrent_dim<64>(r, stream);
            return true;
        case 128:
            launch_recurrent_dim<128>(r, stream);
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED_VARS(a, stream);
    return false;
#endif
}

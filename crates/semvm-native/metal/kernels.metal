// SemVM Native Apple Silicon Metal Kernels (MSL 3.x)
// 100% Model-Agnostic, Zero Python, Zero MLX:
//   - Universal Mixed-Precision Safetensors (FP16/BF16, Q2/Q3/Q4/Q6/Q8) + Native GGUF (F32/F16/BF16/Q4_0/Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS)
//   - Hardware-MMA (`simdgroup_half8x8`) Prefill + Online FlashAttention-Metal
//   - Shift-Invariant Centered-RHT-KV (FP16 / Q8 / RHT4 / RHT2) + Ring-Buffer Sliding Window
//   - Composable Mixers: GQA Attention, Interleaved-Gate Attention, Scaleless-QK Attention, and GatedDeltaNet (Linear Attention)
//   - Composable FFNs: Dense SwiGLU/GeGLU, Adaptive-RMS Sparse SwiGLU, SpectralLMHead, and Beyond-RAM RHT-64 Slab MoE

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Portable scalar readers (F16 and BF16 -> float, zero MSL version hazard!)
// ============================================================================
inline float load_f16(const device half* p, uint idx) {
    return float(p[idx]);
}

inline float load_bf16(const device ushort* p, uint idx) {
    return as_type<float>(uint(p[idx]) << 16u);
}

inline float load_sb(const device ushort* p, uint idx, uint is_bf16) {
    if (is_bf16 != 0u) {
        return as_type<float>(uint(p[idx]) << 16u);
    }
    return float(as_type<half>(p[idx]));
}

// ============================================================================
// 1. High-Bandwidth Affine Q4 Matrix-Vector Multiply (`y[0..M] = W_q4[M, K] @ x[0..K]`)
//    Algebraic factoring: sum( (q*s + b) * x ) = s * sum(q*x) + b * sum(x)
//    4 SIMD groups (128 threads) per TG -> 8 rows per TG (2 rows/SG sharing x in registers!).
//    Each lane handles 2 uint32 words (16 weights) from the SAME 64-weight group (4 lanes/group).
// ============================================================================
struct QmvArgs {
    uint out_dim;
    uint in_dim;
    uint is_bf16;
    uint flags; // bit0: add_bias, bit1: add_residual (out[row] += val)
};

inline float dot_nibbles8(uint q, float4 x0, float4 x1) {
    float4 q0 = float4(
        float((q >>  0u) & 0xFu),
        float((q >>  4u) & 0xFu),
        float((q >>  8u) & 0xFu),
        float((q >> 12u) & 0xFu)
    );
    float4 q1 = float4(
        float((q >> 16u) & 0xFu),
        float((q >> 20u) & 0xFu),
        float((q >> 24u) & 0xFu),
        float((q >> 28u) & 0xFu)
    );
    return dot(q0, x0) + dot(q1, x1);
}

kernel void qmv_q4(
    const device uint*   w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]],
    const device ushort* bias   [[buffer(4)]], // dummy if !(flags & 1)
    device float*        out    [[buffer(5)]],
    constant QmvArgs&    a      [[buffer(6)]],
    uint  tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row0  = (tg_pos << 3) + (sg_id << 1);
    if (row0 >= a.out_dim) return;
    bool has_r1 = (row0 + 1u) < a.out_dim;

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;
    uint r0_w     = row0 * n_words;
    uint r0_s     = row0 * n_groups;
    uint r1_w     = r0_w + n_words;
    uint r1_s     = r0_s + n_groups;

    uint g_in_iter = lane >> 2;         // 0..7 (8 groups = 512 weights per iter)
    uint sub_pair  = (lane & 3u) << 1;  // 0, 2, 4, 6 (2 uint32 = 16 weights)

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint w_off  = (g << 3) + sub_pair;
            uint x_base = w_off << 3;

            float4 x0 = *(const device float4*)(x + x_base);
            float4 x1 = *(const device float4*)(x + x_base + 4u);
            float4 x2 = *(const device float4*)(x + x_base + 8u);
            float4 x3 = *(const device float4*)(x + x_base + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            uint2 q0 = *(const device uint2*)(w + r0_w + w_off);
            float s0 = load_sb(scales, r0_s + g, a.is_bf16);
            float b0 = load_sb(biases, r0_s + g, a.is_bf16);
            float d0 = dot_nibbles8(q0.x, x0, x1) + dot_nibbles8(q0.y, x2, x3);
            acc0 += fma(s0, d0, b0 * sum_x);

            if (has_r1) {
                uint2 q1 = *(const device uint2*)(w + r1_w + w_off);
                float s1 = load_sb(scales, r1_s + g, a.is_bf16);
                float b1 = load_sb(biases, r1_s + g, a.is_bf16);
                float d1 = dot_nibbles8(q1.x, x0, x1) + dot_nibbles8(q1.y, x2, x3);
                acc1 += fma(s1, d1, b1 * sum_x);
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if ((a.flags & 1u) != 0u) {
            acc0 += load_sb(bias, row0, a.is_bf16);
        }
        if ((a.flags & 2u) != 0u) {
            out[row0] += acc0;
        } else {
            out[row0] = acc0;
        }
        if (has_r1) {
            if ((a.flags & 1u) != 0u) {
                acc1 += load_sb(bias, row0 + 1u, a.is_bf16);
            }
            if ((a.flags & 2u) != 0u) {
                out[row0 + 1u] += acc1;
            } else {
                out[row0 + 1u] = acc1;
            }
        }
    }
}

// Specialized Small-K Q4 QMV (e.g. SpectralLMHead Stage 1 `U_r [V, rank=320]`!):
// 1 threadgroup of 128 threads caches `x[0..in_dim]` in threadgroup memory, and assigns
// 1 thread per output row (128 rows/TG) -> ZERO wasted lanes, ZERO simd_sum overhead,
// 100% L1/SLC hit on x, ~105 GB/s peak Apple M4 bandwidth on `U_r`!
kernel void qmv_q4_small_k(
    const device uint*   w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]],
    device float*        out    [[buffer(4)]],
    constant QmvArgs&    a      [[buffer(5)]],
    uint  tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_position_in_threadgroup]]
) {
    threadgroup float x_sh[1024];
    for (uint i = tid; i < a.in_dim; i += 128u) {
        x_sh[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = (tg_pos << 7) + tid;
    if (row >= a.out_dim) return;

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;
    uint row_w    = row * n_words;
    uint row_s    = row * n_groups;

    float acc = 0.0f;
    for (uint g = 0u; g < n_groups; ++g) {
        float s = load_sb(scales, row_s + g, a.is_bf16);
        float b = load_sb(biases, row_s + g, a.is_bf16);
        float qdx = 0.0f;
        float sx  = 0.0f;
        uint w_base = row_w + (g << 3);
        uint x_base = g << 6;
        for (uint k = 0u; k < 8u; ++k) {
            uint q = w[w_base + k];
            uint xb = x_base + (k << 3);
            float4 x0 = float4(x_sh[xb+0u], x_sh[xb+1u], x_sh[xb+2u], x_sh[xb+3u]);
            float4 x1 = float4(x_sh[xb+4u], x_sh[xb+5u], x_sh[xb+6u], x_sh[xb+7u]);
            float4 xs = x0 + x1;
            sx  += (xs.x + xs.y) + (xs.z + xs.w);
            qdx += dot_nibbles8(q, x0, x1);
        }
        acc += fma(s, qdx, b * sx);
    }
    out[row] = acc;
}

// ============================================================================
// 2. Elementwise Utilities (`silu_mul`, `add_inplace`, `matvec_f16_t`)
// ============================================================================
struct ElemArgs {
    uint n;
    uint _p0;
    uint _p1;
    uint _p2;
};

kernel void silu_mul(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant ElemArgs&  a    [[buffer(3)]],
    uint i                   [[thread_position_in_grid]]
) {
    if (i >= a.n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * up[i];
}

kernel void add_inplace(
    device float*       y [[buffer(0)]],
    const device float* x [[buffer(1)]],
    constant ElemArgs&  a [[buffer(2)]],
    uint i                [[thread_position_in_grid]]
) {
    if (i >= a.n) return;
    y[i] += x[i];
}

// Compute `z[r] = sum_{k=0}^{H-1} V_r[k, r] * h[k]` where V_r is `[H, rank]` F16
// Grid: (ceil(rank / 4), 1, 1), TG: (128, 1, 1) -> 4 rank columns per TG
struct VrProjArgs {
    uint hidden_size;
    uint rank;
    uint _p0;
    uint _p1;
};

kernel void matvec_vr_t_f16(
    const device half*  vr  [[buffer(0)]], // [H, rank] row-major
    const device float* h   [[buffer(1)]], // [H]
    device float*       z   [[buffer(2)]], // [rank]
    constant VrProjArgs& a  [[buffer(3)]],
    uint  tg_pos            [[threadgroup_position_in_grid]],
    uint  tid               [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint col   = (tg_pos << 2) + sg_id;
    if (col >= a.rank) return;

    float acc = 0.0f;
    for (uint k = lane; k < a.hidden_size; k += 32u) {
        acc += float(vr[k * a.rank + col]) * h[k];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        z[col] = acc;
    }
}

// ============================================================================
// 7. Layer 1: Adaptive-RMS Sparse SwiGLU (`silu_rms_compact`, `sparse_up_dyn_q4`, `sparse_down_t_dyn_q4`)
// ============================================================================
struct CompactArgs {
    uint  d_ff;
    float alpha;
    uint  max_k;
    uint  _pad;
};

kernel void silu_rms_compact(
    const device float*  g_raw        [[buffer(0)]],
    device uint*         active_idx   [[buffer(1)]],
    device float*        active_g     [[buffer(2)]],
    device uint*         active_count [[buffer(3)]],
    constant CompactArgs& a           [[buffer(4)]],
    uint tid                          [[thread_position_in_threadgroup]]
) {
    constexpr uint TG_SIZE = 512;
    constexpr uint N_SG = TG_SIZE / 32;

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    threadgroup float sg_sq[N_SG];
    threadgroup atomic_uint tg_counter;

    if (tid == 0u) {
        atomic_store_explicit(&tg_counter, 0u, memory_order_relaxed);
    }

    // Pass 1: exact RMS with zero register spill
    float local_sq = 0.0f;
    for (uint i = tid; i < a.d_ff; i += TG_SIZE) {
        float v = g_raw[i];
        float act = v / (1.0f + exp(-v));
        local_sq += act * act;
    }
    float s_sq = simd_sum(local_sq);
    if (lane == 0u) sg_sq[sg_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float val = (lane < N_SG) ? sg_sq[lane] : 0.0f;
        float total_sq = simd_sum(val);
        if (lane == 0u) {
            sg_sq[0] = a.alpha * sqrt(total_sq / float(a.d_ff) + 1e-12f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float thresh = sg_sq[0];

    // Pass 2: SIMD prefix compaction
    for (uint base = 0u; base < a.d_ff; base += TG_SIZE) {
        uint i = base + tid;
        float act = 0.0f;
        uint keep = 0u;
        if (i < a.d_ff) {
            float v = g_raw[i];
            act = v / (1.0f + exp(-v));
            keep = (fabs(act) >= thresh) ? 1u : 0u;
        }
        uint lane_off = simd_prefix_exclusive_sum(keep);
        uint sg_total = simd_sum(keep);
        uint sg_base  = 0u;
        if (lane == 0u && sg_total > 0u) {
            sg_base = atomic_fetch_add_explicit(&tg_counter, sg_total, memory_order_relaxed);
        }
        sg_base = simd_broadcast_first(sg_base);
        if (keep != 0u) {
            uint pos = sg_base + lane_off;
            if (pos < a.max_k) {
                active_idx[pos] = i;
                active_g[pos] = act;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint total = atomic_load_explicit(&tg_counter, memory_order_relaxed);
        active_count[0] = min(total, a.max_k);
    }
}

struct SparseUpArgs {
    uint in_dim;
    uint is_bf16;
    uint _p0;
    uint _p1;
};

kernel void sparse_up_dyn_q4(
    const device uint*   w_up         [[buffer(0)]],
    const device ushort* s_up         [[buffer(1)]],
    const device ushort* b_up         [[buffer(2)]],
    const device float*  x            [[buffer(3)]],
    const device uint*   active_idx   [[buffer(4)]],
    const device float*  active_g     [[buffer(5)]],
    const device uint*   active_count [[buffer(6)]],
    device float*        out_h        [[buffer(7)]],
    constant SparseUpArgs& a          [[buffer(8)]],
    uint  tg_pos                      [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint t_idx = (tg_pos << 2) + sg_id;
    uint K     = active_count[0];
    if (t_idx >= K) return;

    uint row      = active_idx[t_idx];
    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;
    uint row_w    = row * n_words;
    uint row_s    = row * n_groups;

    float acc_u = 0.0f;
    for (uint w_idx = lane; w_idx < n_words; w_idx += 32u) {
        uint g_idx  = w_idx >> 3;
        uint x_base = w_idx << 3;
        float su = load_sb(s_up, row_s + g_idx, a.is_bf16);
        float bu = load_sb(b_up, row_s + g_idx, a.is_bf16);
        uint  wu = w_up[row_w + w_idx];

        float4 x0 = *(const device float4*)(x + x_base);
        float4 x1 = *(const device float4*)(x + x_base + 4u);
        float4 u0 = float4(
            fma(float((wu >>  0u) & 0xFu), su, bu),
            fma(float((wu >>  4u) & 0xFu), su, bu),
            fma(float((wu >>  8u) & 0xFu), su, bu),
            fma(float((wu >> 12u) & 0xFu), su, bu)
        );
        float4 u1 = float4(
            fma(float((wu >> 16u) & 0xFu), su, bu),
            fma(float((wu >> 20u) & 0xFu), su, bu),
            fma(float((wu >> 24u) & 0xFu), su, bu),
            fma(float((wu >> 28u) & 0xFu), su, bu)
        );
        acc_u += dot(u0, x0) + dot(u1, x1);
    }

    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        out_h[t_idx] = active_g[t_idx] * acc_u;
    }
}

struct SparseDownArgs {
    uint d_model;
    uint n_splits;
    uint is_bf16;
    uint _pad;
};

kernel void sparse_down_t_dyn_q4(
    const device uint*   w_down_t     [[buffer(0)]], // [d_ff, d_model/8]
    const device ushort* s_down_t     [[buffer(1)]], // [d_ff, d_model/64]
    const device ushort* b_down_t     [[buffer(2)]], // [d_ff, d_model/64]
    const device float*  h            [[buffer(3)]],
    const device uint*   active_idx   [[buffer(4)]],
    const device uint*   active_count [[buffer(5)]],
    device float*        partial_out  [[buffer(6)]], // [n_splits, d_model]
    constant SparseDownArgs& a        [[buffer(7)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    uint w_idx    = gid.x;
    uint split_id = gid.y;
    uint n_words  = a.d_model >> 3;
    if (w_idx >= n_words || split_id >= a.n_splits) return;

    uint n_groups = n_words >> 3;
    uint K        = active_count[0];
    uint chunk    = (K + a.n_splits - 1u) / a.n_splits;
    uint t_start  = split_id * chunk;
    uint t_end    = min(K, t_start + chunk);
    uint g_idx    = w_idx >> 3;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (uint t = t_start; t < t_end; ++t) {
        uint row = active_idx[t];
        float hv = h[t];
        float sd = load_sb(s_down_t, row * n_groups + g_idx, a.is_bf16);
        float bd = load_sb(b_down_t, row * n_groups + g_idx, a.is_bf16);
        uint  wd = w_down_t[row * n_words + w_idx];

        float hs = hv * sd;
        float hb = hv * bd;
        acc0 += float4(
            fma(float((wd >>  0u) & 0xFu), hs, hb),
            fma(float((wd >>  4u) & 0xFu), hs, hb),
            fma(float((wd >>  8u) & 0xFu), hs, hb),
            fma(float((wd >> 12u) & 0xFu), hs, hb)
        );
        acc1 += float4(
            fma(float((wd >> 16u) & 0xFu), hs, hb),
            fma(float((wd >> 20u) & 0xFu), hs, hb),
            fma(float((wd >> 24u) & 0xFu), hs, hb),
            fma(float((wd >> 28u) & 0xFu), hs, hb)
        );
    }

    uint out_base = split_id * a.d_model + (w_idx << 3);
    *(device float4*)(partial_out + out_base)      = acc0;
    *(device float4*)(partial_out + out_base + 4u) = acc1;
}

kernel void reduce_splits_add(
    const device float* partial_out [[buffer(0)]],
    device float*       y           [[buffer(1)]],
    constant SparseDownArgs& a      [[buffer(2)]],
    uint idx                        [[thread_position_in_grid]]
) {
    if (idx >= a.d_model) return;
    float s = 0.0f;
    for (uint sp = 0u; sp < a.n_splits; ++sp) {
        s += partial_out[sp * a.d_model + idx];
    }
    y[idx] += s;
}

kernel void reduce_splits_set(
    const device float* partial_out [[buffer(0)]],
    device float*       y           [[buffer(1)]],
    constant SparseDownArgs& a      [[buffer(2)]],
    uint idx                        [[thread_position_in_grid]]
) {
    if (idx >= a.d_model) return;
    float s = 0.0f;
    for (uint sp = 0u; sp < a.n_splits; ++sp) {
        s += partial_out[sp * a.d_model + idx];
    }
    y[idx] = s;
}

// ============================================================================
// 8. Layer 1: SpectralLMHead (`strided_bucket_top3` + `sparse_lm_head_q4` + `argmax_f32`)
// ============================================================================
struct BucketArgs {
    uint vocab_size;
    uint n_buckets;
    uint _p0;
    uint _p1;
};

kernel void strided_bucket_top3(
    const device float* approx   [[buffer(0)]],
    device uint*        cand_ids [[buffer(1)]],
    constant BucketArgs& a       [[buffer(2)]],
    uint b                       [[thread_position_in_grid]]
) {
    if (b >= a.n_buckets) return;
    float b0 = -1e30f, b1 = -1e30f, b2 = -1e30f;
    uint  i0 = 0u, i1 = 0u, i2 = 0u;
    for (uint row = b; row < a.vocab_size; row += a.n_buckets) {
        float s = approx[row];
        if (s > b0) {
            b2 = b1; i2 = i1;
            b1 = b0; i1 = i0;
            b0 = s;  i0 = row;
        } else if (s > b1) {
            b2 = b1; i2 = i1;
            b1 = s;  i1 = row;
        } else if (s > b2) {
            b2 = s;  i2 = row;
        }
    }
    uint out_base = b * 3u;
    cand_ids[out_base + 0u] = i0;
    cand_ids[out_base + 1u] = i1;
    cand_ids[out_base + 2u] = i2;
}

struct SparseLmArgs {
    uint n_cands;
    uint hidden_size;
    uint is_bf16;
    uint _pad;
};

kernel void sparse_lm_head_q4(
    const device uint*   w_lm     [[buffer(0)]],
    const device ushort* s_lm     [[buffer(1)]],
    const device ushort* b_lm     [[buffer(2)]],
    const device float*  h        [[buffer(3)]],
    const device uint*   cand_ids [[buffer(4)]],
    device float*        out      [[buffer(5)]],
    constant SparseLmArgs& a      [[buffer(6)]],
    uint  tg_pos                  [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint c_idx = (tg_pos << 2) + sg_id;
    if (c_idx >= a.n_cands) return;

    uint row      = cand_ids[c_idx];
    uint n_words  = a.hidden_size >> 3;
    uint n_groups = n_words >> 3;
    uint row_w    = row * n_words;
    uint row_s    = row * n_groups;

    float acc = 0.0f;
    for (uint w_idx = lane; w_idx < n_words; w_idx += 32u) {
        uint g_idx  = w_idx >> 3;
        uint h_base = w_idx << 3;
        float s = load_sb(s_lm, row_s + g_idx, a.is_bf16);
        float b = load_sb(b_lm, row_s + g_idx, a.is_bf16);
        uint  q = w_lm[row_w + w_idx];

        float4 h0 = *(const device float4*)(h + h_base);
        float4 h1 = *(const device float4*)(h + h_base + 4u);
        float4 w0 = float4(
            fma(float((q >>  0u) & 0xFu), s, b),
            fma(float((q >>  4u) & 0xFu), s, b),
            fma(float((q >>  8u) & 0xFu), s, b),
            fma(float((q >> 12u) & 0xFu), s, b)
        );
        float4 w1 = float4(
            fma(float((q >> 16u) & 0xFu), s, b),
            fma(float((q >> 20u) & 0xFu), s, b),
            fma(float((q >> 24u) & 0xFu), s, b),
            fma(float((q >> 28u) & 0xFu), s, b)
        );
        acc += dot(w0, h0) + dot(w1, h1);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        out[c_idx] = acc;
    }
}

// Single-TG argmax over `vals[0..n]` (optionally mapping through `cand_ids` if `map_ids != 0`)
struct ArgmaxArgs {
    uint n;
    uint map_ids;
    uint _p0;
    uint _p1;
};

kernel void argmax_f32(
    const device float* vals     [[buffer(0)]],
    const device uint*  cand_ids [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    constant ArgmaxArgs& a       [[buffer(3)]],
    uint tid                     [[thread_position_in_threadgroup]]
) {
    constexpr uint TG = 256;
    constexpr uint NSG = TG / 32;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    float best_v = -1e30f;
    uint  best_i = 0u;
    for (uint i = tid; i < a.n; i += TG) {
        float v = vals[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Intra-simdgroup reduction via simd_shuffle_xor
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sh_v[NSG];
    threadgroup uint  sh_i[NSG];
    if (lane == 0u) {
        sh_v[sg_id] = best_v;
        sh_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sh_v[0];
        uint  fi = sh_i[0];
        for (uint s = 1u; s < NSG; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) {
                fv = sh_v[s];
                fi = sh_i[s];
            }
        }
        out_id[0] = (a.map_ids != 0u) ? cand_ids[fi] : fi;
    }
}

// ============================================================================
// 9. Hybrid MoE Kernels: GatedDeltaNet + Partial-RoPE Gated Attention +
//    Fast Walsh-Hadamard RHT-64 + Fused SwitchGLU (Q2 / Q3 / Q4)
// ============================================================================

// Exact RHT-64 signs matching `np.random.default_rng(42).choice([-1.0, 1.0], 64)`
constant float RHT64_SIGNS[64] = {
    -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f,
     1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f,
     1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,
    -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
    -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,
     1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
     1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f
};

// Fast Walsh-Hadamard RHT-64: `out = (x * signs) @ H_64` in 1 SIMD group (32 lanes, 2 floats/lane, ZERO barriers!)
// Grid: (total_elems / 64, 1, 1), TG: (32, 1, 1)
kernel void rotate_rht64(
    const device float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant ElemArgs&  a   [[buffer(2)]],
    uint tg_pos             [[threadgroup_position_in_grid]],
    uint lane               [[thread_position_in_threadgroup]]
) {
    uint base = tg_pos << 6;
    if (base + 64u > a.n) return;
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    float v0 = x[base + i0] * RHT64_SIGNS[i0];
    float v1 = x[base + i1] * RHT64_SIGNS[i1];

    // Stage 0 (s = 1): local butterfly within the lane's pair (i0, i1)
    float t0 = v0 + v1;
    float t1 = v0 - v1;
    v0 = t0;
    v1 = t1;

    // Stages 1..5 (s = 2, 4, 8, 16, 32 => lane xor 1, 2, 4, 8, 16)
    for (uint s = 1u; s < 32u; s <<= 1) {
        float o0 = simd_shuffle_xor(v0, ushort(s));
        float o1 = simd_shuffle_xor(v1, ushort(s));
        bool lo = (lane & s) == 0u;
        v0 = lo ? (v0 + o0) : (o0 - v0);
        v1 = lo ? (v1 + o1) : (o1 - v1);
    }

    out[base + i0] = v0 * 0.125f; // 1 / sqrt(64)
    out[base + i1] = v1 * 0.125f;
}

// Causal Depthwise Conv1d (k=4, F16/BF16 weights `[conv_dim, 4, 1]`) + State Shift + SiLU
// Grid: (conv_dim / 256, 1, 1), TG: (256, 1, 1)
struct ConvArgs {
    uint conv_dim;
    uint is_bf16;
    uint _p1;
    uint _p2;
};

kernel void gdn_conv1d_silu(
    const device float*  qkv_in     [[buffer(0)]], // [conv_dim]
    device float*        conv_state [[buffer(1)]], // [3, conv_dim]
    const device ushort* conv_w     [[buffer(2)]], // [conv_dim, 4] F16/BF16
    device float*        qkv_out    [[buffer(3)]], // [conv_dim]
    constant ConvArgs&   a          [[buffer(4)]],
    uint c                          [[thread_position_in_grid]]
) {
    uint D = a.conv_dim;
    if (c >= D) return;

    float s0 = conv_state[0u * D + c];
    float s1 = conv_state[1u * D + c];
    float s2 = conv_state[2u * D + c];
    float s3 = qkv_in[c];

    conv_state[0u * D + c] = s1;
    conv_state[1u * D + c] = s2;
    conv_state[2u * D + c] = s3;

    uint wb = c * 4u;
    float w0 = load_sb(conv_w, wb + 0u, a.is_bf16);
    float w1 = load_sb(conv_w, wb + 1u, a.is_bf16);
    float w2 = load_sb(conv_w, wb + 2u, a.is_bf16);
    float w3 = load_sb(conv_w, wb + 3u, a.is_bf16);

    float y = fma(s0, w0, fma(s1, w1, fma(s2, w2, s3 * w3)));
    qkv_out[c] = y / (1.0f + exp(-y));
}

// Normalize Q and K in-place inside `qkv_out` (`[key_dim q | key_dim k | val_dim v]`)
// Grid: (2 * Hk, 1, 1), TG: (128, 1, 1) -> first Hk TGs normalize Q (with 1/sqrt(Dk)), next Hk normalize K!
struct NormQkArgs {
    uint num_k_heads;
    uint head_k_dim;
    float eps;
    float inv_scale; // 1 / sqrt(head_k_dim)
};

kernel void gdn_normalize_qk(
    device float*         qkv [[buffer(0)]],
    constant NormQkArgs&  a   [[buffer(1)]],
    uint tg_pos               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    uint is_k = (tg_pos >= a.num_k_heads) ? 1u : 0u;
    uint hk   = is_k ? (tg_pos - a.num_k_heads) : tg_pos;
    uint base = (is_k ? (a.num_k_heads * a.head_k_dim) : 0u) + hk * a.head_k_dim;

    float v = (tid < a.head_k_dim) ? qkv[base + tid] : 0.0f;
    float sg_s = simd_sum(v * v);
    threadgroup float sh[4];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    if (lane == 0u) sh[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = sh[0] + sh[1] + sh[2] + sh[3];
    float factor = rsqrt(total + a.eps) * (is_k ? 1.0f : a.inv_scale);
    if (tid < a.head_k_dim) {
        qkv[base + tid] = v * factor;
    }
}

// Single-Pass Fused GatedDeltaNet Recurrence Step (O(1) per-token recurrent state!)
// State layout: `[Hv, Dv, Dk]` FP32. 1 SIMD group (32 lanes) per `(hv, dv)`, 4 floats/lane!
// Grid: (Hv * Dv / 4, 1, 1), TG: (128, 1, 1)
struct GdnArgs {
    uint num_k_heads;
    uint num_v_heads;
    uint head_k_dim; // 128
    uint head_v_dim; // 128
    uint dt_bf16;
    uint _p0;
    uint _p1;
    uint _p2;
};

kernel void gdn_gated_delta_step(
    const device float*  qkv     [[buffer(0)]], // normalized q[Hk*Dk], k[Hk*Dk], v[Hv*Dv]
    const device float*  a_in    [[buffer(1)]], // [Hv]
    const device float*  b_in    [[buffer(2)]], // [Hv]
    const device float*  a_log   [[buffer(3)]], // [Hv] F32
    const device ushort* dt_bias [[buffer(4)]], // [Hv] F16/BF16
    device float*        state   [[buffer(5)]], // [Hv, Dv, Dk] FP32
    device float*        out_y   [[buffer(6)]], // [Hv, Dv] FP32
    constant GdnArgs&    a       [[buffer(7)]],
    uint tg_pos                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint idx   = (tg_pos << 2) + sg_id; // 0 .. Hv*Dv - 1
    uint total_rows = a.num_v_heads * a.head_v_dim;
    if (idx >= total_rows) return;

    uint hv = idx / a.head_v_dim;
    uint dv = idx - hv * a.head_v_dim;
    uint hk = hv / (a.num_v_heads / a.num_k_heads);

    uint kd = a.num_k_heads * a.head_k_dim;
    uint q_base = hk * a.head_k_dim + (lane << 2);
    uint k_base = kd + hk * a.head_k_dim + (lane << 2);
    float4 q_vec = *(const device float4*)(qkv + q_base);
    float4 k_vec = *(const device float4*)(qkv + k_base);
    float  v_val = qkv[2u * kd + hv * a.head_v_dim + dv];

    // Compute scalar decay `g` and learning rate `beta`
    float av = a_in[hv] + load_sb(dt_bias, hv, a.dt_bf16);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g  = exp(-exp(a_log[hv]) * sp);
    float beta = 1.0f / (1.0f + exp(-b_in[hv]));

    uint st_off = (hv * a.head_v_dim + dv) * a.head_k_dim + (lane << 2);
    float4 s = *(device float4*)(state + st_off);
    s *= g;

    float kv_mem = simd_sum(dot(s, k_vec));
    float delta  = (v_val - kv_mem) * beta;
    s += k_vec * delta;
    float y_val  = simd_sum(dot(s, q_vec));

    *(device float4*)(state + st_off) = s;
    if (lane == 0u) {
        out_y[hv * a.head_v_dim + dv] = y_val;
    }
}


// Per-Head RMSNormGated: `out[hv, d] = rms_norm(x[hv], w, eps) * silu(z[hv, d])`
// Grid: (Hv, 1, 1), TG: (128, 1, 1)
struct NormGatedArgs {
    uint num_v_heads;
    uint head_v_dim;
    float eps;
    uint is_bf16;
};

kernel void gdn_rms_norm_gated_silu(
    const device float*  x   [[buffer(0)]],
    const device float*  z   [[buffer(1)]],
    const device ushort* w   [[buffer(2)]],
    device float*        out [[buffer(3)]],
    constant NormGatedArgs& a [[buffer(4)]],
    uint tg_pos              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    uint hv = tg_pos;
    if (hv >= a.num_v_heads) return;
    uint base = hv * a.head_v_dim;

    float xv = (tid < a.head_v_dim) ? x[base + tid] : 0.0f;
    float sg_s = simd_sum(xv * xv);
    threadgroup float sh[4];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    if (lane == 0u) sh[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = sh[0] + sh[1] + sh[2] + sh[3];
    float inv_rms = rsqrt(total / float(a.head_v_dim) + a.eps);

    if (tid < a.head_v_dim) {
        float wi = load_sb(w, tid, a.is_bf16 & 1u);
        float zv = z[base + tid];
        float act_z = ((a.is_bf16 & 2u) != 0u) ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        out[base + tid] = (xv * inv_rms * wi) * act_z;
    }
}

// Split interleaved fused Q+Gate `[total_heads, 2 * head_dim]` into contiguous `q_out` and `gate_out`.
// Lets fused-gate attention layers reuse `universal_rope_*` and compressed KV-cache kernels!
// Grid: (total_heads, 1, 1), TG: (head_dim, 1, 1)
struct SplitQGateArgs {
    uint total_heads;
    uint head_dim;
    uint _p0;
    uint _p1;
};

// ============================================================================
// Composable Multi-Stream Gated Residual (Hyper-Connection) & Per-Layer N-gram (PLE) Kernels
// ============================================================================
struct HcStreamArgs {
    uint hc;
    uint dim;
    uint lowrank;
    uint flags; // bit0: is_bf16, bit1: use_combine
    float eps;
    uint _p0;
    uint _p1;
    uint _p2;
};

// Replicate `x[0..dim]` across `hc` residual streams `out[c*dim + i] = x[i]`.
kernel void tile_stream_f32(
    const device float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant HcStreamArgs& a [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    uint tot = a.hc * a.dim;
    if (gid >= tot) return;
    out[gid] = x[gid % a.dim];
}

// Zero buffer `out[0..n]`
kernel void zero_buf_f32(
    device float*       out [[buffer(0)]],
    constant ElemArgs&  a   [[buffer(1)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid < a.n) out[gid] = 0.0f;
}

// Group RMSNorm: `hc` independent slices of length `dim`, scaled by `w[c*dim + i]`.
// Grid: (hc, 1, 1), TG: (256, 1, 1)
kernel void group_rms_norm_f32(
    const device float*  x   [[buffer(0)]],
    const device ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant HcStreamArgs& a [[buffer(3)]],
    uint tg_pos              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    uint c = tg_pos;
    if (c >= a.hc) return;
    uint base = c * a.dim;
    float sum = 0.0f;
    for (uint i = tid; i < a.dim; i += 256u) {
        float v = x[base + i];
        sum += v * v;
    }
    float sg_s = simd_sum(sum);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float inv_rms = rsqrt(tot / float(a.dim) + a.eps);
    uint is_bf16 = a.flags & 1u;
    for (uint i = tid; i < a.dim; i += 256u) {
        out[base + i] = x[base + i] * inv_rms * load_sb(w, base + i, is_bf16);
    }
}

// Split & activate down-projection of GatedResidual:
//   w_low[i] = silu(down[i] / hc)  for i < lowrank
//   inject[c] = 2 * sigmoid(down[lowrank + c] / hc)  for c < hc (when use_combine)
kernel void hc_silu_scale_inject(
    const device float* down   [[buffer(0)]],
    device float*       w_low  [[buffer(1)]],
    device float*       inject [[buffer(2)]],
    constant HcStreamArgs& a   [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]
) {
    float inv_hc = 1.0f / float(a.hc);
    if (gid < a.lowrank) {
        float v = down[gid] * inv_hc;
        w_low[gid] = v / (1.0f + exp(-v));
    }
    if (((a.flags & 2u) != 0u) && gid < a.hc) {
        float v = down[a.lowrank + gid] * inv_hc;
        inject[gid] = 2.0f / (1.0f + exp(-v));
    }
}

// Mix `hc` normalized streams into single `dim` vector:
//   out[i] = mean_{c=0..hc} (sigmoid(w_up[c*dim + i]) * normed[c*dim + i])
kernel void hc_mix_streams(
    const device float* w_up   [[buffer(0)]],
    const device float* normed [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant HcStreamArgs& a   [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid >= a.dim) return;
    float acc = 0.0f;
    for (uint c = 0u; c < a.hc; ++c) {
        uint idx = c * a.dim + gid;
        float w = 1.0f / (1.0f + exp(-w_up[idx]));
        acc += w * normed[idx];
    }
    out[gid] = acc / float(a.hc);
}

// Inject sublayer output `sub[0..dim]` into every residual stream:
//   hyper[c*dim + i] += sub[i] * inject[c]
kernel void hc_inject_streams(
    device float*       hyper  [[buffer(0)]],
    const device float* sub    [[buffer(1)]],
    const device float* inject [[buffer(2)]],
    constant HcStreamArgs& a   [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint tot = a.hc * a.dim;
    if (gid >= tot) return;
    uint c = gid / a.dim;
    uint i = gid - c * a.dim;
    hyper[gid] += sub[i] * inject[c];
}

// Per-Layer N-gram Embedding (PLE) gated value per stream:
//   dot = sum_i key[c, i] * query[c, i] / sqrt(dim)
//   gate = sqrt(max(|dot|, 1e-6)) * sign(dot)
//   gated[c, i] = sigmoid(gate) * val[i]
// Grid: (hc, 1, 1), TG: (256, 1, 1)
kernel void ple_gate_mul(
    const device float* key   [[buffer(0)]],
    const device float* query [[buffer(1)]],
    const device float* val   [[buffer(2)]],
    device float*       gated [[buffer(3)]],
    constant HcStreamArgs& a  [[buffer(4)]],
    uint tg_pos               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    uint c = tg_pos;
    if (c >= a.hc) return;
    uint base = c * a.dim;
    float sum = 0.0f;
    for (uint i = tid; i < a.dim; i += 256u) {
        sum += key[base + i] * query[base + i];
    }
    float sg_s = simd_sum(sum);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = (sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7]) * rsqrt(float(a.dim));
    float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    float gate = sqrt(max(fabs(dot), 1e-6f)) * sgn;
    float sig = 1.0f / (1.0f + exp(-gate));
    for (uint i = tid; i < a.dim; i += 256u) {
        gated[base + i] = sig * val[i];
    }
}

struct PleConvArgs {
    uint hc_dim;
    uint k_size;
    uint dilation;
    uint is_bf16;
};

// Causal dilated depthwise Conv1d + SiLU + residual add for PLE:
//   state layout: [state_len, hc_dim], state_len = (k_size - 1) * dilation
//   w layout (MLX): [hc_dim, k_size]
//   hyper[ch] += gated[ch] + silu(conv1d(norm_gated)[ch])
kernel void ple_dilated_conv1d_silu_add(
    device float*        hyper      [[buffer(0)]],
    const device float*  gated      [[buffer(1)]],
    const device float*  norm_gated [[buffer(2)]],
    device float*        conv_state [[buffer(3)]],
    const device ushort* conv_w     [[buffer(4)]],
    constant PleConvArgs& a         [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= a.hc_dim) return;
    uint state_len = (a.k_size - 1u) * a.dilation;
    float x_cur = norm_gated[gid];
    float acc = 0.0f;
    for (uint j = 0u; j < a.k_size; ++j) {
        uint tap = j * a.dilation;
        float xv = (tap < state_len) ? conv_state[tap * a.hc_dim + gid] : x_cur;
        float wv = load_sb(conv_w, gid * a.k_size + j, a.is_bf16);
        acc += xv * wv;
    }
    for (uint t = 0u; t + 1u < state_len; ++t) {
        conv_state[t * a.hc_dim + gid] = conv_state[(t + 1u) * a.hc_dim + gid];
    }
    if (state_len > 0u) {
        conv_state[(state_len - 1u) * a.hc_dim + gid] = x_cur;
    }
    float act = acc / (1.0f + exp(-acc));
    hyper[gid] += gated[gid] + act;
}

kernel void split_interleaved_q_gate(
    const device float* q_and_gate [[buffer(0)]],
    device float*       q_out      [[buffer(1)]],
    device float*       gate_out   [[buffer(2)]],
    constant SplitQGateArgs& a     [[buffer(3)]],
    uint tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    if (tg_pos >= a.total_heads || tid >= a.head_dim) return;
    uint hd = a.head_dim;
    uint src = tg_pos * (hd << 1);
    uint dst = tg_pos * hd;
    q_out[dst + tid]    = q_and_gate[src + tid];
    gate_out[dst + tid] = q_and_gate[src + hd + tid];
}

kernel void mul_sigmoid_inplace(
    device float*       y    [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    constant ElemArgs&  a    [[buffer(2)]],
    uint i                   [[thread_position_in_grid]]
) {
    if (i >= a.n) return;
    y[i] *= (1.0f / (1.0f + exp(-gate[i])));
}

// ============================================================================
// 10. Universal Packed-Slab SwitchGLU Kernels (supports Q2, Q3, and Q4!)
//     Reads DIRECTLY from a single contiguous layer `MTLBuffer` `[slots, record_bytes]`!
// ============================================================================
struct SwitchArgs {
    uint record_bytes;
    uint gate_w_off;
    uint gate_s_off;
    uint gate_b_off;
    uint up_w_off;
    uint up_s_off;
    uint up_b_off;
    uint down_w_off;
    uint down_s_off;
    uint down_b_off;
    uint hidden_size; // 2048
    uint moe_inter;   // 512
    uint bits;        // 2, 3, or 4
    uint is_bf16;     // 0=F16 (RHT-Q2/Q3), 1=BF16 (HyperSlab-Q4)
    uint top_k;       // 8
    uint _pad;
};

template <bool IS_BF16>
inline float load_sb_t(const device ushort* p, uint idx) {
    if (IS_BF16) {
        return as_type<float>(uint(p[idx]) << 16u);
    } else {
        return float(as_type<half>(p[idx]));
    }
}

template <uint BITS>
inline float dot_16_qbits_t(
    const device uchar* row_w_bytes,
    uint g,
    uint sub,
    float4 x0, float4 x1, float4 x2, float4 x3
) {
    if (BITS == 4u) {
        const device uint* wp = (const device uint*)(row_w_bytes + g * 32u + sub * 8u);
        return dot_nibbles8(wp[0], x0, x1) + dot_nibbles8(wp[1], x2, x3);
    } else if (BITS == 2u) {
        uint q = *(const device uint*)(row_w_bytes + g * 16u + sub * 4u);
        float4 a0 = float4(float((q>> 0u)&3u), float((q>> 2u)&3u), float((q>> 4u)&3u), float((q>> 6u)&3u));
        float4 a1 = float4(float((q>> 8u)&3u), float((q>>10u)&3u), float((q>>12u)&3u), float((q>>14u)&3u));
        float4 a2 = float4(float((q>>16u)&3u), float((q>>18u)&3u), float((q>>20u)&3u), float((q>>22u)&3u));
        float4 a3 = float4(float((q>>24u)&3u), float((q>>26u)&3u), float((q>>28u)&3u), float((q>>30u)&3u));
        return dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
    } else {
        const device uchar* p = row_w_bytes + g * 24u + sub * 6u;
        uint v0 = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u);
        uint v1 = uint(p[3]) | (uint(p[4]) << 8u) | (uint(p[5]) << 16u);
        float4 a0 = float4(float((v0>> 0u)&7u), float((v0>> 3u)&7u), float((v0>> 6u)&7u), float((v0>> 9u)&7u));
        float4 a1 = float4(float((v0>>12u)&7u), float((v0>>15u)&7u), float((v0>>18u)&7u), float((v0>>21u)&7u));
        float4 a2 = float4(float((v1>> 0u)&7u), float((v1>> 3u)&7u), float((v1>> 6u)&7u), float((v1>> 9u)&7u));
        float4 a3 = float4(float((v1>>12u)&7u), float((v1>>15u)&7u), float((v1>>18u)&7u), float((v1>>21u)&7u));
        return dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
    }
}

// Compile-time specialized SwitchGLU Gate + Up + SiLU (2 rows/SG = 8 rows/TG, sharing x in registers!)
template <uint BITS, bool IS_BF16>
kernel void switch_gate_up_silu_tmpl(
    const device uchar* slab     [[buffer(0)]],
    const device float* x_in     [[buffer(1)]],
    const device uint*  slot_ids [[buffer(2)]],
    device float*       mid_out  [[buffer(3)]],
    constant SwitchArgs& a       [[buffer(4)]],
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row0  = (tg_pos.x << 3) + (sg_id << 1);
    uint e_idx = tg_pos.y;
    if (row0 >= a.moe_inter || e_idx >= a.top_k) return;
    bool has_r1 = (row0 + 1u) < a.moe_inter;

    uint slot      = slot_ids[e_idx];
    uint n_groups  = a.hidden_size >> 6;
    uint row_bytes = n_groups * (BITS * 8u);

    const device uchar* rec     = slab + ulong(slot) * ulong(a.record_bytes);
    const device uchar* gw0     = rec + a.gate_w_off + ulong(row0) * ulong(row_bytes);
    const device uchar* uw0     = rec + a.up_w_off   + ulong(row0) * ulong(row_bytes);
    const device ushort* gs0    = (const device ushort*)(rec + a.gate_s_off) + ulong(row0) * ulong(n_groups);
    const device ushort* gb0    = (const device ushort*)(rec + a.gate_b_off) + ulong(row0) * ulong(n_groups);
    const device ushort* us0    = (const device ushort*)(rec + a.up_s_off)   + ulong(row0) * ulong(n_groups);
    const device ushort* ub0    = (const device ushort*)(rec + a.up_b_off)   + ulong(row0) * ulong(n_groups);

    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint xb = (g << 6) + (sub << 4);
            float4 x0 = *(const device float4*)(x_in + xb);
            float4 x1 = *(const device float4*)(x_in + xb + 4u);
            float4 x2 = *(const device float4*)(x_in + xb + 8u);
            float4 x3 = *(const device float4*)(x_in + xb + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            acc_g0 += fma(load_sb_t<IS_BF16>(gs0, g), dot_16_qbits_t<BITS>(gw0, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(gb0, g) * sum_x);
            acc_u0 += fma(load_sb_t<IS_BF16>(us0, g), dot_16_qbits_t<BITS>(uw0, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(ub0, g) * sum_x);
            if (has_r1) {
                acc_g1 += fma(load_sb_t<IS_BF16>(gs0 + n_groups, g), dot_16_qbits_t<BITS>(gw0 + row_bytes, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(gb0 + n_groups, g) * sum_x);
                acc_u1 += fma(load_sb_t<IS_BF16>(us0 + n_groups, g), dot_16_qbits_t<BITS>(uw0 + row_bytes, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(ub0 + n_groups, g) * sum_x);
            }
        }
    }

    acc_g0 = simd_sum(acc_g0);
    acc_u0 = simd_sum(acc_u0);
    if (lane == 0u) {
        mid_out[e_idx * a.moe_inter + row0] = (acc_g0 / (1.0f + exp(-acc_g0))) * acc_u0;
    }
    if (has_r1) {
        acc_g1 = simd_sum(acc_g1);
        acc_u1 = simd_sum(acc_u1);
        if (lane == 0u) {
            mid_out[e_idx * a.moe_inter + row0 + 1u] = (acc_g1 / (1.0f + exp(-acc_g1))) * acc_u1;
        }
    }
}

template [[host_name("switch_gate_up_silu_q2_f16")]]  kernel void switch_gate_up_silu_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_q3_f16")]]  kernel void switch_gate_up_silu_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_q4_f16")]]  kernel void switch_gate_up_silu_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_q4_bf16")]] kernel void switch_gate_up_silu_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// ============================================================================
// 11. Universal Model Kernels: Any Quantization (Q2/Q3/Q4/Q6/Q8, g=32/64/128) +
//     Dense FP16/BF16 + Gemma (+1 RMSNorm, GeGLU, sqrt(H) embed) +
//     Qwen3/Gemma3 (q_norm/k_norm) + Generic MoE (any E <= 512, any top_k <= 16)
// ============================================================================

// Dense FP16/BF16 Embedding Lookup (with optional `embed_scale`, e.g. sqrt(H) for Gemma2/3!)
struct EmbedUniversalArgs {
    uint  token_id;
    uint  hidden_size;
    uint  bits;        // 0 = dense FP16/BF16, else 2/3/4/6/8
    uint  group_size;  // 32, 64, 128
    uint  is_bf16;
    float embed_scale; // 1.0 normally, sqrt(H) for Gemma2/3
    uint  _p0;
    uint  _p1;
};

kernel void embed_universal(
    const device uchar*  w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    device float*        out    [[buffer(3)]],
    constant EmbedUniversalArgs& a [[buffer(4)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (i >= a.hidden_size) return;
    float val = 0.0f;
    if (a.bits == 0u) {
        const device ushort* wp = (const device ushort*)w;
        val = load_sb(wp, a.token_id * a.hidden_size + i, a.is_bf16);
    } else {
        uint g = i / a.group_size;
        uint n_groups = a.hidden_size / a.group_size;
        uint row_bytes = (a.hidden_size * a.bits) >> 3;
        const device uchar* row_w = w + ulong(a.token_id) * ulong(row_bytes);
        uint bit_off = i * a.bits;
        uint byte_off = bit_off >> 3;
        uint shift = bit_off & 7u;
        uint mask = (1u << a.bits) - 1u;
        uint word = uint(row_w[byte_off]);
        if (shift + a.bits > 8u) {
            word |= uint(row_w[byte_off + 1u]) << 8u;
        }
        float q = float((word >> shift) & mask);
        float s = load_sb(scales, a.token_id * n_groups + g, a.is_bf16);
        float b = load_sb(biases, a.token_id * n_groups + g, a.is_bf16);
        val = fma(q, s, b);
    }
    out[i] = val * a.embed_scale;
}

// Universal RMSNorm with optional `weight_offset` (`0.0` for Llama/Qwen/Mistral, `+1.0` for Gemma2/3!)
struct RmsUniversalArgs {
    uint  dim;
    float eps;
    uint  is_bf16;
    float weight_offset; // 0.0 or 1.0
};

kernel void rms_norm_universal(
    const device float*  x   [[buffer(0)]],
    const device ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant RmsUniversalArgs& a [[buffer(3)]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    constexpr uint TG = 256;
    constexpr uint NSG = TG / 32;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    threadgroup float sg_sum[NSG];

    float local_sq = 0.0f;
    for (uint i = tid; i < a.dim; i += TG) {
        float v = x[i];
        local_sq += v * v;
    }
    float s = simd_sum(local_sq);
    if (lane == 0u) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < NSG) ? sg_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) {
            sg_sum[0] = rsqrt(total / float(a.dim) + a.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sum[0];

    for (uint i = tid; i < a.dim; i += TG) {
        float wi = load_sb(w, i, a.is_bf16) + a.weight_offset;
        out[i] = x[i] * inv_rms * wi;
    }
}

// Fused RMSNorm + RHT-64 dual output (`norm_out = rms(x)*w` AND `rot_out = RHT64(norm_out)` in 1 single pass!)
// Eliminates the separate `rotate_rht64` dispatch, GPU barrier, and global read of `norm_out` on every MoE layer.
// Grid: (1, 1, 1), TG: (256, 1, 1) — requires `a.dim % 64 == 0`.
kernel void rms_norm_rht64_dual(
    const device float*  x        [[buffer(0)]],
    const device ushort* w        [[buffer(1)]],
    device float*        norm_out [[buffer(2)]],
    device float*        rot_out  [[buffer(3)]],
    constant RmsUniversalArgs& a  [[buffer(4)]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    constexpr uint TG = 256;
    constexpr uint NSG = TG / 32;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    threadgroup float sg_sum[NSG];

    float local_sq = 0.0f;
    for (uint i = tid; i < a.dim; i += TG) {
        float v = x[i];
        local_sq += v * v;
    }
    float s = simd_sum(local_sq);
    if (lane == 0u) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < NSG) ? sg_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) {
            sg_sum[0] = rsqrt(total / float(a.dim) + a.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sum[0];

    uint n_blocks = a.dim >> 6;
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    for (uint blk = sg_id; blk < n_blocks; blk += NSG) {
        uint base = blk << 6;
        float nv0 = x[base + i0] * inv_rms * (load_sb(w, base + i0, a.is_bf16) + a.weight_offset);
        float nv1 = x[base + i1] * inv_rms * (load_sb(w, base + i1, a.is_bf16) + a.weight_offset);
        norm_out[base + i0] = nv0;
        norm_out[base + i1] = nv1;

        float v0 = nv0 * RHT64_SIGNS[i0];
        float v1 = nv1 * RHT64_SIGNS[i1];
        float t0 = v0 + v1;
        float t1 = v0 - v1;
        v0 = t0;
        v1 = t1;
        for (uint st = 1u; st < 32u; st <<= 1) {
            float o0 = simd_shuffle_xor(v0, ushort(st));
            float o1 = simd_shuffle_xor(v1, ushort(st));
            bool lo = (lane & st) == 0u;
            v0 = lo ? (v0 + o0) : (o0 - v0);
            v1 = lo ? (v1 + o1) : (o1 - v1);
        }
        rot_out[base + i0] = v0 * 0.125f;
        rot_out[base + i1] = v1 * 0.125f;
    }
}

// Universal Matrix-Vector Multiply supporting Dense FP16/BF16 AND Affine Q2/Q3/Q4/Q6/Q8 (any group_size 32/64/128!)
// For Q4 g=64 we still dispatch our ultra-tuned `qmv_q4`; this kernel handles ALL other bit widths & FP16/BF16!
// Grid: (ceil(out_dim / 4), 1, 1), TG: (128, 1, 1) -> 4 rows per TG
struct QmvUniversalArgs {
    uint out_dim;
    uint in_dim;
    uint bits;       // 0 = dense FP16/BF16, or 2, 3, 4, 6, 8
    uint group_size; // 32, 64, 128
    uint is_bf16;
    uint flags;      // bit0: add_bias, bit1: add_residual
    uint _p0;
    uint _p1;
};

kernel void qmv_universal(
    const device uchar*  w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]],
    const device ushort* bias   [[buffer(4)]],
    device float*        out    [[buffer(5)]],
    constant QmvUniversalArgs& a [[buffer(6)]],
    uint tg_pos                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos << 2) + sg_id;
    if (row >= a.out_dim) return;

    float acc = 0.0f;
    if (a.bits == 0u) {
        // Dense FP16 / BF16 matrix-vector product (4 elements per lane iteration)
        const device ushort* wr = (const device ushort*)w + ulong(row) * ulong(a.in_dim);
        for (uint k = lane * 4u; k < a.in_dim; k += 128u) {
            float4 xv = *(const device float4*)(x + k);
            float4 wv = float4(
                load_sb(wr, k + 0u, a.is_bf16),
                load_sb(wr, k + 1u, a.is_bf16),
                load_sb(wr, k + 2u, a.is_bf16),
                load_sb(wr, k + 3u, a.is_bf16)
            );
            acc += dot(wv, xv);
        }
    } else if (a.bits == 8u) {
        uint n_groups = a.in_dim / a.group_size;
        const device uchar* wr = w + ulong(row) * ulong(a.in_dim);
        const device ushort* sr = scales + ulong(row) * ulong(n_groups);
        const device ushort* br = biases + ulong(row) * ulong(n_groups);
        for (uint k = lane * 4u; k < a.in_dim; k += 128u) {
            uint g = k / a.group_size;
            float s = load_sb(sr, g, a.is_bf16);
            float b = load_sb(br, g, a.is_bf16);
            float4 xv = *(const device float4*)(x + k);
            float4 qv = float4(float(wr[k]), float(wr[k+1u]), float(wr[k+2u]), float(wr[k+3u]));
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
            acc += fma(s, dot(qv, xv), b * sum_x);
        }
    } else {
        // Generic exact bit-unpacking for Q2, Q3, Q4 (g!=64), Q6 (4 elements per step = exact byte alignment for 2/4/6/8!)
        uint n_groups = a.in_dim / a.group_size;
        uint row_bytes = (a.in_dim * a.bits) >> 3;
        const device uchar* wr = w + ulong(row) * ulong(row_bytes);
        const device ushort* sr = scales + ulong(row) * ulong(n_groups);
        const device ushort* br = biases + ulong(row) * ulong(n_groups);
        uint mask = (1u << a.bits) - 1u;
        for (uint k = lane * 4u; k < a.in_dim; k += 128u) {
            uint g = k / a.group_size;
            float s = load_sb(sr, g, a.is_bf16);
            float b = load_sb(br, g, a.is_bf16);
            float4 xv = *(const device float4*)(x + k);
            float q_arr[4];
            for (uint j = 0u; j < 4u; ++j) {
                uint bit_off = (k + j) * a.bits;
                uint bo = bit_off >> 3;
                uint sh = bit_off & 7u;
                uint wd = uint(wr[bo]);
                if (sh + a.bits > 8u) wd |= uint(wr[bo + 1u]) << 8u;
                q_arr[j] = float((wd >> sh) & mask);
            }
            float4 qv = float4(q_arr[0], q_arr[1], q_arr[2], q_arr[3]);
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
            acc += fma(s, dot(qv, xv), b * sum_x);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if ((a.flags & 1u) != 0u) acc += load_sb(bias, row, a.is_bf16);
        if ((a.flags & 2u) != 0u) out[row] += acc;
        else out[row] = acc;
    }
}

// Universal Q/K Per-Head RMSNorm + RoPE (Neox OR Traditional interleaved) + KV-Cache Store!
// Supports Qwen2/2.5, Qwen3/Qwen3-MoE (q_norm/k_norm), Llama 2/3, Mistral/Mixtral, Gemma 2/3, DeepSeek!
// Grid: (n_heads + n_kv_heads, 1, 1), TG: (head_dim, 1, 1) (supports head_dim = 64, 96, 128, 256!)
struct UniversalRopeKvArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  rot_dim;
    uint  pos;
    uint  max_seq;
    float rope_theta;
    float rms_eps;
    uint  has_qk_norm;
    uint  is_bf16;
    float norm_offset;   // 0.0 normally, 1.0 for Gemma3
    uint  traditional;   // 0 = Neox half-split, 1 = interleaved pairs (Llama1/2/traditional)
};

kernel void universal_rope_kv_store(
    device float*        q        [[buffer(0)]],
    const device float*  k_in     [[buffer(1)]],
    const device float*  v_in     [[buffer(2)]],
    const device ushort* q_norm_w [[buffer(3)]], // dummy if !has_qk_norm
    const device ushort* k_norm_w [[buffer(4)]], // dummy if !has_qk_norm
    device float*        k_cache  [[buffer(5)]],
    device float*        v_cache  [[buffer(6)]],
    constant UniversalRopeKvArgs& a [[buffer(7)]],
    uint tg_pos                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    uint hd = a.head_dim;
    if (tid >= hd) return;

    threadgroup float sh_sq[8];
    threadgroup float sh_vec[256];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_sg  = (hd + 31u) >> 5;
    uint half_rot = a.rot_dim >> 1;

    bool is_q = tg_pos < a.n_heads;
    uint h_idx = is_q ? tg_pos : (tg_pos - a.n_heads);
    if (!is_q && h_idx >= a.n_kv_heads) return;

    float val = is_q ? q[h_idx * hd + tid] : k_in[h_idx * hd + tid];

    if (a.has_qk_norm != 0u) {
        float sg_s = simd_sum(val * val);
        if (lane == 0u) sh_sq[sg_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += sh_sq[s];
        float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
        float w = load_sb(is_q ? q_norm_w : k_norm_w, tid, a.is_bf16) + a.norm_offset;
        val = val * inv_rms * w;
    }

    sh_vec[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rotated = sh_vec[tid];
    if (tid < a.rot_dim) {
        if (a.traditional == 0u) {
            // Neox half-split: (tid, tid + half_rot)
            uint k = (tid < half_rot) ? tid : (tid - half_rot);
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(a.pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            rotated = (tid < half_rot)
                ? (sh_vec[k] * c - sh_vec[k + half_rot] * s)
                : (sh_vec[k + half_rot] * c + sh_vec[k] * s);
        } else {
            // Traditional interleaved pairs: (2k, 2k+1)
            uint k = tid >> 1;
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(a.pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            rotated = ((tid & 1u) == 0u)
                ? (sh_vec[2u * k] * c - sh_vec[2u * k + 1u] * s)
                : (sh_vec[2u * k + 1u] * c + sh_vec[2u * k] * s);
        }
    }

    if (is_q) {
        q[h_idx * hd + tid] = rotated;
    } else {
        uint slot = (a.pos < a.max_seq) ? a.pos : (a.pos % a.max_seq);
        ulong cache_off = (ulong(h_idx) * ulong(a.max_seq) + ulong(slot)) * ulong(hd) + tid;
        k_cache[cache_off] = rotated;
        v_cache[cache_off] = v_in[h_idx * hd + tid];
    }
}

// Universal Online-Softmax GQA Attention (head_dim = 64/96/128/256 + optional sliding_window + optional softcap!)
struct AttnUniversalArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  seq_len;
    uint  max_seq;
    float scale;
    uint  sliding_window; // 0 = full causal attention
    float softcap;        // 0.0 = disabled, e.g. 50.0 for Gemma2
};

kernel void gqa_attn_universal(
    const device float* q       [[buffer(0)]],
    const device float* k_cache [[buffer(1)]],
    const device float* v_cache [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttnUniversalArgs& a [[buffer(4)]],
    uint tg_pos                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    constexpr uint NSG = 8u;
    uint h = tg_pos;
    if (h >= a.n_heads) return;

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint kv_h  = h / (a.n_heads / a.n_kv_heads);
    uint hd    = a.head_dim;
    uint d_per_lane = (hd + 31u) >> 5; // 2 (64), 3 (96), 4 (128), 8 (256)

    float q_reg[8];
    float acc[8];
    uint q_base = h * hd;
    for (uint j = 0u; j < d_per_lane; ++j) {
        uint d = lane + (j << 5);
        q_reg[j] = (d < hd) ? q[q_base + d] : 0.0f;
        acc[j]   = 0.0f;
    }

    uint t_begin = (a.sliding_window > 0u && a.seq_len > a.sliding_window)
        ? (a.seq_len - a.sliding_window)
        : 0u;

    float m_sg = -1e30f;
    float l_sg = 0.0f;

    for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
        uint slot = (t < a.max_seq) ? t : (t % a.max_seq);
        ulong row_off = ulong(kv_h) * ulong(a.max_seq) * ulong(hd) + ulong(slot) * ulong(hd);
        float dot_part = 0.0f;
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + (j << 5);
            if (d < hd) dot_part += q_reg[j] * k_cache[row_off + d];
        }
        float score = simd_sum(dot_part) * a.scale;
        if (a.softcap > 0.0f) {
            score = a.softcap * tanh(score / a.softcap);
        }

        float m_new = max(m_sg, score);
        float alpha = exp(m_sg - m_new);
        float p     = exp(score - m_new);
        l_sg = l_sg * alpha + p;
        m_sg = m_new;

        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + (j << 5);
            if (d < hd) acc[j] = fma(acc[j], alpha, p * v_cache[row_off + d]);
        }
    }

    threadgroup float sh_m[NSG];
    threadgroup float sh_l[NSG];
    threadgroup float sh_acc[NSG * 256];

    if (lane == 0u) {
        sh_m[sg_id] = m_sg;
        sh_l[sg_id] = l_sg;
    }
    for (uint j = 0u; j < d_per_lane; ++j) {
        uint d = lane + (j << 5);
        if (d < hd) sh_acc[sg_id * 256u + d] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < hd) {
        float m_glob = -1e30f;
        for (uint s = 0u; s < NSG; ++s) {
            if (sh_l[s] > 0.0f) m_glob = max(m_glob, sh_m[s]);
        }
        float l_glob = 0.0f;
        float val = 0.0f;
        for (uint s = 0u; s < NSG; ++s) {
            if (sh_l[s] > 0.0f) {
                float w = exp(sh_m[s] - m_glob);
                l_glob += sh_l[s] * w;
                val    += sh_acc[s * 256u + tid] * w;
            }
        }
        out[q_base + tid] = (l_glob > 0.0f) ? (val / l_glob) : 0.0f;
    }
}

// GeGLU activation for Gemma 2 / Gemma 3 (`gelu_tanh(gate) * up`)
kernel void geglu_mul(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant ElemArgs&  a    [[buffer(3)]],
    uint i                   [[thread_position_in_grid]]
) {
    if (i >= a.n) return;
    float g = gate[i];
    // Exact PyTorch / MLX `gelu_approx` (tanh approximation used by Gemma2/3)
    float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
    float gelu = 0.5f * g * (1.0f + tanh(inner));
    out[i] = gelu * up[i];
}

// Generic MoE Top-K Router supporting ANY `num_experts <= 512`, ANY `top_k <= 16`,
// BOTH Softmax routing (Qwen3/3.5, Llama 4, Mistral) AND Sigmoid + bias + scaling routing
// (DeepSeek-V3/R1, GLM-4.5/4.7 MoE, Kimi K2.5)!
// Grid: (1, 1, 1), TG: (256, 1, 1)
struct GenericRouterArgs {
    uint  num_experts;
    uint  top_k;
    uint  norm_topk;        // 1 = renormalize top-k weights to sum=1
    uint  use_sigmoid;      // 0 = softmax, 1 = sigmoid (DeepSeek-V3 / GLM-4-MoE)
    float routed_scale;     // 1.0 normally, e.g. 2.5 for DeepSeek-V3
    uint  has_corr_bias;    // 1 = add e_score_correction_bias during top-k selection
    uint  _p0;
    uint  _p1;
};

kernel void moe_topk_generic(
    const device float* logits    [[buffer(0)]],
    const device float* corr_bias [[buffer(1)]], // dummy if !has_corr_bias
    device uint*        top_ids   [[buffer(2)]],
    device float*       top_w     [[buffer(3)]],
    constant GenericRouterArgs& a [[buffer(4)]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    threadgroup float scores[512];
    threadgroup float sel_scores[512];
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    if (a.use_sigmoid != 0u) {
        for (uint i = tid; i < a.num_experts; i += 256u) {
            float p = 1.0f / (1.0f + exp(-logits[i]));
            scores[i] = p;
            sel_scores[i] = (a.has_corr_bias != 0u) ? (p + corr_bias[i]) : p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float local_max = -1e30f;
        for (uint i = tid; i < a.num_experts; i += 256u) {
            local_max = max(local_max, logits[i]);
        }
        float mx = simd_max(local_max);
        if (lane == 0u) sh_max[sg_id] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_max = max(max(max(sh_max[0], sh_max[1]), max(sh_max[2], sh_max[3])),
                          max(max(sh_max[4], sh_max[5]), max(sh_max[6], sh_max[7])));

        float local_sum = 0.0f;
        for (uint i = tid; i < a.num_experts; i += 256u) {
            float e = exp(logits[i] - g_max);
            scores[i] = e;
            local_sum += e;
        }
        float sm = simd_sum(local_sum);
        if (lane == 0u) sh_sum[sg_id] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_sum = sh_sum[0]+sh_sum[1]+sh_sum[2]+sh_sum[3]+sh_sum[4]+sh_sum[5]+sh_sum[6]+sh_sum[7];
        float inv_z = 1.0f / max(g_sum, 1e-30f);

        for (uint i = tid; i < a.num_experts; i += 256u) {
            float p = scores[i] * inv_z;
            scores[i] = p;
            sel_scores[i] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
            float bv = -1e30f;
            uint  bi = 0u;
            for (uint i = 0u; i < a.num_experts; ++i) {
                float p = sel_scores[i];
                if (p > bv) { bv = p; bi = i; }
            }
            top_ids[k] = bi;
            top_w[k]   = scores[bi];
            w_sum     += scores[bi];
            sel_scores[bi] = -1e30f;
        }
        float scale = (a.norm_topk != 0u && w_sum > 1e-12f)
            ? (a.routed_scale / w_sum)
            : a.routed_scale;
        for (uint k = 0u; k < a.top_k; ++k) top_w[k] *= scale;
    }
}

// Generic SwitchGLU Down Weighted Add with optional `has_shared` flag (for Mixtral / Qwen3-MoE without shared expert!)
kernel void switch_down_weighted_add_generic(
    const device uchar* slab       [[buffer(0)]],
    const device float* mid_in     [[buffer(1)]],
    const device uint*  slot_ids   [[buffer(2)]],
    const device float* top_w      [[buffer(3)]],
    const device float* sh_out     [[buffer(4)]], // dummy if !has_shared
    const device float* sh_gate    [[buffer(5)]], // dummy if !has_shared
    device float*       h_residual [[buffer(6)]],
    constant SwitchArgs& a         [[buffer(7)]], // a._pad bit0 = has_shared, bit1 = has_shared_gate
    uint tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos << 2) + sg_id;
    if (row >= a.hidden_size) return;

    uint n_groups  = a.moe_inter >> 6;
    uint row_bytes = n_groups * (a.bits * 8u);
    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    float total = 0.0f;
    for (uint e_idx = 0u; e_idx < a.top_k; ++e_idx) {
        uint slot = slot_ids[e_idx];
        float wt  = top_w[e_idx];
        const device uchar* rec    = slab + ulong(slot) * ulong(a.record_bytes);
        const device uchar* dw_row = rec + a.down_w_off + row * row_bytes;
        const device ushort* ds    = (const device ushort*)(rec + a.down_s_off) + row * n_groups;
        const device ushort* db    = (const device ushort*)(rec + a.down_b_off) + row * n_groups;

        for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
            uint g = g_base + g_in_iter;
            if (g < n_groups) {
                uint xb = e_idx * a.moe_inter + (g << 6) + (sub << 4);
                float4 x0 = *(const device float4*)(mid_in + xb);
                float4 x1 = *(const device float4*)(mid_in + xb + 4u);
                float4 x2 = *(const device float4*)(mid_in + xb + 8u);
                float4 x3 = *(const device float4*)(mid_in + xb + 12u);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

                float dd = (a.bits == 4u)
                    ? dot_16_qbits_t<4u>(dw_row, g, sub, x0, x1, x2, x3)
                    : (a.bits == 2u)
                        ? dot_16_qbits_t<2u>(dw_row, g, sub, x0, x1, x2, x3)
                        : dot_16_qbits_t<3u>(dw_row, g, sub, x0, x1, x2, x3);
                float sd = load_sb(ds, g, a.is_bf16);
                float bd = load_sb(db, g, a.is_bf16);
                total += wt * fma(sd, dd, bd * sum_x);
            }
        }
    }

    total = simd_sum(total);
    if (lane == 0u) {
        float extra = 0.0f;
        if ((a._pad & 1u) != 0u) {
            float sg = ((a._pad & 2u) != 0u) ? (1.0f / (1.0f + exp(-sh_gate[0]))) : 1.0f;
            extra = sg * sh_out[row];
        }
        h_residual[row] += total + extra;
    }
}

// ============================================================================
// 12. Production Optimizations + Muse-Glimmer-1.5-30B (Meta 2026) Kernels:
//     - Scaleless RMSNorm (embeddings & QK)
//     - Glimmer QK-norm + qk_scale_factor + optional NoPE per layer
//     - Scaled logit softcapping: `cap * tanh((x * mult) / cap)`
//     - Batched Q4 Matrix-Matrix (`qmm_q4_b8`): processes up to 8 prompt tokens
//       sharing ONE single Q4 weight read (3x-6x faster prefill!)
// ============================================================================

struct ScalelessRmsArgs {
    uint  dim;
    float eps;
    uint  _p0;
    uint  _p1;
};

kernel void rms_norm_scaleless_inplace(
    device float*            x [[buffer(0)]],
    constant ScalelessRmsArgs& a [[buffer(1)]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    constexpr uint TG = 256;
    constexpr uint NSG = TG / 32;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    threadgroup float sg_sum[NSG];

    float local_sq = 0.0f;
    for (uint i = tid; i < a.dim; i += TG) {
        float v = x[i];
        local_sq += v * v;
    }
    float s = simd_sum(local_sq);
    if (lane == 0u) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < NSG) ? sg_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sum[0] = rsqrt(total / float(a.dim) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sum[0];
    for (uint i = tid; i < a.dim; i += TG) {
        x[i] *= inv_rms;
    }
}

struct ScalelessQkRopeArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  pos;
    uint  max_seq;
    float rope_theta;
    float rms_eps;
    float qk_scale_factor;
    uint  use_rope;        // 1 on RoPE layers, 0 on NoPE layers
    uint  rot_dim;         // 0 = full head_dim, else partial Neox RoPE dim (even <= head_dim)
    uint  _p1;
    uint  _p2;
};

// Scaleless QK RMSNorm + Q*qk_scale_factor + optional RoPE (full or partial rot_dim) + Ring-Buffer KV store!
// Grid: (n_heads + n_kv_heads, 1, 1), TG: (head_dim, 1, 1)
kernel void scaleless_qk_rope_kv_store(
    device float*       q       [[buffer(0)]],
    const device float* k_in    [[buffer(1)]],
    const device float* v_in    [[buffer(2)]],
    device float*       k_cache [[buffer(3)]],
    device float*       v_cache [[buffer(4)]],
    constant ScalelessQkRopeArgs& a [[buffer(5)]],
    uint tg_pos                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    uint hd = a.head_dim;
    if (tid >= hd) return;

    threadgroup float sh_sq[8];
    threadgroup float sh_vec[256];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_sg  = (hd + 31u) >> 5;
    uint rdim  = (a.rot_dim > 0u && a.rot_dim <= hd) ? a.rot_dim : hd;
    uint half_rot = rdim >> 1;

    bool is_q = tg_pos < a.n_heads;
    uint h_idx = is_q ? tg_pos : (tg_pos - a.n_heads);
    if (!is_q && h_idx >= a.n_kv_heads) return;

    float val = is_q ? q[h_idx * hd + tid] : k_in[h_idx * hd + tid];

    // Scaleless RMSNorm over head_dim
    float sg_s = simd_sum(val * val);
    if (lane == 0u) sh_sq[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot += sh_sq[s];
    float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
    val *= inv_rms;
    if (is_q) val *= a.qk_scale_factor;

    sh_vec[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh_vec[tid];
    if (a.use_rope != 0u && tid < rdim) {
        uint k = (tid < half_rot) ? tid : (tid - half_rot);
        float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(rdim));
        float ang = float(a.pos) * inv_freq;
        float c = cos(ang), s = sin(ang);
        out_v = (tid < half_rot)
            ? (sh_vec[k] * c - sh_vec[k + half_rot] * s)
            : (sh_vec[k + half_rot] * c + sh_vec[k] * s);
    }

    if (is_q) {
        q[h_idx * hd + tid] = out_v;
    } else {
        uint slot = (a.pos < a.max_seq) ? a.pos : (a.pos % a.max_seq);
        ulong cache_off = (ulong(h_idx) * ulong(a.max_seq) + ulong(slot)) * ulong(hd) + tid;
        k_cache[cache_off] = out_v;
        v_cache[cache_off] = v_in[h_idx * hd + tid];
    }
}

struct ScaledSoftcapArgs {
    uint  n;
    float mult;
    float cap;
    uint  _pad;
};

kernel void logit_scale_softcap_inplace(
    device float*               x [[buffer(0)]],
    constant ScaledSoftcapArgs& a [[buffer(1)]],
    uint i                        [[thread_position_in_grid]]
) {
    if (i >= a.n) return;
    float v = x[i] * a.mult;
    if (a.cap > 0.0f) {
        v = a.cap * tanh(v / a.cap);
    }
    x[i] = v;
}

// ============================================================================
// 13. Front 1: Apple Silicon `simdgroup_half8x8` Fused Dequant-in-Tiles GEMM +
//     Batched Embed / RMSNorm / RoPE + Tiled Online FlashAttention-Metal Prefill!
//     Breaks the memory-bandwidth wall: 128+ FLOPs/byte at B=32..64 with <20 MB scratch!
// ============================================================================

struct QmmSimdArgs {
    uint out_dim;
    uint in_dim;
    uint batch;      // any B >= 1 (tiled across grid.y in blocks of 32!)
    uint bits;       // 0 = dense FP16/BF16, else 2, 3, 4, 6, 8
    uint group_size; // 32, 64, 128
    uint is_bf16;
    uint flags;      // bit0: add_bias, bit1: add_residual
    uint _pad;
};

// Ultra-Fast Apple Silicon Hardware-MMA Q4 (g=64) Batched GEMM:
//   Y[B, M] = X[B, K] @ W_q4[M, K]^T   (+ optional bias + optional residual)
// Tile: BM=32, BN=32, BK=32 | TG: 128 threads (4 SIMD groups, 2x2 grid of 16x16 = 4x simdgroup_float8x8)
// 128 threads cooperatively dequantize 32x32=1024 Q4 weights = EXACTLY 1 uint32 per thread!
// Grid: (ceil(out_dim / 32), ceil(batch / 32), 1), TG: (128, 1, 1)
kernel void qmm_simd_q4(
    const device uint*   w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]], // [batch, in_dim]
    const device ushort* bias   [[buffer(4)]],
    device float*        out    [[buffer(5)]], // [batch, out_dim]
    constant QmmSimdArgs& a     [[buffer(6)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    constexpr uint STRIDE = 36u; // padded half stride to avoid TG bank conflicts
    threadgroup half  sh_X[32u * STRIDE];
    threadgroup half  sh_W[32u * STRIDE]; // [n_local][k_local], loaded transposed by simdgroup_load!
    threadgroup float sh_C[32u * 32u];

    uint sg_id = tid >> 5;
    uint sg_b  = (sg_id >> 1) * 16u;
    uint sg_n  = (sg_id & 1u) * 16u;

    uint n_base = tg_pos.x * 32u;
    uint b_base = tg_pos.y * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;

    uint loc_r   = tid >> 2;         // 0..31
    uint loc_w   = tid & 3u;         // 0..3 (each covers 8 K elements)
    uint loc_k0  = loc_w << 3;       // 0, 8, 16, 24

    uint x_b_idx = b_base + loc_r;
    uint w_row   = n_base + loc_r;
    bool valid_x = (x_b_idx < a.batch);
    bool valid_w = (w_row < a.out_dim);

    uint r_w_off = valid_w ? (w_row * n_words) : 0u;
    uint r_s_off = valid_w ? (w_row * n_groups) : 0u;

    for (uint k_base = 0u; k_base < a.in_dim; k_base += 32u) {
        // 1. Cooperative load X tile [32, 32] -> half
        uint x_dst = loc_r * STRIDE + loc_k0;
        if (valid_x && (k_base + loc_k0 + 7u < a.in_dim)) {
            const device float* xp = x + ulong(x_b_idx) * ulong(a.in_dim) + k_base + loc_k0;
            float4 v0 = *(const device float4*)(xp);
            float4 v1 = *(const device float4*)(xp + 4u);
            sh_X[x_dst + 0u] = half(v0.x); sh_X[x_dst + 1u] = half(v0.y);
            sh_X[x_dst + 2u] = half(v0.z); sh_X[x_dst + 3u] = half(v0.w);
            sh_X[x_dst + 4u] = half(v1.x); sh_X[x_dst + 5u] = half(v1.y);
            sh_X[x_dst + 6u] = half(v1.z); sh_X[x_dst + 7u] = half(v1.w);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint kg = k_base + loc_k0 + j;
                sh_X[x_dst + j] = (valid_x && kg < a.in_dim)
                    ? half(x[ulong(x_b_idx) * ulong(a.in_dim) + kg]) : half(0.0h);
            }
        }

        // 2. Cooperative dequantize W_q4 tile [32, 32] -> half (1 uint32 word per thread!)
        uint w_dst = loc_r * STRIDE + loc_k0;
        if (valid_w && (k_base + loc_k0 < a.in_dim)) {
            uint wi = (k_base >> 3) + loc_w;
            uint g  = wi >> 3;
            uint q  = w[r_w_off + wi];
            float s = load_sb(scales, r_s_off + g, a.is_bf16);
            float b = load_sb(biases, r_s_off + g, a.is_bf16);
            sh_W[w_dst + 0u] = half(fma(float((q >>  0u) & 0xFu), s, b));
            sh_W[w_dst + 1u] = half(fma(float((q >>  4u) & 0xFu), s, b));
            sh_W[w_dst + 2u] = half(fma(float((q >>  8u) & 0xFu), s, b));
            sh_W[w_dst + 3u] = half(fma(float((q >> 12u) & 0xFu), s, b));
            sh_W[w_dst + 4u] = half(fma(float((q >> 16u) & 0xFu), s, b));
            sh_W[w_dst + 5u] = half(fma(float((q >> 20u) & 0xFu), s, b));
            sh_W[w_dst + 6u] = half(fma(float((q >> 24u) & 0xFu), s, b));
            sh_W[w_dst + 7u] = half(fma(float((q >> 28u) & 0xFu), s, b));
        } else {
            for (uint j = 0u; j < 8u; ++j) sh_W[w_dst + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware Apple M4 simdgroup_half8x8 MMA across BK=32 (4 steps of 8)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, &sh_X[(sg_b + 0u) * STRIDE + kk], STRIDE);
            simdgroup_load(A1, &sh_X[(sg_b + 8u) * STRIDE + kk], STRIDE);
            simdgroup_load(B0, &sh_W[(sg_n + 0u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, &sh_W[(sg_n + 8u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, A0, B0, acc00);
            simdgroup_multiply_accumulate(acc01, A0, B1, acc01);
            simdgroup_multiply_accumulate(acc10, A1, B0, acc10);
            simdgroup_multiply_accumulate(acc11, A1, B1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Epilogue: store accumulators to sh_C and write out [batch, out_dim]
    simdgroup_store(acc00, &sh_C[(sg_b + 0u) * 32u + (sg_n + 0u)], 32u);
    simdgroup_store(acc01, &sh_C[(sg_b + 0u) * 32u + (sg_n + 8u)], 32u);
    simdgroup_store(acc10, &sh_C[(sg_b + 8u) * 32u + (sg_n + 0u)], 32u);
    simdgroup_store(acc11, &sh_C[(sg_b + 8u) * 32u + (sg_n + 8u)], 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        ulong out_row_base = ulong(x_b_idx) * ulong(a.out_dim);
        for (uint j = 0u; j < 8u; ++j) {
            uint row = n_base + loc_k0 + j;
            if (row < a.out_dim) {
                float v = sh_C[loc_r * 32u + loc_k0 + j];
                if ((a.flags & 1u) != 0u) v += load_sb(bias, row, a.is_bf16);
                if ((a.flags & 2u) != 0u) out[out_row_base + row] += v;
                else out[out_row_base + row] = v;
            }
        }
    }
}

// Universal Hardware-MMA Batched GEMM (FP16/BF16, Q8, Q4-g32/64/128, Q2/Q3/Q6!)
// Uses the EXACT SAME simdgroup_half8x8 MMA core with a unified per-tile dequantizer!
// Grid: (ceil(out_dim / 32), ceil(batch / 32), 1), TG: (128, 1, 1)
kernel void qmm_simd_universal(
    const device uchar*  w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]],
    const device ushort* bias   [[buffer(4)]],
    device float*        out    [[buffer(5)]],
    constant QmmSimdArgs& a     [[buffer(6)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    constexpr uint STRIDE = 36u;
    threadgroup half  sh_X[32u * STRIDE];
    threadgroup half  sh_W[32u * STRIDE];
    threadgroup float sh_C[32u * 32u];

    uint sg_id = tid >> 5;
    uint sg_b  = (sg_id >> 1) * 16u;
    uint sg_n  = (sg_id & 1u) * 16u;

    uint n_base = tg_pos.x * 32u;
    uint b_base = tg_pos.y * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint loc_r  = tid >> 2;
    uint loc_w  = tid & 3u;
    uint loc_k0 = loc_w << 3;

    uint x_b_idx = b_base + loc_r;
    uint w_row   = n_base + loc_r;
    bool valid_x = (x_b_idx < a.batch);
    bool valid_w = (w_row < a.out_dim);

    uint n_groups  = (a.bits > 0u) ? (a.in_dim / a.group_size) : 0u;
    uint row_bytes = (a.bits > 0u) ? ((a.in_dim * a.bits) >> 3) : (a.in_dim * 2u);
    ulong r_w_byte = valid_w ? (ulong(w_row) * ulong(row_bytes)) : 0ul;
    ulong r_s_off  = valid_w ? (ulong(w_row) * ulong(n_groups)) : 0ul;
    uint mask = (a.bits > 0u) ? ((1u << a.bits) - 1u) : 0u;

    for (uint k_base = 0u; k_base < a.in_dim; k_base += 32u) {
        // 1. Load X tile [32, 32]
        uint x_dst = loc_r * STRIDE + loc_k0;
        if (valid_x && (k_base + loc_k0 + 7u < a.in_dim)) {
            const device float* xp = x + ulong(x_b_idx) * ulong(a.in_dim) + k_base + loc_k0;
            float4 v0 = *(const device float4*)(xp);
            float4 v1 = *(const device float4*)(xp + 4u);
            sh_X[x_dst + 0u] = half(v0.x); sh_X[x_dst + 1u] = half(v0.y);
            sh_X[x_dst + 2u] = half(v0.z); sh_X[x_dst + 3u] = half(v0.w);
            sh_X[x_dst + 4u] = half(v1.x); sh_X[x_dst + 5u] = half(v1.y);
            sh_X[x_dst + 6u] = half(v1.z); sh_X[x_dst + 7u] = half(v1.w);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint kg = k_base + loc_k0 + j;
                sh_X[x_dst + j] = (valid_x && kg < a.in_dim)
                    ? half(x[ulong(x_b_idx) * ulong(a.in_dim) + kg]) : half(0.0h);
            }
        }

        // 2. Unified Dequantizer for ANY MLX quant (FP16/BF16, Q8, Q4, Q2, Q3, Q6; g=32/64/128!)
        uint w_dst = loc_r * STRIDE + loc_k0;
        if (valid_w && (k_base + loc_k0 < a.in_dim)) {
            uint k0 = k_base + loc_k0;
            if (a.bits == 0u) {
                const device ushort* wp = (const device ushort*)(w + r_w_byte) + k0;
                for (uint j = 0u; j < 8u; ++j) {
                    sh_W[w_dst + j] = (k0 + j < a.in_dim) ? half(load_sb(wp, j, a.is_bf16)) : half(0.0h);
                }
            } else if (a.bits == 4u) {
                uint g = k0 / a.group_size;
                float s = load_sb(scales, r_s_off + g, a.is_bf16);
                float b = load_sb(biases, r_s_off + g, a.is_bf16);
                uint q = *(const device uint*)(w + r_w_byte + (k0 >> 1));
                sh_W[w_dst + 0u] = half(fma(float((q >>  0u) & 0xFu), s, b));
                sh_W[w_dst + 1u] = half(fma(float((q >>  4u) & 0xFu), s, b));
                sh_W[w_dst + 2u] = half(fma(float((q >>  8u) & 0xFu), s, b));
                sh_W[w_dst + 3u] = half(fma(float((q >> 12u) & 0xFu), s, b));
                sh_W[w_dst + 4u] = half(fma(float((q >> 16u) & 0xFu), s, b));
                sh_W[w_dst + 5u] = half(fma(float((q >> 20u) & 0xFu), s, b));
                sh_W[w_dst + 6u] = half(fma(float((q >> 24u) & 0xFu), s, b));
                sh_W[w_dst + 7u] = half(fma(float((q >> 28u) & 0xFu), s, b));
            } else if (a.bits == 8u) {
                uint g = k0 / a.group_size;
                float s = load_sb(scales, r_s_off + g, a.is_bf16);
                float b = load_sb(biases, r_s_off + g, a.is_bf16);
                const device uchar* wp = w + r_w_byte + k0;
                for (uint j = 0u; j < 8u; ++j) {
                    sh_W[w_dst + j] = (k0 + j < a.in_dim) ? half(fma(float(wp[j]), s, b)) : half(0.0h);
                }
            } else {
                const device uchar* wr = w + r_w_byte;
                uint g = k0 / a.group_size;
                float s = load_sb(scales, r_s_off + g, a.is_bf16);
                float b = load_sb(biases, r_s_off + g, a.is_bf16);
                for (uint j = 0u; j < 8u; ++j) {
                    if (k0 + j < a.in_dim) {
                        uint bit_off = (k0 + j) * a.bits;
                        uint bo = bit_off >> 3;
                        uint sh = bit_off & 7u;
                        uint wd = uint(wr[bo]);
                        if (sh + a.bits > 8u) wd |= uint(wr[bo + 1u]) << 8u;
                        sh_W[w_dst + j] = half(fma(float((wd >> sh) & mask), s, b));
                    } else {
                        sh_W[w_dst + j] = half(0.0h);
                    }
                }
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) sh_W[w_dst + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, &sh_X[(sg_b + 0u) * STRIDE + kk], STRIDE);
            simdgroup_load(A1, &sh_X[(sg_b + 8u) * STRIDE + kk], STRIDE);
            simdgroup_load(B0, &sh_W[(sg_n + 0u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, &sh_W[(sg_n + 8u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, A0, B0, acc00);
            simdgroup_multiply_accumulate(acc01, A0, B1, acc01);
            simdgroup_multiply_accumulate(acc10, A1, B0, acc10);
            simdgroup_multiply_accumulate(acc11, A1, B1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sh_C[(sg_b + 0u) * 32u + (sg_n + 0u)], 32u);
    simdgroup_store(acc01, &sh_C[(sg_b + 0u) * 32u + (sg_n + 8u)], 32u);
    simdgroup_store(acc10, &sh_C[(sg_b + 8u) * 32u + (sg_n + 0u)], 32u);
    simdgroup_store(acc11, &sh_C[(sg_b + 8u) * 32u + (sg_n + 8u)], 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        ulong out_row_base = ulong(x_b_idx) * ulong(a.out_dim);
        for (uint j = 0u; j < 8u; ++j) {
            uint row = n_base + loc_k0 + j;
            if (row < a.out_dim) {
                float v = sh_C[loc_r * 32u + loc_k0 + j];
                if ((a.flags & 1u) != 0u) v += load_sb(bias, row, a.is_bf16);
                if ((a.flags & 2u) != 0u) out[out_row_base + row] += v;
                else out[out_row_base + row] = v;
            }
        }
    }
}

// Batched Universal Embedding Lookup (`tokens[0..batch]` -> `out[batch, hidden_size]`)
// Grid: (ceil(hidden_size / 256), batch, 1), TG: (256, 1, 1)
struct EmbedBatchArgs {
    uint  batch;
    uint  hidden_size;
    uint  bits;
    uint  group_size;
    uint  is_bf16;
    float embed_scale;
    uint  _p0;
    uint  _p1;
};

kernel void embed_batch_universal(
    const device uchar*  w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device uint*   tokens [[buffer(3)]],
    device float*        out    [[buffer(4)]],
    constant EmbedBatchArgs& a  [[buffer(5)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint b = gid.y;
    if (i >= a.hidden_size || b >= a.batch) return;
    uint tok = tokens[b];
    float val = 0.0f;
    if (a.bits == 0u) {
        const device ushort* wp = (const device ushort*)w;
        val = load_sb(wp, ulong(tok) * ulong(a.hidden_size) + i, a.is_bf16);
    } else {
        uint g = i / a.group_size;
        uint n_groups = a.hidden_size / a.group_size;
        uint row_bytes = (a.hidden_size * a.bits) >> 3;
        const device uchar* row_w = w + ulong(tok) * ulong(row_bytes);
        uint bit_off = i * a.bits;
        uint byte_off = bit_off >> 3;
        uint shift = bit_off & 7u;
        uint mask = (1u << a.bits) - 1u;
        uint word = uint(row_w[byte_off]);
        if (shift + a.bits > 8u) word |= uint(row_w[byte_off + 1u]) << 8u;
        float q = float((word >> shift) & mask);
        float s = load_sb(scales, ulong(tok) * ulong(n_groups) + g, a.is_bf16);
        float bi = load_sb(biases, ulong(tok) * ulong(n_groups) + g, a.is_bf16);
        val = fma(q, s, bi);
    }
    out[ulong(b) * ulong(a.hidden_size) + i] = val * a.embed_scale;
}

// Batched Scaleless RMSNorm in-place (`x[batch, dim]`)
// Grid: (batch, 1, 1), TG: (256, 1, 1)
kernel void rms_norm_scaleless_batch_inplace(
    device float*            x [[buffer(0)]],
    constant ScalelessRmsArgs& a [[buffer(1)]],
    uint tg_pos              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    constexpr uint TG = 256;
    constexpr uint NSG = TG / 32;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    threadgroup float sg_sum[NSG];

    device float* row = x + ulong(tg_pos) * ulong(a.dim);
    float local_sq = 0.0f;
    for (uint i = tid; i < a.dim; i += TG) {
        float v = row[i];
        local_sq += v * v;
    }
    float s = simd_sum(local_sq);
    if (lane == 0u) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < NSG) ? sg_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sum[0] = rsqrt(total / float(a.dim) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sum[0];
    for (uint i = tid; i < a.dim; i += TG) {
        row[i] *= inv_rms;
    }
}

// Batched Universal RMSNorm (`x[batch, dim]` -> `out[batch, dim]`)
// Grid: (batch, 1, 1), TG: (256, 1, 1)
kernel void rms_norm_batch_universal(
    const device float*  x   [[buffer(0)]],
    const device ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant RmsUniversalArgs& a [[buffer(3)]],
    uint tg_pos              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    constexpr uint TG = 256;
    constexpr uint NSG = TG / 32;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    threadgroup float sg_sum[NSG];

    const device float* xr = x + ulong(tg_pos) * ulong(a.dim);
    device float*       orow = out + ulong(tg_pos) * ulong(a.dim);

    float local_sq = 0.0f;
    for (uint i = tid; i < a.dim; i += TG) {
        float v = xr[i];
        local_sq += v * v;
    }
    float s = simd_sum(local_sq);
    if (lane == 0u) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < NSG) ? sg_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sum[0] = rsqrt(total / float(a.dim) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sum[0];

    for (uint i = tid; i < a.dim; i += TG) {
        float wi = load_sb(w, i, a.is_bf16) + a.weight_offset;
        orow[i] = xr[i] * inv_rms * wi;
    }
}

// Batched Universal QK-Norm + RoPE + Ring-Buffer KV-Cache Store (`pos = pos_start + tg_pos.y`)!
// Grid: (n_heads + n_kv_heads, batch, 1), TG: (head_dim, 1, 1)
kernel void universal_rope_kv_store_batch(
    device float*        q        [[buffer(0)]], // [batch, n_heads * head_dim]
    const device float*  k_in     [[buffer(1)]], // [batch, n_kv_heads * head_dim]
    const device float*  v_in     [[buffer(2)]], // [batch, n_kv_heads * head_dim]
    const device ushort* q_norm_w [[buffer(3)]],
    const device ushort* k_norm_w [[buffer(4)]],
    device float*        k_cache  [[buffer(5)]], // [n_kv_heads, kv_cap, head_dim]
    device float*        v_cache  [[buffer(6)]],
    constant UniversalRopeKvArgs& a [[buffer(7)]], // a.pos = pos_start, a.max_seq = kv_cap
    uint2 tg_pos                  [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint hd = a.head_dim;
    if (tid >= hd) return;

    threadgroup float sh_sq[8];
    threadgroup float sh_vec[256];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_sg  = (hd + 31u) >> 5;
    uint half_rot = a.rot_dim >> 1;

    uint b_idx = tg_pos.y;
    uint pos   = a.pos + b_idx;
    bool is_q  = tg_pos.x < a.n_heads;
    uint h_idx = is_q ? tg_pos.x : (tg_pos.x - a.n_heads);
    if (!is_q && h_idx >= a.n_kv_heads) return;

    ulong q_off = (ulong(b_idx) * ulong(a.n_heads) + ulong(h_idx)) * ulong(hd) + tid;
    ulong k_off = (ulong(b_idx) * ulong(a.n_kv_heads) + ulong(h_idx)) * ulong(hd) + tid;
    float val = is_q ? q[q_off] : k_in[k_off];

    if (a.has_qk_norm != 0u) {
        float sg_s = simd_sum(val * val);
        if (lane == 0u) sh_sq[sg_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += sh_sq[s];
        float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
        float w = load_sb(is_q ? q_norm_w : k_norm_w, tid, a.is_bf16) + a.norm_offset;
        val = val * inv_rms * w;
    }

    sh_vec[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rotated = sh_vec[tid];
    if (tid < a.rot_dim) {
        if (a.traditional == 0u) {
            uint k = (tid < half_rot) ? tid : (tid - half_rot);
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            rotated = (tid < half_rot)
                ? (sh_vec[k] * c - sh_vec[k + half_rot] * s)
                : (sh_vec[k + half_rot] * c + sh_vec[k] * s);
        } else {
            uint k = tid >> 1;
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            rotated = ((tid & 1u) == 0u)
                ? (sh_vec[2u * k] * c - sh_vec[2u * k + 1u] * s)
                : (sh_vec[2u * k + 1u] * c + sh_vec[2u * k] * s);
        }
    }

    if (is_q) {
        q[q_off] = rotated;
    } else {
        uint slot = (pos < a.max_seq) ? pos : (pos % a.max_seq);
        ulong cache_off = (ulong(h_idx) * ulong(a.max_seq) + ulong(slot)) * ulong(hd) + tid;
        k_cache[cache_off] = rotated;
        v_cache[cache_off] = v_in[k_off];
    }
}

// Batched Scaleless QK-Norm + Optional RoPE + Ring-Buffer KV-Cache Store!
// Grid: (n_heads + n_kv_heads, batch, 1), TG: (head_dim, 1, 1)
kernel void scaleless_qk_rope_kv_store_batch(
    device float*       q       [[buffer(0)]],
    const device float* k_in    [[buffer(1)]],
    const device float* v_in    [[buffer(2)]],
    device float*       k_cache [[buffer(3)]],
    device float*       v_cache [[buffer(4)]],
    constant ScalelessQkRopeArgs& a [[buffer(5)]], // a.pos = pos_start, a.max_seq = kv_cap
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint hd = a.head_dim;
    if (tid >= hd) return;

    threadgroup float sh_sq[8];
    threadgroup float sh_vec[256];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_sg  = (hd + 31u) >> 5;
    uint rdim  = (a.rot_dim > 0u && a.rot_dim <= hd) ? a.rot_dim : hd;
    uint half_rot = rdim >> 1;

    uint b_idx = tg_pos.y;
    uint pos   = a.pos + b_idx;
    bool is_q  = tg_pos.x < a.n_heads;
    uint h_idx = is_q ? tg_pos.x : (tg_pos.x - a.n_heads);
    if (!is_q && h_idx >= a.n_kv_heads) return;

    ulong q_off = (ulong(b_idx) * ulong(a.n_heads) + ulong(h_idx)) * ulong(hd) + tid;
    ulong k_off = (ulong(b_idx) * ulong(a.n_kv_heads) + ulong(h_idx)) * ulong(hd) + tid;
    float val = is_q ? q[q_off] : k_in[k_off];

    float sg_s = simd_sum(val * val);
    if (lane == 0u) sh_sq[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot += sh_sq[s];
    float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
    val *= inv_rms;
    if (is_q) val *= a.qk_scale_factor;

    sh_vec[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh_vec[tid];
    if (a.use_rope != 0u && tid < rdim) {
        uint k = (tid < half_rot) ? tid : (tid - half_rot);
        float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(rdim));
        float ang = float(pos) * inv_freq;
        float c = cos(ang), s = sin(ang);
        out_v = (tid < half_rot)
            ? (sh_vec[k] * c - sh_vec[k + half_rot] * s)
            : (sh_vec[k + half_rot] * c + sh_vec[k] * s);
    }

    if (is_q) {
        q[q_off] = out_v;
    } else {
        uint slot = (pos < a.max_seq) ? pos : (pos % a.max_seq);
        ulong cache_off = (ulong(h_idx) * ulong(a.max_seq) + ulong(slot)) * ulong(hd) + tid;
        k_cache[cache_off] = out_v;
        v_cache[cache_off] = v_in[k_off];
    }
}

// Tiled Online FlashAttention-Metal for Batched Causal Prefill (ZERO O(T^2) memory!)
// Processes BQ=4 query tokens per Threadgroup (for head_dim <= 128), sharing each K/V DRAM read
// across 4 query tokens (4x KV bandwidth reduction!). Supports GQA, Sliding Window, Ring Buffer, Softcap!
// Grid: (n_heads, ceil(batch / 4), 1) when hd<=128, or (n_heads, batch, 1) when hd>128. TG: (256, 1, 1)
struct FlashPrefillArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  batch;
    uint  pos_start;
    uint  kv_cap;
    float scale;
    uint  sliding_window; // 0 = full causal
    float softcap;        // 0.0 = disabled
    uint  bq_tile;        // 4 for hd<=128, 1 for hd>128
    uint  _p0;
    uint  _p1;
};

kernel void gqa_flash_attn_prefill(
    const device float* q       [[buffer(0)]], // [batch, n_heads, head_dim]
    const device float* k_cache [[buffer(1)]], // [n_kv_heads, kv_cap, head_dim]
    const device float* v_cache [[buffer(2)]], // [n_kv_heads, kv_cap, head_dim]
    device float*       out     [[buffer(3)]], // [batch, n_heads, head_dim]
    constant FlashPrefillArgs& a [[buffer(4)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    constexpr uint NSG = 8u;
    uint h = tg_pos.x;
    uint b0 = tg_pos.y * a.bq_tile;
    if (h >= a.n_heads || b0 >= a.batch) return;
    uint bq = min(a.bq_tile, a.batch - b0);

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint kv_h  = h / (a.n_heads / a.n_kv_heads);
    uint hd    = a.head_dim;
    uint d_per_lane = (hd + 31u) >> 5;

    threadgroup float sh_q[4u * 128u];
    threadgroup float sh_m[NSG];
    threadgroup float sh_l[NSG];
    threadgroup float sh_acc[NSG * 256u];

    uint t_end = a.pos_start + b0 + bq; // exclusive max key pos
    uint t_min = (a.sliding_window > 0u && (a.pos_start + b0 + 1u) > a.sliding_window)
        ? (a.pos_start + b0 + 1u - a.sliding_window)
        : 0u;
    ulong kv_head_off = ulong(kv_h) * ulong(a.kv_cap) * ulong(hd);

    if (a.bq_tile == 4u && hd <= 128u) {
        // Load up to 4 query vectors into threadgroup memory (`sh_q`)
        if (tid < hd) {
            for (uint qi = 0u; qi < bq; ++qi) {
                ulong q_off = (ulong(b0 + qi) * ulong(a.n_heads) + ulong(h)) * ulong(hd) + tid;
                sh_q[qi * 128u + tid] = q[q_off];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_sg[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        float l_sg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc[4][4];
        for (uint qi = 0u; qi < 4u; ++qi)
            for (uint j = 0u; j < 4u; ++j) acc[qi][j] = 0.0f;

        for (uint t = t_min + sg_id; t < t_end; t += NSG) {
            uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
            ulong row_off = kv_head_off + ulong(slot) * ulong(hd);

            float k_r[4];
            float v_r[4];
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                k_r[j] = (d < hd) ? k_cache[row_off + d] : 0.0f;
                v_r[j] = (d < hd) ? v_cache[row_off + d] : 0.0f;
            }

            for (uint qi = 0u; qi < bq; ++qi) {
                uint qp = a.pos_start + b0 + qi;
                bool causal_ok = (t <= qp);
                bool sw_ok = (a.sliding_window == 0u)
                    || (qp + 1u <= a.sliding_window)
                    || (t >= qp + 1u - a.sliding_window);
                if (causal_ok && sw_ok) {
                    float dp = 0.0f;
                    for (uint j = 0u; j < d_per_lane; ++j) {
                        uint d = lane + (j << 5);
                        if (d < hd) dp += sh_q[qi * 128u + d] * k_r[j];
                    }
                    float score = simd_sum(dp) * a.scale;
                    if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                    float m_new = max(m_sg[qi], score);
                    float alpha = exp(m_sg[qi] - m_new);
                    float p     = exp(score - m_new);
                    l_sg[qi] = l_sg[qi] * alpha + p;
                    m_sg[qi] = m_new;
                    for (uint j = 0u; j < d_per_lane; ++j) {
                        acc[qi][j] = fma(acc[qi][j], alpha, p * v_r[j]);
                    }
                }
            }
        }

        // Merge 8 SIMD groups per query token `qi`
        for (uint qi = 0u; qi < bq; ++qi) {
            if (lane == 0u) {
                sh_m[sg_id] = m_sg[qi];
                sh_l[sg_id] = l_sg[qi];
            }
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) sh_acc[sg_id * 256u + d] = acc[qi][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < hd) {
                float m_glob = -1e30f;
                for (uint s = 0u; s < NSG; ++s) {
                    if (sh_l[s] > 0.0f) m_glob = max(m_glob, sh_m[s]);
                }
                float l_glob = 0.0f;
                float val = 0.0f;
                for (uint s = 0u; s < NSG; ++s) {
                    if (sh_l[s] > 0.0f) {
                        float w = exp(sh_m[s] - m_glob);
                        l_glob += sh_l[s] * w;
                        val    += sh_acc[s * 256u + tid] * w;
                    }
                }
                ulong out_off = (ulong(b0 + qi) * ulong(a.n_heads) + ulong(h)) * ulong(hd) + tid;
                out[out_off] = (l_glob > 0.0f) ? (val / l_glob) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // General head_dim <= 256 path (bq = 1, 8 floats/lane -> ZERO register spill!)
        uint qp = a.pos_start + b0;
        uint tb = (a.sliding_window > 0u && qp + 1u > a.sliding_window) ? (qp + 1u - a.sliding_window) : 0u;
        float q_r[8];
        float acc1[8];
        ulong q_base = (ulong(b0) * ulong(a.n_heads) + ulong(h)) * ulong(hd);
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + (j << 5);
            q_r[j] = (d < hd) ? q[q_base + d] : 0.0f;
            acc1[j] = 0.0f;
        }
        float m_sg = -1e30f;
        float l_sg = 0.0f;
        for (uint t = tb + sg_id; t <= qp; t += NSG) {
            uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
            ulong row_off = kv_head_off + ulong(slot) * ulong(hd);
            float dp = 0.0f;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) dp += q_r[j] * k_cache[row_off + d];
            }
            float score = simd_sum(dp) * a.scale;
            if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
            float m_new = max(m_sg, score);
            float alpha = exp(m_sg - m_new);
            float p     = exp(score - m_new);
            l_sg = l_sg * alpha + p;
            m_sg = m_new;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) acc1[j] = fma(acc1[j], alpha, p * v_cache[row_off + d]);
            }
        }
        if (lane == 0u) { sh_m[sg_id] = m_sg; sh_l[sg_id] = l_sg; }
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + (j << 5);
            if (d < hd) sh_acc[sg_id * 256u + d] = acc1[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float m_glob = -1e30f;
            for (uint s = 0u; s < NSG; ++s) if (sh_l[s] > 0.0f) m_glob = max(m_glob, sh_m[s]);
            float l_glob = 0.0f;
            float val = 0.0f;
            for (uint s = 0u; s < NSG; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = exp(sh_m[s] - m_glob);
                    l_glob += sh_l[s] * w;
                    val    += sh_acc[s * 256u + tid] * w;
                }
            }
            out[q_base + tid] = (l_glob > 0.0f) ? (val / l_glob) : 0.0f;
        }
    }
}

// Copy last row `src[(batch-1)*dim .. batch*dim]` into `dst[0..dim]` after batched prefill
struct CopyRowArgs {
    uint dim;
    uint src_row;
    uint _p0;
    uint _p1;
};

kernel void copy_row_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant CopyRowArgs& a [[buffer(2)]],
    uint i                  [[thread_position_in_grid]]
) {
    if (i >= a.dim) return;
    dst[i] = src[ulong(a.src_row) * ulong(a.dim) + i];
}

// ============================================================================
// 13b. High-Roofline `BM=64, BN=64, BK=32` Hardware-MMA Q4 GEMM (4x less DRAM traffic!)
//      8 SIMD groups (256 threads = 2 along M x 4 along N): each SG owns 32x16 = 4x2 simdgroup_float8x8
//      (ONLY 16 floats/lane -> ZERO register spill on Apple M4! 1 uint32 Q4 word per thread!)
//      Grid: (ceil(out_dim / 64), ceil(batch / 64), 1), TG: (256, 1, 1)
// ============================================================================
kernel void qmm_simd_q4_bm64(
    const device uint*   w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]], // [batch, in_dim]
    const device ushort* bias   [[buffer(4)]],
    device float*        out    [[buffer(5)]], // [batch, out_dim]
    constant QmmSimdArgs& a     [[buffer(6)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    constexpr uint STRIDE = 36u;
    threadgroup half  sh_X[64u * STRIDE]; // 4,608 B
    threadgroup half  sh_W[64u * STRIDE]; // 4,608 B
    threadgroup float sh_C[32u * 64u];    // 8,192 B (reused for top 32 then bottom 32 rows -> 17.4 KB total!)

    uint sg_id = tid >> 5;            // 0..7
    uint sg_b  = (sg_id >> 2) * 32u;  // 0 or 32
    uint sg_n  = (sg_id & 3u) * 16u;  // 0, 16, 32, 48

    uint n_base = tg_pos.x * 64u;
    uint b_base = tg_pos.y * 64u;

    simdgroup_float8x8 acc[4][2];
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;

    // 256 threads = 64 rows x 4 word-columns (8 elements per thread -> exact 1:1 cover of 64x32!)
    uint loc_r  = tid >> 2;   // 0..63
    uint loc_w  = tid & 3u;   // 0..3
    uint loc_k0 = loc_w << 3; // 0, 8, 16, 24

    uint w_row   = n_base + loc_r;
    bool valid_w = (w_row < a.out_dim);
    uint r_w_off = valid_w ? (w_row * n_words) : 0u;
    uint r_s_off = valid_w ? (w_row * n_groups) : 0u;

    uint xb = b_base + loc_r;
    bool vx = (xb < a.batch);

    for (uint k_base = 0u; k_base < a.in_dim; k_base += 32u) {
        // 1. Cooperative load X tile [64, 32] -> half (1 float4x2 per thread!)
        uint x_dst = loc_r * STRIDE + loc_k0;
        if (vx && (k_base + loc_k0 + 7u < a.in_dim)) {
            const device float* xp = x + ulong(xb) * ulong(a.in_dim) + k_base + loc_k0;
            float4 v0 = *(const device float4*)(xp);
            float4 v1 = *(const device float4*)(xp + 4u);
            *(threadgroup half4*)(sh_X + x_dst)      = half4(v0);
            *(threadgroup half4*)(sh_X + x_dst + 4u) = half4(v1);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint kg = k_base + loc_k0 + j;
                sh_X[x_dst + j] = (vx && kg < a.in_dim) ? half(x[ulong(xb) * ulong(a.in_dim) + kg]) : half(0.0h);
            }
        }

        // 2. Cooperative vectorized half4 dequantize W_q4 [64, 32] (EXACTLY 1 uint32 per thread!)
        uint w_dst = loc_r * STRIDE + loc_k0;
        if (valid_w && (k_base + loc_k0 < a.in_dim)) {
            uint wi = (k_base >> 3) + loc_w;
            uint g  = wi >> 3;
            uint q  = w[r_w_off + wi];
            half s  = half(load_sb(scales, r_s_off + g, a.is_bf16));
            half b  = half(load_sb(biases, r_s_off + g, a.is_bf16));
            half4 q0 = half4(half((q >>  0u) & 0xFu), half((q >>  4u) & 0xFu), half((q >>  8u) & 0xFu), half((q >> 12u) & 0xFu));
            half4 q1 = half4(half((q >> 16u) & 0xFu), half((q >> 20u) & 0xFu), half((q >> 24u) & 0xFu), half((q >> 28u) & 0xFu));
            *(threadgroup half4*)(sh_W + w_dst)      = fma(q0, s, b);
            *(threadgroup half4*)(sh_W + w_dst + 4u) = fma(q1, s, b);
        } else {
            *(threadgroup half4*)(sh_W + w_dst)      = half4(0.0h);
            *(threadgroup half4*)(sh_W + w_dst + 4u) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware Apple M4 simdgroup_half8x8 MMA: 4 steps of BK=8, 8 MMAs/step!
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 B0, B1;
            simdgroup_load(B0, &sh_W[(sg_n + 0u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, &sh_W[(sg_n + 8u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            for (uint m = 0u; m < 4u; ++m) {
                simdgroup_half8x8 A;
                simdgroup_load(A, &sh_X[(sg_b + m * 8u) * STRIDE + kk], STRIDE);
                simdgroup_multiply_accumulate(acc[m][0], A, B0, acc[m][0]);
                simdgroup_multiply_accumulate(acc[m][1], A, B1, acc[m][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Epilogue in 2 halves (top 32 rows from sg 0..3; bottom 32 rows from sg 4..7)
    // 256 threads write 32x64 = 2048 floats = 8 floats per thread!
    uint er = tid >> 3;         // 0..31
    uint ec = (tid & 7u) << 3;  // 0, 8, 16, 24, 32, 40, 48, 56
    for (uint half_id = 0u; half_id < 2u; ++half_id) {
        if ((sg_id >> 2) == half_id) {
            for (uint m = 0u; m < 4u; ++m) {
                simdgroup_store(acc[m][0], &sh_C[(m * 8u) * 64u + (sg_n + 0u)], 64u);
                simdgroup_store(acc[m][1], &sh_C[(m * 8u) * 64u + (sg_n + 8u)], 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bx = b_base + half_id * 32u + er;
        if (bx < a.batch) {
            ulong out_row_base = ulong(bx) * ulong(a.out_dim);
            for (uint j = 0u; j < 8u; ++j) {
                uint row = n_base + ec + j;
                if (row < a.out_dim) {
                    float v = sh_C[er * 64u + ec + j];
                    if ((a.flags & 1u) != 0u) v += load_sb(bias, row, a.is_bf16);
                    if ((a.flags & 2u) != 0u) out[out_row_base + row] += v;
                    else out[out_row_base + row] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 13c. True Hardware-MMA `simdgroup_half8x8` Online FlashAttention-Metal Prefill!
//      Tile: BQ=16 query tokens x BKV=32 key/value tokens per loop step!
//      Uses `simdgroup_half8x8` for BOTH `S = Q @ K^T` AND `O += P @ V`!
//      Total TG memory = 22.6 KB (< 32 KB), ZERO O(T^2) RAM, ZERO register spill!
//      Supports head_dim <= 128 (64, 96, 128), GQA, causal mask, sliding window, ring buffer, softcap!
//      Grid: (n_heads, ceil(batch / 16), 1), TG: (128, 1, 1)
// ============================================================================
kernel void flash_attn_simd_prefill(
    const device float* q       [[buffer(0)]], // [batch, n_heads, head_dim]
    const device float* k_cache [[buffer(1)]], // [n_kv_heads, kv_cap, head_dim]
    const device float* v_cache [[buffer(2)]], // [n_kv_heads, kv_cap, head_dim]
    device float*       out     [[buffer(3)]], // [batch, n_heads, head_dim]
    constant FlashPrefillArgs& a [[buffer(4)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    uint h  = tg_pos.x;
    uint b0 = tg_pos.y * 16u;
    if (h >= a.n_heads || b0 >= a.batch) return;
    uint bq = min(16u, a.batch - b0);

    uint kv_h = h / (a.n_heads / a.n_kv_heads);
    uint hd   = a.head_dim; // <= 128
    constexpr uint HD_STRIDE = 132u;

    threadgroup half  sh_Q[16u * HD_STRIDE];  // 4,224 B
    threadgroup half  sh_KV[32u * HD_STRIDE]; // 8,448 B (reused for K tile then V tile!)
    threadgroup float sh_S[16u * 32u];        // 2,048 B (scores S[16, 32])
    threadgroup half  sh_P[16u * 36u];        // 1,152 B (softmax probs P[16, 32])
    threadgroup float sh_O[16u * 128u];       // 8,192 B (running unnormalized output O[16, 128])
    // Total = 24,064 bytes!

    // 1. Load Q[bq, hd] -> sh_Q (zero-pad remaining rows/cols) and zero sh_O
    for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
        uint r = idx >> 7;
        uint d = idx & 127u;
        float qv = (r < bq && d < hd)
            ? q[(ulong(b0 + r) * ulong(a.n_heads) + ulong(h)) * ulong(hd) + d]
            : 0.0f;
        sh_Q[r * HD_STRIDE + d] = half(qv);
        sh_O[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax running stats: each SG owns 4 query rows: `sg_id * 4 + 0..3`!
    float m_row[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_row[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint t_end = a.pos_start + b0 + bq;
    uint t_min = (a.sliding_window > 0u && (a.pos_start + b0 + 1u) > a.sliding_window)
        ? (a.pos_start + b0 + 1u - a.sliding_window)
        : 0u;
    ulong kv_head_off = ulong(kv_h) * ulong(a.kv_cap) * ulong(hd);

    uint sg_q = (sg_id >> 1) * 8u;  // 0 or 8
    uint sg_k = (sg_id & 1u) * 16u; // 0 or 16
    uint sg_d = (sg_id & 1u) * 64u; // 0 or 64

    for (uint kv_base = t_min; kv_base < t_end; kv_base += 32u) {
        // 2a. Cooperative load K tile [32, hd] -> sh_KV
        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            uint r = idx >> 7;
            uint d = idx & 127u;
            uint t = kv_base + r;
            half kv = half(0.0h);
            if (t < t_end && d < hd) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                kv = half(k_cache[kv_head_off + ulong(slot) * ulong(hd) + d]);
            }
            sh_KV[r * HD_STRIDE + d] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Hardware MMA: S[16, 32] = Q[16, hd] @ K[32, hd]^T
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < hd; kk += 8u) {
            simdgroup_half8x8 A, B0, B1;
            simdgroup_load(A,  &sh_Q[sg_q * HD_STRIDE + kk], HD_STRIDE);
            simdgroup_load(B0, &sh_KV[(sg_k + 0u) * HD_STRIDE + kk], HD_STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, &sh_KV[(sg_k + 8u) * HD_STRIDE + kk], HD_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, A, B0, s0);
            simdgroup_multiply_accumulate(s1, A, B1, s1);
        }
        simdgroup_store(s0, &sh_S[sg_q * 32u + sg_k + 0u], 32u);
        simdgroup_store(s1, &sh_S[sg_q * 32u + sg_k + 8u], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Online Softmax across the 32 KV columns (each SG processes 4 rows; 32 lanes = 32 KV cols!)
        for (uint ri = 0u; ri < 4u; ++ri) {
            uint r = sg_id * 4u + ri;
            if (r < bq) {
                uint qp = a.pos_start + b0 + r;
                uint t  = kv_base + lane;
                bool ok = (t <= qp) && (t < t_end)
                    && (a.sliding_window == 0u || (qp + 1u <= a.sliding_window) || (t >= qp + 1u - a.sliding_window));
                float sc = ok ? (sh_S[r * 32u + lane] * a.scale) : -1e30f;
                if (ok && a.softcap > 0.0f) sc = a.softcap * tanh(sc / a.softcap);

                float rmax = simd_max(sc);
                float m_new = max(m_row[ri], rmax);
                float alpha = (m_new > -1e20f && m_row[ri] > -1e20f) ? exp(m_row[ri] - m_new) : 0.0f;
                float p = (ok && m_new > -1e20f) ? exp(sc - m_new) : 0.0f;
                float rsum = simd_sum(p);

                l_row[ri] = l_row[ri] * alpha + rsum;
                m_row[ri] = m_new;
                sh_P[r * 36u + lane] = half(p);

                // Rescale running O[r, 0..127] by alpha in place (4 floats per lane)
                if (alpha != 1.0f) {
                    uint ob = r * 128u;
                    sh_O[ob + lane +  0u] *= alpha;
                    sh_O[ob + lane + 32u] *= alpha;
                    sh_O[ob + lane + 64u] *= alpha;
                    sh_O[ob + lane + 96u] *= alpha;
                }
            } else {
                sh_P[r * 36u + lane] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. Cooperative load V tile [32, hd] -> sh_KV
        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            uint r = idx >> 7;
            uint d = idx & 127u;
            uint t = kv_base + r;
            half vv = half(0.0h);
            if (t < t_end && d < hd) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                vv = half(v_cache[kv_head_off + ulong(slot) * ulong(hd) + d]);
            }
            sh_KV[r * HD_STRIDE + d] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. Hardware MMA: O[16, 128] += P[16, 32] @ V[32, 128]
        for (uint dd = 0u; dd < 64u; dd += 16u) {
            uint d_off = sg_d + dd;
            if (d_off >= hd) break;
            simdgroup_float8x8 o0, o1;
            simdgroup_load(o0, &sh_O[sg_q * 128u + d_off + 0u], 128u);
            simdgroup_load(o1, &sh_O[sg_q * 128u + d_off + 8u], 128u);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 P, V0, V1;
                simdgroup_load(P,  &sh_P[sg_q * 36u + kk], 36u);
                simdgroup_load(V0, &sh_KV[kk * HD_STRIDE + d_off + 0u], HD_STRIDE);
                simdgroup_load(V1, &sh_KV[kk * HD_STRIDE + d_off + 8u], HD_STRIDE);
                simdgroup_multiply_accumulate(o0, P, V0, o0);
                simdgroup_multiply_accumulate(o1, P, V1, o1);
            }
            simdgroup_store(o0, &sh_O[sg_q * 128u + d_off + 0u], 128u);
            simdgroup_store(o1, &sh_O[sg_q * 128u + d_off + 8u], 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final normalization `out = sh_O / l_row` (each SG normalizes its 4 rows!)
    for (uint ri = 0u; ri < 4u; ++ri) {
        uint r = sg_id * 4u + ri;
        if (r < bq) {
            float inv_l = (l_row[ri] > 0.0f) ? (1.0f / l_row[ri]) : 0.0f;
            ulong dst = (ulong(b0 + r) * ulong(a.n_heads) + ulong(h)) * ulong(hd);
            uint ob = r * 128u;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) {
                    out[dst + d] = sh_O[ob + d] * inv_l;
                }
            }
        }
    }
}

// ============================================================================
// 14. Front 2: Shift-Invariant Centered Orthogonal KV-Cache (`Centered-RHT-KV`)!
//     Theorem: softmax(q^T k_t / sqrt(d)) == softmax(q^T (k_t - mu) / sqrt(d))
//                                          == softmax((H q)^T H(k_t - mu) / sqrt(d))
//     Eliminates common-mode key bias (e.g. ||mu||=888 on Qwen2.5 L0) with ZERO
//     attention overhead, Gaussianizes coordinates (kurtosis 12.7 -> 2.79), and
//     quantizes with Shannon-optimal Lloyd-Max N(0,1) LUT using ONLY 1 FP16 RMS scale!
//
//     kv_mode: 0=FP32, 1=FP16 (2x), 2=Q8 (3.9x), 3=Centered-RHT-Q4 (7.8x), 4=Centered-RHT-Q2 (15.1x)
// ============================================================================

constant float LM2_LUT[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };

constant float LM4_LUT[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// Deterministic Rademacher sign sequence (+1/-1) for up to head_dim=256
inline float rht_sign(uint d) {
    uint h = (d * 0x9E3779B9u) ^ 0xA5A55A5Au;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

inline uint rht_block_size(uint hd) {
    // Power-of-two block: 256->256, 128->128, 64->64, 96->32 (3 orthogonal blocks of 32)
    return (hd == 96u) ? 32u : hd;
}

inline float rht_inv_sqrt(uint blk) {
    if (blk == 128u) return 0.0883883476f;
    if (blk == 64u)  return 0.125f;
    if (blk == 256u) return 0.0625f;
    return 0.1767766953f; // 1/sqrt(32)
}

inline void rht_forward_tg(threadgroup float* sh, uint tid, uint hd) {
    uint blk = rht_block_size(hd);
    float inv_s = rht_inv_sqrt(blk);
    if (tid < hd) sh[tid] *= rht_sign(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 1u; s < blk; s <<= 1) {
        float mine = (tid < hd) ? sh[tid] : 0.0f;
        uint partner = tid ^ s;
        float other = (tid < hd) ? sh[partner] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) sh[tid] = ((tid & s) == 0u) ? (mine + other) : (other - mine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < hd) sh[tid] *= inv_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void rht_inverse_tg(threadgroup float* sh, uint tid, uint hd) {
    uint blk = rht_block_size(hd);
    float inv_s = rht_inv_sqrt(blk);
    for (uint s = 1u; s < blk; s <<= 1) {
        float mine = (tid < hd) ? sh[tid] : 0.0f;
        uint partner = tid ^ s;
        float other = (tid < hd) ? sh[partner] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) sh[tid] = ((tid & s) == 0u) ? (mine + other) : (other - mine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < hd) sh[tid] = sh[tid] * inv_s * rht_sign(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline uint quantize_lm4(float xn) {
    float ax = fabs(xn);
    uint mag = 0u;
    if (ax >= 1.09925f) {
        mag = (ax >= 1.84350f) ? ((ax >= 2.40080f) ? 7u : 6u)
                               : ((ax >= 1.43710f) ? 5u : 4u);
    } else {
        mag = (ax >= 0.52240f) ? ((ax >= 0.79955f) ? 3u : 2u)
                               : ((ax >= 0.25820f) ? 1u : 0u);
    }
    return (xn >= 0.0f) ? (8u + mag) : (7u - mag);
}

inline uint quantize_lm2(float xn) {
    if (xn < -0.9815988f) return 0u;
    if (xn < 0.0f)        return 1u;
    if (xn <  0.9815988f) return 2u;
    return 3u;
}

// Compute online-causal common-mode key center `k_mu[kv_h, d]` from the first prefill chunk!
// Excludes t=0 BOS sink when batch >= 4 so `k_mu` reflects steady-state key bias cleanly.
// Grid: (n_kv_heads, 1, 1), TG: (head_dim, 1, 1)
struct KMeanArgs {
    uint n_kv_heads;
    uint head_dim;
    uint batch;
    uint start_b; // 0 if batch < 4, else 1
};

kernel void kv_init_k_mean(
    const device float* k_roped [[buffer(0)]], // [batch, n_kv_heads, head_dim]
    device float*       k_mu    [[buffer(1)]], // [n_kv_heads, head_dim]
    constant KMeanArgs& a       [[buffer(2)]],
    uint tg_pos                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    uint kv_h = tg_pos;
    if (kv_h >= a.n_kv_heads || tid >= a.head_dim) return;
    uint b_end = min(a.batch, 32u);
    uint cnt = (b_end > a.start_b) ? (b_end - a.start_b) : 1u;
    float sum = 0.0f;
    for (uint b = a.start_b; b < b_end; ++b) {
        sum += k_roped[(ulong(b) * ulong(a.n_kv_heads) + ulong(kv_h)) * ulong(a.head_dim) + tid];
    }
    k_mu[kv_h * a.head_dim + tid] = sum / float(cnt);
}

// In-place QK-Norm + RoPE on `q[batch, n_heads, hd]` and `k[batch, n_kv_heads, hd]` WITHOUT storing KV yet!
// Allows `kv_init_k_mean` + `kv_compress_store_batch` to run cleanly for ANY kv_mode!
// Grid: (n_heads + n_kv_heads, batch, 1), TG: (head_dim, 1, 1)
kernel void universal_rope_inplace_batch(
    device float*        q        [[buffer(0)]],
    device float*        k_buf    [[buffer(1)]],
    const device ushort* q_norm_w [[buffer(2)]],
    const device ushort* k_norm_w [[buffer(3)]],
    constant UniversalRopeKvArgs& a [[buffer(4)]], // a.pos = pos_start
    uint2 tg_pos                  [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint hd = a.head_dim;
    if (tid >= hd) return;

    threadgroup float sh_sq[8];
    threadgroup float sh_vec[256];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_sg  = (hd + 31u) >> 5;
    uint half_rot = a.rot_dim >> 1;

    uint b_idx = tg_pos.y;
    uint pos   = a.pos + b_idx;
    bool is_q  = tg_pos.x < a.n_heads;
    uint h_idx = is_q ? tg_pos.x : (tg_pos.x - a.n_heads);
    if (!is_q && h_idx >= a.n_kv_heads) return;

    ulong off = is_q
        ? ((ulong(b_idx) * ulong(a.n_heads) + ulong(h_idx)) * ulong(hd) + tid)
        : ((ulong(b_idx) * ulong(a.n_kv_heads) + ulong(h_idx)) * ulong(hd) + tid);
    float val = is_q ? q[off] : k_buf[off];

    if (a.has_qk_norm != 0u) {
        float sg_s = simd_sum(val * val);
        if (lane == 0u) sh_sq[sg_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += sh_sq[s];
        float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
        float w = load_sb(is_q ? q_norm_w : k_norm_w, tid, a.is_bf16) + a.norm_offset;
        val = val * inv_rms * w;
    }

    sh_vec[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rotated = sh_vec[tid];
    if (tid < a.rot_dim) {
        if (a.traditional == 0u) {
            uint k = (tid < half_rot) ? tid : (tid - half_rot);
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            rotated = (tid < half_rot)
                ? (sh_vec[k] * c - sh_vec[k + half_rot] * s)
                : (sh_vec[k + half_rot] * c + sh_vec[k] * s);
        } else {
            uint k = tid >> 1;
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            rotated = ((tid & 1u) == 0u)
                ? (sh_vec[2u * k] * c - sh_vec[2u * k + 1u] * s)
                : (sh_vec[2u * k + 1u] * c + sh_vec[2u * k] * s);
        }
    }
    if (is_q) q[off] = rotated;
    else k_buf[off] = rotated;
}

kernel void scaleless_qk_rope_inplace_batch(
    device float* q     [[buffer(0)]],
    device float* k_buf [[buffer(1)]],
    constant ScalelessQkRopeArgs& a [[buffer(2)]],
    uint2 tg_pos        [[threadgroup_position_in_grid]],
    uint2 tid2          [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint hd = a.head_dim;
    if (tid >= hd) return;

    threadgroup float sh_sq[8];
    threadgroup float sh_vec[256];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_sg  = (hd + 31u) >> 5;
    uint rdim  = (a.rot_dim > 0u && a.rot_dim <= hd) ? a.rot_dim : hd;
    uint half_rot = rdim >> 1;

    uint b_idx = tg_pos.y;
    uint pos   = a.pos + b_idx;
    bool is_q  = tg_pos.x < a.n_heads;
    uint h_idx = is_q ? tg_pos.x : (tg_pos.x - a.n_heads);
    if (!is_q && h_idx >= a.n_kv_heads) return;

    ulong off = is_q
        ? ((ulong(b_idx) * ulong(a.n_heads) + ulong(h_idx)) * ulong(hd) + tid)
        : ((ulong(b_idx) * ulong(a.n_kv_heads) + ulong(h_idx)) * ulong(hd) + tid);
    float val = is_q ? q[off] : k_buf[off];

    float sg_s = simd_sum(val * val);
    if (lane == 0u) sh_sq[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot += sh_sq[s];
    float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
    val *= inv_rms;
    if (is_q) val *= a.qk_scale_factor;

    sh_vec[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh_vec[tid];
    if (a.use_rope != 0u && tid < rdim) {
        uint k = (tid < half_rot) ? tid : (tid - half_rot);
        float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(rdim));
        float ang = float(pos) * inv_freq;
        float c = cos(ang), s = sin(ang);
        out_v = (tid < half_rot)
            ? (sh_vec[k] * c - sh_vec[k + half_rot] * s)
            : (sh_vec[k + half_rot] * c + sh_vec[k] * s);
    }
    if (is_q) q[off] = out_v;
    else k_buf[off] = out_v;
}

// Unified Compressed KV-Cache Store (`batch >= 1`, supports FP16 / Q8 / Centered-RHT-Q4 / Centered-RHT-Q2!)
// Grid: (2 * n_kv_heads, batch, 1) -> [0..n_kv_heads) stores K, [n_kv_heads..2*n_kv_heads) stores V!
// TG: (head_dim, 1, 1)
struct KvStoreArgs {
    uint n_kv_heads;
    uint head_dim;
    uint pos_start;
    uint kv_cap;
    uint kv_mode; // 1=FP16, 2=Q8, 3=RHT4, 4=RHT2
    uint _p0;
    uint _p1;
    uint _p2;
};

kernel void kv_compress_store_batch(
    const device float* k_roped  [[buffer(0)]], // [batch, n_kv_heads, hd]
    const device float* v_in     [[buffer(1)]], // [batch, n_kv_heads, hd]
    const device float* k_mu     [[buffer(2)]], // [n_kv_heads, hd] (used when kv_mode >= 3)
    device uchar*       k_data   [[buffer(3)]],
    device half*        k_scales [[buffer(4)]],
    device uchar*       v_data   [[buffer(5)]],
    device half*        v_scales [[buffer(6)]],
    constant KvStoreArgs& a      [[buffer(7)]],
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint hd = a.head_dim;
    if (tid >= hd) return;

    bool is_k = tg_pos.x < a.n_kv_heads;
    uint kv_h = is_k ? tg_pos.x : (tg_pos.x - a.n_kv_heads);
    if (kv_h >= a.n_kv_heads) return;

    uint b_idx = tg_pos.y;
    uint pos   = a.pos_start + b_idx;
    uint slot  = (pos < a.kv_cap) ? pos : (pos % a.kv_cap);
    ulong in_off = (ulong(b_idx) * ulong(a.n_kv_heads) + ulong(kv_h)) * ulong(hd) + tid;
    ulong vec_idx = ulong(kv_h) * ulong(a.kv_cap) + ulong(slot);

    device uchar* dst_data   = is_k ? k_data   : v_data;
    device half*  dst_scales = is_k ? k_scales : v_scales;

    float val = is_k ? k_roped[in_off] : v_in[in_off];

    if (a.kv_mode == 1u) {
        // Exact FP16 KV-cache
        ((device half*)dst_data)[vec_idx * ulong(hd) + tid] = half(val);
        return;
    }

    threadgroup float sh[256];
    threadgroup float sh_red[8];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_sg  = (hd + 31u) >> 5;

    if (a.kv_mode == 2u) {
        // Symmetric Per-Vector Q8 (int8 + 1 FP16 scale)
        float amax = simd_max(fabs(val));
        if (lane == 0u) sh_red[sg_id] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) gmax = max(gmax, sh_red[s]);
        float scale = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
        float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
        if (tid == 0u) dst_scales[vec_idx] = half(scale);
        int q = clamp(int(rint(val * inv_s)), -127, 127);
        ((device char*)dst_data)[vec_idx * ulong(hd) + tid] = char(q);
        return;
    }

    // Mode 3 (Centered-RHT-Q4) or Mode 4 (Centered-RHT-Q2)!
    // Subtract common-mode `k_mu` for Keys (shift-invariant in softmax!), then orthogonal FWHT!
    if (is_k) {
        val -= k_mu[kv_h * hd + tid];
    }
    sh[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rht_forward_tg(sh, tid, hd);

    float vr = sh[tid];
    float sq_s = simd_sum(vr * vr);
    if (lane == 0u) sh_red[sg_id] = sq_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot_sq += sh_red[s];
    float sigma = sqrt(tot_sq / float(hd) + 1e-12f);
    if (tid == 0u) dst_scales[vec_idx] = half(sigma);
    float xn = vr / sigma;

    threadgroup uchar sh_q[256];
    if (a.kv_mode == 3u) {
        sh_q[tid] = uchar(quantize_lm4(xn));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < (hd >> 1)) {
            uchar lo = sh_q[tid * 2u];
            uchar hi = sh_q[tid * 2u + 1u];
            dst_data[vec_idx * ulong(hd >> 1) + tid] = lo | (hi << 4u);
        }
    } else {
        sh_q[tid] = uchar(quantize_lm2(xn));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < (hd >> 2)) {
            uint b0 = tid * 4u;
            uchar packed = sh_q[b0] | (sh_q[b0 + 1u] << 2u) | (sh_q[b0 + 2u] << 4u) | (sh_q[b0 + 3u] << 6u);
            dst_data[vec_idx * ulong(hd >> 2) + tid] = packed;
        }
    }
}

// Unified Compressed KV-Cache Decode Attention (`FP16`, `Q8`, `Centered-RHT-Q4`, `Centered-RHT-Q2`)!
// For RHT4/RHT2: rotates Q ONCE into Hadamard domain, runs entire attention scan directly in
// Hadamard domain (ZERO inverse RHT per token!), then applies ONE inverse RHT on final output!
// Grid: (n_heads, 1, 1), TG: (256, 1, 1)
struct AttnCompressedArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  seq_len;
    uint  kv_cap;
    float scale;
    uint  sliding_window;
    float softcap;
    uint  kv_mode; // 1=FP16, 2=Q8, 3=RHT4, 4=RHT2
    uint  _p0;
    uint  _p1;
    uint  _p2;
};

inline float decode_kv_elem(
    const device uchar* data,
    ulong vec_idx,
    uint d,
    uint hd,
    uint kv_mode,
    float sc
) {
    if (kv_mode == 1u) {
        return float(((const device half*)data)[vec_idx * ulong(hd) + d]);
    } else if (kv_mode == 2u) {
        return float(((const device char*)data)[vec_idx * ulong(hd) + d]) * sc;
    } else if (kv_mode == 3u) {
        uchar packed = data[vec_idx * ulong(hd >> 1) + (d >> 1)];
        uint nib = ((d & 1u) == 0u) ? (packed & 0xFu) : (packed >> 4u);
        return LM4_LUT[nib] * sc;
    } else {
        uchar packed = data[vec_idx * ulong(hd >> 2) + (d >> 2)];
        uint idx = (packed >> ((d & 3u) * 2u)) & 3u;
        return LM2_LUT[idx] * sc;
    }
}

kernel void gqa_attn_decode_compressed(
    const device float* q        [[buffer(0)]],
    const device uchar* k_data   [[buffer(1)]],
    const device half*  k_scales [[buffer(2)]],
    const device uchar* v_data   [[buffer(3)]],
    const device half*  v_scales [[buffer(4)]],
    const device float* k_mu     [[buffer(5)]],
    device float*       out      [[buffer(6)]],
    constant AttnCompressedArgs& a [[buffer(7)]],
    uint tg_pos                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]]
) {
    constexpr uint NSG = 8u;
    uint h = tg_pos;
    if (h >= a.n_heads) return;

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint kv_h  = h / (a.n_heads / a.n_kv_heads);
    uint hd    = a.head_dim;
    uint d_per_lane = (hd + 31u) >> 5;
    uint q_base = h * hd;

    threadgroup float sh_q[256];
    threadgroup float sh_m[NSG];
    threadgroup float sh_l[NSG];
    threadgroup float sh_acc[NSG * 256u];

    if (tid < hd) {
        sh_q[tid] = q[q_base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional scalar shift only when `softcap > 0` (exact even with tanh softcap!)
    float mu_shift = 0.0f;
    if (a.kv_mode >= 3u && a.softcap > 0.0f) {
        float dp = (tid < hd) ? (sh_q[tid] * k_mu[kv_h * hd + tid]) : 0.0f;
        float s = simd_sum(dp);
        if (lane == 0u) sh_m[sg_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0u; i < NSG; ++i) tot += sh_m[i];
        mu_shift = tot * a.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Rotate Q ONCE into Hadamard domain for RHT4/RHT2!
    if (a.kv_mode >= 3u) {
        rht_forward_tg(sh_q, tid, hd);
    }

    float q_reg[8];
    float acc[8];
    for (uint j = 0u; j < d_per_lane; ++j) {
        uint d = lane + (j << 5);
        q_reg[j] = (d < hd) ? sh_q[d] : 0.0f;
        acc[j]   = 0.0f;
    }

    uint t_begin = (a.sliding_window > 0u && a.seq_len > a.sliding_window)
        ? (a.seq_len - a.sliding_window)
        : 0u;

    float m_sg = -1e30f;
    float l_sg = 0.0f;

    // Fast coalesced contiguous-4 path for head_dim == 128 (covers Qwen2.5/3, Llama3/4, Muse-Glimmer-30B, Mistral!)
    // Each lane owns 4 contiguous dims `[lane*4 .. lane*4+3]` -> 1 single load per token (uchar for RHT2, ushort for RHT4, char4 for Q8, half4 for FP16)!
    if (hd == 128u) {
        uint d0 = lane << 2;
        float4 qv = float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]);
        float4 av = float4(0.0f);
        ulong kv_base_vec = ulong(kv_h) * ulong(a.kv_cap);

        if (a.kv_mode == 3u) {
            // Centered-RHT-Q4: 1 ushort (2 bytes = 4 nibbles) per lane -> 64 bytes coalesced per SIMD group!
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                ushort kp = ((const device ushort*)k_data)[vidx * 32ul + lane];
                float4 kv = float4(
                    LM4_LUT[kp & 0xFu],
                    LM4_LUT[(kp >> 4u) & 0xFu],
                    LM4_LUT[(kp >> 8u) & 0xFu],
                    LM4_LUT[(kp >> 12u) & 0xFu]
                );
                float score = simd_sum(dot(qv, kv)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                float v_sc = float(v_scales[vidx]);
                ushort vp = ((const device ushort*)v_data)[vidx * 32ul + lane];
                float4 vv = float4(
                    LM4_LUT[vp & 0xFu],
                    LM4_LUT[(vp >> 4u) & 0xFu],
                    LM4_LUT[(vp >> 8u) & 0xFu],
                    LM4_LUT[(vp >> 12u) & 0xFu]
                );
                av = fma(av, alpha, (p * v_sc) * vv);
            }
        } else if (a.kv_mode == 4u) {
            // Centered-RHT-Q2: 1 uchar (1 byte = 4 crumbs) per lane -> 32 bytes coalesced per SIMD group!
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                uchar kp = k_data[vidx * 32ul + lane];
                float4 kv = float4(
                    LM2_LUT[kp & 3u],
                    LM2_LUT[(kp >> 2u) & 3u],
                    LM2_LUT[(kp >> 4u) & 3u],
                    LM2_LUT[(kp >> 6u) & 3u]
                );
                float score = simd_sum(dot(qv, kv)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                float v_sc = float(v_scales[vidx]);
                uchar vp = v_data[vidx * 32ul + lane];
                float4 vv = float4(
                    LM2_LUT[vp & 3u],
                    LM2_LUT[(vp >> 2u) & 3u],
                    LM2_LUT[(vp >> 4u) & 3u],
                    LM2_LUT[(vp >> 6u) & 3u]
                );
                av = fma(av, alpha, (p * v_sc) * vv);
            }
        } else if (a.kv_mode == 2u) {
            // Q8: 1 char4 (4 bytes) per lane
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                char4 kp = ((const device char4*)k_data)[vidx * 32ul + lane];
                float score = simd_sum(dot(qv, float4(kp))) * (k_sc * a.scale);
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                float v_sc = float(v_scales[vidx]);
                char4 vp = ((const device char4*)v_data)[vidx * 32ul + lane];
                av = fma(av, alpha, (p * v_sc) * float4(vp));
            }
        } else {
            // FP16: 1 half4 (8 bytes) per lane
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                half4 kp = ((const device half4*)k_data)[vidx * 32ul + lane];
                float score = simd_sum(dot(qv, float4(kp))) * a.scale;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                half4 vp = ((const device half4*)v_data)[vidx * 32ul + lane];
                av = fma(av, alpha, p * float4(vp));
            }
        }

        if (lane == 0u) {
            sh_m[sg_id] = m_sg;
            sh_l[sg_id] = l_sg;
        }
        sh_acc[sg_id * 256u + d0 + 0u] = av.x;
        sh_acc[sg_id * 256u + d0 + 1u] = av.y;
        sh_acc[sg_id * 256u + d0 + 2u] = av.z;
        sh_acc[sg_id * 256u + d0 + 3u] = av.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (hd == 256u) {
        // Fast coalesced contiguous-8 path for head_dim == 256 (Qwen3.5/Qwen4/Ornith/Gemma3!)
        // Each lane owns 8 contiguous dims `[lane*8 .. lane*8+7]` -> 1 coalesced uint (RHT4) or ushort (RHT2) per lane!
        uint d0 = lane << 3;
        float4 qv0 = float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]);
        float4 qv1 = float4(sh_q[d0 + 4u], sh_q[d0 + 5u], sh_q[d0 + 6u], sh_q[d0 + 7u]);
        float4 av0 = float4(0.0f);
        float4 av1 = float4(0.0f);
        ulong kv_base_vec = ulong(kv_h) * ulong(a.kv_cap);

        if (a.kv_mode == 3u) {
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                uint kp = ((const device uint*)k_data)[vidx * 32ul + lane];
                float4 kv0 = float4(LM4_LUT[kp & 0xFu], LM4_LUT[(kp >> 4u) & 0xFu], LM4_LUT[(kp >> 8u) & 0xFu], LM4_LUT[(kp >> 12u) & 0xFu]);
                float4 kv1 = float4(LM4_LUT[(kp >> 16u) & 0xFu], LM4_LUT[(kp >> 20u) & 0xFu], LM4_LUT[(kp >> 24u) & 0xFu], LM4_LUT[(kp >> 28u) & 0xFu]);
                float score = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                float pv = p * float(v_scales[vidx]);
                uint vp = ((const device uint*)v_data)[vidx * 32ul + lane];
                float4 vv0 = float4(LM4_LUT[vp & 0xFu], LM4_LUT[(vp >> 4u) & 0xFu], LM4_LUT[(vp >> 8u) & 0xFu], LM4_LUT[(vp >> 12u) & 0xFu]);
                float4 vv1 = float4(LM4_LUT[(vp >> 16u) & 0xFu], LM4_LUT[(vp >> 20u) & 0xFu], LM4_LUT[(vp >> 24u) & 0xFu], LM4_LUT[(vp >> 28u) & 0xFu]);
                av0 = fma(av0, alpha, pv * vv0);
                av1 = fma(av1, alpha, pv * vv1);
            }
        } else if (a.kv_mode == 4u) {
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                ushort kp = ((const device ushort*)k_data)[vidx * 32ul + lane];
                float4 kv0 = float4(LM2_LUT[kp & 3u], LM2_LUT[(kp >> 2u) & 3u], LM2_LUT[(kp >> 4u) & 3u], LM2_LUT[(kp >> 6u) & 3u]);
                float4 kv1 = float4(LM2_LUT[(kp >> 8u) & 3u], LM2_LUT[(kp >> 10u) & 3u], LM2_LUT[(kp >> 12u) & 3u], LM2_LUT[(kp >> 14u) & 3u]);
                float score = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                float pv = p * float(v_scales[vidx]);
                ushort vp = ((const device ushort*)v_data)[vidx * 32ul + lane];
                float4 vv0 = float4(LM2_LUT[vp & 3u], LM2_LUT[(vp >> 2u) & 3u], LM2_LUT[(vp >> 4u) & 3u], LM2_LUT[(vp >> 6u) & 3u]);
                float4 vv1 = float4(LM2_LUT[(vp >> 8u) & 3u], LM2_LUT[(vp >> 10u) & 3u], LM2_LUT[(vp >> 12u) & 3u], LM2_LUT[(vp >> 14u) & 3u]);
                av0 = fma(av0, alpha, pv * vv0);
                av1 = fma(av1, alpha, pv * vv1);
            }
        } else if (a.kv_mode == 2u) {
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                const device char4* kp = ((const device char4*)k_data) + vidx * 64ul + (lane << 1);
                float score = simd_sum(dot(qv0, float4(kp[0])) + dot(qv1, float4(kp[1]))) * (k_sc * a.scale);
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                float pv = p * float(v_scales[vidx]);
                const device char4* vp = ((const device char4*)v_data) + vidx * 64ul + (lane << 1);
                av0 = fma(av0, alpha, pv * float4(vp[0]));
                av1 = fma(av1, alpha, pv * float4(vp[1]));
            }
        } else {
            for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                const device half4* kp = ((const device half4*)k_data) + vidx * 64ul + (lane << 1);
                float score = simd_sum(dot(qv0, float4(kp[0])) + dot(qv1, float4(kp[1]))) * a.scale;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;

                const device half4* vp = ((const device half4*)v_data) + vidx * 64ul + (lane << 1);
                av0 = fma(av0, alpha, p * float4(vp[0]));
                av1 = fma(av1, alpha, p * float4(vp[1]));
            }
        }

        if (lane == 0u) {
            sh_m[sg_id] = m_sg;
            sh_l[sg_id] = l_sg;
        }
        sh_acc[sg_id * 256u + d0 + 0u] = av0.x;
        sh_acc[sg_id * 256u + d0 + 1u] = av0.y;
        sh_acc[sg_id * 256u + d0 + 2u] = av0.z;
        sh_acc[sg_id * 256u + d0 + 3u] = av0.w;
        sh_acc[sg_id * 256u + d0 + 4u] = av1.x;
        sh_acc[sg_id * 256u + d0 + 5u] = av1.y;
        sh_acc[sg_id * 256u + d0 + 6u] = av1.z;
        sh_acc[sg_id * 256u + d0 + 7u] = av1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
            uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
            ulong vec_idx = ulong(kv_h) * ulong(a.kv_cap) + ulong(slot);
            float k_sc = (a.kv_mode >= 2u) ? float(k_scales[vec_idx]) : 1.0f;
            float v_sc = (a.kv_mode >= 2u) ? float(v_scales[vec_idx]) : 1.0f;

            float dot_part = 0.0f;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) {
                    dot_part += q_reg[j] * decode_kv_elem(k_data, vec_idx, d, hd, a.kv_mode, k_sc);
                }
            }
            float score = simd_sum(dot_part) * a.scale + mu_shift;
            if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

            float m_new = max(m_sg, score);
            float alpha = exp(m_sg - m_new);
            float p     = exp(score - m_new);
            l_sg = l_sg * alpha + p;
            m_sg = m_new;

            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) {
                    acc[j] = fma(acc[j], alpha, p * decode_kv_elem(v_data, vec_idx, d, hd, a.kv_mode, v_sc));
                }
            }
        }

        if (lane == 0u) {
            sh_m[sg_id] = m_sg;
            sh_l[sg_id] = l_sg;
        }
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + (j << 5);
            if (d < hd) sh_acc[sg_id * 256u + d] = acc[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < hd) {
        float m_glob = -1e30f;
        for (uint s = 0u; s < NSG; ++s) {
            if (sh_l[s] > 0.0f) m_glob = max(m_glob, sh_m[s]);
        }
        float l_glob = 0.0f;
        float val = 0.0f;
        for (uint s = 0u; s < NSG; ++s) {
            if (sh_l[s] > 0.0f) {
                float w = exp(sh_m[s] - m_glob);
                l_glob += sh_l[s] * w;
                val    += sh_acc[s * 256u + tid] * w;
            }
        }
        sh_q[tid] = (l_glob > 0.0f) ? (val / l_glob) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Inverse FWHT ONCE on final attention output vector!
    if (a.kv_mode >= 3u) {
        rht_inverse_tg(sh_q, tid, hd);
    }
    if (tid < hd) {
        out[q_base + tid] = sh_q[tid];
    }
}

// Hardware-MMA `simdgroup_half8x8` Online FlashAttention-Metal DIRECTLY over Compressed KV-Cache!
// Supports FP16 (mode 1), Q8 (mode 2), Centered-RHT-Q4 (mode 3), Centered-RHT-Q2 (mode 4)!
// Grid: (n_heads, ceil(batch / 16), 1), TG: (128, 1, 1)
struct FlashCompressedArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  batch;
    uint  pos_start;
    uint  kv_cap;
    float scale;
    uint  sliding_window;
    float softcap;
    uint  kv_mode; // 1=FP16, 2=Q8, 3=RHT4, 4=RHT2
    uint  _p0;
    uint  _p1;
};

kernel void flash_attn_simd_compressed(
    const device float* q        [[buffer(0)]],
    const device uchar* k_data   [[buffer(1)]],
    const device half*  k_scales [[buffer(2)]],
    const device uchar* v_data   [[buffer(3)]],
    const device half*  v_scales [[buffer(4)]],
    const device float* k_mu     [[buffer(5)]],
    device float*       out      [[buffer(6)]],
    constant FlashCompressedArgs& a [[buffer(7)]],
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    uint h  = tg_pos.x;
    uint b0 = tg_pos.y * 16u;
    if (h >= a.n_heads || b0 >= a.batch) return;
    uint bq = min(16u, a.batch - b0);

    uint kv_h = h / (a.n_heads / a.n_kv_heads);
    uint hd   = a.head_dim; // <= 128
    constexpr uint HD_STRIDE = 132u;

    threadgroup half  sh_Q[16u * HD_STRIDE];
    threadgroup half  sh_KV[32u * HD_STRIDE];
    threadgroup float sh_S[16u * 32u];
    threadgroup half  sh_P[16u * 36u];
    threadgroup float sh_O[16u * 128u];
    threadgroup float sh_tmp[128u];

    // 1. Load Q[bq, hd] (and apply FWHT per row when kv_mode >= 3!) + zero sh_O
    float mu_shifts[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (a.kv_mode >= 3u) {
        for (uint r = 0u; r < 16u; ++r) {
            if (r < bq) {
                float qv = (tid < hd)
                    ? q[(ulong(b0 + r) * ulong(a.n_heads) + ulong(h)) * ulong(hd) + tid]
                    : 0.0f;
                if (a.softcap > 0.0f) {
                    float dp = (tid < hd) ? (qv * k_mu[kv_h * hd + tid]) : 0.0f;
                    float s = simd_sum(dp);
                    if (lane == 0u) sh_S[sg_id] = s;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float tot = sh_S[0] + sh_S[1] + sh_S[2] + sh_S[3];
                    if ((r >> 2) == sg_id) mu_shifts[r & 3u] = tot * a.scale;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                sh_tmp[tid] = qv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                rht_forward_tg(sh_tmp, tid, hd);
                sh_Q[r * HD_STRIDE + tid] = (tid < hd) ? half(sh_tmp[tid]) : half(0.0h);
            } else {
                sh_Q[r * HD_STRIDE + tid] = half(0.0h);
            }
            sh_O[r * 128u + tid] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
            uint r = idx >> 7;
            uint d = idx & 127u;
            float qv = (r < bq && d < hd)
                ? q[(ulong(b0 + r) * ulong(a.n_heads) + ulong(h)) * ulong(hd) + d]
                : 0.0f;
            sh_Q[r * HD_STRIDE + d] = half(qv);
            sh_O[idx] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_row[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_row[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint t_end = a.pos_start + b0 + bq;
    uint t_min = (a.sliding_window > 0u && (a.pos_start + b0 + 1u) > a.sliding_window)
        ? (a.pos_start + b0 + 1u - a.sliding_window)
        : 0u;

    uint sg_q = (sg_id >> 1) * 8u;
    uint sg_k = (sg_id & 1u) * 16u;
    uint sg_d = (sg_id & 1u) * 64u;

    for (uint kv_base = t_min; kv_base < t_end; kv_base += 32u) {
        // 2a. Cooperative vectorized fused dequantize K tile [32, hd] -> sh_KV (4 elements per thread step!)
        if (hd == 128u) {
            for (uint blk = tid; blk < 32u * 32u; blk += 128u) {
                uint r = blk >> 5;       // 0..31
                uint c = blk & 31u;      // 0..31 (4 elems each)
                uint t = kv_base + r;
                uint dst = r * HD_STRIDE + (c << 2);
                half4 kv4 = half4(0.0h);
                if (t < t_end) {
                    uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                    ulong vidx = ulong(kv_h) * ulong(a.kv_cap) + ulong(slot);
                    if (a.kv_mode == 1u) {
                        kv4 = ((const device half4*)k_data)[vidx * 32ul + c];
                    } else if (a.kv_mode == 2u) {
                        half sc = k_scales[vidx];
                        char4 q = ((const device char4*)k_data)[vidx * 32ul + c];
                        kv4 = half4(q) * sc;
                    } else if (a.kv_mode == 3u) {
                        half sc = k_scales[vidx];
                        ushort kp = ((const device ushort*)k_data)[vidx * 32ul + c];
                        kv4 = half4(LM4_LUT[kp & 0xFu], LM4_LUT[(kp >> 4u) & 0xFu], LM4_LUT[(kp >> 8u) & 0xFu], LM4_LUT[(kp >> 12u) & 0xFu]) * sc;
                    } else {
                        half sc = k_scales[vidx];
                        uchar kp = k_data[vidx * 32ul + c];
                        kv4 = half4(LM2_LUT[kp & 3u], LM2_LUT[(kp >> 2u) & 3u], LM2_LUT[(kp >> 4u) & 3u], LM2_LUT[(kp >> 6u) & 3u]) * sc;
                    }
                }
                *(threadgroup half4*)(sh_KV + dst) = kv4;
            }
        } else {
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                uint r = idx >> 7;
                uint d = idx & 127u;
                uint t = kv_base + r;
                half kv = half(0.0h);
                if (t < t_end && d < hd) {
                    uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                    ulong vec_idx = ulong(kv_h) * ulong(a.kv_cap) + ulong(slot);
                    float sc = (a.kv_mode >= 2u) ? float(k_scales[vec_idx]) : 1.0f;
                    kv = half(decode_kv_elem(k_data, vec_idx, d, hd, a.kv_mode, sc));
                }
                sh_KV[r * HD_STRIDE + d] = kv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Hardware MMA S = Q @ K^T
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < hd; kk += 8u) {
            simdgroup_half8x8 A, B0, B1;
            simdgroup_load(A,  &sh_Q[sg_q * HD_STRIDE + kk], HD_STRIDE);
            simdgroup_load(B0, &sh_KV[(sg_k + 0u) * HD_STRIDE + kk], HD_STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, &sh_KV[(sg_k + 8u) * HD_STRIDE + kk], HD_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, A, B0, s0);
            simdgroup_multiply_accumulate(s1, A, B1, s1);
        }
        simdgroup_store(s0, &sh_S[sg_q * 32u + sg_k + 0u], 32u);
        simdgroup_store(s1, &sh_S[sg_q * 32u + sg_k + 8u], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Online Softmax
        for (uint ri = 0u; ri < 4u; ++ri) {
            uint r = sg_id * 4u + ri;
            if (r < bq) {
                uint qp = a.pos_start + b0 + r;
                uint t  = kv_base + lane;
                bool ok = (t <= qp) && (t < t_end)
                    && (a.sliding_window == 0u || (qp + 1u <= a.sliding_window) || (t >= qp + 1u - a.sliding_window));
                float sc = ok ? (sh_S[r * 32u + lane] * a.scale + mu_shifts[ri]) : -1e30f;
                if (ok && a.softcap > 0.0f) sc = a.softcap * tanh(sc / a.softcap);

                float rmax = simd_max(sc);
                float m_new = max(m_row[ri], rmax);
                float alpha = (m_new > -1e20f && m_row[ri] > -1e20f) ? exp(m_row[ri] - m_new) : 0.0f;
                float p = (ok && m_new > -1e20f) ? exp(sc - m_new) : 0.0f;
                float rsum = simd_sum(p);

                l_row[ri] = l_row[ri] * alpha + rsum;
                m_row[ri] = m_new;
                sh_P[r * 36u + lane] = half(p);

                if (alpha != 1.0f) {
                    uint ob = r * 128u;
                    sh_O[ob + lane +  0u] *= alpha;
                    sh_O[ob + lane + 32u] *= alpha;
                    sh_O[ob + lane + 64u] *= alpha;
                    sh_O[ob + lane + 96u] *= alpha;
                }
            } else {
                sh_P[r * 36u + lane] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. Cooperative vectorized fused dequantize V tile [32, hd] -> sh_KV (4 elements per step!)
        if (hd == 128u) {
            for (uint blk = tid; blk < 32u * 32u; blk += 128u) {
                uint r = blk >> 5;
                uint c = blk & 31u;
                uint t = kv_base + r;
                uint dst = r * HD_STRIDE + (c << 2);
                half4 vv4 = half4(0.0h);
                if (t < t_end) {
                    uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                    ulong vidx = ulong(kv_h) * ulong(a.kv_cap) + ulong(slot);
                    if (a.kv_mode == 1u) {
                        vv4 = ((const device half4*)v_data)[vidx * 32ul + c];
                    } else if (a.kv_mode == 2u) {
                        half sc = v_scales[vidx];
                        char4 q = ((const device char4*)v_data)[vidx * 32ul + c];
                        vv4 = half4(q) * sc;
                    } else if (a.kv_mode == 3u) {
                        half sc = v_scales[vidx];
                        ushort vp = ((const device ushort*)v_data)[vidx * 32ul + c];
                        vv4 = half4(LM4_LUT[vp & 0xFu], LM4_LUT[(vp >> 4u) & 0xFu], LM4_LUT[(vp >> 8u) & 0xFu], LM4_LUT[(vp >> 12u) & 0xFu]) * sc;
                    } else {
                        half sc = v_scales[vidx];
                        uchar vp = v_data[vidx * 32ul + c];
                        vv4 = half4(LM2_LUT[vp & 3u], LM2_LUT[(vp >> 2u) & 3u], LM2_LUT[(vp >> 4u) & 3u], LM2_LUT[(vp >> 6u) & 3u]) * sc;
                    }
                }
                *(threadgroup half4*)(sh_KV + dst) = vv4;
            }
        } else {
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                uint r = idx >> 7;
                uint d = idx & 127u;
                uint t = kv_base + r;
                half vv = half(0.0h);
                if (t < t_end && d < hd) {
                    uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                    ulong vec_idx = ulong(kv_h) * ulong(a.kv_cap) + ulong(slot);
                    float sc = (a.kv_mode >= 2u) ? float(v_scales[vec_idx]) : 1.0f;
                    vv = half(decode_kv_elem(v_data, vec_idx, d, hd, a.kv_mode, sc));
                }
                sh_KV[r * HD_STRIDE + d] = vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. Hardware MMA O += P @ V
        for (uint dd = 0u; dd < 64u; dd += 16u) {
            uint d_off = sg_d + dd;
            if (d_off >= hd) break;
            simdgroup_float8x8 o0, o1;
            simdgroup_load(o0, &sh_O[sg_q * 128u + d_off + 0u], 128u);
            simdgroup_load(o1, &sh_O[sg_q * 128u + d_off + 8u], 128u);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 P, V0, V1;
                simdgroup_load(P,  &sh_P[sg_q * 36u + kk], 36u);
                simdgroup_load(V0, &sh_KV[kk * HD_STRIDE + d_off + 0u], HD_STRIDE);
                simdgroup_load(V1, &sh_KV[kk * HD_STRIDE + d_off + 8u], HD_STRIDE);
                simdgroup_multiply_accumulate(o0, P, V0, o0);
                simdgroup_multiply_accumulate(o1, P, V1, o1);
            }
            simdgroup_store(o0, &sh_O[sg_q * 128u + d_off + 0u], 128u);
            simdgroup_store(o1, &sh_O[sg_q * 128u + d_off + 8u], 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final normalization + inverse FWHT (when kv_mode >= 3)!
    for (uint ri = 0u; ri < 4u; ++ri) {
        uint r = sg_id * 4u + ri;
        if (r < bq) {
            float inv_l = (l_row[ri] > 0.0f) ? (1.0f / l_row[ri]) : 0.0f;
            uint ob = r * 128u;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) sh_O[ob + d] *= inv_l;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (a.kv_mode >= 3u) {
        for (uint r = 0u; r < bq; ++r) {
            sh_tmp[tid] = (tid < hd) ? sh_O[r * 128u + tid] : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            rht_inverse_tg(sh_tmp, tid, hd);
            if (tid < hd) {
                ulong dst = (ulong(b0 + r) * ulong(a.n_heads) + ulong(h)) * ulong(hd) + tid;
                out[dst] = sh_tmp[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint idx = tid; idx < bq * 128u; idx += 128u) {
            uint r = idx >> 7;
            uint d = idx & 127u;
            if (d < hd) {
                ulong dst = (ulong(b0 + r) * ulong(a.n_heads) + ulong(h)) * ulong(hd) + d;
                out[dst] = sh_O[idx];
            }
        }
    }
}

// ============================================================================
// 15. Front 3: Unified GGUF & OCP Microscaling Quantization Algebra in Metal!
//     ONE single inline dequantizer supports F32, F16, BF16, Q4_0, Q8_0,
//     Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ4_NL, IQ4_XS, MXFP4, NVFP4, F8_E4M3, MXFP8
//     feeding BOTH high-bandwidth single-token `qmv_gguf` AND hardware-MMA
//     `simdgroup_half8x8` batched prefill `qmm_simd_gguf` + `embed_gguf`!
// ============================================================================

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

constant int8_t KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

constant uchar KSIGNS_IQ2XS[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

constant ulong IQ2XXS_GRID[256] = {
    0x0808080808080808ul, 0x080808080808082bul, 0x0808080808081919ul, 0x0808080808082b08ul,
    0x0808080808082b2bul, 0x0808080808190819ul, 0x0808080808191908ul, 0x08080808082b0808ul,
    0x08080808082b082bul, 0x08080808082b2b08ul, 0x08080808082b2b2bul, 0x0808080819080819ul,
    0x0808080819081908ul, 0x0808080819190808ul, 0x0808080819192b08ul, 0x08080808192b0819ul,
    0x08080808192b1908ul, 0x080808082b080808ul, 0x080808082b08082bul, 0x080808082b082b2bul,
    0x080808082b2b082bul, 0x0808081908080819ul, 0x0808081908081908ul, 0x0808081908190808ul,
    0x0808081908191919ul, 0x0808081919080808ul, 0x080808192b081908ul, 0x080808192b192b08ul,
    0x0808082b08080808ul, 0x0808082b0808082bul, 0x0808082b082b082bul, 0x0808082b2b08082bul,
    0x0808190808080819ul, 0x0808190808081908ul, 0x0808190808190808ul, 0x08081908082b0819ul,
    0x08081908082b1908ul, 0x0808190819080808ul, 0x080819081908082bul, 0x0808190819082b08ul,
    0x08081908192b0808ul, 0x080819082b080819ul, 0x080819082b081908ul, 0x080819082b190808ul,
    0x080819082b2b1908ul, 0x0808191908080808ul, 0x080819190808082bul, 0x0808191908082b08ul,
    0x08081919082b0808ul, 0x080819191908192bul, 0x08081919192b2b19ul, 0x080819192b080808ul,
    0x080819192b190819ul, 0x0808192b08082b19ul, 0x0808192b08190808ul, 0x0808192b19080808ul,
    0x0808192b2b081908ul, 0x0808192b2b2b1908ul, 0x08082b0808080808ul, 0x08082b0808081919ul,
    0x08082b0808082b08ul, 0x08082b0808191908ul, 0x08082b08082b2b08ul, 0x08082b0819080819ul,
    0x08082b0819081908ul, 0x08082b0819190808ul, 0x08082b081919082bul, 0x08082b082b082b08ul,
    0x08082b1908081908ul, 0x08082b1919080808ul, 0x08082b2b0808082bul, 0x08082b2b08191908ul,
    0x0819080808080819ul, 0x0819080808081908ul, 0x0819080808190808ul, 0x08190808082b0819ul,
    0x0819080819080808ul, 0x08190808192b0808ul, 0x081908082b081908ul, 0x081908082b190808ul,
    0x081908082b191919ul, 0x0819081908080808ul, 0x0819081908082b08ul, 0x08190819082b0808ul,
    0x0819081919190808ul, 0x0819081919192b2bul, 0x081908192b080808ul, 0x0819082b082b1908ul,
    0x0819082b19081919ul, 0x0819190808080808ul, 0x0819190808082b08ul, 0x08191908082b0808ul,
    0x08191908082b1919ul, 0x0819190819082b19ul, 0x081919082b080808ul, 0x0819191908192b08ul,
    0x08191919192b082bul, 0x0819192b08080808ul, 0x0819192b0819192bul, 0x08192b0808080819ul,
    0x08192b0808081908ul, 0x08192b0808190808ul, 0x08192b0819080808ul, 0x08192b082b080819ul,
    0x08192b1908080808ul, 0x08192b1908081919ul, 0x08192b192b2b0808ul, 0x08192b2b19190819ul,
    0x082b080808080808ul, 0x082b08080808082bul, 0x082b080808082b2bul, 0x082b080819081908ul,
    0x082b0808192b0819ul, 0x082b08082b080808ul, 0x082b08082b08082bul, 0x082b0819082b2b19ul,
    0x082b081919082b08ul, 0x082b082b08080808ul, 0x082b082b0808082bul, 0x082b190808080819ul,
    0x082b190808081908ul, 0x082b190808190808ul, 0x082b190819080808ul, 0x082b19081919192bul,
    0x082b191908080808ul, 0x082b191919080819ul, 0x082b1919192b1908ul, 0x082b192b2b190808ul,
    0x082b2b0808082b08ul, 0x082b2b08082b0808ul, 0x082b2b082b191908ul, 0x082b2b2b19081908ul,
    0x1908080808080819ul, 0x1908080808081908ul, 0x1908080808190808ul, 0x1908080808192b08ul,
    0x19080808082b0819ul, 0x19080808082b1908ul, 0x1908080819080808ul, 0x1908080819082b08ul,
    0x190808081919192bul, 0x19080808192b0808ul, 0x190808082b080819ul, 0x190808082b081908ul,
    0x190808082b190808ul, 0x1908081908080808ul, 0x19080819082b0808ul, 0x19080819192b0819ul,
    0x190808192b080808ul, 0x190808192b081919ul, 0x1908082b08080819ul, 0x1908082b08190808ul,
    0x1908082b19082b08ul, 0x1908082b1919192bul, 0x1908082b192b2b08ul, 0x1908190808080808ul,
    0x1908190808082b08ul, 0x19081908082b0808ul, 0x190819082b080808ul, 0x190819082b192b19ul,
    0x190819190819082bul, 0x19081919082b1908ul, 0x1908192b08080808ul, 0x19082b0808080819ul,
    0x19082b0808081908ul, 0x19082b0808190808ul, 0x19082b0819080808ul, 0x19082b0819081919ul,
    0x19082b1908080808ul, 0x19082b1919192b08ul, 0x19082b19192b0819ul, 0x19082b192b08082bul,
    0x19082b2b19081919ul, 0x19082b2b2b190808ul, 0x1919080808080808ul, 0x1919080808082b08ul,
    0x1919080808190819ul, 0x1919080808192b19ul, 0x19190808082b0808ul, 0x191908082b080808ul,
    0x191908082b082b08ul, 0x1919081908081908ul, 0x191908191908082bul, 0x191908192b2b1908ul,
    0x1919082b2b190819ul, 0x191919082b190808ul, 0x191919082b19082bul, 0x1919191908082b2bul,
    0x1919192b08080819ul, 0x1919192b19191908ul, 0x19192b0808080808ul, 0x19192b0808190819ul,
    0x19192b0808192b19ul, 0x19192b08192b1908ul, 0x19192b1919080808ul, 0x19192b2b08082b08ul,
    0x192b080808081908ul, 0x192b080808190808ul, 0x192b080819080808ul, 0x192b0808192b2b08ul,
    0x192b081908080808ul, 0x192b081919191919ul, 0x192b082b08192b08ul, 0x192b082b192b0808ul,
    0x192b190808080808ul, 0x192b190808081919ul, 0x192b191908190808ul, 0x192b19190819082bul,
    0x192b19192b081908ul, 0x192b2b081908082bul, 0x2b08080808080808ul, 0x2b0808080808082bul,
    0x2b08080808082b2bul, 0x2b08080819080819ul, 0x2b0808082b08082bul, 0x2b08081908081908ul,
    0x2b08081908192b08ul, 0x2b08081919080808ul, 0x2b08082b08190819ul, 0x2b08190808080819ul,
    0x2b08190808081908ul, 0x2b08190808190808ul, 0x2b08190808191919ul, 0x2b08190819080808ul,
    0x2b081908192b0808ul, 0x2b08191908080808ul, 0x2b0819191908192bul, 0x2b0819192b191908ul,
    0x2b08192b08082b19ul, 0x2b08192b19080808ul, 0x2b08192b192b0808ul, 0x2b082b080808082bul,
    0x2b082b1908081908ul, 0x2b082b2b08190819ul, 0x2b19080808081908ul, 0x2b19080808190808ul,
    0x2b190808082b1908ul, 0x2b19080819080808ul, 0x2b1908082b2b0819ul, 0x2b1908190819192bul,
    0x2b1908192b080808ul, 0x2b19082b19081919ul, 0x2b19190808080808ul, 0x2b191908082b082bul,
    0x2b19190819081908ul, 0x2b19191919190819ul, 0x2b192b082b080819ul, 0x2b192b19082b0808ul,
    0x2b2b08080808082bul, 0x2b2b080819190808ul, 0x2b2b08082b081919ul, 0x2b2b081908082b19ul,
    0x2b2b082b08080808ul, 0x2b2b190808192b08ul, 0x2b2b2b0819190808ul, 0x2b2b2b1908081908ul
};

constant ulong IQ2XS_GRID[512] = {
    0x0808080808080808ul, 0x080808080808082bul, 0x0808080808081919ul, 0x0808080808082b08ul,
    0x0808080808082b2bul, 0x0808080808190819ul, 0x0808080808191908ul, 0x080808080819192bul,
    0x0808080808192b19ul, 0x08080808082b0808ul, 0x08080808082b082bul, 0x08080808082b1919ul,
    0x08080808082b2b08ul, 0x0808080819080819ul, 0x0808080819081908ul, 0x080808081908192bul,
    0x0808080819082b19ul, 0x0808080819190808ul, 0x080808081919082bul, 0x0808080819191919ul,
    0x0808080819192b08ul, 0x08080808192b0819ul, 0x08080808192b1908ul, 0x080808082b080808ul,
    0x080808082b08082bul, 0x080808082b081919ul, 0x080808082b082b08ul, 0x080808082b190819ul,
    0x080808082b191908ul, 0x080808082b192b19ul, 0x080808082b2b0808ul, 0x0808081908080819ul,
    0x0808081908081908ul, 0x080808190808192bul, 0x0808081908082b19ul, 0x0808081908190808ul,
    0x080808190819082bul, 0x0808081908191919ul, 0x0808081908192b08ul, 0x0808081908192b2bul,
    0x08080819082b0819ul, 0x08080819082b1908ul, 0x0808081919080808ul, 0x080808191908082bul,
    0x0808081919081919ul, 0x0808081919082b08ul, 0x0808081919190819ul, 0x0808081919191908ul,
    0x08080819192b0808ul, 0x08080819192b2b08ul, 0x080808192b080819ul, 0x080808192b081908ul,
    0x080808192b190808ul, 0x0808082b08080808ul, 0x0808082b0808082bul, 0x0808082b08081919ul,
    0x0808082b08082b08ul, 0x0808082b08190819ul, 0x0808082b08191908ul, 0x0808082b082b0808ul,
    0x0808082b19080819ul, 0x0808082b19081908ul, 0x0808082b19190808ul, 0x0808082b19191919ul,
    0x0808082b2b080808ul, 0x0808082b2b082b2bul, 0x0808190808080819ul, 0x0808190808081908ul,
    0x080819080808192bul, 0x0808190808082b19ul, 0x0808190808190808ul, 0x080819080819082bul,
    0x0808190808191919ul, 0x0808190808192b08ul, 0x08081908082b0819ul, 0x08081908082b1908ul,
    0x0808190819080808ul, 0x080819081908082bul, 0x0808190819081919ul, 0x0808190819082b08ul,
    0x0808190819190819ul, 0x0808190819191908ul, 0x080819081919192bul, 0x08081908192b0808ul,
    0x080819082b080819ul, 0x080819082b081908ul, 0x080819082b190808ul, 0x0808191908080808ul,
    0x080819190808082bul, 0x0808191908081919ul, 0x0808191908082b08ul, 0x0808191908190819ul,
    0x0808191908191908ul, 0x08081919082b0808ul, 0x0808191919080819ul, 0x0808191919081908ul,
    0x0808191919190808ul, 0x08081919192b0819ul, 0x080819192b080808ul, 0x0808192b08080819ul,
    0x0808192b08081908ul, 0x0808192b08190808ul, 0x0808192b082b192bul, 0x0808192b19080808ul,
    0x0808192b1908082bul, 0x0808192b2b081908ul, 0x08082b0808080808ul, 0x08082b080808082bul,
    0x08082b0808081919ul, 0x08082b0808082b08ul, 0x08082b0808082b2bul, 0x08082b0808190819ul,
    0x08082b0808191908ul, 0x08082b08082b0808ul, 0x08082b08082b1919ul, 0x08082b0819080819ul,
    0x08082b0819081908ul, 0x08082b0819190808ul, 0x08082b0819192b08ul, 0x08082b082b080808ul,
    0x08082b082b2b0808ul, 0x08082b082b2b2b2bul, 0x08082b1908080819ul, 0x08082b1908081908ul,
    0x08082b1908190808ul, 0x08082b1919080808ul, 0x08082b192b080819ul, 0x08082b192b082b19ul,
    0x08082b2b08080808ul, 0x08082b2b082b0808ul, 0x08082b2b082b2b08ul, 0x08082b2b2b19192bul,
    0x08082b2b2b2b0808ul, 0x0819080808080819ul, 0x0819080808081908ul, 0x081908080808192bul,
    0x0819080808082b19ul, 0x0819080808190808ul, 0x081908080819082bul, 0x0819080808191919ul,
    0x0819080808192b08ul, 0x08190808082b0819ul, 0x08190808082b1908ul, 0x0819080819080808ul,
    0x081908081908082bul, 0x0819080819081919ul, 0x0819080819082b08ul, 0x0819080819190819ul,
    0x0819080819191908ul, 0x08190808192b0808ul, 0x08190808192b2b2bul, 0x081908082b080819ul,
    0x081908082b081908ul, 0x081908082b190808ul, 0x0819081908080808ul, 0x081908190808082bul,
    0x0819081908081919ul, 0x0819081908082b08ul, 0x0819081908190819ul, 0x0819081908191908ul,
    0x08190819082b0808ul, 0x0819081919080819ul, 0x0819081919081908ul, 0x0819081919190808ul,
    0x081908192b080808ul, 0x081908192b191908ul, 0x081908192b19192bul, 0x0819082b08080819ul,
    0x0819082b08081908ul, 0x0819082b0808192bul, 0x0819082b08190808ul, 0x0819082b19080808ul,
    0x0819082b192b0808ul, 0x0819190808080808ul, 0x081919080808082bul, 0x0819190808081919ul,
    0x0819190808082b08ul, 0x0819190808190819ul, 0x0819190808191908ul, 0x08191908082b0808ul,
    0x0819190819080819ul, 0x0819190819081908ul, 0x0819190819082b19ul, 0x0819190819190808ul,
    0x08191908192b1908ul, 0x081919082b080808ul, 0x0819191908080819ul, 0x0819191908081908ul,
    0x0819191908190808ul, 0x0819191919080808ul, 0x0819192b08080808ul, 0x0819192b08191908ul,
    0x0819192b19082b19ul, 0x08192b0808080819ul, 0x08192b0808081908ul, 0x08192b0808190808ul,
    0x08192b080819082bul, 0x08192b0819080808ul, 0x08192b0819191908ul, 0x08192b082b08192bul,
    0x08192b1908080808ul, 0x08192b1908081919ul, 0x08192b19192b192bul, 0x08192b2b19190819ul,
    0x08192b2b2b2b2b19ul, 0x082b080808080808ul, 0x082b08080808082bul, 0x082b080808081919ul,
    0x082b080808082b08ul, 0x082b080808082b2bul, 0x082b080808190819ul, 0x082b080808191908ul,
    0x082b0808082b0808ul, 0x082b080819080819ul, 0x082b080819081908ul, 0x082b080819190808ul,
    0x082b08082b080808ul, 0x082b08082b2b0808ul, 0x082b081908080819ul, 0x082b081908081908ul,
    0x082b081908190808ul, 0x082b081919080808ul, 0x082b081919082b08ul, 0x082b0819192b1919ul,
    0x082b082b08080808ul, 0x082b082b082b082bul, 0x082b082b2b080808ul, 0x082b082b2b2b2b08ul,
    0x082b190808080819ul, 0x082b190808081908ul, 0x082b190808190808ul, 0x082b1908082b2b19ul,
    0x082b190819080808ul, 0x082b191908080808ul, 0x082b191919080819ul, 0x082b19191919082bul,
    0x082b19192b192b19ul, 0x082b192b08080819ul, 0x082b192b08192b2bul, 0x082b192b2b2b192bul,
    0x082b2b0808080808ul, 0x082b2b0808082b08ul, 0x082b2b0808082b2bul, 0x082b2b08082b0808ul,
    0x082b2b0819191919ul, 0x082b2b082b082b08ul, 0x082b2b082b2b082bul, 0x082b2b19192b2b08ul,
    0x082b2b192b190808ul, 0x082b2b2b08082b08ul, 0x082b2b2b082b0808ul, 0x082b2b2b2b08082bul,
    0x082b2b2b2b082b08ul, 0x082b2b2b2b082b2bul, 0x1908080808080819ul, 0x1908080808081908ul,
    0x190808080808192bul, 0x1908080808082b19ul, 0x1908080808190808ul, 0x190808080819082bul,
    0x1908080808191919ul, 0x1908080808192b08ul, 0x19080808082b0819ul, 0x19080808082b1908ul,
    0x1908080819080808ul, 0x190808081908082bul, 0x1908080819081919ul, 0x1908080819082b08ul,
    0x1908080819082b2bul, 0x1908080819190819ul, 0x1908080819191908ul, 0x19080808192b0808ul,
    0x19080808192b1919ul, 0x190808082b080819ul, 0x190808082b081908ul, 0x190808082b190808ul,
    0x1908081908080808ul, 0x190808190808082bul, 0x1908081908081919ul, 0x1908081908082b08ul,
    0x1908081908190819ul, 0x1908081908191908ul, 0x19080819082b0808ul, 0x1908081919080819ul,
    0x1908081919081908ul, 0x1908081919190808ul, 0x190808192b080808ul, 0x190808192b081919ul,
    0x190808192b2b082bul, 0x1908082b08080819ul, 0x1908082b08081908ul, 0x1908082b08190808ul,
    0x1908082b0819082bul, 0x1908082b082b2b19ul, 0x1908082b19080808ul, 0x1908190808080808ul,
    0x190819080808082bul, 0x1908190808081919ul, 0x1908190808082b08ul, 0x1908190808190819ul,
    0x1908190808191908ul, 0x1908190808192b19ul, 0x19081908082b0808ul, 0x1908190819080819ul,
    0x1908190819081908ul, 0x1908190819190808ul, 0x190819082b080808ul, 0x190819082b191908ul,
    0x1908191908080819ul, 0x1908191908081908ul, 0x1908191908190808ul, 0x19081919082b1908ul,
    0x1908191919080808ul, 0x190819192b192b2bul, 0x1908192b08080808ul, 0x1908192b08082b2bul,
    0x1908192b19081908ul, 0x1908192b19190808ul, 0x19082b0808080819ul, 0x19082b0808081908ul,
    0x19082b0808190808ul, 0x19082b0819080808ul, 0x19082b0819081919ul, 0x19082b0819191908ul,
    0x19082b08192b082bul, 0x19082b1908080808ul, 0x19082b1908190819ul, 0x19082b1919081908ul,
    0x19082b1919190808ul, 0x19082b19192b2b19ul, 0x19082b2b08081908ul, 0x1919080808080808ul,
    0x191908080808082bul, 0x1919080808081919ul, 0x1919080808082b08ul, 0x1919080808190819ul,
    0x1919080808191908ul, 0x19190808082b0808ul, 0x19190808082b2b08ul, 0x1919080819080819ul,
    0x1919080819081908ul, 0x1919080819190808ul, 0x191908082b080808ul, 0x1919081908080819ul,
    0x1919081908081908ul, 0x1919081908190808ul, 0x1919081908191919ul, 0x1919081919080808ul,
    0x191908191908082bul, 0x1919082b08080808ul, 0x1919082b19081908ul, 0x1919082b2b2b2b2bul,
    0x1919190808080819ul, 0x1919190808081908ul, 0x1919190808190808ul, 0x19191908082b0819ul,
    0x1919190819080808ul, 0x19191908192b0808ul, 0x191919082b080819ul, 0x191919082b2b0819ul,
    0x1919191908080808ul, 0x1919191908082b08ul, 0x191919192b080808ul, 0x191919192b082b08ul,
    0x1919192b082b0819ul, 0x1919192b192b2b08ul, 0x1919192b2b2b0819ul, 0x19192b0808080808ul,
    0x19192b0808191908ul, 0x19192b0819080819ul, 0x19192b0819190808ul, 0x19192b082b192b19ul,
    0x19192b1908192b2bul, 0x19192b1919080808ul, 0x19192b191908082bul, 0x19192b2b2b081919ul,
    0x192b080808080819ul, 0x192b080808081908ul, 0x192b080808190808ul, 0x192b080819080808ul,
    0x192b080819191908ul, 0x192b0808192b082bul, 0x192b08082b08192bul, 0x192b08082b2b2b19ul,
    0x192b081908080808ul, 0x192b082b082b1908ul, 0x192b082b19082b2bul, 0x192b082b2b19082bul,
    0x192b190808080808ul, 0x192b19080819192bul, 0x192b191908190808ul, 0x192b191919080808ul,
    0x192b191919081919ul, 0x192b19192b2b1908ul, 0x192b2b0808080819ul, 0x192b2b08192b2b2bul,
    0x192b2b19082b1919ul, 0x192b2b2b0808192bul, 0x192b2b2b19191908ul, 0x192b2b2b192b082bul,
    0x2b08080808080808ul, 0x2b0808080808082bul, 0x2b08080808081919ul, 0x2b08080808082b08ul,
    0x2b08080808190819ul, 0x2b08080808191908ul, 0x2b080808082b0808ul, 0x2b080808082b2b2bul,
    0x2b08080819080819ul, 0x2b08080819081908ul, 0x2b08080819190808ul, 0x2b0808082b080808ul,
    0x2b0808082b08082bul, 0x2b0808082b2b2b08ul, 0x2b0808082b2b2b2bul, 0x2b08081908080819ul,
    0x2b08081908081908ul, 0x2b0808190808192bul, 0x2b08081908190808ul, 0x2b08081919080808ul,
    0x2b08081919190819ul, 0x2b08081919192b19ul, 0x2b08082b08080808ul, 0x2b08082b082b0808ul,
    0x2b08082b2b080808ul, 0x2b08082b2b08082bul, 0x2b08082b2b2b0808ul, 0x2b08082b2b2b2b08ul,
    0x2b08190808080819ul, 0x2b08190808081908ul, 0x2b08190808190808ul, 0x2b0819080819082bul,
    0x2b08190808191919ul, 0x2b08190819080808ul, 0x2b081908192b0808ul, 0x2b0819082b082b19ul,
    0x2b08191908080808ul, 0x2b08191919081908ul, 0x2b0819192b2b1919ul, 0x2b08192b08192b08ul,
    0x2b08192b192b2b2bul, 0x2b082b0808080808ul, 0x2b082b0808082b08ul, 0x2b082b08082b1919ul,
    0x2b082b0819192b2bul, 0x2b082b082b080808ul, 0x2b082b082b08082bul, 0x2b082b082b2b2b08ul,
    0x2b082b190808192bul, 0x2b082b2b082b082bul, 0x2b082b2b2b080808ul, 0x2b082b2b2b082b08ul,
    0x2b082b2b2b19192bul, 0x2b082b2b2b2b2b08ul, 0x2b19080808080819ul, 0x2b19080808081908ul,
    0x2b19080808190808ul, 0x2b19080819080808ul, 0x2b1908081919192bul, 0x2b1908082b081908ul,
    0x2b19081908080808ul, 0x2b190819082b082bul, 0x2b190819192b1908ul, 0x2b19082b1919192bul,
    0x2b19082b2b082b19ul, 0x2b19190808080808ul, 0x2b19190808081919ul, 0x2b19190819081908ul,
    0x2b19190819190808ul, 0x2b19190819192b08ul, 0x2b191919082b2b19ul, 0x2b1919192b190808ul,
    0x2b1919192b19082bul, 0x2b19192b19080819ul, 0x2b192b0819190819ul, 0x2b192b082b2b192bul,
    0x2b192b1919082b19ul, 0x2b192b2b08191919ul, 0x2b192b2b192b0808ul, 0x2b2b080808080808ul,
    0x2b2b08080808082bul, 0x2b2b080808082b08ul, 0x2b2b080808082b2bul, 0x2b2b0808082b0808ul,
    0x2b2b0808082b2b2bul, 0x2b2b08082b2b0808ul, 0x2b2b081919190819ul, 0x2b2b081919192b19ul,
    0x2b2b08192b2b192bul, 0x2b2b082b08080808ul, 0x2b2b082b0808082bul, 0x2b2b082b08082b08ul,
    0x2b2b082b082b2b2bul, 0x2b2b082b2b080808ul, 0x2b2b082b2b2b0808ul, 0x2b2b190819080808ul,
    0x2b2b19082b191919ul, 0x2b2b192b192b1919ul, 0x2b2b192b2b192b08ul, 0x2b2b2b0808082b2bul,
    0x2b2b2b08082b0808ul, 0x2b2b2b08082b082bul, 0x2b2b2b08082b2b08ul, 0x2b2b2b082b2b0808ul,
    0x2b2b2b082b2b2b08ul, 0x2b2b2b1908081908ul, 0x2b2b2b192b081908ul, 0x2b2b2b192b08192bul,
    0x2b2b2b2b082b2b08ul, 0x2b2b2b2b082b2b2bul, 0x2b2b2b2b2b190819ul, 0x2b2b2b2b2b2b2b2bul,
};

constant uint IQ3XXS_GRID[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

constant uint IQ3S_GRID[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

constant ulong IQ2S_GRID[1024] = {
    0x0808080808080808ul, 0x080808080808082bul, 0x0808080808081919ul, 0x0808080808082b08ul,
    0x0808080808082b2bul, 0x0808080808190819ul, 0x0808080808191908ul, 0x080808080819192bul,
    0x0808080808192b19ul, 0x08080808082b0808ul, 0x08080808082b082bul, 0x08080808082b1919ul,
    0x08080808082b2b08ul, 0x0808080819080819ul, 0x0808080819081908ul, 0x080808081908192bul,
    0x0808080819082b19ul, 0x0808080819190808ul, 0x080808081919082bul, 0x0808080819191919ul,
    0x0808080819192b08ul, 0x08080808192b0819ul, 0x08080808192b1908ul, 0x08080808192b192bul,
    0x08080808192b2b19ul, 0x080808082b080808ul, 0x080808082b08082bul, 0x080808082b081919ul,
    0x080808082b082b08ul, 0x080808082b190819ul, 0x080808082b191908ul, 0x080808082b2b0808ul,
    0x080808082b2b1919ul, 0x080808082b2b2b2bul, 0x0808081908080819ul, 0x0808081908081908ul,
    0x080808190808192bul, 0x0808081908082b19ul, 0x0808081908190808ul, 0x080808190819082bul,
    0x0808081908191919ul, 0x0808081908192b08ul, 0x08080819082b0819ul, 0x08080819082b1908ul,
    0x0808081919080808ul, 0x080808191908082bul, 0x0808081919081919ul, 0x0808081919082b08ul,
    0x0808081919190819ul, 0x0808081919191908ul, 0x080808191919192bul, 0x0808081919192b19ul,
    0x08080819192b0808ul, 0x08080819192b1919ul, 0x08080819192b2b08ul, 0x080808192b080819ul,
    0x080808192b081908ul, 0x080808192b190808ul, 0x080808192b19082bul, 0x080808192b191919ul,
    0x080808192b2b0819ul, 0x080808192b2b1908ul, 0x0808082b08080808ul, 0x0808082b0808082bul,
    0x0808082b08081919ul, 0x0808082b08082b08ul, 0x0808082b08190819ul, 0x0808082b08191908ul,
    0x0808082b082b0808ul, 0x0808082b082b2b2bul, 0x0808082b19080819ul, 0x0808082b19081908ul,
    0x0808082b1908192bul, 0x0808082b19082b19ul, 0x0808082b19190808ul, 0x0808082b19191919ul,
    0x0808082b2b080808ul, 0x0808082b2b081919ul, 0x0808082b2b082b2bul, 0x0808082b2b191908ul,
    0x0808082b2b2b082bul, 0x0808190808080819ul, 0x0808190808081908ul, 0x080819080808192bul,
    0x0808190808082b19ul, 0x0808190808190808ul, 0x080819080819082bul, 0x0808190808191919ul,
    0x0808190808192b08ul, 0x08081908082b0819ul, 0x08081908082b1908ul, 0x08081908082b192bul,
    0x08081908082b2b19ul, 0x0808190819080808ul, 0x080819081908082bul, 0x0808190819081919ul,
    0x0808190819082b08ul, 0x0808190819082b2bul, 0x0808190819190819ul, 0x0808190819191908ul,
    0x080819081919192bul, 0x0808190819192b19ul, 0x08081908192b0808ul, 0x08081908192b082bul,
    0x08081908192b1919ul, 0x080819082b080819ul, 0x080819082b081908ul, 0x080819082b08192bul,
    0x080819082b082b19ul, 0x080819082b190808ul, 0x080819082b191919ul, 0x080819082b192b08ul,
    0x080819082b2b0819ul, 0x080819082b2b1908ul, 0x0808191908080808ul, 0x080819190808082bul,
    0x0808191908081919ul, 0x0808191908082b08ul, 0x0808191908082b2bul, 0x0808191908190819ul,
    0x0808191908191908ul, 0x080819190819192bul, 0x0808191908192b19ul, 0x08081919082b0808ul,
    0x08081919082b1919ul, 0x08081919082b2b08ul, 0x0808191919080819ul, 0x0808191919081908ul,
    0x080819191908192bul, 0x0808191919082b19ul, 0x0808191919190808ul, 0x080819191919082bul,
    0x0808191919191919ul, 0x0808191919192b08ul, 0x08081919192b0819ul, 0x08081919192b1908ul,
    0x080819192b080808ul, 0x080819192b08082bul, 0x080819192b081919ul, 0x080819192b082b08ul,
    0x080819192b190819ul, 0x080819192b191908ul, 0x080819192b2b0808ul, 0x0808192b08080819ul,
    0x0808192b08081908ul, 0x0808192b0808192bul, 0x0808192b08082b19ul, 0x0808192b08190808ul,
    0x0808192b08191919ul, 0x0808192b19080808ul, 0x0808192b19081919ul, 0x0808192b19082b08ul,
    0x0808192b19190819ul, 0x0808192b19191908ul, 0x0808192b192b0808ul, 0x0808192b2b080819ul,
    0x0808192b2b081908ul, 0x0808192b2b190808ul, 0x08082b0808080808ul, 0x08082b080808082bul,
    0x08082b0808081919ul, 0x08082b0808082b08ul, 0x08082b0808190819ul, 0x08082b0808191908ul,
    0x08082b080819192bul, 0x08082b0808192b19ul, 0x08082b08082b0808ul, 0x08082b08082b1919ul,
    0x08082b08082b2b2bul, 0x08082b0819080819ul, 0x08082b0819081908ul, 0x08082b081908192bul,
    0x08082b0819082b19ul, 0x08082b0819190808ul, 0x08082b081919082bul, 0x08082b0819191919ul,
    0x08082b0819192b08ul, 0x08082b08192b0819ul, 0x08082b08192b1908ul, 0x08082b082b080808ul,
    0x08082b082b081919ul, 0x08082b082b191908ul, 0x08082b082b2b2b2bul, 0x08082b1908080819ul,
    0x08082b1908081908ul, 0x08082b1908190808ul, 0x08082b190819082bul, 0x08082b1908191919ul,
    0x08082b1908192b08ul, 0x08082b19082b0819ul, 0x08082b1919080808ul, 0x08082b1919081919ul,
    0x08082b1919082b08ul, 0x08082b1919190819ul, 0x08082b1919191908ul, 0x08082b19192b0808ul,
    0x08082b192b080819ul, 0x08082b192b190808ul, 0x08082b2b08080808ul, 0x08082b2b08190819ul,
    0x08082b2b08191908ul, 0x08082b2b082b082bul, 0x08082b2b082b2b08ul, 0x08082b2b082b2b2bul,
    0x08082b2b19190808ul, 0x08082b2b2b192b19ul, 0x0819080808080819ul, 0x0819080808081908ul,
    0x081908080808192bul, 0x0819080808082b19ul, 0x0819080808190808ul, 0x081908080819082bul,
    0x0819080808191919ul, 0x0819080808192b08ul, 0x08190808082b0819ul, 0x08190808082b1908ul,
    0x08190808082b192bul, 0x0819080819080808ul, 0x081908081908082bul, 0x0819080819081919ul,
    0x0819080819082b08ul, 0x0819080819190819ul, 0x0819080819191908ul, 0x081908081919192bul,
    0x0819080819192b19ul, 0x08190808192b0808ul, 0x08190808192b082bul, 0x08190808192b1919ul,
    0x08190808192b2b08ul, 0x081908082b080819ul, 0x081908082b081908ul, 0x081908082b08192bul,
    0x081908082b190808ul, 0x081908082b191919ul, 0x081908082b192b08ul, 0x081908082b2b0819ul,
    0x081908082b2b1908ul, 0x0819081908080808ul, 0x081908190808082bul, 0x0819081908081919ul,
    0x0819081908082b08ul, 0x0819081908082b2bul, 0x0819081908190819ul, 0x0819081908191908ul,
    0x081908190819192bul, 0x0819081908192b19ul, 0x08190819082b0808ul, 0x08190819082b082bul,
    0x08190819082b1919ul, 0x08190819082b2b08ul, 0x0819081919080819ul, 0x0819081919081908ul,
    0x081908191908192bul, 0x0819081919082b19ul, 0x0819081919190808ul, 0x081908191919082bul,
    0x0819081919191919ul, 0x0819081919192b08ul, 0x08190819192b0819ul, 0x08190819192b1908ul,
    0x081908192b080808ul, 0x081908192b08082bul, 0x081908192b081919ul, 0x081908192b082b08ul,
    0x081908192b190819ul, 0x081908192b191908ul, 0x0819082b08080819ul, 0x0819082b08081908ul,
    0x0819082b08082b19ul, 0x0819082b08190808ul, 0x0819082b08191919ul, 0x0819082b082b0819ul,
    0x0819082b082b1908ul, 0x0819082b19080808ul, 0x0819082b19081919ul, 0x0819082b19190819ul,
    0x0819082b19191908ul, 0x0819082b2b080819ul, 0x0819082b2b081908ul, 0x0819082b2b190808ul,
    0x0819190808080808ul, 0x081919080808082bul, 0x0819190808081919ul, 0x0819190808082b08ul,
    0x0819190808190819ul, 0x0819190808191908ul, 0x081919080819192bul, 0x0819190808192b19ul,
    0x08191908082b0808ul, 0x08191908082b1919ul, 0x08191908082b2b08ul, 0x0819190819080819ul,
    0x0819190819081908ul, 0x081919081908192bul, 0x0819190819082b19ul, 0x0819190819190808ul,
    0x081919081919082bul, 0x0819190819191919ul, 0x0819190819192b08ul, 0x08191908192b0819ul,
    0x08191908192b1908ul, 0x081919082b080808ul, 0x081919082b08082bul, 0x081919082b081919ul,
    0x081919082b082b08ul, 0x081919082b190819ul, 0x081919082b191908ul, 0x081919082b2b0808ul,
    0x0819191908080819ul, 0x0819191908081908ul, 0x081919190808192bul, 0x0819191908082b19ul,
    0x0819191908190808ul, 0x081919190819082bul, 0x0819191908191919ul, 0x0819191908192b08ul,
    0x08191919082b0819ul, 0x08191919082b1908ul, 0x0819191919080808ul, 0x081919191908082bul,
    0x0819191919081919ul, 0x0819191919082b08ul, 0x0819191919190819ul, 0x0819191919191908ul,
    0x08191919192b0808ul, 0x081919192b080819ul, 0x081919192b081908ul, 0x081919192b190808ul,
    0x0819192b08080808ul, 0x0819192b08081919ul, 0x0819192b08082b08ul, 0x0819192b08190819ul,
    0x0819192b08191908ul, 0x0819192b082b0808ul, 0x0819192b19080819ul, 0x0819192b19081908ul,
    0x0819192b19190808ul, 0x0819192b2b080808ul, 0x0819192b2b2b2b2bul, 0x08192b0808080819ul,
    0x08192b0808081908ul, 0x08192b080808192bul, 0x08192b0808082b19ul, 0x08192b0808190808ul,
    0x08192b0808191919ul, 0x08192b0808192b08ul, 0x08192b08082b0819ul, 0x08192b0819080808ul,
    0x08192b081908082bul, 0x08192b0819081919ul, 0x08192b0819082b08ul, 0x08192b0819190819ul,
    0x08192b0819191908ul, 0x08192b08192b0808ul, 0x08192b082b080819ul, 0x08192b082b081908ul,
    0x08192b1908080808ul, 0x08192b190808082bul, 0x08192b1908081919ul, 0x08192b1908082b08ul,
    0x08192b1908190819ul, 0x08192b1908191908ul, 0x08192b19082b0808ul, 0x08192b1919080819ul,
    0x08192b1919081908ul, 0x08192b1919190808ul, 0x08192b19192b2b19ul, 0x08192b192b2b082bul,
    0x08192b2b08081908ul, 0x08192b2b08190808ul, 0x08192b2b19080808ul, 0x08192b2b1919192bul,
    0x082b080808080808ul, 0x082b08080808082bul, 0x082b080808081919ul, 0x082b080808082b08ul,
    0x082b080808190819ul, 0x082b080808191908ul, 0x082b08080819192bul, 0x082b080808192b19ul,
    0x082b0808082b0808ul, 0x082b0808082b1919ul, 0x082b0808082b2b2bul, 0x082b080819080819ul,
    0x082b080819081908ul, 0x082b080819190808ul, 0x082b08081919082bul, 0x082b080819191919ul,
    0x082b0808192b1908ul, 0x082b08082b080808ul, 0x082b08082b082b2bul, 0x082b08082b191908ul,
    0x082b08082b2b2b2bul, 0x082b081908080819ul, 0x082b081908081908ul, 0x082b081908190808ul,
    0x082b08190819082bul, 0x082b081908191919ul, 0x082b0819082b0819ul, 0x082b081919080808ul,
    0x082b08191908082bul, 0x082b081919081919ul, 0x082b081919190819ul, 0x082b081919191908ul,
    0x082b0819192b0808ul, 0x082b08192b080819ul, 0x082b08192b081908ul, 0x082b08192b190808ul,
    0x082b082b08080808ul, 0x082b082b08082b2bul, 0x082b082b082b082bul, 0x082b082b082b2b08ul,
    0x082b082b082b2b2bul, 0x082b082b19081908ul, 0x082b082b19190808ul, 0x082b082b2b082b08ul,
    0x082b082b2b082b2bul, 0x082b082b2b2b2b08ul, 0x082b190808080819ul, 0x082b190808081908ul,
    0x082b19080808192bul, 0x082b190808082b19ul, 0x082b190808190808ul, 0x082b190808191919ul,
    0x082b190808192b08ul, 0x082b1908082b0819ul, 0x082b1908082b1908ul, 0x082b190819080808ul,
    0x082b19081908082bul, 0x082b190819081919ul, 0x082b190819082b08ul, 0x082b190819190819ul,
    0x082b190819191908ul, 0x082b1908192b0808ul, 0x082b19082b080819ul, 0x082b19082b081908ul,
    0x082b19082b190808ul, 0x082b191908080808ul, 0x082b191908081919ul, 0x082b191908082b08ul,
    0x082b191908190819ul, 0x082b191908191908ul, 0x082b1919082b0808ul, 0x082b191919080819ul,
    0x082b191919081908ul, 0x082b191919190808ul, 0x082b1919192b192bul, 0x082b19192b080808ul,
    0x082b192b08080819ul, 0x082b192b08081908ul, 0x082b192b08190808ul, 0x082b192b19080808ul,
    0x082b192b19192b19ul, 0x082b2b0808080808ul, 0x082b2b0808081919ul, 0x082b2b0808190819ul,
    0x082b2b0808191908ul, 0x082b2b0819080819ul, 0x082b2b0819081908ul, 0x082b2b0819190808ul,
    0x082b2b082b082b2bul, 0x082b2b082b2b2b2bul, 0x082b2b1908080819ul, 0x082b2b1908081908ul,
    0x082b2b1908190808ul, 0x082b2b192b191919ul, 0x082b2b2b08082b2bul, 0x082b2b2b082b082bul,
    0x082b2b2b192b1908ul, 0x082b2b2b2b082b08ul, 0x082b2b2b2b082b2bul, 0x1908080808080819ul,
    0x1908080808081908ul, 0x190808080808192bul, 0x1908080808082b19ul, 0x1908080808190808ul,
    0x190808080819082bul, 0x1908080808191919ul, 0x1908080808192b08ul, 0x1908080808192b2bul,
    0x19080808082b0819ul, 0x19080808082b1908ul, 0x19080808082b192bul, 0x1908080819080808ul,
    0x190808081908082bul, 0x1908080819081919ul, 0x1908080819082b08ul, 0x1908080819082b2bul,
    0x1908080819190819ul, 0x1908080819191908ul, 0x190808081919192bul, 0x1908080819192b19ul,
    0x19080808192b0808ul, 0x19080808192b082bul, 0x19080808192b1919ul, 0x190808082b080819ul,
    0x190808082b081908ul, 0x190808082b190808ul, 0x190808082b191919ul, 0x190808082b192b08ul,
    0x190808082b2b0819ul, 0x190808082b2b1908ul, 0x1908081908080808ul, 0x190808190808082bul,
    0x1908081908081919ul, 0x1908081908082b08ul, 0x1908081908190819ul, 0x1908081908191908ul,
    0x190808190819192bul, 0x1908081908192b19ul, 0x19080819082b0808ul, 0x19080819082b082bul,
    0x19080819082b1919ul, 0x1908081919080819ul, 0x1908081919081908ul, 0x190808191908192bul,
    0x1908081919082b19ul, 0x1908081919190808ul, 0x190808191919082bul, 0x1908081919191919ul,
    0x1908081919192b08ul, 0x19080819192b0819ul, 0x19080819192b1908ul, 0x190808192b080808ul,
    0x190808192b08082bul, 0x190808192b081919ul, 0x190808192b082b08ul, 0x190808192b190819ul,
    0x190808192b191908ul, 0x190808192b2b0808ul, 0x1908082b08080819ul, 0x1908082b08081908ul,
    0x1908082b08190808ul, 0x1908082b0819082bul, 0x1908082b08191919ul, 0x1908082b08192b08ul,
    0x1908082b082b1908ul, 0x1908082b19080808ul, 0x1908082b19081919ul, 0x1908082b19082b08ul,
    0x1908082b19190819ul, 0x1908082b19191908ul, 0x1908082b192b0808ul, 0x1908082b2b080819ul,
    0x1908082b2b081908ul, 0x1908190808080808ul, 0x190819080808082bul, 0x1908190808081919ul,
    0x1908190808082b08ul, 0x1908190808082b2bul, 0x1908190808190819ul, 0x1908190808191908ul,
    0x190819080819192bul, 0x1908190808192b19ul, 0x19081908082b0808ul, 0x19081908082b082bul,
    0x19081908082b1919ul, 0x19081908082b2b08ul, 0x1908190819080819ul, 0x1908190819081908ul,
    0x190819081908192bul, 0x1908190819082b19ul, 0x1908190819190808ul, 0x190819081919082bul,
    0x1908190819191919ul, 0x1908190819192b08ul, 0x19081908192b0819ul, 0x19081908192b1908ul,
    0x190819082b080808ul, 0x190819082b08082bul, 0x190819082b081919ul, 0x190819082b082b08ul,
    0x190819082b190819ul, 0x190819082b191908ul, 0x190819082b2b0808ul, 0x1908191908080819ul,
    0x1908191908081908ul, 0x190819190808192bul, 0x1908191908082b19ul, 0x1908191908190808ul,
    0x190819190819082bul, 0x1908191908191919ul, 0x1908191908192b08ul, 0x19081919082b0819ul,
    0x19081919082b1908ul, 0x1908191919080808ul, 0x190819191908082bul, 0x1908191919081919ul,
    0x1908191919082b08ul, 0x1908191919190819ul, 0x1908191919191908ul, 0x19081919192b0808ul,
    0x19081919192b2b2bul, 0x190819192b080819ul, 0x190819192b081908ul, 0x190819192b190808ul,
    0x1908192b08080808ul, 0x1908192b0808082bul, 0x1908192b08081919ul, 0x1908192b08082b08ul,
    0x1908192b08190819ul, 0x1908192b08191908ul, 0x1908192b082b0808ul, 0x1908192b19080819ul,
    0x1908192b19081908ul, 0x1908192b19190808ul, 0x1908192b2b080808ul, 0x1908192b2b2b1919ul,
    0x19082b0808080819ul, 0x19082b0808081908ul, 0x19082b0808082b19ul, 0x19082b0808190808ul,
    0x19082b080819082bul, 0x19082b0808191919ul, 0x19082b0808192b08ul, 0x19082b08082b0819ul,
    0x19082b08082b1908ul, 0x19082b0819080808ul, 0x19082b081908082bul, 0x19082b0819081919ul,
    0x19082b0819082b08ul, 0x19082b0819190819ul, 0x19082b0819191908ul, 0x19082b08192b0808ul,
    0x19082b082b081908ul, 0x19082b082b190808ul, 0x19082b1908080808ul, 0x19082b190808082bul,
    0x19082b1908081919ul, 0x19082b1908082b08ul, 0x19082b1908190819ul, 0x19082b1908191908ul,
    0x19082b19082b0808ul, 0x19082b1919080819ul, 0x19082b1919081908ul, 0x19082b1919190808ul,
    0x19082b192b080808ul, 0x19082b192b19192bul, 0x19082b2b08080819ul, 0x19082b2b08081908ul,
    0x19082b2b08190808ul, 0x19082b2b19080808ul, 0x1919080808080808ul, 0x191908080808082bul,
    0x1919080808081919ul, 0x1919080808082b08ul, 0x1919080808190819ul, 0x1919080808191908ul,
    0x191908080819192bul, 0x1919080808192b19ul, 0x19190808082b0808ul, 0x19190808082b082bul,
    0x19190808082b1919ul, 0x19190808082b2b08ul, 0x1919080819080819ul, 0x1919080819081908ul,
    0x191908081908192bul, 0x1919080819082b19ul, 0x1919080819190808ul, 0x191908081919082bul,
    0x1919080819191919ul, 0x1919080819192b08ul, 0x19190808192b0819ul, 0x19190808192b1908ul,
    0x191908082b080808ul, 0x191908082b08082bul, 0x191908082b081919ul, 0x191908082b082b08ul,
    0x191908082b190819ul, 0x191908082b191908ul, 0x1919081908080819ul, 0x1919081908081908ul,
    0x191908190808192bul, 0x1919081908082b19ul, 0x1919081908190808ul, 0x191908190819082bul,
    0x1919081908191919ul, 0x1919081908192b08ul, 0x19190819082b0819ul, 0x19190819082b1908ul,
    0x1919081919080808ul, 0x191908191908082bul, 0x1919081919081919ul, 0x1919081919082b08ul,
    0x1919081919190819ul, 0x1919081919191908ul, 0x19190819192b0808ul, 0x191908192b080819ul,
    0x191908192b081908ul, 0x191908192b190808ul, 0x1919082b08080808ul, 0x1919082b08081919ul,
    0x1919082b08082b08ul, 0x1919082b08190819ul, 0x1919082b08191908ul, 0x1919082b082b0808ul,
    0x1919082b19080819ul, 0x1919082b19081908ul, 0x1919082b19190808ul, 0x1919082b192b2b19ul,
    0x1919082b2b080808ul, 0x1919190808080819ul, 0x1919190808081908ul, 0x191919080808192bul,
    0x1919190808082b19ul, 0x1919190808190808ul, 0x191919080819082bul, 0x1919190808191919ul,
    0x1919190808192b08ul, 0x19191908082b0819ul, 0x19191908082b1908ul, 0x1919190819080808ul,
    0x191919081908082bul, 0x1919190819081919ul, 0x1919190819082b08ul, 0x1919190819190819ul,
    0x1919190819191908ul, 0x19191908192b0808ul, 0x191919082b080819ul, 0x191919082b081908ul,
    0x191919082b190808ul, 0x1919191908080808ul, 0x191919190808082bul, 0x1919191908081919ul,
    0x1919191908082b08ul, 0x1919191908190819ul, 0x1919191908191908ul, 0x19191919082b0808ul,
    0x1919191919080819ul, 0x1919191919081908ul, 0x1919191919190808ul, 0x191919192b080808ul,
    0x1919192b08080819ul, 0x1919192b08081908ul, 0x1919192b08190808ul, 0x1919192b082b192bul,
    0x1919192b19080808ul, 0x19192b0808080808ul, 0x19192b080808082bul, 0x19192b0808081919ul,
    0x19192b0808082b08ul, 0x19192b0808190819ul, 0x19192b0808191908ul, 0x19192b08082b0808ul,
    0x19192b0819080819ul, 0x19192b0819081908ul, 0x19192b0819190808ul, 0x19192b0819192b2bul,
    0x19192b082b080808ul, 0x19192b1908080819ul, 0x19192b1908081908ul, 0x19192b1908190808ul,
    0x19192b1919080808ul, 0x19192b2b08080808ul, 0x19192b2b08192b19ul, 0x19192b2b2b081919ul,
    0x19192b2b2b2b2b08ul, 0x192b080808080819ul, 0x192b080808081908ul, 0x192b08080808192bul,
    0x192b080808190808ul, 0x192b08080819082bul, 0x192b080808191919ul, 0x192b080808192b08ul,
    0x192b0808082b0819ul, 0x192b0808082b1908ul, 0x192b080819080808ul, 0x192b080819081919ul,
    0x192b080819082b08ul, 0x192b080819190819ul, 0x192b080819191908ul, 0x192b0808192b0808ul,
    0x192b08082b081908ul, 0x192b08082b190808ul, 0x192b081908080808ul, 0x192b08190808082bul,
    0x192b081908081919ul, 0x192b081908082b08ul, 0x192b081908190819ul, 0x192b081908191908ul,
    0x192b0819082b0808ul, 0x192b081919080819ul, 0x192b081919081908ul, 0x192b081919190808ul,
    0x192b08192b080808ul, 0x192b08192b192b19ul, 0x192b082b08081908ul, 0x192b082b08190808ul,
    0x192b082b19080808ul, 0x192b082b1919192bul, 0x192b082b2b2b0819ul, 0x192b190808080808ul,
    0x192b190808081919ul, 0x192b190808082b08ul, 0x192b190808190819ul, 0x192b190808191908ul,
    0x192b1908082b0808ul, 0x192b190819080819ul, 0x192b190819081908ul, 0x192b190819190808ul,
    0x192b19082b080808ul, 0x192b191908080819ul, 0x192b191908081908ul, 0x192b191908190808ul,
    0x192b191919080808ul, 0x192b191919082b2bul, 0x192b1919192b2b08ul, 0x192b19192b19082bul,
    0x192b192b08080808ul, 0x192b192b2b191908ul, 0x192b2b0808080819ul, 0x192b2b0808081908ul,
    0x192b2b0808190808ul, 0x192b2b08192b1919ul, 0x192b2b082b192b08ul, 0x192b2b1908080808ul,
    0x192b2b19082b2b2bul, 0x192b2b2b1908082bul, 0x192b2b2b2b2b0819ul, 0x2b08080808080808ul,
    0x2b0808080808082bul, 0x2b08080808081919ul, 0x2b08080808082b08ul, 0x2b08080808190819ul,
    0x2b08080808191908ul, 0x2b08080808192b19ul, 0x2b080808082b0808ul, 0x2b080808082b1919ul,
    0x2b08080819080819ul, 0x2b08080819081908ul, 0x2b08080819190808ul, 0x2b0808081919082bul,
    0x2b08080819191919ul, 0x2b08080819192b08ul, 0x2b080808192b0819ul, 0x2b0808082b080808ul,
    0x2b0808082b081919ul, 0x2b0808082b190819ul, 0x2b0808082b191908ul, 0x2b08081908080819ul,
    0x2b08081908081908ul, 0x2b08081908082b19ul, 0x2b08081908190808ul, 0x2b0808190819082bul,
    0x2b08081908191919ul, 0x2b08081908192b08ul, 0x2b080819082b0819ul, 0x2b080819082b1908ul,
    0x2b08081919080808ul, 0x2b0808191908082bul, 0x2b08081919081919ul, 0x2b08081919082b08ul,
    0x2b08081919190819ul, 0x2b08081919191908ul, 0x2b0808192b080819ul, 0x2b0808192b081908ul,
    0x2b0808192b190808ul, 0x2b0808192b2b2b19ul, 0x2b08082b08080808ul, 0x2b08082b08081919ul,
    0x2b08082b08082b2bul, 0x2b08082b08190819ul, 0x2b08082b08191908ul, 0x2b08082b19080819ul,
    0x2b08082b19081908ul, 0x2b08082b19190808ul, 0x2b08190808080819ul, 0x2b08190808081908ul,
    0x2b0819080808192bul, 0x2b08190808082b19ul, 0x2b08190808190808ul, 0x2b0819080819082bul,
    0x2b08190808191919ul, 0x2b08190808192b08ul, 0x2b081908082b0819ul, 0x2b08190819080808ul,
    0x2b0819081908082bul, 0x2b08190819081919ul, 0x2b08190819082b08ul, 0x2b08190819190819ul,
    0x2b08190819191908ul, 0x2b081908192b0808ul, 0x2b0819082b080819ul, 0x2b0819082b081908ul,
    0x2b0819082b190808ul, 0x2b08191908080808ul, 0x2b0819190808082bul, 0x2b08191908081919ul,
    0x2b08191908082b08ul, 0x2b08191908190819ul, 0x2b08191908191908ul, 0x2b081919082b0808ul,
    0x2b08191919080819ul, 0x2b08191919081908ul, 0x2b08191919190808ul, 0x2b0819192b080808ul,
    0x2b0819192b082b2bul, 0x2b08192b08080819ul, 0x2b08192b08081908ul, 0x2b08192b08190808ul,
    0x2b08192b082b2b19ul, 0x2b08192b19080808ul, 0x2b082b0808080808ul, 0x2b082b0808081919ul,
    0x2b082b0808190819ul, 0x2b082b0808191908ul, 0x2b082b0819080819ul, 0x2b082b0819081908ul,
    0x2b082b0819190808ul, 0x2b082b082b2b082bul, 0x2b082b1908080819ul, 0x2b082b1908081908ul,
    0x2b082b1919080808ul, 0x2b082b19192b1919ul, 0x2b082b2b082b082bul, 0x2b082b2b19192b08ul,
    0x2b082b2b19192b2bul, 0x2b082b2b2b08082bul, 0x2b082b2b2b2b082bul, 0x2b19080808080819ul,
    0x2b19080808081908ul, 0x2b19080808082b19ul, 0x2b19080808190808ul, 0x2b1908080819082bul,
    0x2b19080808191919ul, 0x2b19080808192b08ul, 0x2b190808082b1908ul, 0x2b19080819080808ul,
    0x2b1908081908082bul, 0x2b19080819081919ul, 0x2b19080819082b08ul, 0x2b19080819190819ul,
    0x2b19080819191908ul, 0x2b190808192b0808ul, 0x2b1908082b080819ul, 0x2b1908082b081908ul,
    0x2b1908082b190808ul, 0x2b19081908080808ul, 0x2b19081908081919ul, 0x2b19081908190819ul,
    0x2b19081908191908ul, 0x2b19081919080819ul, 0x2b19081919081908ul, 0x2b19081919190808ul,
    0x2b19081919192b2bul, 0x2b19082b08080819ul, 0x2b19082b08081908ul, 0x2b19082b08190808ul,
    0x2b19082b19080808ul, 0x2b19082b2b2b192bul, 0x2b19190808080808ul, 0x2b1919080808082bul,
    0x2b19190808081919ul, 0x2b19190808082b08ul, 0x2b19190808190819ul, 0x2b19190808191908ul,
    0x2b191908082b0808ul, 0x2b19190819080819ul, 0x2b19190819081908ul, 0x2b19190819190808ul,
    0x2b1919082b080808ul, 0x2b1919082b19192bul, 0x2b19191908080819ul, 0x2b19191908081908ul,
    0x2b19191908190808ul, 0x2b19191919080808ul, 0x2b1919192b192b08ul, 0x2b1919192b2b0819ul,
    0x2b19192b08080808ul, 0x2b19192b1908192bul, 0x2b19192b192b1908ul, 0x2b192b0808080819ul,
    0x2b192b0808081908ul, 0x2b192b0808190808ul, 0x2b192b08082b192bul, 0x2b192b0819080808ul,
    0x2b192b082b2b2b19ul, 0x2b192b1908080808ul, 0x2b192b1919082b19ul, 0x2b192b191919082bul,
    0x2b192b2b2b190808ul, 0x2b2b080808080808ul, 0x2b2b080808081919ul, 0x2b2b080808082b2bul,
    0x2b2b080808191908ul, 0x2b2b0808082b082bul, 0x2b2b0808082b2b2bul, 0x2b2b080819080819ul,
    0x2b2b080819081908ul, 0x2b2b080819190808ul, 0x2b2b08082b2b082bul, 0x2b2b08082b2b2b2bul,
    0x2b2b081919080808ul, 0x2b2b0819192b1919ul, 0x2b2b082b0808082bul, 0x2b2b082b08082b2bul,
    0x2b2b082b082b082bul, 0x2b2b082b082b2b08ul, 0x2b2b082b082b2b2bul, 0x2b2b082b2b08082bul,
    0x2b2b082b2b082b08ul, 0x2b2b082b2b082b2bul, 0x2b2b082b2b2b2b08ul, 0x2b2b190808080819ul,
    0x2b2b190808081908ul, 0x2b2b190808190808ul, 0x2b2b190819080808ul, 0x2b2b19082b082b19ul,
    0x2b2b19082b2b1908ul, 0x2b2b191908080808ul, 0x2b2b191908192b19ul, 0x2b2b192b19190819ul,
    0x2b2b2b0808082b2bul, 0x2b2b2b08082b2b08ul, 0x2b2b2b082b2b082bul, 0x2b2b2b1919191908ul,
    0x2b2b2b192b08192bul, 0x2b2b2b2b08082b08ul, 0x2b2b2b2b08082b2bul, 0x2b2b2b2b082b0808ul,
    0x2b2b2b2b082b082bul, 0x2b2b2b2b082b2b08ul, 0x2b2b2b2b2b082b08ul, 0x2b2b2b2b2b2b2b2bul,
};

inline float gguf_e8m0_to_fp32_half(uchar x) {
    uint bits = (x < 2u) ? (0x00200000u << x) : (uint(x - 1u) << 23u);
    return as_type<float>(bits);
}

inline float gguf_e8m0_to_fp32(uchar x) {
    if (x == 0u) return as_type<float>(0x00400000u);
    if (x == 255u) return 0.0f;
    return as_type<float>(uint(x) << 23u);
}

inline float gguf_ue4m3_to_fp32(uchar x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    int exp = int((x >> 3u) & 0xFu);
    float man = float(x & 0x7u);
    float raw = (exp == 0)
        ? (man * (1.0f / 512.0f))
        : ((1.0f + man * 0.125f) * exp2(float(exp - 7)));
    return raw * 0.5f;
}

inline float gguf_f8_e4m3_to_fp32(uchar x) {
    uint sign = (uint(x) >> 7u) & 1u;
    uint exp  = (uint(x) >> 3u) & 0xFu;
    uint man  = uint(x) & 0x7u;
    if (exp == 15u && man == 7u) return 0.0f;
    if (exp == 0u) {
        float mag = float(man) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    uint bits = (sign << 31u) | ((exp + 120u) << 23u) | (man << 20u);
    return as_type<float>(bits);
}

inline float gguf_load_f16_unaligned(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

inline uint gguf_row_bytes(uint in_dim, uint gtype) {
    if (gtype == 100u) return in_dim * 4u;               // F32
    if (gtype == 1u || gtype == 30u) return in_dim * 2u; // F16 / BF16
    if (gtype == 2u)  return (in_dim >> 5) * 18u;        // Q4_0
    if (gtype == 6u)  return (in_dim >> 5) * 22u;        // Q5_0
    if (gtype == 8u)  return (in_dim >> 5) * 34u;        // Q8_0
    if (gtype == 10u) return (in_dim >> 8) * 84u;        // Q2_K
    if (gtype == 11u) return (in_dim >> 8) * 110u;       // Q3_K
    if (gtype == 12u) return (in_dim >> 8) * 144u;       // Q4_K
    if (gtype == 13u) return (in_dim >> 8) * 176u;       // Q5_K
    if (gtype == 14u) return (in_dim >> 8) * 210u;       // Q6_K
    if (gtype == 16u) return (in_dim >> 8) * 66u;        // IQ2_XXS
    if (gtype == 17u) return (in_dim >> 8) * 74u;        // IQ2_XS
    if (gtype == 18u) return (in_dim >> 8) * 98u;        // IQ3_XXS
    if (gtype == 20u) return (in_dim >> 5) * 18u;        // IQ4_NL
    if (gtype == 21u) return (in_dim >> 8) * 110u;       // IQ3_S
    if (gtype == 22u) return (in_dim >> 8) * 82u;        // IQ2_S
    if (gtype == 23u) return (in_dim >> 8) * 136u;       // IQ4_XS
    if (gtype == 39u) return (in_dim >> 5) * 17u;        // MXFP4
    if (gtype == 40u) return (in_dim >> 6) * 36u;        // NVFP4
    if (gtype == 43u) return in_dim;                     // F8_E4M3
    if (gtype == 44u) return (in_dim >> 5) * 33u;        // MXFP8
    return in_dim * 2u;
}

inline void get_scale_min_k4(uint j, const device uchar* q, thread uchar& sc, thread uchar& m) {
    if (j < 4u) {
        sc = q[j] & 63u;
        m  = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6u) << 4u);
        m  = (q[j + 4u] >> 4u)  | ((q[j]      >> 6u) << 4u);
    }
}

// Unified Exact Dequantization of 1 element at index `k` from a GGUF quantized row!
inline float gguf_dequant_elem(const device uchar* row, uint k, uint gtype) {
    if (gtype == 100u) {
        return ((const device float*)row)[k];
    } else if (gtype == 1u) {
        return float(((const device half*)row)[k]);
    } else if (gtype == 30u) {
        ushort bits = ((const device ushort*)row)[k];
        return as_type<float>(uint(bits) << 16u);
    } else if (gtype == 2u) {
        // Q4_0: 32 weights = 2B f16 d + 16B qs (lo=0..15, hi=16..31)
        const device uchar* blk = row + (k >> 5) * 18u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k & 31u;
        uchar b = blk[2u + (r & 15u)];
        int q = (r < 16u) ? int(b & 0xFu) : int(b >> 4u);
        return float(q - 8) * d;
    } else if (gtype == 6u) {
        // Q5_0: 32 weights = 2B f16 d + 4B u32 qh + 16B qs
        const device uchar* blk = row + (k >> 5) * 22u;
        float d = gguf_load_f16_unaligned(blk);
        uint qh = uint(blk[2]) | (uint(blk[3]) << 8u) | (uint(blk[4]) << 16u) | (uint(blk[5]) << 24u);
        uint r  = k & 31u;
        uint j  = r & 15u;
        uchar b = blk[6u + j];
        uint lo = (r < 16u) ? uint(b & 0xFu) : uint(b >> 4u);
        uint hi = (r < 16u) ? (((qh >> j) << 4u) & 0x10u) : ((qh >> (j + 12u)) & 0x10u);
        return float(int(lo | hi) - 16) * d;
    } else if (gtype == 8u) {
        // Q8_0: 32 weights = 2B f16 d + 32B int8 qs
        const device uchar* blk = row + (k >> 5) * 34u;
        float d = gguf_load_f16_unaligned(blk);
        int8_t q = int8_t(blk[2u + (k & 31u)]);
        return float(q) * d;
    } else if (gtype == 12u) {
        // Q4_K: 256 weights = 2B d + 2B dmin + 12B scales + 128B qs
        const device uchar* blk = row + (k >> 8) * 144u;
        float d    = gguf_load_f16_unaligned(blk);
        float dmin = gguf_load_f16_unaligned(blk + 2u);
        uint r     = k & 255u;
        uint chunk = r >> 6;         // 0..3 (64 weights each)
        uint in64  = r & 63u;
        uint sb    = chunk * 2u + (in64 >> 5); // 0..7
        uchar sc, mn;
        get_scale_min_k4(sb, blk + 4u, sc, mn);
        uchar qb = blk[16u + chunk * 32u + (in64 & 31u)];
        uint q = (in64 < 32u) ? (qb & 0xFu) : (qb >> 4u);
        return (d * float(sc)) * float(q) - (dmin * float(mn));
    } else if (gtype == 13u) {
        // Q5_K: 256 weights = 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
        const device uchar* blk = row + (k >> 8) * 176u;
        float d    = gguf_load_f16_unaligned(blk);
        float dmin = gguf_load_f16_unaligned(blk + 2u);
        uint r     = k & 255u;
        uint chunk = r >> 6;
        uint in64  = r & 63u;
        uint l     = in64 & 31u;
        uint sb    = chunk * 2u + (in64 >> 5);
        uchar sc, mn;
        get_scale_min_k4(sb, blk + 4u, sc, mn);
        uchar qb = blk[48u + chunk * 32u + l];
        uint q = (in64 < 32u) ? (qb & 0xFu) : (qb >> 4u);
        if ((blk[16u + l] & (1u << sb)) != 0u) q += 16u;
        return (d * float(sc)) * float(q) - (dmin * float(mn));
    } else if (gtype == 14u) {
        // Q6_K: 256 weights = 128B ql + 64B qh + 16B int8 scales + 2B d
        const device uchar* blk = row + (k >> 8) * 210u;
        float d = gguf_load_f16_unaligned(blk + 208u);
        uint r     = k & 255u;
        uint half_i = r >> 7;        // 0 or 1
        uint in128  = r & 127u;
        uint q_grp  = in128 >> 5;    // 0, 1, 2, 3
        uint l      = in128 & 31u;
        uint is     = l >> 4;        // 0 or 1
        const device uchar* ql = blk + half_i * 64u;
        const device uchar* qh = blk + 128u + half_i * 32u;
        const device int8_t* sc = (const device int8_t*)(blk + 192u + half_i * 8u);
        uint ql_v = ((q_grp & 1u) == 0u) ? ql[l] : ql[l + 32u];
        uint lo4  = (q_grp < 2u) ? (ql_v & 0xFu) : (ql_v >> 4u);
        uint hi2  = (qh[l] >> (q_grp * 2u)) & 3u;
        int q     = int(lo4 | (hi2 << 4u)) - 32;
        float s   = d * float(sc[is + q_grp * 2u]);
        return s * float(q);
    } else if (gtype == 16u) {
        // IQ2_XXS: 256 weights = 2B f16 d + 8 * 8B (4B grid idx + 4B 4x7b signs + 4b scale)
        const device uchar* blk = row + (k >> 8) * 66u;
        float d = gguf_load_f16_unaligned(blk);
        uint r    = k & 255u;
        uint ib32 = r >> 5;
        uint in32 = r & 31u;
        uint l    = in32 >> 3;
        uint j    = in32 & 7u;
        const device uchar* p = blk + 2u + ib32 * 8u;
        uint aux1 = uint(p[4u]) | (uint(p[5u]) << 8u) | (uint(p[6u]) << 16u) | (uint(p[7u]) << 24u);
        float db  = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
        ulong grid = IQ2XXS_GRID[p[l]];
        uchar signs = KSIGNS_IQ2XS[(aux1 >> (7u * l)) & 127u];
        float gv = float((grid >> (8u * j)) & 0xFFul);
        return ((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv);
    } else if (gtype == 17u) {
        // IQ2_XS: 256 weights = 2B f16 d + 64B qs (32xu16) + 8B scales
        const device uchar* blk = row + (k >> 8) * 74u;
        float d = gguf_load_f16_unaligned(blk);
        uint r    = k & 255u;
        uint ib32 = r >> 5;
        uint in32 = r & 31u;
        uint l    = in32 >> 3;
        uint j    = in32 & 7u;
        uchar sc  = blk[66u + ib32];
        uint sc4  = (l < 2u) ? uint(sc & 0xFu) : uint(sc >> 4u);
        float db  = d * (0.5f + float(sc4)) * 0.25f;
        uint qoff = 2u + 2u * (4u * ib32 + l);
        uint q16  = uint(blk[qoff]) | (uint(blk[qoff + 1u]) << 8u);
        ulong grid = IQ2XS_GRID[q16 & 511u];
        uchar signs = KSIGNS_IQ2XS[q16 >> 9u];
        float gv   = float((grid >> (8u * j)) & 0xFFul);
        return ((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv);
    } else if (gtype == 18u) {
        // IQ3_XXS: 256 weights = 2B f16 d + 64B qs + 32B scales_and_signs
        const device uchar* blk = row + (k >> 8) * 98u;
        float d = gguf_load_f16_unaligned(blk);
        uint r    = k & 255u;
        uint ib32 = r >> 5;
        uint in32 = r & 31u;
        uint l    = in32 >> 3;
        uint j    = in32 & 7u;
        const device uchar* p = blk + 66u + ib32 * 4u;
        uint aux32 = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
        float db   = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
        uchar signs = KSIGNS_IQ2XS[(aux32 >> (7u * l)) & 127u];
        uint grid   = IQ3XXS_GRID[blk[2u + ib32 * 8u + 2u * l + (j >> 2)]];
        float gv    = float((grid >> (8u * (j & 3u))) & 0xFFu);
        return ((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv);
    } else if (gtype == 21u) {
        // IQ3_S: 256 weights = 2B f16 d + 64B qs + 8B qh + 32B signs + 4B scales
        const device uchar* blk = row + (k >> 8) * 110u;
        float d = gguf_load_f16_unaligned(blk);
        uint r    = k & 255u;
        uint ib32 = r >> 5;
        uint in32 = r & 31u;
        uint l    = in32 >> 3;
        uint j    = in32 & 7u;
        uchar sc_b = blk[106u + (ib32 >> 1)];
        uint sc4   = ((ib32 & 1u) == 0u) ? uint(sc_b & 0xFu) : uint(sc_b >> 4u);
        float db   = d * float(1u + 2u * sc4);
        uint sub   = j >> 2;
        uint qh_b  = uint(blk[66u + ib32]);
        uint idx   = uint(blk[2u + ib32 * 8u + 2u * l + sub]) | ((qh_b << (8u - 2u * l - sub)) & 256u);
        uint grid  = IQ3S_GRID[idx];
        uchar signs = blk[74u + ib32 * 4u + l];
        float gv    = float((grid >> (8u * (j & 3u))) & 0xFFu);
        return ((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv);
    } else if (gtype == 22u) {
        // IQ2_S: 256 weights = 2B f16 d + 32B qs + 32B signs + 8B qh + 8B scales
        const device uchar* blk = row + (k >> 8) * 82u;
        float d = gguf_load_f16_unaligned(blk);
        uint r    = k & 255u;
        uint ib32 = r >> 5;
        uint in32 = r & 31u;
        uint l    = in32 >> 3;
        uint j    = in32 & 7u;
        uchar sc_b = blk[74u + ib32];
        uint sc4   = (l < 2u) ? uint(sc_b & 0xFu) : uint(sc_b >> 4u);
        float db   = d * (0.5f + float(sc4)) * 0.25f;
        uint idx   = uint(blk[2u + ib32 * 4u + l]) | ((uint(blk[66u + ib32]) << (8u - 2u * l)) & 0x300u);
        ulong grid = IQ2S_GRID[idx];
        uchar signs = blk[34u + ib32 * 4u + l];
        float gv    = float((grid >> (8u * j)) & 0xFFul);
        return ((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv);
    } else if (gtype == 20u) {
        // IQ4_NL: 32 weights = 2B f16 d + 16B qs (lo=0..15, hi=16..31)
        const device uchar* blk = row + (k >> 5) * 18u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k & 31u;
        uchar qb = blk[2u + (r & 15u)];
        uint idx = (r < 16u) ? (qb & 0xFu) : (qb >> 4u);
        return d * float(KVALUES_IQ4NL[idx]);
    } else if (gtype == 39u) {
        // MXFP4: 32 weights = 1B E8M0 e + 16B qs (lo=0..15, hi=16..31)
        const device uchar* blk = row + (k >> 5) * 17u;
        float d = gguf_e8m0_to_fp32_half(blk[0]);
        uint r = k & 31u;
        uchar qb = blk[1u + (r & 15u)];
        uint idx = (r < 16u) ? (qb & 0xFu) : (qb >> 4u);
        return d * float(KVALUES_MXFP4[idx]);
    } else if (gtype == 40u) {
        // NVFP4: 64 weights = 4B UE4M3 scales + 32B qs (4 sub-blocks of 16)
        const device uchar* blk = row + (k >> 6) * 36u;
        uint r = k & 63u;
        uint s = r >> 4;
        uint j = r & 15u;
        float d = gguf_ue4m3_to_fp32(blk[s]);
        uchar qb = blk[4u + s * 8u + (j & 7u)];
        uint idx = (j < 8u) ? (qb & 0xFu) : (qb >> 4u);
        return d * float(KVALUES_MXFP4[idx]);
    } else if (gtype == 43u) {
        // Scalar OCP FP8 E4M3FN
        return gguf_f8_e4m3_to_fp32(row[k]);
    } else if (gtype == 44u) {
        // OCP MXFP8: 32 weights = 1B E8M0 e + 32B FP8 E4M3FN qs
        const device uchar* blk = row + (k >> 5) * 33u;
        float d = gguf_e8m0_to_fp32(blk[0]);
        return d * gguf_f8_e4m3_to_fp32(blk[1u + (k & 31u)]);
    } else if (gtype == 23u) {
        // IQ4_XS: 256 weights = 2B d + 2B scales_h + 4B scales_l + 128B qs
        const device uchar* blk = row + (k >> 8) * 136u;
        float d = gguf_load_f16_unaligned(blk);
        ushort sh = ushort(blk[2u]) | (ushort(blk[3u]) << 8u);
        uint r  = k & 255u;
        uint ib = r >> 5; // 0..7
        uint l  = r & 31u;
        uint sl = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu;
        uint ls = sl | (((uint(sh) >> (2u * ib)) & 3u) << 4u);
        float dl = d * (float(ls) - 32.0f);
        uchar qb = blk[8u + ib * 16u + (l & 15u)];
        uint idx = (l < 16u) ? (qb & 0xFu) : (qb >> 4u);
        return dl * float(KVALUES_IQ4NL[idx]);
    } else if (gtype == 10u) {
        // Q2_K: 256 weights = 16B scales + 64B qs + 2B f16 d + 2B f16 dmin
        const device uchar* blk = row + (k >> 8) * 84u;
        float d    = gguf_load_f16_unaligned(blk + 80u);
        float dmin = gguf_load_f16_unaligned(blk + 82u);
        uint r      = k & 255u;
        uint half_i = r >> 7;
        uint in128  = r & 127u;
        uint j      = in128 >> 5;
        uint in32   = in128 & 31u;
        uint is     = (half_i << 3) + (j << 1) + (in32 >> 4);
        uchar sc    = blk[is];
        uint q      = (blk[16u + (half_i << 5) + in32] >> (j << 1)) & 3u;
        return (d * float(sc & 0xFu)) * float(q) - (dmin * float(sc >> 4u));
    } else if (gtype == 11u) {
        // Q3_K: 256 weights = 32B hmask + 64B qs + 12B scales + 2B d
        const device uchar* blk = row + (k >> 8) * 110u;
        float d = gguf_load_f16_unaligned(blk + 108u);
        uint r  = k & 255u;
        uint sb = r >> 4; // 0..15 (16 sub-blocks of 16 weights)
        // Unpack 6-bit scale `sb` from 12 bytes at `blk + 96`
        const device uchar* scb = blk + 96u;
        uint lo4 = (sb < 8u) ? (scb[sb] & 0xFu) : (scb[sb - 8u] >> 4u);
        uint hi2 = (scb[8u + (sb & 3u)] >> (2u * (sb >> 2))) & 3u;
        int sc_i = int(lo4 | (hi2 << 4u)) - 32;
        uint half_i = r >> 7;
        uint in128  = r & 127u;
        uint grp    = in128 >> 5; // 0..3
        uint l      = in128 & 31u;
        uint q2     = (blk[32u + half_i * 32u + l] >> (grp * 2u)) & 3u;
        uint hm_bit = blk[l] & (1u << (half_i * 4u + grp));
        int q       = int(q2) - ((hm_bit != 0u) ? 0 : 4);
        return d * float(sc_i) * float(q);
    }
    return 0.0f;
}

// GGUF Embedding Lookup (single token and batched!)
struct EmbedGgufArgs {
    uint  token_id;
    uint  hidden_size;
    uint  gguf_type;
    float embed_scale;
};

kernel void embed_gguf(
    const device uchar* w     [[buffer(0)]],
    device float*       out   [[buffer(1)]],
    constant EmbedGgufArgs& a [[buffer(2)]],
    uint i                    [[thread_position_in_grid]]
) {
    if (i >= a.hidden_size) return;
    uint rb = gguf_row_bytes(a.hidden_size, a.gguf_type);
    const device uchar* row = w + ulong(a.token_id) * ulong(rb);
    out[i] = gguf_dequant_elem(row, i, a.gguf_type) * a.embed_scale;
}

struct EmbedGgufBatchArgs {
    uint  batch;
    uint  hidden_size;
    uint  gguf_type;
    float embed_scale;
};

kernel void embed_batch_gguf(
    const device uchar* w     [[buffer(0)]],
    const device uint*  toks  [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant EmbedGgufBatchArgs& a [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint b = gid.y;
    if (i >= a.hidden_size || b >= a.batch) return;
    uint tok = toks[b];
    uint rb = gguf_row_bytes(a.hidden_size, a.gguf_type);
    const device uchar* row = w + ulong(tok) * ulong(rb);
    out[ulong(b) * ulong(a.hidden_size) + i] = gguf_dequant_elem(row, i, a.gguf_type) * a.embed_scale;
}

// ============================================================================
// High-Bandwidth Vectorized GGUF Helpers (`Q4_K`, `Q6_K`, `Q8_0`)
// Shared by `qmv_gguf`, `qmv_gguf_gated_ffn_fused`, and `qmv_gguf_qkv_fused`!
// ============================================================================

inline void gguf_extract_q4k_scales(uint s0, uint s1, uint s2, uint ch,
                                    thread float& sc0, thread float& m0,
                                    thread float& sc1, thread float& m1) {
    if (ch < 2u) {
        uint sh = ch << 4;
        sc0 = float((s0 >> sh) & 63u);
        sc1 = float((s0 >> (sh + 8u)) & 63u);
        m0  = float((s1 >> sh) & 63u);
        m1  = float((s1 >> (sh + 8u)) & 63u);
    } else {
        uint sh = (ch - 2u) << 4;
        uint b_lo = (s2 >> sh) & 0xFFu;
        uint b_hi = (s2 >> (sh + 8u)) & 0xFFu;
        sc0 = float((b_lo & 0xFu) | (((s0 >> (sh + 6u)) & 3u) << 4u));
        m0  = float((b_lo >> 4u)  | (((s1 >> (sh + 6u)) & 3u) << 4u));
        sc1 = float((b_hi & 0xFu) | (((s0 >> (sh + 14u)) & 3u) << 4u));
        m1  = float((b_hi >> 4u)  | (((s1 >> (sh + 14u)) & 3u) << 4u));
    }
}

inline void gguf_q4k_dot_word(uint qw, float4 xl, float4 xh,
                              thread float& d_lo, thread float& d_hi) {
    float4 ql = float4(float(qw & 0xFu),
                       float((qw >>  8u) & 0xFu),
                       float((qw >> 16u) & 0xFu),
                       float((qw >> 24u) & 0xFu));
    float4 qh = float4(float((qw >>  4u) & 0xFu),
                       float((qw >> 12u) & 0xFu),
                       float((qw >> 20u) & 0xFu),
                       float((qw >> 28u) & 0xFu));
    d_lo += dot(ql, xl);
    d_hi += dot(qh, xh);
}

inline float gguf_q4k_block_half(const device uchar* bptr, uint iq, uint ch,
                                 float4 xl0, float4 xl1, float4 xh0, float4 xh1,
                                 float sum_xl, float sum_xh) {
    uint dd = *(const device uint*)bptr;
    float d  = float(as_type<half>(ushort(dd & 0xFFFFu)));
    float dm = float(as_type<half>(ushort(dd >> 16u)));
    uint s0 = *(const device uint*)(bptr + 4u);
    uint s1 = *(const device uint*)(bptr + 8u);
    uint s2 = *(const device uint*)(bptr + 12u);
    float sc0, m0, sc1, m1;
    gguf_extract_q4k_scales(s0, s1, s2, ch, sc0, m0, sc1, m1);
    uint2 qv = *(const device uint2*)(bptr + 16u + (iq << 3));
    float d_lo = 0.0f, d_hi = 0.0f;
    gguf_q4k_dot_word(qv.x, xl0, xh0, d_lo, d_hi);
    gguf_q4k_dot_word(qv.y, xl1, xh1, d_lo, d_hi);
    return fma(d, fma(sc0, d_lo, sc1 * d_hi), -dm * fma(m0, sum_xl, m1 * sum_xh));
}

inline void gguf_q5k_dot_word(uint qw, uint hw, uint ml, uint mh, float4 xl, float4 xh,
                              thread float& d_lo, thread float& d_hi) {
    float4 ql = float4(
        float((qw & 0xFu)         + (((hw         & ml) != 0u) ? 16u : 0u)),
        float(((qw >>  8u) & 0xFu) + ((((hw >>  8u) & ml) != 0u) ? 16u : 0u)),
        float(((qw >> 16u) & 0xFu) + ((((hw >> 16u) & ml) != 0u) ? 16u : 0u)),
        float(((qw >> 24u) & 0xFu) + ((((hw >> 24u) & ml) != 0u) ? 16u : 0u))
    );
    float4 qh = float4(
        float(((qw >>  4u) & 0xFu) + (((hw         & mh) != 0u) ? 16u : 0u)),
        float(((qw >> 12u) & 0xFu) + ((((hw >>  8u) & mh) != 0u) ? 16u : 0u)),
        float(((qw >> 20u) & 0xFu) + ((((hw >> 16u) & mh) != 0u) ? 16u : 0u)),
        float(((qw >> 28u) & 0xFu) + ((((hw >> 24u) & mh) != 0u) ? 16u : 0u))
    );
    d_lo += dot(ql, xl);
    d_hi += dot(qh, xh);
}

inline float gguf_q5k_block_half(const device uchar* bptr, uint iq, uint ch, uint l0,
                                 float4 xl0, float4 xl1, float4 xh0, float4 xh1,
                                 float sum_xl, float sum_xh) {
    uint dd = *(const device uint*)bptr;
    float d  = float(as_type<half>(ushort(dd & 0xFFFFu)));
    float dm = float(as_type<half>(ushort(dd >> 16u)));
    uint s0 = *(const device uint*)(bptr + 4u);
    uint s1 = *(const device uint*)(bptr + 8u);
    uint s2 = *(const device uint*)(bptr + 12u);
    float sc0, m0, sc1, m1;
    gguf_extract_q4k_scales(s0, s1, s2, ch, sc0, m0, sc1, m1);
    uint2 hv = *(const device uint2*)(bptr + 16u + l0);
    uint2 qv = *(const device uint2*)(bptr + 48u + (iq << 3));
    uint ml = 1u << (ch << 1);
    uint mh = ml << 1;
    float d_lo = 0.0f, d_hi = 0.0f;
    gguf_q5k_dot_word(qv.x, hv.x, ml, mh, xl0, xh0, d_lo, d_hi);
    gguf_q5k_dot_word(qv.y, hv.y, ml, mh, xl1, xh1, d_lo, d_hi);
    return fma(d, fma(sc0, d_lo, sc1 * d_hi), -dm * fma(m0, sum_xl, m1 * sum_xh));
}

inline float gguf_q6k_block_quad(const device uchar* bptr, uint hi, uint l0, uint is,
                                 float4 x0, float4 x1, float4 x2, float4 x3) {
    float d = float(*(const device half*)(bptr + 208u));
    ushort2 ql0s = *(const device ushort2*)(bptr + hi * 64u + l0);
    ushort2 ql1s = *(const device ushort2*)(bptr + hi * 64u + 32u + l0);
    ushort2 qhs  = *(const device ushort2*)(bptr + 128u + hi * 32u + l0);
    uint ql0 = uint(ql0s.x) | (uint(ql0s.y) << 16u);
    uint ql1 = uint(ql1s.x) | (uint(ql1s.y) << 16u);
    uint qh  = uint(qhs.x)  | (uint(qhs.y)  << 16u);
    const device int8_t* sc = (const device int8_t*)(bptr + 192u + hi * 8u);

    float4 q1 = float4(
        float(int(((ql0 >>  0u) & 0xFu) | (((qh >>  0u) & 3u) << 4u)) - 32),
        float(int(((ql0 >>  8u) & 0xFu) | (((qh >>  8u) & 3u) << 4u)) - 32),
        float(int(((ql0 >> 16u) & 0xFu) | (((qh >> 16u) & 3u) << 4u)) - 32),
        float(int(((ql0 >> 24u) & 0xFu) | (((qh >> 24u) & 3u) << 4u)) - 32)
    );
    float4 q2 = float4(
        float(int(((ql1 >>  0u) & 0xFu) | (((qh >>  2u) & 3u) << 4u)) - 32),
        float(int(((ql1 >>  8u) & 0xFu) | (((qh >> 10u) & 3u) << 4u)) - 32),
        float(int(((ql1 >> 16u) & 0xFu) | (((qh >> 18u) & 3u) << 4u)) - 32),
        float(int(((ql1 >> 24u) & 0xFu) | (((qh >> 26u) & 3u) << 4u)) - 32)
    );
    float4 q3 = float4(
        float(int(((ql0 >>  4u) & 0xFu) | (((qh >>  4u) & 3u) << 4u)) - 32),
        float(int(((ql0 >> 12u) & 0xFu) | (((qh >> 12u) & 3u) << 4u)) - 32),
        float(int(((ql0 >> 20u) & 0xFu) | (((qh >> 20u) & 3u) << 4u)) - 32),
        float(int(((ql0 >> 28u) & 0xFu) | (((qh >> 28u) & 3u) << 4u)) - 32)
    );
    float4 q4 = float4(
        float(int(((ql1 >>  4u) & 0xFu) | (((qh >>  6u) & 3u) << 4u)) - 32),
        float(int(((ql1 >> 12u) & 0xFu) | (((qh >> 14u) & 3u) << 4u)) - 32),
        float(int(((ql1 >> 20u) & 0xFu) | (((qh >> 22u) & 3u) << 4u)) - 32),
        float(int(((ql1 >> 28u) & 0xFu) | (((qh >> 30u) & 3u) << 4u)) - 32)
    );
    return d * (float(sc[is + 0u]) * dot(q1, x0)
              + float(sc[is + 2u]) * dot(q2, x1)
              + float(sc[is + 4u]) * dot(q3, x2)
              + float(sc[is + 6u]) * dot(q4, x3));
}

inline void gguf_dot_2rows(
    const device uchar* wr0,
    const device uchar* wr1,
    bool has_r1,
    const device float* x,
    uint in_dim,
    uint gtype,
    uint lane,
    thread float& acc0,
    thread float& acc1
) {
    acc0 = 0.0f;
    acc1 = 0.0f;
    if (gtype == 12u) {
        // High-bandwidth Q4_K: 16 lanes/superblock (2 superblocks in parallel!), uint2 64-bit loads + float4 x + algebraic factoring!
        uint n_sb = in_dim >> 8;
        uint ib = lane >> 4;
        uint iq = lane & 15u;
        uint ch = iq >> 2;
        uint l0 = (iq & 3u) << 3;
        for (uint b = ib; b < n_sb; b += 2u) {
            uint kb = (b << 8) + (ch << 6) + l0;
            float4 xl0 = *(const device float4*)(x + kb);
            float4 xl1 = *(const device float4*)(x + kb + 4u);
            float4 xh0 = *(const device float4*)(x + kb + 32u);
            float4 xh1 = *(const device float4*)(x + kb + 36u);
            float4 sl  = xl0 + xl1;
            float4 sh  = xh0 + xh1;
            float sum_xl = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xh = (sh.x + sh.y) + (sh.z + sh.w);
            acc0 += gguf_q4k_block_half(wr0 + b * 144u, iq, ch, xl0, xl1, xh0, xh1, sum_xl, sum_xh);
            if (has_r1) {
                acc1 += gguf_q4k_block_half(wr1 + b * 144u, iq, ch, xl0, xl1, xh0, xh1, sum_xl, sum_xh);
            }
        }
    } else if (gtype == 13u) {
        // High-bandwidth Q5_K: 16 lanes/superblock (2 superblocks in parallel!), uint2 64-bit loads + float4 x + algebraic factoring!
        uint n_sb = in_dim >> 8;
        uint ib = lane >> 4;
        uint iq = lane & 15u;
        uint ch = iq >> 2;
        uint l0 = (iq & 3u) << 3;
        for (uint b = ib; b < n_sb; b += 2u) {
            uint kb = (b << 8) + (ch << 6) + l0;
            float4 xl0 = *(const device float4*)(x + kb);
            float4 xl1 = *(const device float4*)(x + kb + 4u);
            float4 xh0 = *(const device float4*)(x + kb + 32u);
            float4 xh1 = *(const device float4*)(x + kb + 36u);
            float4 sl  = xl0 + xl1;
            float4 sh  = xh0 + xh1;
            float sum_xl = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xh = (sh.x + sh.y) + (sh.z + sh.w);
            acc0 += gguf_q5k_block_half(wr0 + b * 176u, iq, ch, l0, xl0, xl1, xh0, xh1, sum_xl, sum_xh);
            if (has_r1) {
                acc1 += gguf_q5k_block_half(wr1 + b * 176u, iq, ch, l0, xl0, xl1, xh0, xh1, sum_xl, sum_xh);
            }
        }
    } else if (gtype == 14u) {
        // High-bandwidth Q6_K: 16 lanes/superblock (2 superblocks in parallel!), ushort2 32-bit loads + float4 x + factored scales!
        uint n_sb = in_dim >> 8;
        uint ib = lane >> 4;
        uint iq = lane & 15u;
        uint hi = iq >> 3;
        uint l0 = (iq & 7u) << 2;
        uint is = (iq & 7u) >> 2;
        for (uint b = ib; b < n_sb; b += 2u) {
            uint kb = (b << 8) + (hi << 7) + l0;
            float4 x0 = *(const device float4*)(x + kb +  0u);
            float4 x1 = *(const device float4*)(x + kb + 32u);
            float4 x2 = *(const device float4*)(x + kb + 64u);
            float4 x3 = *(const device float4*)(x + kb + 96u);
            acc0 += gguf_q6k_block_quad(wr0 + b * 210u, hi, l0, is, x0, x1, x2, x3);
            if (has_r1) {
                acc1 += gguf_q6k_block_quad(wr1 + b * 210u, hi, l0, is, x0, x1, x2, x3);
            }
        }
    } else if (gtype == 8u) {
        // High-bandwidth Q8_0: 8 lanes/block (4 blocks in parallel!), ushort2 32-bit loads + float4 x!
        uint n_b = in_dim >> 5;
        uint ib = lane >> 3;
        uint l0 = (lane & 7u) << 2;
        for (uint b = ib; b < n_b; b += 4u) {
            float4 xv = *(const device float4*)(x + (b << 5) + l0);
            const device uchar* b0 = wr0 + b * 34u;
            float d0 = float(*(const device half*)b0);
            ushort2 q0s = *(const device ushort2*)(b0 + 2u + l0);
            uint q0 = uint(q0s.x) | (uint(q0s.y) << 16u);
            float4 w0 = float4(float(int8_t(q0 & 0xFFu)), float(int8_t((q0 >> 8u) & 0xFFu)),
                               float(int8_t((q0 >> 16u) & 0xFFu)), float(int8_t((q0 >> 24u) & 0xFFu)));
            acc0 += d0 * dot(w0, xv);
            if (has_r1) {
                const device uchar* b1 = wr1 + b * 34u;
                float d1 = float(*(const device half*)b1);
                ushort2 q1s = *(const device ushort2*)(b1 + 2u + l0);
                uint q1 = uint(q1s.x) | (uint(q1s.y) << 16u);
                float4 w1 = float4(float(int8_t(q1 & 0xFFu)), float(int8_t((q1 >> 8u) & 0xFFu)),
                                   float(int8_t((q1 >> 16u) & 0xFFu)), float(int8_t((q1 >> 24u) & 0xFFu)));
                acc1 += d1 * dot(w1, xv);
            }
        }
    } else if (gtype == 16u) {
        // High-bandwidth IQ2_XXS: 32 lanes/superblock (each lane owns 1 8-weight sub-vector!), 0 wasted lookups!
        uint n_sb = in_dim >> 8;
        uint ib32 = lane >> 2;
        uint l    = lane & 3u;
        uint sh   = 7u * l;
        for (uint b = 0u; b < n_sb; ++b) {
            uint kb = (b << 8) + (ib32 << 5) + (l << 3);
            float4 x0 = *(const device float4*)(x + kb);
            float4 x1 = *(const device float4*)(x + kb + 4u);

            const device uchar* blk0 = wr0 + b * 66u;
            float d0 = gguf_load_f16_unaligned(blk0);
            const device uchar* p0 = blk0 + 2u + ib32 * 8u;
            uint aux0 = uint(p0[4u]) | (uint(p0[5u]) << 8u) | (uint(p0[6u]) << 16u) | (uint(p0[7u]) << 24u);
            float db0 = d0 * (0.5f + float(aux0 >> 28u)) * 0.25f;
            ulong g0  = IQ2XXS_GRID[p0[l]];
            uchar sg0 = KSIGNS_IQ2XS[(aux0 >> sh) & 127u];
            float4 w0a = float4(
                ((sg0 & 1u) != 0u) ? -float((g0 >>  0u) & 0xFFul) : float((g0 >>  0u) & 0xFFul),
                ((sg0 & 2u) != 0u) ? -float((g0 >>  8u) & 0xFFul) : float((g0 >>  8u) & 0xFFul),
                ((sg0 & 4u) != 0u) ? -float((g0 >> 16u) & 0xFFul) : float((g0 >> 16u) & 0xFFul),
                ((sg0 & 8u) != 0u) ? -float((g0 >> 24u) & 0xFFul) : float((g0 >> 24u) & 0xFFul)
            );
            float4 w0b = float4(
                ((sg0 &  16u) != 0u) ? -float((g0 >> 32u) & 0xFFul) : float((g0 >> 32u) & 0xFFul),
                ((sg0 &  32u) != 0u) ? -float((g0 >> 40u) & 0xFFul) : float((g0 >> 40u) & 0xFFul),
                ((sg0 &  64u) != 0u) ? -float((g0 >> 48u) & 0xFFul) : float((g0 >> 48u) & 0xFFul),
                ((sg0 & 128u) != 0u) ? -float((g0 >> 56u) & 0xFFul) : float((g0 >> 56u) & 0xFFul)
            );
            acc0 += db0 * (dot(w0a, x0) + dot(w0b, x1));

            if (has_r1) {
                const device uchar* blk1 = wr1 + b * 66u;
                float d1 = gguf_load_f16_unaligned(blk1);
                const device uchar* p1 = blk1 + 2u + ib32 * 8u;
                uint aux1 = uint(p1[4u]) | (uint(p1[5u]) << 8u) | (uint(p1[6u]) << 16u) | (uint(p1[7u]) << 24u);
                float db1 = d1 * (0.5f + float(aux1 >> 28u)) * 0.25f;
                ulong g1  = IQ2XXS_GRID[p1[l]];
                uchar sg1 = KSIGNS_IQ2XS[(aux1 >> sh) & 127u];
                float4 w1a = float4(
                    ((sg1 & 1u) != 0u) ? -float((g1 >>  0u) & 0xFFul) : float((g1 >>  0u) & 0xFFul),
                    ((sg1 & 2u) != 0u) ? -float((g1 >>  8u) & 0xFFul) : float((g1 >>  8u) & 0xFFul),
                    ((sg1 & 4u) != 0u) ? -float((g1 >> 16u) & 0xFFul) : float((g1 >> 16u) & 0xFFul),
                    ((sg1 & 8u) != 0u) ? -float((g1 >> 24u) & 0xFFul) : float((g1 >> 24u) & 0xFFul)
                );
                float4 w1b = float4(
                    ((sg1 &  16u) != 0u) ? -float((g1 >> 32u) & 0xFFul) : float((g1 >> 32u) & 0xFFul),
                    ((sg1 &  32u) != 0u) ? -float((g1 >> 40u) & 0xFFul) : float((g1 >> 40u) & 0xFFul),
                    ((sg1 &  64u) != 0u) ? -float((g1 >> 48u) & 0xFFul) : float((g1 >> 48u) & 0xFFul),
                    ((sg1 & 128u) != 0u) ? -float((g1 >> 56u) & 0xFFul) : float((g1 >> 56u) & 0xFFul)
                );
                acc1 += db1 * (dot(w1a, x0) + dot(w1b, x1));
            }
        }
    } else if (gtype == 10u) {
        // High-bandwidth Q2_K: 16 lanes/superblock (2 superblocks in parallel!), 16 weights/lane sharing 1 scale byte!
        uint n_sb   = in_dim >> 8;
        uint ib     = lane >> 4;
        uint iq     = lane & 15u;
        uint half_i = iq >> 3;
        uint j      = (iq >> 1) & 3u;
        uint hi16   = iq & 1u;
        uint sh     = j << 1;
        uint q_off  = 16u + (half_i << 5) + (hi16 << 4);
        for (uint b = ib; b < n_sb; b += 2u) {
            uint kb = (b << 8) + (iq << 4);
            float4 x0 = *(const device float4*)(x + kb);
            float4 x1 = *(const device float4*)(x + kb + 4u);
            float4 x2 = *(const device float4*)(x + kb + 8u);
            float4 x3 = *(const device float4*)(x + kb + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            const device uchar* b0 = wr0 + b * 84u;
            float d0 = gguf_load_f16_unaligned(b0 + 80u);
            float m0 = gguf_load_f16_unaligned(b0 + 82u);
            uchar s0 = b0[iq];
            const device uchar* qp0 = b0 + q_off;
            float4 q0a = float4(float((qp0[ 0] >> sh) & 3u), float((qp0[ 1] >> sh) & 3u), float((qp0[ 2] >> sh) & 3u), float((qp0[ 3] >> sh) & 3u));
            float4 q0b = float4(float((qp0[ 4] >> sh) & 3u), float((qp0[ 5] >> sh) & 3u), float((qp0[ 6] >> sh) & 3u), float((qp0[ 7] >> sh) & 3u));
            float4 q0c = float4(float((qp0[ 8] >> sh) & 3u), float((qp0[ 9] >> sh) & 3u), float((qp0[10] >> sh) & 3u), float((qp0[11] >> sh) & 3u));
            float4 q0d = float4(float((qp0[12] >> sh) & 3u), float((qp0[13] >> sh) & 3u), float((qp0[14] >> sh) & 3u), float((qp0[15] >> sh) & 3u));
            acc0 += fma(d0 * float(s0 & 0xFu), (dot(q0a, x0) + dot(q0b, x1)) + (dot(q0c, x2) + dot(q0d, x3)), -(m0 * float(s0 >> 4u)) * sum_x);

            if (has_r1) {
                const device uchar* b1 = wr1 + b * 84u;
                float d1 = gguf_load_f16_unaligned(b1 + 80u);
                float m1 = gguf_load_f16_unaligned(b1 + 82u);
                uchar s1 = b1[iq];
                const device uchar* qp1 = b1 + q_off;
                float4 q1a = float4(float((qp1[ 0] >> sh) & 3u), float((qp1[ 1] >> sh) & 3u), float((qp1[ 2] >> sh) & 3u), float((qp1[ 3] >> sh) & 3u));
                float4 q1b = float4(float((qp1[ 4] >> sh) & 3u), float((qp1[ 5] >> sh) & 3u), float((qp1[ 6] >> sh) & 3u), float((qp1[ 7] >> sh) & 3u));
                float4 q1c = float4(float((qp1[ 8] >> sh) & 3u), float((qp1[ 9] >> sh) & 3u), float((qp1[10] >> sh) & 3u), float((qp1[11] >> sh) & 3u));
                float4 q1d = float4(float((qp1[12] >> sh) & 3u), float((qp1[13] >> sh) & 3u), float((qp1[14] >> sh) & 3u), float((qp1[15] >> sh) & 3u));
                acc1 += fma(d1 * float(s1 & 0xFu), (dot(q1a, x0) + dot(q1b, x1)) + (dot(q1c, x2) + dot(q1d, x3)), -(m1 * float(s1 >> 4u)) * sum_x);
            }
        }
    } else if (gtype == 18u) {
        // High-bandwidth IQ3_XXS: 32 lanes/superblock (1 lane = 8-weight sub-vector!), sharing float4 x0/x1!
        uint n_sb = in_dim >> 8;
        uint ib32 = lane >> 2;
        uint l    = lane & 3u;
        uint sh   = 7u * l;
        for (uint b = 0u; b < n_sb; ++b) {
            uint kb = (b << 8) + (ib32 << 5) + (l << 3);
            float4 x0 = *(const device float4*)(x + kb);
            float4 x1 = *(const device float4*)(x + kb + 4u);

            const device uchar* blk0 = wr0 + b * 98u;
            float d0 = gguf_load_f16_unaligned(blk0);
            const device uchar* p0 = blk0 + 66u + ib32 * 4u;
            uint aux0 = uint(p0[0]) | (uint(p0[1]) << 8u) | (uint(p0[2]) << 16u) | (uint(p0[3]) << 24u);
            float db0 = d0 * (0.5f + float(aux0 >> 28u)) * 0.5f;
            uchar sg0 = KSIGNS_IQ2XS[(aux0 >> sh) & 127u];
            uint g0a  = IQ3XXS_GRID[blk0[2u + ib32 * 8u + 2u * l]];
            uint g0b  = IQ3XXS_GRID[blk0[2u + ib32 * 8u + 2u * l + 1u]];
            float4 w0a = float4(
                ((sg0 &  1u) != 0u) ? -float((g0a >>  0u) & 0xFFu) : float((g0a >>  0u) & 0xFFu),
                ((sg0 &  2u) != 0u) ? -float((g0a >>  8u) & 0xFFu) : float((g0a >>  8u) & 0xFFu),
                ((sg0 &  4u) != 0u) ? -float((g0a >> 16u) & 0xFFu) : float((g0a >> 16u) & 0xFFu),
                ((sg0 &  8u) != 0u) ? -float((g0a >> 24u) & 0xFFu) : float((g0a >> 24u) & 0xFFu)
            );
            float4 w0b = float4(
                ((sg0 &  16u) != 0u) ? -float((g0b >>  0u) & 0xFFu) : float((g0b >>  0u) & 0xFFu),
                ((sg0 &  32u) != 0u) ? -float((g0b >>  8u) & 0xFFu) : float((g0b >>  8u) & 0xFFu),
                ((sg0 &  64u) != 0u) ? -float((g0b >> 16u) & 0xFFu) : float((g0b >> 16u) & 0xFFu),
                ((sg0 & 128u) != 0u) ? -float((g0b >> 24u) & 0xFFu) : float((g0b >> 24u) & 0xFFu)
            );
            acc0 += db0 * (dot(w0a, x0) + dot(w0b, x1));

            if (has_r1) {
                const device uchar* blk1 = wr1 + b * 98u;
                float d1 = gguf_load_f16_unaligned(blk1);
                const device uchar* p1 = blk1 + 66u + ib32 * 4u;
                uint aux1 = uint(p1[0]) | (uint(p1[1]) << 8u) | (uint(p1[2]) << 16u) | (uint(p1[3]) << 24u);
                float db1 = d1 * (0.5f + float(aux1 >> 28u)) * 0.5f;
                uchar sg1 = KSIGNS_IQ2XS[(aux1 >> sh) & 127u];
                uint g1a  = IQ3XXS_GRID[blk1[2u + ib32 * 8u + 2u * l]];
                uint g1b  = IQ3XXS_GRID[blk1[2u + ib32 * 8u + 2u * l + 1u]];
                float4 w1a = float4(
                    ((sg1 &  1u) != 0u) ? -float((g1a >>  0u) & 0xFFu) : float((g1a >>  0u) & 0xFFu),
                    ((sg1 &  2u) != 0u) ? -float((g1a >>  8u) & 0xFFu) : float((g1a >>  8u) & 0xFFu),
                    ((sg1 &  4u) != 0u) ? -float((g1a >> 16u) & 0xFFu) : float((g1a >> 16u) & 0xFFu),
                    ((sg1 &  8u) != 0u) ? -float((g1a >> 24u) & 0xFFu) : float((g1a >> 24u) & 0xFFu)
                );
                float4 w1b = float4(
                    ((sg1 &  16u) != 0u) ? -float((g1b >>  0u) & 0xFFu) : float((g1b >>  0u) & 0xFFu),
                    ((sg1 &  32u) != 0u) ? -float((g1b >>  8u) & 0xFFu) : float((g1b >>  8u) & 0xFFu),
                    ((sg1 &  64u) != 0u) ? -float((g1b >> 16u) & 0xFFu) : float((g1b >> 16u) & 0xFFu),
                    ((sg1 & 128u) != 0u) ? -float((g1b >> 24u) & 0xFFu) : float((g1b >> 24u) & 0xFFu)
                );
                acc1 += db1 * (dot(w1a, x0) + dot(w1b, x1));
            }
        }
    } else if (gtype == 21u) {
        // High-bandwidth IQ3_S: 32 lanes/superblock (1 lane = 8-weight sub-vector!), sharing float4 x0/x1!
        uint n_sb = in_dim >> 8;
        uint ib32 = lane >> 2;
        uint l    = lane & 3u;
        uint sh0  = 8u - 2u * l;
        uint sh1  = 7u - 2u * l;
        for (uint b = 0u; b < n_sb; ++b) {
            uint kb = (b << 8) + (ib32 << 5) + (l << 3);
            float4 x0 = *(const device float4*)(x + kb);
            float4 x1 = *(const device float4*)(x + kb + 4u);

            const device uchar* blk0 = wr0 + b * 110u;
            float d0   = gguf_load_f16_unaligned(blk0);
            uchar sc0b = blk0[106u + (ib32 >> 1)];
            uint sc0   = ((ib32 & 1u) == 0u) ? uint(sc0b & 0xFu) : uint(sc0b >> 4u);
            float db0  = d0 * float(1u + 2u * sc0);
            uint qh0   = uint(blk0[66u + ib32]);
            uint g0a   = IQ3S_GRID[uint(blk0[2u + ib32 * 8u + 2u * l])      | ((qh0 << sh0) & 256u)];
            uint g0b   = IQ3S_GRID[uint(blk0[2u + ib32 * 8u + 2u * l + 1u]) | ((qh0 << sh1) & 256u)];
            uchar sg0  = blk0[74u + ib32 * 4u + l];
            float4 w0a = float4(
                ((sg0 &  1u) != 0u) ? -float((g0a >>  0u) & 0xFFu) : float((g0a >>  0u) & 0xFFu),
                ((sg0 &  2u) != 0u) ? -float((g0a >>  8u) & 0xFFu) : float((g0a >>  8u) & 0xFFu),
                ((sg0 &  4u) != 0u) ? -float((g0a >> 16u) & 0xFFu) : float((g0a >> 16u) & 0xFFu),
                ((sg0 &  8u) != 0u) ? -float((g0a >> 24u) & 0xFFu) : float((g0a >> 24u) & 0xFFu)
            );
            float4 w0b = float4(
                ((sg0 &  16u) != 0u) ? -float((g0b >>  0u) & 0xFFu) : float((g0b >>  0u) & 0xFFu),
                ((sg0 &  32u) != 0u) ? -float((g0b >>  8u) & 0xFFu) : float((g0b >>  8u) & 0xFFu),
                ((sg0 &  64u) != 0u) ? -float((g0b >> 16u) & 0xFFu) : float((g0b >> 16u) & 0xFFu),
                ((sg0 & 128u) != 0u) ? -float((g0b >> 24u) & 0xFFu) : float((g0b >> 24u) & 0xFFu)
            );
            acc0 += db0 * (dot(w0a, x0) + dot(w0b, x1));

            if (has_r1) {
                const device uchar* blk1 = wr1 + b * 110u;
                float d1   = gguf_load_f16_unaligned(blk1);
                uchar sc1b = blk1[106u + (ib32 >> 1)];
                uint sc1   = ((ib32 & 1u) == 0u) ? uint(sc1b & 0xFu) : uint(sc1b >> 4u);
                float db1  = d1 * float(1u + 2u * sc1);
                uint qh1   = uint(blk1[66u + ib32]);
                uint g1a   = IQ3S_GRID[uint(blk1[2u + ib32 * 8u + 2u * l])      | ((qh1 << sh0) & 256u)];
                uint g1b   = IQ3S_GRID[uint(blk1[2u + ib32 * 8u + 2u * l + 1u]) | ((qh1 << sh1) & 256u)];
                uchar sg1  = blk1[74u + ib32 * 4u + l];
                float4 w1a = float4(
                    ((sg1 &  1u) != 0u) ? -float((g1a >>  0u) & 0xFFu) : float((g1a >>  0u) & 0xFFu),
                    ((sg1 &  2u) != 0u) ? -float((g1a >>  8u) & 0xFFu) : float((g1a >>  8u) & 0xFFu),
                    ((sg1 &  4u) != 0u) ? -float((g1a >> 16u) & 0xFFu) : float((g1a >> 16u) & 0xFFu),
                    ((sg1 &  8u) != 0u) ? -float((g1a >> 24u) & 0xFFu) : float((g1a >> 24u) & 0xFFu)
                );
                float4 w1b = float4(
                    ((sg1 &  16u) != 0u) ? -float((g1b >>  0u) & 0xFFu) : float((g1b >>  0u) & 0xFFu),
                    ((sg1 &  32u) != 0u) ? -float((g1b >>  8u) & 0xFFu) : float((g1b >>  8u) & 0xFFu),
                    ((sg1 &  64u) != 0u) ? -float((g1b >> 16u) & 0xFFu) : float((g1b >> 16u) & 0xFFu),
                    ((sg1 & 128u) != 0u) ? -float((g1b >> 24u) & 0xFFu) : float((g1b >> 24u) & 0xFFu)
                );
                acc1 += db1 * (dot(w1a, x0) + dot(w1b, x1));
            }
        }
    } else if (gtype == 22u) {
        // High-bandwidth IQ2_S: 32 lanes/superblock (1 lane = 8-weight sub-vector!), sharing float4 x0/x1!
        uint n_sb = in_dim >> 8;
        uint ib32 = lane >> 2;
        uint l    = lane & 3u;
        uint sh   = 8u - 2u * l;
        for (uint b = 0u; b < n_sb; ++b) {
            uint kb = (b << 8) + (ib32 << 5) + (l << 3);
            float4 x0 = *(const device float4*)(x + kb);
            float4 x1 = *(const device float4*)(x + kb + 4u);

            const device uchar* blk0 = wr0 + b * 82u;
            float d0   = gguf_load_f16_unaligned(blk0);
            uchar sc0b = blk0[74u + ib32];
            uint sc0   = (l < 2u) ? uint(sc0b & 0xFu) : uint(sc0b >> 4u);
            float db0  = d0 * (0.5f + float(sc0)) * 0.25f;
            ulong g0   = IQ2S_GRID[uint(blk0[2u + ib32 * 4u + l]) | ((uint(blk0[66u + ib32]) << sh) & 0x300u)];
            uchar sg0  = blk0[34u + ib32 * 4u + l];
            float4 w0a = float4(
                ((sg0 &  1u) != 0u) ? -float((g0 >>  0u) & 0xFFul) : float((g0 >>  0u) & 0xFFul),
                ((sg0 &  2u) != 0u) ? -float((g0 >>  8u) & 0xFFul) : float((g0 >>  8u) & 0xFFul),
                ((sg0 &  4u) != 0u) ? -float((g0 >> 16u) & 0xFFul) : float((g0 >> 16u) & 0xFFul),
                ((sg0 &  8u) != 0u) ? -float((g0 >> 24u) & 0xFFul) : float((g0 >> 24u) & 0xFFul)
            );
            float4 w0b = float4(
                ((sg0 &  16u) != 0u) ? -float((g0 >> 32u) & 0xFFul) : float((g0 >> 32u) & 0xFFul),
                ((sg0 &  32u) != 0u) ? -float((g0 >> 40u) & 0xFFul) : float((g0 >> 40u) & 0xFFul),
                ((sg0 &  64u) != 0u) ? -float((g0 >> 48u) & 0xFFul) : float((g0 >> 48u) & 0xFFul),
                ((sg0 & 128u) != 0u) ? -float((g0 >> 56u) & 0xFFul) : float((g0 >> 56u) & 0xFFul)
            );
            acc0 += db0 * (dot(w0a, x0) + dot(w0b, x1));

            if (has_r1) {
                const device uchar* blk1 = wr1 + b * 82u;
                float d1   = gguf_load_f16_unaligned(blk1);
                uchar sc1b = blk1[74u + ib32];
                uint sc1   = (l < 2u) ? uint(sc1b & 0xFu) : uint(sc1b >> 4u);
                float db1  = d1 * (0.5f + float(sc1)) * 0.25f;
                ulong g1   = IQ2S_GRID[uint(blk1[2u + ib32 * 4u + l]) | ((uint(blk1[66u + ib32]) << sh) & 0x300u)];
                uchar sg1  = blk1[34u + ib32 * 4u + l];
                float4 w1a = float4(
                    ((sg1 &  1u) != 0u) ? -float((g1 >>  0u) & 0xFFul) : float((g1 >>  0u) & 0xFFul),
                    ((sg1 &  2u) != 0u) ? -float((g1 >>  8u) & 0xFFul) : float((g1 >>  8u) & 0xFFul),
                    ((sg1 &  4u) != 0u) ? -float((g1 >> 16u) & 0xFFul) : float((g1 >> 16u) & 0xFFul),
                    ((sg1 &  8u) != 0u) ? -float((g1 >> 24u) & 0xFFul) : float((g1 >> 24u) & 0xFFul)
                );
                float4 w1b = float4(
                    ((sg1 &  16u) != 0u) ? -float((g1 >> 32u) & 0xFFul) : float((g1 >> 32u) & 0xFFul),
                    ((sg1 &  32u) != 0u) ? -float((g1 >> 40u) & 0xFFul) : float((g1 >> 40u) & 0xFFul),
                    ((sg1 &  64u) != 0u) ? -float((g1 >> 48u) & 0xFFul) : float((g1 >> 48u) & 0xFFul),
                    ((sg1 & 128u) != 0u) ? -float((g1 >> 56u) & 0xFFul) : float((g1 >> 56u) & 0xFFul)
                );
                acc1 += db1 * (dot(w1a, x0) + dot(w1b, x1));
            }
        }
    } else if (gtype == 6u) {
        // High-bandwidth Q5_0: 4 lanes/block (8 blocks in parallel!), 8 weights/lane sharing float4 x!
        uint n_b = in_dim >> 5;
        uint ib  = lane >> 2;
        uint j0  = (lane & 3u) << 2;
        for (uint b = ib; b < n_b; b += 8u) {
            float4 xl = *(const device float4*)(x + (b << 5) + j0);
            float4 xh = *(const device float4*)(x + (b << 5) + 16u + j0);

            const device uchar* b0 = wr0 + b * 22u;
            float d0 = gguf_load_f16_unaligned(b0);
            uint qh0 = uint(b0[2]) | (uint(b0[3]) << 8u) | (uint(b0[4]) << 16u) | (uint(b0[5]) << 24u);
            uchar q00 = b0[6u + j0], q01 = b0[7u + j0], q02 = b0[8u + j0], q03 = b0[9u + j0];
            float4 w0l = float4(
                float(int((q00 & 0xFu) | (((qh0 >> (j0 + 0u)) << 4u) & 0x10u)) - 16),
                float(int((q01 & 0xFu) | (((qh0 >> (j0 + 1u)) << 4u) & 0x10u)) - 16),
                float(int((q02 & 0xFu) | (((qh0 >> (j0 + 2u)) << 4u) & 0x10u)) - 16),
                float(int((q03 & 0xFu) | (((qh0 >> (j0 + 3u)) << 4u) & 0x10u)) - 16)
            );
            float4 w0h = float4(
                float(int((q00 >> 4u) | ((qh0 >> (j0 + 12u)) & 0x10u)) - 16),
                float(int((q01 >> 4u) | ((qh0 >> (j0 + 13u)) & 0x10u)) - 16),
                float(int((q02 >> 4u) | ((qh0 >> (j0 + 14u)) & 0x10u)) - 16),
                float(int((q03 >> 4u) | ((qh0 >> (j0 + 15u)) & 0x10u)) - 16)
            );
            acc0 += d0 * (dot(w0l, xl) + dot(w0h, xh));

            if (has_r1) {
                const device uchar* b1 = wr1 + b * 22u;
                float d1 = gguf_load_f16_unaligned(b1);
                uint qh1 = uint(b1[2]) | (uint(b1[3]) << 8u) | (uint(b1[4]) << 16u) | (uint(b1[5]) << 24u);
                uchar q10 = b1[6u + j0], q11 = b1[7u + j0], q12 = b1[8u + j0], q13 = b1[9u + j0];
                float4 w1l = float4(
                    float(int((q10 & 0xFu) | (((qh1 >> (j0 + 0u)) << 4u) & 0x10u)) - 16),
                    float(int((q11 & 0xFu) | (((qh1 >> (j0 + 1u)) << 4u) & 0x10u)) - 16),
                    float(int((q12 & 0xFu) | (((qh1 >> (j0 + 2u)) << 4u) & 0x10u)) - 16),
                    float(int((q13 & 0xFu) | (((qh1 >> (j0 + 3u)) << 4u) & 0x10u)) - 16)
                );
                float4 w1h = float4(
                    float(int((q10 >> 4u) | ((qh1 >> (j0 + 12u)) & 0x10u)) - 16),
                    float(int((q11 >> 4u) | ((qh1 >> (j0 + 13u)) & 0x10u)) - 16),
                    float(int((q12 >> 4u) | ((qh1 >> (j0 + 14u)) & 0x10u)) - 16),
                    float(int((q13 >> 4u) | ((qh1 >> (j0 + 15u)) & 0x10u)) - 16)
                );
                acc1 += d1 * (dot(w1l, xl) + dot(w1h, xh));
            }
        }
    } else if (gtype == 17u) {
        // High-bandwidth IQ2_XS: 32 lanes/superblock (1 lane = 8-weight sub-vector!), sharing float4 x0/x1!
        uint n_sb = in_dim >> 8;
        uint ib32 = lane >> 2;
        uint l    = lane & 3u;
        uint qoff = 2u + 2u * (4u * ib32 + l);
        for (uint b = 0u; b < n_sb; ++b) {
            uint kb = (b << 8) + (ib32 << 5) + (l << 3);
            float4 x0 = *(const device float4*)(x + kb);
            float4 x1 = *(const device float4*)(x + kb + 4u);

            const device uchar* blk0 = wr0 + b * 74u;
            float d0  = gguf_load_f16_unaligned(blk0);
            uchar sc0 = blk0[66u + ib32];
            float db0 = d0 * (0.5f + float((l < 2u) ? (sc0 & 0xFu) : (sc0 >> 4u))) * 0.25f;
            uint q160 = uint(blk0[qoff]) | (uint(blk0[qoff + 1u]) << 8u);
            ulong g0  = IQ2XS_GRID[q160 & 511u];
            uchar sg0 = KSIGNS_IQ2XS[q160 >> 9u];
            float4 w0a = float4(
                ((sg0 &  1u) != 0u) ? -float((g0 >>  0u) & 0xFFul) : float((g0 >>  0u) & 0xFFul),
                ((sg0 &  2u) != 0u) ? -float((g0 >>  8u) & 0xFFul) : float((g0 >>  8u) & 0xFFul),
                ((sg0 &  4u) != 0u) ? -float((g0 >> 16u) & 0xFFul) : float((g0 >> 16u) & 0xFFul),
                ((sg0 &  8u) != 0u) ? -float((g0 >> 24u) & 0xFFul) : float((g0 >> 24u) & 0xFFul)
            );
            float4 w0b = float4(
                ((sg0 &  16u) != 0u) ? -float((g0 >> 32u) & 0xFFul) : float((g0 >> 32u) & 0xFFul),
                ((sg0 &  32u) != 0u) ? -float((g0 >> 40u) & 0xFFul) : float((g0 >> 40u) & 0xFFul),
                ((sg0 &  64u) != 0u) ? -float((g0 >> 48u) & 0xFFul) : float((g0 >> 48u) & 0xFFul),
                ((sg0 & 128u) != 0u) ? -float((g0 >> 56u) & 0xFFul) : float((g0 >> 56u) & 0xFFul)
            );
            acc0 += db0 * (dot(w0a, x0) + dot(w0b, x1));

            if (has_r1) {
                const device uchar* blk1 = wr1 + b * 74u;
                float d1  = gguf_load_f16_unaligned(blk1);
                uchar sc1 = blk1[66u + ib32];
                float db1 = d1 * (0.5f + float((l < 2u) ? (sc1 & 0xFu) : (sc1 >> 4u))) * 0.25f;
                uint q161 = uint(blk1[qoff]) | (uint(blk1[qoff + 1u]) << 8u);
                ulong g1  = IQ2XS_GRID[q161 & 511u];
                uchar sg1 = KSIGNS_IQ2XS[q161 >> 9u];
                float4 w1a = float4(
                    ((sg1 &  1u) != 0u) ? -float((g1 >>  0u) & 0xFFul) : float((g1 >>  0u) & 0xFFul),
                    ((sg1 &  2u) != 0u) ? -float((g1 >>  8u) & 0xFFul) : float((g1 >>  8u) & 0xFFul),
                    ((sg1 &  4u) != 0u) ? -float((g1 >> 16u) & 0xFFul) : float((g1 >> 16u) & 0xFFul),
                    ((sg1 &  8u) != 0u) ? -float((g1 >> 24u) & 0xFFul) : float((g1 >> 24u) & 0xFFul)
                );
                float4 w1b = float4(
                    ((sg1 &  16u) != 0u) ? -float((g1 >> 32u) & 0xFFul) : float((g1 >> 32u) & 0xFFul),
                    ((sg1 &  32u) != 0u) ? -float((g1 >> 40u) & 0xFFul) : float((g1 >> 40u) & 0xFFul),
                    ((sg1 &  64u) != 0u) ? -float((g1 >> 48u) & 0xFFul) : float((g1 >> 48u) & 0xFFul),
                    ((sg1 & 128u) != 0u) ? -float((g1 >> 56u) & 0xFFul) : float((g1 >> 56u) & 0xFFul)
                );
                acc1 += db1 * (dot(w1a, x0) + dot(w1b, x1));
            }
        }
    } else if (gtype == 23u) {
        // High-bandwidth IQ4_XS: 32 lanes/superblock (4 lanes per 32-weight sub-block!), sharing float4 xl/xh!
        uint n_sb = in_dim >> 8;
        uint ib   = lane >> 2;
        uint j0   = (lane & 3u) << 2;
        for (uint b = 0u; b < n_sb; ++b) {
            uint kb = (b << 8) + (ib << 5) + j0;
            float4 xl = *(const device float4*)(x + kb);
            float4 xh = *(const device float4*)(x + kb + 16u);

            const device uchar* blk0 = wr0 + b * 136u;
            float d0  = gguf_load_f16_unaligned(blk0);
            uint sh0  = uint(blk0[2]) | (uint(blk0[3]) << 8u);
            uint sl0  = (blk0[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu;
            float dl0 = d0 * float(int(sl0 | (((sh0 >> (2u * ib)) & 3u) << 4u)) - 32);
            const device uchar* qp0 = blk0 + 8u + ib * 16u + j0;
            float4 w0l = float4(float(KVALUES_IQ4NL[qp0[0] & 0xFu]), float(KVALUES_IQ4NL[qp0[1] & 0xFu]),
                                float(KVALUES_IQ4NL[qp0[2] & 0xFu]), float(KVALUES_IQ4NL[qp0[3] & 0xFu]));
            float4 w0h = float4(float(KVALUES_IQ4NL[qp0[0] >> 4u]), float(KVALUES_IQ4NL[qp0[1] >> 4u]),
                                float(KVALUES_IQ4NL[qp0[2] >> 4u]), float(KVALUES_IQ4NL[qp0[3] >> 4u]));
            acc0 += dl0 * (dot(w0l, xl) + dot(w0h, xh));

            if (has_r1) {
                const device uchar* blk1 = wr1 + b * 136u;
                float d1  = gguf_load_f16_unaligned(blk1);
                uint sh1  = uint(blk1[2]) | (uint(blk1[3]) << 8u);
                uint sl1  = (blk1[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu;
                float dl1 = d1 * float(int(sl1 | (((sh1 >> (2u * ib)) & 3u) << 4u)) - 32);
                const device uchar* qp1 = blk1 + 8u + ib * 16u + j0;
                float4 w1l = float4(float(KVALUES_IQ4NL[qp1[0] & 0xFu]), float(KVALUES_IQ4NL[qp1[1] & 0xFu]),
                                    float(KVALUES_IQ4NL[qp1[2] & 0xFu]), float(KVALUES_IQ4NL[qp1[3] & 0xFu]));
                float4 w1h = float4(float(KVALUES_IQ4NL[qp1[0] >> 4u]), float(KVALUES_IQ4NL[qp1[1] >> 4u]),
                                    float(KVALUES_IQ4NL[qp1[2] >> 4u]), float(KVALUES_IQ4NL[qp1[3] >> 4u]));
                acc1 += dl1 * (dot(w1l, xl) + dot(w1h, xh));
            }
        }
    } else if (gtype == 20u) {
        // High-bandwidth IQ4_NL: 4 lanes/block (8 blocks in parallel!), 8 weights/lane sharing float4 x!
        uint n_b = in_dim >> 5;
        uint ib  = lane >> 2;
        uint j0  = (lane & 3u) << 2;
        for (uint b = ib; b < n_b; b += 8u) {
            float4 xl = *(const device float4*)(x + (b << 5) + j0);
            float4 xh = *(const device float4*)(x + (b << 5) + 16u + j0);

            const device uchar* b0 = wr0 + b * 18u;
            float d0 = gguf_load_f16_unaligned(b0);
            uchar q00 = b0[2u + j0 + 0u], q01 = b0[2u + j0 + 1u], q02 = b0[2u + j0 + 2u], q03 = b0[2u + j0 + 3u];
            float4 w0l = float4(float(KVALUES_IQ4NL[q00 & 0xFu]), float(KVALUES_IQ4NL[q01 & 0xFu]),
                                float(KVALUES_IQ4NL[q02 & 0xFu]), float(KVALUES_IQ4NL[q03 & 0xFu]));
            float4 w0h = float4(float(KVALUES_IQ4NL[q00 >> 4u]), float(KVALUES_IQ4NL[q01 >> 4u]),
                                float(KVALUES_IQ4NL[q02 >> 4u]), float(KVALUES_IQ4NL[q03 >> 4u]));
            acc0 += d0 * (dot(w0l, xl) + dot(w0h, xh));

            if (has_r1) {
                const device uchar* b1 = wr1 + b * 18u;
                float d1 = gguf_load_f16_unaligned(b1);
                uchar q10 = b1[2u + j0 + 0u], q11 = b1[2u + j0 + 1u], q12 = b1[2u + j0 + 2u], q13 = b1[2u + j0 + 3u];
                float4 w1l = float4(float(KVALUES_IQ4NL[q10 & 0xFu]), float(KVALUES_IQ4NL[q11 & 0xFu]),
                                    float(KVALUES_IQ4NL[q12 & 0xFu]), float(KVALUES_IQ4NL[q13 & 0xFu]));
                float4 w1h = float4(float(KVALUES_IQ4NL[q10 >> 4u]), float(KVALUES_IQ4NL[q11 >> 4u]),
                                    float(KVALUES_IQ4NL[q12 >> 4u]), float(KVALUES_IQ4NL[q13 >> 4u]));
                acc1 += d1 * (dot(w1l, xl) + dot(w1h, xh));
            }
        }
    } else if (gtype == 39u) {
        // High-bandwidth MXFP4: 4 lanes/block (8 blocks in parallel!), 8 weights/lane!
        uint n_b = in_dim >> 5;
        uint ib  = lane >> 2;
        uint j0  = (lane & 3u) << 2;
        for (uint b = ib; b < n_b; b += 8u) {
            float4 xl = *(const device float4*)(x + (b << 5) + j0);
            float4 xh = *(const device float4*)(x + (b << 5) + 16u + j0);

            const device uchar* b0 = wr0 + b * 17u;
            float d0 = gguf_e8m0_to_fp32_half(b0[0]);
            uchar q00 = b0[1u + j0 + 0u], q01 = b0[1u + j0 + 1u], q02 = b0[1u + j0 + 2u], q03 = b0[1u + j0 + 3u];
            float4 w0l = float4(float(KVALUES_MXFP4[q00 & 0xFu]), float(KVALUES_MXFP4[q01 & 0xFu]),
                                float(KVALUES_MXFP4[q02 & 0xFu]), float(KVALUES_MXFP4[q03 & 0xFu]));
            float4 w0h = float4(float(KVALUES_MXFP4[q00 >> 4u]), float(KVALUES_MXFP4[q01 >> 4u]),
                                float(KVALUES_MXFP4[q02 >> 4u]), float(KVALUES_MXFP4[q03 >> 4u]));
            acc0 += d0 * (dot(w0l, xl) + dot(w0h, xh));

            if (has_r1) {
                const device uchar* b1 = wr1 + b * 17u;
                float d1 = gguf_e8m0_to_fp32_half(b1[0]);
                uchar q10 = b1[1u + j0 + 0u], q11 = b1[1u + j0 + 1u], q12 = b1[1u + j0 + 2u], q13 = b1[1u + j0 + 3u];
                float4 w1l = float4(float(KVALUES_MXFP4[q10 & 0xFu]), float(KVALUES_MXFP4[q11 & 0xFu]),
                                    float(KVALUES_MXFP4[q12 & 0xFu]), float(KVALUES_MXFP4[q13 & 0xFu]));
                float4 w1h = float4(float(KVALUES_MXFP4[q10 >> 4u]), float(KVALUES_MXFP4[q11 >> 4u]),
                                    float(KVALUES_MXFP4[q12 >> 4u]), float(KVALUES_MXFP4[q13 >> 4u]));
                acc1 += d1 * (dot(w1l, xl) + dot(w1h, xh));
            }
        }
    } else if (gtype == 44u) {
        // High-bandwidth OCP MXFP8: 8 lanes/block (4 blocks in parallel!), 4 FP8 E4M3 weights/lane!
        uint n_b = in_dim >> 5;
        uint ib  = lane >> 3;
        uint l0  = (lane & 7u) << 2;
        for (uint b = ib; b < n_b; b += 4u) {
            float4 xv = *(const device float4*)(x + (b << 5) + l0);

            const device uchar* b0 = wr0 + b * 33u;
            float d0 = gguf_e8m0_to_fp32(b0[0]);
            float4 w0 = float4(
                gguf_f8_e4m3_to_fp32(b0[1u + l0 + 0u]),
                gguf_f8_e4m3_to_fp32(b0[1u + l0 + 1u]),
                gguf_f8_e4m3_to_fp32(b0[1u + l0 + 2u]),
                gguf_f8_e4m3_to_fp32(b0[1u + l0 + 3u])
            );
            acc0 += d0 * dot(w0, xv);

            if (has_r1) {
                const device uchar* b1 = wr1 + b * 33u;
                float d1 = gguf_e8m0_to_fp32(b1[0]);
                float4 w1 = float4(
                    gguf_f8_e4m3_to_fp32(b1[1u + l0 + 0u]),
                    gguf_f8_e4m3_to_fp32(b1[1u + l0 + 1u]),
                    gguf_f8_e4m3_to_fp32(b1[1u + l0 + 2u]),
                    gguf_f8_e4m3_to_fp32(b1[1u + l0 + 3u])
                );
                acc1 += d1 * dot(w1, xv);
            }
        }
    } else {
        for (uint k = lane; k < in_dim; k += 32u) {
            float xv = x[k];
            acc0 += gguf_dequant_elem(wr0, k, gtype) * xv;
            if (has_r1) acc1 += gguf_dequant_elem(wr1, k, gtype) * xv;
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
}

// High-Bandwidth Single-Token GGUF Matrix-Vector Multiply (`y[M] = W_gguf[M, K] @ x[K]`)
// Grid: (ceil(out_dim / 8), 1, 1), TG: (128, 1, 1) -> 8 rows/TG (2 rows/SG sharing float4 x!)
struct QmvGgufArgs {
    uint out_dim;
    uint in_dim;
    uint gguf_type;
    uint flags; // bit0: add_bias, bit1: add_residual, bit2: bias_is_bf16
};

kernel void qmv_gguf(
    const device uchar*  w    [[buffer(0)]],
    const device float*  x    [[buffer(1)]],
    const device ushort* bias [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant QmvGgufArgs& a   [[buffer(4)]],
    uint tg_pos               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row0  = (tg_pos << 3) + (sg_id << 1);
    if (row0 >= a.out_dim) return;
    bool has_r1 = (row0 + 1u) < a.out_dim;

    uint rb = gguf_row_bytes(a.in_dim, a.gguf_type);
    const device uchar* wr0 = w + ulong(row0) * ulong(rb);
    const device uchar* wr1 = has_r1 ? (wr0 + rb) : wr0;
    float acc0, acc1;
    gguf_dot_2rows(wr0, wr1, has_r1, x, a.in_dim, a.gguf_type, lane, acc0, acc1);

    if (lane == 0u) {
        uint b_bf16 = (a.flags >> 2u) & 1u;
        if ((a.flags & 1u) != 0u) acc0 += load_sb(bias, row0, b_bf16);
        if ((a.flags & 2u) != 0u) out[row0] += acc0;
        else out[row0] = acc0;
        if (has_r1) {
            if ((a.flags & 1u) != 0u) acc1 += load_sb(bias, row0 + 1u, b_bf16);
            if ((a.flags & 2u) != 0u) out[row0 + 1u] += acc1;
            else out[row0 + 1u] = acc1;
        }
    }
}

// ============================================================================
// 16. Model-Agnostic Fused Decode Kernels (MLX Q4 & GGUF):
//     - Fused Gate+Up+Activation (`silu(W_gate x) * (W_up x)` or GeGLU):
//       1 dispatch instead of 3, shares `x` in registers, ZERO DRAM traffic for gate/up!
//     - Fused Q+K+V Projection:
//       1 dispatch instead of 3, keeps `norm_out` hot in L1/L2 cache!
// ============================================================================

inline float apply_gated_act(float g, float u, uint use_geglu) {
    if (use_geglu != 0u) {
        float t = tanh(0.7978845608f * (g + 0.044715f * g * g * g));
        return (0.5f * g * (1.0f + t)) * u;
    }
    return (g / (1.0f + exp(-g))) * u;
}

struct FusedFfnQ4Args {
    uint out_dim;
    uint in_dim;
    uint is_bf16;
    uint use_geglu;
};

// Grid: (ceil(out_dim / 4), 1, 1), TG: (128, 1, 1) -> 4 output rows/TG, sharing x between gate & up!
kernel void qmv_q4_gated_ffn_fused(
    const device uint*   gw  [[buffer(0)]],
    const device ushort* gs  [[buffer(1)]],
    const device ushort* gb  [[buffer(2)]],
    const device uint*   uw  [[buffer(3)]],
    const device ushort* us  [[buffer(4)]],
    const device ushort* ub  [[buffer(5)]],
    const device float*  x   [[buffer(6)]],
    device float*        out [[buffer(7)]],
    constant FusedFfnQ4Args& a [[buffer(8)]],
    uint tg_pos              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos << 2) + sg_id;
    if (row >= a.out_dim) return;

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;
    uint rw = row * n_words;
    uint rs = row * n_groups;
    uint g_in_iter = lane >> 2;
    uint sub_pair  = (lane & 3u) << 1;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint w_off = (g << 3) + sub_pair;
            uint x_off = w_off << 3;
            float4 x0 = *(const device float4*)(x + x_off);
            float4 x1 = *(const device float4*)(x + x_off + 4u);
            float4 x2 = *(const device float4*)(x + x_off + 8u);
            float4 x3 = *(const device float4*)(x + x_off + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            uint2 qg = *(const device uint2*)(gw + rw + w_off);
            float sg_v = load_sb(gs, rs + g, a.is_bf16);
            float bg_v = load_sb(gb, rs + g, a.is_bf16);
            float dg = dot_nibbles8(qg.x, x0, x1) + dot_nibbles8(qg.y, x2, x3);
            acc_g += fma(sg_v, dg, bg_v * sum_x);

            uint2 qu = *(const device uint2*)(uw + rw + w_off);
            float su_v = load_sb(us, rs + g, a.is_bf16);
            float bu_v = load_sb(ub, rs + g, a.is_bf16);
            float du = dot_nibbles8(qu.x, x0, x1) + dot_nibbles8(qu.y, x2, x3);
            acc_u += fma(su_v, du, bu_v * sum_x);
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        out[row] = apply_gated_act(acc_g, acc_u, a.use_geglu);
    }
}

struct FusedFfnGgufArgs {
    uint out_dim;
    uint in_dim;
    uint gguf_type;
    uint use_geglu;
};

// Grid: (ceil(out_dim / 4), 1, 1), TG: (128, 1, 1) -> 4 output rows/TG, sharing float4 x between gate & up!
kernel void qmv_gguf_gated_ffn_fused(
    const device uchar* gw  [[buffer(0)]],
    const device uchar* uw  [[buffer(1)]],
    const device float* x   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant FusedFfnGgufArgs& a [[buffer(4)]],
    uint tg_pos             [[threadgroup_position_in_grid]],
    uint tid                [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos << 2) + sg_id;
    if (row >= a.out_dim) return;

    uint rb = gguf_row_bytes(a.in_dim, a.gguf_type);
    const device uchar* gr = gw + ulong(row) * ulong(rb);
    const device uchar* ur = uw + ulong(row) * ulong(rb);
    float acc_g, acc_u;
    gguf_dot_2rows(gr, ur, true, x, a.in_dim, a.gguf_type, lane, acc_g, acc_u);
    if (lane == 0u) {
        out[row] = apply_gated_act(acc_g, acc_u, a.use_geglu);
    }
}

struct FusedQkvQ4Args {
    uint q_dim;
    uint k_dim;
    uint v_dim;
    uint in_dim;
    uint is_bf16;
    uint bias_mask; // bit0=q_bias, bit1=k_bias, bit2=v_bias
    uint _p0;
    uint _p1;
};

// Fused Q+K+V Projection in 1 dispatch for MLX Q4 (g=64): 8 rows/TG (2 rows/SG sharing x)!
// Grid: (ceil((q_dim + k_dim + v_dim) / 8), 1, 1), TG: (128, 1, 1)
kernel void qmv_q4_qkv_fused(
    const device uint*   qw   [[buffer(0)]],
    const device ushort* qs   [[buffer(1)]],
    const device ushort* qb   [[buffer(2)]],
    const device ushort* qbi  [[buffer(3)]],
    const device uint*   kw   [[buffer(4)]],
    const device ushort* ks   [[buffer(5)]],
    const device ushort* kb   [[buffer(6)]],
    const device ushort* kbi  [[buffer(7)]],
    const device uint*   vw   [[buffer(8)]],
    const device ushort* vs   [[buffer(9)]],
    const device ushort* vb   [[buffer(10)]],
    const device ushort* vbi  [[buffer(11)]],
    const device float*  x    [[buffer(12)]],
    device float*        qout [[buffer(13)]],
    device float*        kout [[buffer(14)]],
    device float*        vout [[buffer(15)]],
    constant FusedQkvQ4Args& a [[buffer(16)]],
    uint tg_pos               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint g_row = (tg_pos << 3) + (sg_id << 1);
    uint tot   = a.q_dim + a.k_dim + a.v_dim;
    if (g_row >= tot) return;

    const device uint*   w;
    const device ushort* scales;
    const device ushort* biases;
    const device ushort* bias;
    device float*        out;
    uint row0, limit, has_bias;
    if (g_row < a.q_dim) {
        w = qw; scales = qs; biases = qb; bias = qbi; out = qout;
        row0 = g_row; limit = a.q_dim; has_bias = a.bias_mask & 1u;
    } else if (g_row < a.q_dim + a.k_dim) {
        w = kw; scales = ks; biases = kb; bias = kbi; out = kout;
        row0 = g_row - a.q_dim; limit = a.k_dim; has_bias = (a.bias_mask >> 1u) & 1u;
    } else {
        w = vw; scales = vs; biases = vb; bias = vbi; out = vout;
        row0 = g_row - a.q_dim - a.k_dim; limit = a.v_dim; has_bias = (a.bias_mask >> 2u) & 1u;
    }
    bool has_r1 = (row0 + 1u) < limit;

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;
    uint r0_w = row0 * n_words;
    uint r0_s = row0 * n_groups;
    uint g_in_iter = lane >> 2;
    uint sub_pair  = (lane & 3u) << 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint w_off = (g << 3) + sub_pair;
            uint x_off = w_off << 3;
            float4 x0 = *(const device float4*)(x + x_off);
            float4 x1 = *(const device float4*)(x + x_off + 4u);
            float4 x2 = *(const device float4*)(x + x_off + 8u);
            float4 x3 = *(const device float4*)(x + x_off + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            uint2 q0 = *(const device uint2*)(w + r0_w + w_off);
            float s0 = load_sb(scales, r0_s + g, a.is_bf16);
            float b0 = load_sb(biases, r0_s + g, a.is_bf16);
            acc0 += fma(s0, dot_nibbles8(q0.x, x0, x1) + dot_nibbles8(q0.y, x2, x3), b0 * sum_x);

            if (has_r1) {
                uint2 q1 = *(const device uint2*)(w + r0_w + n_words + w_off);
                float s1 = load_sb(scales, r0_s + n_groups + g, a.is_bf16);
                float b1 = load_sb(biases, r0_s + n_groups + g, a.is_bf16);
                acc1 += fma(s1, dot_nibbles8(q1.x, x0, x1) + dot_nibbles8(q1.y, x2, x3), b1 * sum_x);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (has_bias != 0u) acc0 += load_sb(bias, row0, a.is_bf16);
        out[row0] = acc0;
        if (has_r1) {
            if (has_bias != 0u) acc1 += load_sb(bias, row0 + 1u, a.is_bf16);
            out[row0 + 1u] = acc1;
        }
    }
}

struct FusedQkvGgufArgs {
    uint q_dim;
    uint k_dim;
    uint v_dim;
    uint in_dim;
    uint q_type;
    uint k_type;
    uint v_type;
    uint bias_mask; // bit0=q_bias, bit1=k_bias, bit2=v_bias, bit3=bias_bf16
};

// Fused Q+K+V Projection in 1 dispatch for GGUF (supports mixed types across Q/K/V, e.g. Q4_K + Q6_K!):
// Grid: (ceil((q_dim + k_dim + v_dim) / 8), 1, 1), TG: (128, 1, 1)
kernel void qmv_gguf_qkv_fused(
    const device uchar*  qw   [[buffer(0)]],
    const device ushort* qbi  [[buffer(1)]],
    const device uchar*  kw   [[buffer(2)]],
    const device ushort* kbi  [[buffer(3)]],
    const device uchar*  vw   [[buffer(4)]],
    const device ushort* vbi  [[buffer(5)]],
    const device float*  x    [[buffer(6)]],
    device float*        qout [[buffer(7)]],
    device float*        kout [[buffer(8)]],
    device float*        vout [[buffer(9)]],
    constant FusedQkvGgufArgs& a [[buffer(10)]],
    uint tg_pos               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint g_row = (tg_pos << 3) + (sg_id << 1);
    uint tot   = a.q_dim + a.k_dim + a.v_dim;
    if (g_row >= tot) return;

    const device uchar*  w;
    const device ushort* bias;
    device float*        out;
    uint row0, limit, gtype, has_bias;
    if (g_row < a.q_dim) {
        w = qw; bias = qbi; out = qout;
        row0 = g_row; limit = a.q_dim; gtype = a.q_type; has_bias = a.bias_mask & 1u;
    } else if (g_row < a.q_dim + a.k_dim) {
        w = kw; bias = kbi; out = kout;
        row0 = g_row - a.q_dim; limit = a.k_dim; gtype = a.k_type; has_bias = (a.bias_mask >> 1u) & 1u;
    } else {
        w = vw; bias = vbi; out = vout;
        row0 = g_row - a.q_dim - a.k_dim; limit = a.v_dim; gtype = a.v_type; has_bias = (a.bias_mask >> 2u) & 1u;
    }
    bool has_r1 = (row0 + 1u) < limit;
    uint rb = gguf_row_bytes(a.in_dim, gtype);
    const device uchar* wr0 = w + ulong(row0) * ulong(rb);
    const device uchar* wr1 = has_r1 ? (wr0 + rb) : wr0;
    float acc0, acc1;
    gguf_dot_2rows(wr0, wr1, has_r1, x, a.in_dim, gtype, lane, acc0, acc1);
    if (lane == 0u) {
        uint b_bf16 = (a.bias_mask >> 3u) & 1u;
        if (has_bias != 0u) acc0 += load_sb(bias, row0, b_bf16);
        out[row0] = acc0;
        if (has_r1) {
            if (has_bias != 0u) acc1 += load_sb(bias, row0 + 1u, b_bf16);
            out[row0 + 1u] = acc1;
        }
    }
}

// Unified Hardware-MMA `simdgroup_half8x8` Batched GEMM for ALL GGUF Quantization Formats!
// Feeds the EXACT SAME 32x32x32 Apple M4 MMA tile core directly from GGUF super-blocks!
// Grid: (ceil(out_dim / 32), ceil(batch / 32), 1), TG: (128, 1, 1)
struct QmmGgufArgs {
    uint out_dim;
    uint in_dim;
    uint batch;
    uint gguf_type;
    uint flags; // bit0: add_bias, bit1: add_residual, bit2: bias_is_bf16
    uint _p0;
    uint _p1;
    uint _p2;
};

// Cooperative 8-weight sub-block dequantizer (`k0` is a multiple of 8) into threadgroup `half` tile!
// When `GTYPE != 0u`, Metal dead-code-eliminates ALL other 21 quant branches at compile time,
// eliminating register spill on Apple M4 GPU! (`GTYPE == 0u` dispatches runtime `gtype_rt` for all 22 formats.)
template <uint GTYPE>
inline void gguf_dequant_8_to_sh_t(
    const device uchar* wr,
    uint k0,
    uint in_dim,
    uint gtype_rt,
    threadgroup half* w_dst
) {
    const uint gtype = (GTYPE != 0u) ? GTYPE : gtype_rt;
    if (k0 + 7u >= in_dim) {
        for (uint j = 0u; j < 8u; ++j) {
            uint kg = k0 + j;
            w_dst[j] = (kg < in_dim) ? half(gguf_dequant_elem(wr, kg, gtype)) : half(0.0h);
        }
        return;
    }
    if (gtype == 12u) {
        // Fast 8-weight sub-block Q4_K decode (1 scale lookup for all 8 weights!)
        const device uchar* blk = wr + (k0 >> 8) * 144u;
        float d = gguf_load_f16_unaligned(blk);
        float dmin = gguf_load_f16_unaligned(blk + 2u);
        uint r = k0 & 255u;
        uint chunk = r >> 6;
        uint in64 = r & 63u;
        uint sb = chunk * 2u + (in64 >> 5);
        uchar sc, mn;
        get_scale_min_k4(sb, blk + 4u, sc, mn);
        half ds = half(d * float(sc));
        half dm = half(-dmin * float(mn));
        const device uchar* qp = blk + 16u + chunk * 32u + (in64 & 31u);
        if (in64 < 32u) {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = fma(half(qp[j] & 0xFu), ds, dm);
        } else {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = fma(half(qp[j] >> 4u), ds, dm);
        }
    } else if (gtype == 13u) {
        // Fast 8-weight sub-block Q5_K decode (1 scale lookup for all 8 weights, FP32 FMA before half!)
        const device uchar* blk = wr + (k0 >> 8) * 176u;
        float d = gguf_load_f16_unaligned(blk);
        float dmin = gguf_load_f16_unaligned(blk + 2u);
        uint r = k0 & 255u;
        uint chunk = r >> 6;
        uint in64 = r & 63u;
        uint l = in64 & 31u;
        uint sb = chunk * 2u + (in64 >> 5);
        uchar sc, mn;
        get_scale_min_k4(sb, blk + 4u, sc, mn);
        float ds = d * float(sc);
        float dm = -dmin * float(mn);
        const device uchar* qp = blk + 48u + chunk * 32u + l;
        const device uchar* hp = blk + 16u + l;
        uchar hmask = uchar(1u << sb);
        if (in64 < 32u) {
            for (uint j = 0u; j < 8u; ++j) {
                uint q = uint(qp[j] & 0xFu) + (((hp[j] & hmask) != 0u) ? 16u : 0u);
                w_dst[j] = half(fma(float(q), ds, dm));
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint q = uint(qp[j] >> 4u) + (((hp[j] & hmask) != 0u) ? 16u : 0u);
                w_dst[j] = half(fma(float(q), ds, dm));
            }
        }
    } else if (gtype == 14u) {
        // Fast 8-weight sub-block Q6_K decode (1 scale lookup for all 8 weights!)
        const device uchar* blk = wr + (k0 >> 8) * 210u;
        float d = gguf_load_f16_unaligned(blk + 208u);
        uint r = k0 & 255u;
        uint half_i = r >> 7;
        uint in128 = r & 127u;
        uint q_grp = in128 >> 5;
        uint l = in128 & 31u;
        uint is = l >> 4;
        const device uchar* ql = blk + half_i * 64u + (((q_grp & 1u) == 0u) ? 0u : 32u) + l;
        const device uchar* qh = blk + 128u + half_i * 32u + l;
        const device int8_t* sc = (const device int8_t*)(blk + 192u + half_i * 8u);
        float s = d * float(sc[is + q_grp * 2u]);
        uint qh_sh = q_grp * 2u;
        if (q_grp < 2u) {
            for (uint j = 0u; j < 8u; ++j) {
                uint q = uint(ql[j] & 0xFu) | (((uint(qh[j]) >> qh_sh) & 3u) << 4u);
                w_dst[j] = half(s * float(int(q) - 32));
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint q = uint(ql[j] >> 4u) | (((uint(qh[j]) >> qh_sh) & 3u) << 4u);
                w_dst[j] = half(s * float(int(q) - 32));
            }
        }
    } else if (gtype == 2u) {
        // Fast 8-weight Q4_0 decode (1 f16 scale load for all 8 weights!)
        const device uchar* blk = wr + (k0 >> 5) * 18u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 31u;
        const device uchar* qp = blk + 2u + (r & 15u);
        if (r < 16u) {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(float(int(qp[j] & 0xFu) - 8) * d);
        } else {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(float(int(qp[j] >> 4u) - 8) * d);
        }
    } else if (gtype == 8u) {
        // Fast 8-weight Q8_0 decode (1 f16 scale load for all 8 weights!)
        const device uchar* blk = wr + (k0 >> 5) * 34u;
        float d = gguf_load_f16_unaligned(blk);
        const device int8_t* qp = (const device int8_t*)(blk + 2u + (k0 & 31u));
        for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(float(qp[j]) * d);
    } else if (gtype == 16u) {
        // Fast 8-weight sub-vector IQ2_XXS decode
        const device uchar* blk = wr + (k0 >> 8) * 66u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        const device uchar* p = blk + 2u + ib32 * 8u;
        uint aux = uint(p[4u]) | (uint(p[5u]) << 8u) | (uint(p[6u]) << 16u) | (uint(p[7u]) << 24u);
        float db = d * (0.5f + float(aux >> 28u)) * 0.25f;
        ulong grid = IQ2XXS_GRID[p[l]];
        uchar signs = KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
        for (uint j = 0u; j < 8u; ++j) {
            float gv = float((grid >> (8u * j)) & 0xFFul);
            w_dst[j] = half(((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv));
        }
    } else if (gtype == 10u) {
        // Fast 8-weight Q2_K decode
        const device uchar* blk = wr + (k0 >> 8) * 84u;
        float d = gguf_load_f16_unaligned(blk + 80u);
        float dmin = gguf_load_f16_unaligned(blk + 82u);
        uint r = k0 & 255u;
        uint half_i = r >> 7;
        uint in128 = r & 127u;
        uint jg = in128 >> 5;
        uint in32 = in128 & 31u;
        uchar sc = blk[(half_i << 3) + (jg << 1) + (in32 >> 4)];
        float dl = d * float(sc & 0xFu);
        float ml = -dmin * float(sc >> 4u);
        uint sh = jg << 1;
        const device uchar* qp = blk + 16u + (half_i << 5) + in32;
        for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(fma(float((qp[j] >> sh) & 3u), dl, ml));
    } else if (gtype == 18u) {
        // Fast 8-weight sub-vector IQ3_XXS decode
        const device uchar* blk = wr + (k0 >> 8) * 98u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        const device uchar* p = blk + 66u + ib32 * 4u;
        uint aux = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
        float db = d * (0.5f + float(aux >> 28u)) * 0.5f;
        uchar signs = KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
        uint g1 = IQ3XXS_GRID[blk[2u + ib32 * 8u + 2u * l]];
        uint g2 = IQ3XXS_GRID[blk[2u + ib32 * 8u + 2u * l + 1u]];
        for (uint j = 0u; j < 4u; ++j) {
            float v1 = float((g1 >> (8u * j)) & 0xFFu);
            float v2 = float((g2 >> (8u * j)) & 0xFFu);
            w_dst[j]      = half(((signs & (1u << j)) != 0u) ? (-db * v1) : (db * v1));
            w_dst[j + 4u] = half(((signs & (1u << (j + 4u))) != 0u) ? (-db * v2) : (db * v2));
        }
    } else if (gtype == 21u) {
        // Fast 8-weight sub-vector IQ3_S decode
        const device uchar* blk = wr + (k0 >> 8) * 110u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        uchar sc_b = blk[106u + (ib32 >> 1)];
        uint sc4 = ((ib32 & 1u) == 0u) ? uint(sc_b & 0xFu) : uint(sc_b >> 4u);
        float db = d * float(1u + 2u * sc4);
        uint qh_b = uint(blk[66u + ib32]);
        uint g1 = IQ3S_GRID[uint(blk[2u + ib32 * 8u + 2u * l])      | ((qh_b << (8u - 2u * l)) & 256u)];
        uint g2 = IQ3S_GRID[uint(blk[2u + ib32 * 8u + 2u * l + 1u]) | ((qh_b << (7u - 2u * l)) & 256u)];
        uchar signs = blk[74u + ib32 * 4u + l];
        for (uint j = 0u; j < 4u; ++j) {
            float v1 = float((g1 >> (8u * j)) & 0xFFu);
            float v2 = float((g2 >> (8u * j)) & 0xFFu);
            w_dst[j]      = half(((signs & (1u << j)) != 0u) ? (-db * v1) : (db * v1));
            w_dst[j + 4u] = half(((signs & (1u << (j + 4u))) != 0u) ? (-db * v2) : (db * v2));
        }
    } else if (gtype == 22u) {
        // Fast 8-weight sub-vector IQ2_S decode
        const device uchar* blk = wr + (k0 >> 8) * 82u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        uchar sc_b = blk[74u + ib32];
        uint sc4 = (l < 2u) ? uint(sc_b & 0xFu) : uint(sc_b >> 4u);
        float db = d * (0.5f + float(sc4)) * 0.25f;
        ulong grid = IQ2S_GRID[uint(blk[2u + ib32 * 4u + l]) | ((uint(blk[66u + ib32]) << (8u - 2u * l)) & 0x300u)];
        uchar signs = blk[34u + ib32 * 4u + l];
        for (uint j = 0u; j < 8u; ++j) {
            float gv = float((grid >> (8u * j)) & 0xFFul);
            w_dst[j] = half(((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv));
        }
    } else if (gtype == 6u) {
        // Fast 8-weight Q5_0 decode
        const device uchar* blk = wr + (k0 >> 5) * 22u;
        float d = gguf_load_f16_unaligned(blk);
        uint qh = uint(blk[2]) | (uint(blk[3]) << 8u) | (uint(blk[4]) << 16u) | (uint(blk[5]) << 24u);
        uint r = k0 & 31u;
        uint j0 = r & 15u;
        const device uchar* qp = blk + 6u + j0;
        if (r < 16u) {
            for (uint j = 0u; j < 8u; ++j) {
                uint lo = uint(qp[j] & 0xFu);
                uint hi = ((qh >> (j0 + j)) << 4u) & 0x10u;
                w_dst[j] = half(float(int(lo | hi) - 16) * d);
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint lo = uint(qp[j] >> 4u);
                uint hi = (qh >> (j0 + j + 12u)) & 0x10u;
                w_dst[j] = half(float(int(lo | hi) - 16) * d);
            }
        }
    } else if (gtype == 17u) {
        // Fast 8-weight sub-vector IQ2_XS decode
        const device uchar* blk = wr + (k0 >> 8) * 74u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        uchar sc = blk[66u + ib32];
        float db = d * (0.5f + float((l < 2u) ? (sc & 0xFu) : (sc >> 4u))) * 0.25f;
        uint qoff = 2u + 2u * (4u * ib32 + l);
        uint q16 = uint(blk[qoff]) | (uint(blk[qoff + 1u]) << 8u);
        ulong grid = IQ2XS_GRID[q16 & 511u];
        uchar signs = KSIGNS_IQ2XS[q16 >> 9u];
        for (uint j = 0u; j < 8u; ++j) {
            float gv = float((grid >> (8u * j)) & 0xFFul);
            w_dst[j] = half(((signs & (1u << j)) != 0u) ? (-db * gv) : (db * gv));
        }
    } else if (gtype == 23u) {
        // Fast 8-weight sub-block IQ4_XS decode
        const device uchar* blk = wr + (k0 >> 8) * 136u;
        float d = gguf_load_f16_unaligned(blk);
        uint sh = uint(blk[2]) | (uint(blk[3]) << 8u);
        uint r = k0 & 255u;
        uint ib = r >> 5;
        uint sl = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu;
        float dl = d * float(int(sl | (((sh >> (2u * ib)) & 3u) << 4u)) - 32);
        uint in32 = r & 31u;
        const device uchar* qp = blk + 8u + ib * 16u + (in32 & 15u);
        if (in32 < 16u) {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(dl * float(KVALUES_IQ4NL[qp[j] & 0xFu]));
        } else {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(dl * float(KVALUES_IQ4NL[qp[j] >> 4u]));
        }
    } else if (gtype == 20u) {
        // Fast 8-weight sub-block IQ4_NL decode
        const device uchar* blk = wr + (k0 >> 5) * 18u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 31u;
        const device uchar* qp = blk + 2u + (r & 15u);
        if (r < 16u) {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(d * float(KVALUES_IQ4NL[qp[j] & 0xFu]));
        } else {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(d * float(KVALUES_IQ4NL[qp[j] >> 4u]));
        }
    } else if (gtype == 39u) {
        // Fast 8-weight sub-block MXFP4 decode
        const device uchar* blk = wr + (k0 >> 5) * 17u;
        float d = gguf_e8m0_to_fp32_half(blk[0]);
        uint r = k0 & 31u;
        const device uchar* qp = blk + 1u + (r & 15u);
        if (r < 16u) {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(d * float(KVALUES_MXFP4[qp[j] & 0xFu]));
        } else {
            for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(d * float(KVALUES_MXFP4[qp[j] >> 4u]));
        }
    } else if (gtype == 44u) {
        // Fast 8-weight sub-block OCP MXFP8 decode
        const device uchar* blk = wr + (k0 >> 5) * 33u;
        float d = gguf_e8m0_to_fp32(blk[0]);
        const device uchar* qp = blk + 1u + (k0 & 31u);
        for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(d * gguf_f8_e4m3_to_fp32(qp[j]));
    } else if (gtype == 1u) {
        const device half* hp = ((const device half*)wr) + k0;
        *(threadgroup half4*)(w_dst)      = *(const device half4*)(hp);
        *(threadgroup half4*)(w_dst + 4u) = *(const device half4*)(hp + 4u);
    } else if (gtype == 30u) {
        const device ushort* bp = ((const device ushort*)wr) + k0;
        for (uint j = 0u; j < 8u; ++j) w_dst[j] = half(as_type<float>(uint(bp[j]) << 16u));
    } else if (gtype == 100u) {
        const device float* fp = ((const device float*)wr) + k0;
        *(threadgroup half4*)(w_dst)      = half4(*(const device float4*)(fp));
        *(threadgroup half4*)(w_dst + 4u) = half4(*(const device float4*)(fp + 4u));
    } else {
        for (uint j = 0u; j < 8u; ++j) {
            w_dst[j] = half(gguf_dequant_elem(wr, k0 + j, gtype));
        }
    }
}

inline void gguf_dequant_8_to_sh(
    const device uchar* wr,
    uint k0,
    uint in_dim,
    uint gtype,
    threadgroup half* w_dst
) {
    gguf_dequant_8_to_sh_t<0u>(wr, k0, in_dim, gtype, w_dst);
}

kernel void qmm_simd_gguf(
    const device uchar*  w    [[buffer(0)]],
    const device float*  x    [[buffer(1)]],
    const device ushort* bias [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant QmmGgufArgs& a   [[buffer(4)]],
    uint2 tg_pos              [[threadgroup_position_in_grid]],
    uint2 tid2                [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    constexpr uint STRIDE = 36u;
    threadgroup half  sh_X[32u * STRIDE];
    threadgroup half  sh_W[32u * STRIDE];
    threadgroup float sh_C[32u * 32u];

    uint sg_id = tid >> 5;
    uint sg_b  = (sg_id >> 1) * 16u;
    uint sg_n  = (sg_id & 1u) * 16u;

    uint n_base = tg_pos.x * 32u;
    uint b_base = tg_pos.y * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint loc_r  = tid >> 2;
    uint loc_w  = tid & 3u;
    uint loc_k0 = loc_w << 3;

    uint x_b_idx = b_base + loc_r;
    uint w_row   = n_base + loc_r;
    bool valid_x = (x_b_idx < a.batch);
    bool valid_w = (w_row < a.out_dim);
    uint rb = gguf_row_bytes(a.in_dim, a.gguf_type);
    const device uchar* wr = valid_w ? (w + ulong(w_row) * ulong(rb)) : w;

    for (uint k_base = 0u; k_base < a.in_dim; k_base += 32u) {
        uint x_dst = loc_r * STRIDE + loc_k0;
        if (valid_x && (k_base + loc_k0 + 7u < a.in_dim)) {
            const device float* xp = x + ulong(x_b_idx) * ulong(a.in_dim) + k_base + loc_k0;
            *(threadgroup half4*)(sh_X + x_dst)      = half4(*(const device float4*)(xp));
            *(threadgroup half4*)(sh_X + x_dst + 4u) = half4(*(const device float4*)(xp + 4u));
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint kg = k_base + loc_k0 + j;
                sh_X[x_dst + j] = (valid_x && kg < a.in_dim) ? half(x[ulong(x_b_idx) * ulong(a.in_dim) + kg]) : half(0.0h);
            }
        }

        uint w_dst = loc_r * STRIDE + loc_k0;
        if (valid_w && (k_base + loc_k0 < a.in_dim)) {
            gguf_dequant_8_to_sh(wr, k_base + loc_k0, a.in_dim, a.gguf_type, sh_W + w_dst);
        } else {
            *(threadgroup half4*)(sh_W + w_dst)      = half4(0.0h);
            *(threadgroup half4*)(sh_W + w_dst + 4u) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, &sh_X[(sg_b + 0u) * STRIDE + kk], STRIDE);
            simdgroup_load(A1, &sh_X[(sg_b + 8u) * STRIDE + kk], STRIDE);
            simdgroup_load(B0, &sh_W[(sg_n + 0u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, &sh_W[(sg_n + 8u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, A0, B0, acc00);
            simdgroup_multiply_accumulate(acc01, A0, B1, acc01);
            simdgroup_multiply_accumulate(acc10, A1, B0, acc10);
            simdgroup_multiply_accumulate(acc11, A1, B1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sh_C[(sg_b + 0u) * 32u + (sg_n + 0u)], 32u);
    simdgroup_store(acc01, &sh_C[(sg_b + 0u) * 32u + (sg_n + 8u)], 32u);
    simdgroup_store(acc10, &sh_C[(sg_b + 8u) * 32u + (sg_n + 0u)], 32u);
    simdgroup_store(acc11, &sh_C[(sg_b + 8u) * 32u + (sg_n + 8u)], 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        ulong out_row_base = ulong(x_b_idx) * ulong(a.out_dim);
        for (uint j = 0u; j < 8u; ++j) {
            uint row = n_base + loc_k0 + j;
            if (row < a.out_dim) {
                float v = sh_C[loc_r * 32u + loc_k0 + j];
                if ((a.flags & 1u) != 0u) v += load_sb(bias, row, (a.flags >> 2u) & 1u);
                if ((a.flags & 2u) != 0u) out[out_row_base + row] += v;
                else out[out_row_base + row] = v;
            }
        }
    }
}

// ============================================================================
// 16. Zero-Disk On-The-Fly MoE Expert Repacker (Q4 / Q8 / F16 / BF16 -> RHT-Q2 / RHT-Q3 / Q4)
//     100% SIMD-group registers (TG = 32 lanes = 1 warp, ZERO threadgroup memory, ZERO barriers!).
//     Converts a full 35B MoE checkpoint directly from original `.safetensors` into resident
//     RHT-Q2/RHT-Q3 MTLBuffers in ~0.2s GPU time with ZERO bytes duplicated on disk!
//     Grid: (cols / 64, rows, num_experts), TG: (32, 1, 1)
// ============================================================================
struct RepackRhtArgs {
    uint  num_experts;
    uint  rows;
    uint  cols;         // multiple of 64
    uint  in_bits;      // 4, 8, or 16 (dense F16/BF16)
    uint  in_is_bf16;   // 0=F16, 1=BF16
    uint  out_bits;     // 2, 3, or 4
    uint  apply_rht;    // 0 or 1
    float clip_sigma;   // 0.0 (none) or 1.85 (Q2 Gaussian clip)
    uint  record_bytes;
    uint  dst_w_off;
    uint  dst_s_off;
    uint  dst_b_off;
};

kernel void repack_expert_to_rht_affine(
    const device uchar*  src_w     [[buffer(0)]],
    const device ushort* src_s     [[buffer(1)]],
    const device ushort* src_b     [[buffer(2)]],
    device uchar*        dst_arena [[buffer(3)]],
    constant RepackRhtArgs& a      [[buffer(4)]],
    uint3 tg_pos                   [[threadgroup_position_in_grid]],
    uint3 tid3                     [[thread_position_in_threadgroup]]
) {
    uint lane = tid3.x;
    uint n_groups = a.cols >> 6;
    uint g = tg_pos.x;
    uint r = tg_pos.y;
    uint e = tg_pos.z;
    if (g >= n_groups || r >= a.rows || e >= a.num_experts) return;

    ulong er_idx = ulong(e) * ulong(a.rows) + ulong(r);
    ulong sb_idx_in = er_idx * ulong(n_groups) + ulong(g);

    float v0, v1;
    if (a.in_bits == 4u) {
        float s_in = load_sb(src_s, uint(sb_idx_in), a.in_is_bf16);
        float b_in = load_sb(src_b, uint(sb_idx_in), a.in_is_bf16);
        ulong w_off = er_idx * ulong(a.cols >> 1) + ulong(g) * 32ul + ulong(lane);
        uchar p = src_w[w_off];
        v0 = float(p & 0xFu) * s_in + b_in;
        v1 = float(p >> 4u) * s_in + b_in;
    } else if (a.in_bits == 8u) {
        float s_in = load_sb(src_s, uint(sb_idx_in), a.in_is_bf16);
        float b_in = load_sb(src_b, uint(sb_idx_in), a.in_is_bf16);
        ulong w_off = er_idx * ulong(a.cols) + ulong(g) * 64ul + ulong(lane << 1);
        v0 = float(src_w[w_off]) * s_in + b_in;
        v1 = float(src_w[w_off + 1ul]) * s_in + b_in;
    } else {
        // Dense F16 or BF16 (`in_bits == 16`)
        const device ushort* src_u16 = (const device ushort*)src_w;
        ulong u_off = er_idx * ulong(a.cols) + ulong(g) * 64ul + ulong(lane << 1);
        v0 = load_sb(src_u16, uint(u_off), a.in_is_bf16);
        v1 = load_sb(src_u16, uint(u_off + 1ul), a.in_is_bf16);
    }

    if (a.apply_rht != 0u) {
        uint i0 = lane << 1;
        uint i1 = i0 + 1u;
        v0 *= RHT64_SIGNS[i0];
        v1 *= RHT64_SIGNS[i1];
        float t0 = v0 + v1;
        float t1 = v0 - v1;
        v0 = t0;
        v1 = t1;
        for (uint s = 1u; s < 32u; s <<= 1) {
            float o0 = simd_shuffle_xor(v0, ushort(s));
            float o1 = simd_shuffle_xor(v1, ushort(s));
            bool lo = (lane & s) == 0u;
            v0 = lo ? (v0 + o0) : (o0 - v0);
            v1 = lo ? (v1 + o1) : (o1 - v1);
        }
        v0 *= 0.125f;
        v1 *= 0.125f;
    }

    if (a.clip_sigma > 0.0f) {
        float mean = simd_sum(v0 + v1) * (1.0f / 64.0f);
        float d0 = v0 - mean;
        float d1 = v1 - mean;
        float sd = sqrt(simd_sum(d0 * d0 + d1 * d1) * (1.0f / 64.0f) + 1e-8f);
        float lo_c = mean - a.clip_sigma * sd;
        float hi_c = mean + a.clip_sigma * sd;
        v0 = clamp(v0, lo_c, hi_c);
        v1 = clamp(v1, lo_c, hi_c);
    }

    float q_max = float((1u << a.out_bits) - 1u);
    float mn = simd_min(min(v0, v1));
    float mx = simd_max(max(v0, v1));
    float scale = (mx > mn) ? ((mx - mn) / q_max) : 1.0f;
    float inv_s = (mx > mn) ? (q_max / (mx - mn)) : 0.0f;

    device uchar* dst_rec = dst_arena + ulong(e) * ulong(a.record_bytes);
    ulong sb_idx_out = ulong(r) * ulong(n_groups) + ulong(g);
    if (lane == 0u) {
        ((device half*)(dst_rec + a.dst_s_off))[sb_idx_out] = half(scale);
        ((device half*)(dst_rec + a.dst_b_off))[sb_idx_out] = half(mn);
    }

    uint q0 = uint(clamp(rint((v0 - mn) * inv_s), 0.0f, q_max));
    uint q1 = uint(clamp(rint((v1 - mn) * inv_s), 0.0f, q_max));
    device uchar* dst_w = dst_rec + a.dst_w_off;

    if (a.out_bits == 4u) {
        ulong out_off = ulong(r) * ulong(n_groups) * 32ul + ulong(g) * 32ul + ulong(lane);
        dst_w[out_off] = uchar(q0 | (q1 << 4u));
    } else if (a.out_bits == 2u) {
        uint pair = q0 | (q1 << 2u);
        uint next_pair = simd_shuffle_down(pair, 1u);
        if ((lane & 1u) == 0u) {
            ulong out_off = ulong(r) * ulong(n_groups) * 16ul + ulong(g) * 16ul + ulong(lane >> 1);
            dst_w[out_off] = uchar(pair | (next_pair << 4u));
        }
    } else {
        // out_bits == 3: 8 weights (4 lanes) -> 3 bytes (exact MLX Q3 layout)
        uint p0 = q0 | (q1 << 3u);
        uint p1 = simd_shuffle_down(p0, 1u);
        uint p2 = simd_shuffle_down(p0, 2u);
        uint p3 = simd_shuffle_down(p0, 3u);
        if ((lane & 3u) == 0u) {
            uint blk = lane >> 2;
            uint v24 = p0 | (p1 << 6u) | (p2 << 12u) | (p3 << 18u);
            ulong out_off = ulong(r) * ulong(n_groups) * 24ul + ulong(g) * 24ul + ulong(blk) * 3ul;
            dst_w[out_off + 0ul] = uchar(v24 & 0xFFu);
            dst_w[out_off + 1ul] = uchar((v24 >> 8u) & 0xFFu);
            dst_w[out_off + 2ul] = uchar((v24 >> 16u) & 0xFFu);
        }
    }
}

// ============================================================================
// 17. Model-Agnostic Kernel Fusions (Zero Quality Loss) & Dense RHT-Q2/Q3 Kernels:
//     - `gdn_conv1d_silu_norm_qk`: fuses 4-tap causal conv1d + SiLU + Q/K L2 norm
//     - `gdn_gated_delta_rms_norm_gated`: fuses GatedDeltaNet recurrence + per-head
//       RMSNormGated, loading q/k/g/beta ONCE per head (128x fewer exp/log ops!)
//     - `qmv_q4_multi4`: fuses 4 Q4 g=64 projections sharing one input vector `x`
//     - `hc_up_mix_q4_fused`: fuses HyperConnection silu/inject + Q4 up + stream mix
//     - `switch_down_weighted_add_tmpl<BITS, IS_BF16>`: branch-free templated MoE down
//       with bit2 overwrite flag (eliminates `zero_buf_f32`)
//     - `qmv_qbits_g64_tmpl<BITS>` & `qmv_qbits_gated_ffn_fused_tmpl<BITS>`:
//       fast branch-free dense Q2/Q3 g=64 F16 GEMV & fused SwiGLU/GeGLU
// ============================================================================

struct ConvNormQkArgs {
    uint  conv_dim;
    uint  num_k_heads;
    uint  head_k_dim;
    uint  head_v_dim;
    uint  is_bf16;
    float eps;
    float inv_scale;
    uint  _pad;
};

// Grid: (2 * num_k_heads + num_v_heads, 1, 1), TG: (128, 1, 1)
kernel void gdn_conv1d_silu_norm_qk(
    const device float*  qkv_in     [[buffer(0)]],
    device float*        conv_state [[buffer(1)]],
    const device ushort* conv_w     [[buffer(2)]],
    device float*        qkv_out    [[buffer(3)]],
    constant ConvNormQkArgs& a      [[buffer(4)]],
    uint tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    uint D = a.conv_dim;
    uint two_hk = a.num_k_heads << 1;
    bool is_v = tg_pos >= two_hk;
    uint hd = is_v ? a.head_v_dim : a.head_k_dim;
    uint base = is_v
        ? (two_hk * a.head_k_dim + (tg_pos - two_hk) * a.head_v_dim)
        : (tg_pos * a.head_k_dim);

    float y = 0.0f;
    uint c = base + tid;
    if (tid < hd && c < D) {
        float s0 = conv_state[0u * D + c];
        float s1 = conv_state[1u * D + c];
        float s2 = conv_state[2u * D + c];
        float s3 = qkv_in[c];

        conv_state[0u * D + c] = s1;
        conv_state[1u * D + c] = s2;
        conv_state[2u * D + c] = s3;

        uint wb = c * 4u;
        float w0 = load_sb(conv_w, wb + 0u, a.is_bf16);
        float w1 = load_sb(conv_w, wb + 1u, a.is_bf16);
        float w2 = load_sb(conv_w, wb + 2u, a.is_bf16);
        float w3 = load_sb(conv_w, wb + 3u, a.is_bf16);

        float raw = fma(s0, w0, fma(s1, w1, fma(s2, w2, s3 * w3)));
        y = raw / (1.0f + exp(-raw));
    }

    if (is_v) {
        if (tid < hd && c < D) {
            qkv_out[c] = y;
        }
        return;
    }

    float sg_s = simd_sum(y * y);
    threadgroup float sh[4];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    if (lane == 0u) sh[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = sh[0] + sh[1] + sh[2] + sh[3];
    bool is_k = tg_pos >= a.num_k_heads;
    float factor = rsqrt(total + a.eps) * (is_k ? 1.0f : a.inv_scale);
    if (tid < hd && c < D) {
        qkv_out[c] = y * factor;
    }
}

// Generic 4-matrix Q4 g=64 projection sharing ONE input vector `x` (8 rows/TG = 2 rows/SG, exact `qmv_q4` speed!)
// Precondition: d0, d1, d2, d3 are even (or any multiple of 2) so both rows of a SIMD group belong to the same matrix.
// Grid: (ceil((d0 + d1 + d2 + d3) / 8), 1, 1), TG: (128, 1, 1)
struct Multi4Q4Args {
    uint d0;
    uint d1;
    uint d2;
    uint d3;
    uint in_dim;
    uint is_bf16;
    uint _p0;
    uint _p1;
};

kernel void qmv_q4_multi4(
    const device uint*   w0   [[buffer(0)]],
    const device ushort* s0   [[buffer(1)]],
    const device ushort* b0   [[buffer(2)]],
    const device uint*   w1   [[buffer(3)]],
    const device ushort* s1   [[buffer(4)]],
    const device ushort* b1   [[buffer(5)]],
    const device uint*   w2   [[buffer(6)]],
    const device ushort* s2   [[buffer(7)]],
    const device ushort* b2   [[buffer(8)]],
    const device uint*   w3   [[buffer(9)]],
    const device ushort* s3   [[buffer(10)]],
    const device ushort* b3   [[buffer(11)]],
    const device float*  x    [[buffer(12)]],
    device float*        out0 [[buffer(13)]],
    device float*        out1 [[buffer(14)]],
    device float*        out2 [[buffer(15)]],
    device float*        out3 [[buffer(16)]],
    constant Multi4Q4Args& a  [[buffer(17)]],
    uint tg_pos               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint grow0 = (tg_pos << 3) + (sg_id << 1);
    uint c1 = a.d0;
    uint c2 = c1 + a.d1;
    uint c3 = c2 + a.d2;
    uint c4 = c3 + a.d3;
    if (grow0 >= c4) return;

    const device uint*   wm;
    const device ushort* sm;
    const device ushort* bm;
    device float*        dst;
    uint row0;
    uint max_r;
    if (grow0 < c1) {
        wm = w0; sm = s0; bm = b0; dst = out0; row0 = grow0;      max_r = a.d0;
    } else if (grow0 < c2) {
        wm = w1; sm = s1; bm = b1; dst = out1; row0 = grow0 - c1; max_r = a.d1;
    } else if (grow0 < c3) {
        wm = w2; sm = s2; bm = b2; dst = out2; row0 = grow0 - c2; max_r = a.d2;
    } else {
        wm = w3; sm = s3; bm = b3; dst = out3; row0 = grow0 - c3; max_r = a.d3;
    }
    uint row1 = row0 + 1u;
    bool has1 = row1 < max_r;

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;
    ulong rw0 = ulong(row0) * ulong(n_words);
    ulong rs0 = ulong(row0) * ulong(n_groups);
    ulong rw1 = ulong(row1) * ulong(n_words);
    ulong rs1 = ulong(row1) * ulong(n_groups);
    uint g_in_iter = lane >> 2;
    uint sub_pair  = (lane & 3u) << 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint w_off = (g << 3) + sub_pair;
            uint x_off = w_off << 3;
            float4 x0 = *(const device float4*)(x + x_off);
            float4 x1 = *(const device float4*)(x + x_off + 4u);
            float4 x2 = *(const device float4*)(x + x_off + 8u);
            float4 x3 = *(const device float4*)(x + x_off + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            uint2 qw0 = *(const device uint2*)(wm + rw0 + w_off);
            float sv0 = load_sb(sm, uint(rs0 + g), a.is_bf16);
            float bv0 = load_sb(bm, uint(rs0 + g), a.is_bf16);
            acc0 += fma(sv0, dot_nibbles8(qw0.x, x0, x1) + dot_nibbles8(qw0.y, x2, x3), bv0 * sum_x);

            if (has1) {
                uint2 qw1 = *(const device uint2*)(wm + rw1 + w_off);
                float sv1 = load_sb(sm, uint(rs1 + g), a.is_bf16);
                float bv1 = load_sb(bm, uint(rs1 + g), a.is_bf16);
                acc1 += fma(sv1, dot_nibbles8(qw1.x, x0, x1) + dot_nibbles8(qw1.y, x2, x3), bv1 * sum_x);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        dst[row0] = acc0;
        if (has1) dst[row1] = acc1;
    }
}

// Fused HyperConnection: silu_scale_inject + Q4 g=64 up_proj + stream mix (3 dispatches -> 1!)
// When lowrank == 256 (4 groups = 16 lanes), packs 2 output indices per SIMD group (100% of 32 lanes active!)
// Grid: (ceil(dim / 8), 1, 1) when lowrank <= 256 else (ceil(dim / 4), 1, 1), TG: (128, 1, 1)
kernel void hc_up_mix_q4_fused(
    const device float*  hc_down   [[buffer(0)]],
    const device float*  hc_normed [[buffer(1)]],
    const device uint*   up_w      [[buffer(2)]],
    const device ushort* up_s      [[buffer(3)]],
    const device ushort* up_b      [[buffer(4)]],
    device float*        out       [[buffer(5)]],
    device float*        hc_inject [[buffer(6)]],
    constant HcStreamArgs& a       [[buffer(7)]], // flags bit0: is_bf16, bit1: use_combine
    uint tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    threadgroup float sh_low[512];
    float inv_hc = 1.0f / float(a.hc);
    for (uint k = tid; k < a.lowrank; k += 128u) {
        float v = hc_down[k] * inv_hc;
        sh_low[k] = v / (1.0f + exp(-v));
    }
    if (tg_pos == 0u && ((a.flags & 2u) != 0u) && tid < a.hc) {
        float v = hc_down[a.lowrank + tid] * inv_hc;
        hc_inject[tid] = 2.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_words  = a.lowrank >> 3;
    uint n_groups = n_words >> 3;
    uint is_bf16  = a.flags & 1u;

    if (n_groups <= 4u) {
        // Half-warp packing: lanes 0..15 compute row_i0, lanes 16..31 compute row_i1 -> 100% SIMD utilization!
        uint half_id = lane >> 4;
        uint hl      = lane & 15u;
        uint row_i   = (tg_pos << 3) + (sg_id << 1) + half_id;
        if (row_i >= a.dim) return;

        uint g = hl >> 2;
        uint sub_pair = (hl & 3u) << 1;
        uint w_off = (g << 3) + sub_pair;
        uint x_off = w_off << 3;
        float4 x0 = (g < n_groups) ? *(const threadgroup float4*)(sh_low + x_off) : float4(0.0f);
        float4 x1 = (g < n_groups) ? *(const threadgroup float4*)(sh_low + x_off + 4u) : float4(0.0f);
        float4 x2 = (g < n_groups) ? *(const threadgroup float4*)(sh_low + x_off + 8u) : float4(0.0f);
        float4 x3 = (g < n_groups) ? *(const threadgroup float4*)(sh_low + x_off + 12u) : float4(0.0f);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

        float acc_out = 0.0f;
        for (uint c = 0u; c < a.hc; ++c) {
            uint row = c * a.dim + row_i;
            float acc_c = 0.0f;
            if (g < n_groups) {
                ulong rw = ulong(row) * ulong(n_words);
                ulong rs = ulong(row) * ulong(n_groups);
                uint2 qw = *(const device uint2*)(up_w + rw + w_off);
                float sv = load_sb(up_s, uint(rs + g), is_bf16);
                float bv = load_sb(up_b, uint(rs + g), is_bf16);
                acc_c = fma(sv, dot_nibbles8(qw.x, x0, x1) + dot_nibbles8(qw.y, x2, x3), bv * sum_x);
            }
            // 16-lane half-warp reduction
            acc_c += simd_shuffle_xor(acc_c, ushort(8));
            acc_c += simd_shuffle_xor(acc_c, ushort(4));
            acc_c += simd_shuffle_xor(acc_c, ushort(2));
            acc_c += simd_shuffle_xor(acc_c, ushort(1));
            if (hl == 0u) {
                float sig = 1.0f / (1.0f + exp(-acc_c));
                acc_out += sig * hc_normed[row];
            }
        }
        if (hl == 0u) {
            out[row_i] = acc_out * inv_hc;
        }
        return;
    }

    uint row_i = (tg_pos << 2) + sg_id;
    if (row_i >= a.dim) return;
    uint g_in_iter = lane >> 2;
    uint sub_pair  = (lane & 3u) << 1;

    float acc_out = 0.0f;
    for (uint c = 0u; c < a.hc; ++c) {
        uint row = c * a.dim + row_i;
        ulong rw = ulong(row) * ulong(n_words);
        ulong rs = ulong(row) * ulong(n_groups);

        float acc_c = 0.0f;
        for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
            uint g = g_base + g_in_iter;
            if (g < n_groups) {
                uint w_off = (g << 3) + sub_pair;
                uint x_off = w_off << 3;
                float4 x0 = *(const threadgroup float4*)(sh_low + x_off);
                float4 x1 = *(const threadgroup float4*)(sh_low + x_off + 4u);
                float4 x2 = *(const threadgroup float4*)(sh_low + x_off + 8u);
                float4 x3 = *(const threadgroup float4*)(sh_low + x_off + 12u);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

                uint2 qw = *(const device uint2*)(up_w + rw + w_off);
                float sv = load_sb(up_s, uint(rs + g), is_bf16);
                float bv = load_sb(up_b, uint(rs + g), is_bf16);
                float d  = dot_nibbles8(qw.x, x0, x1) + dot_nibbles8(qw.y, x2, x3);
                acc_c += fma(sv, d, bv * sum_x);
            }
        }
        float wu = simd_sum(acc_c);
        if (lane == 0u) {
            float sig = 1.0f / (1.0f + exp(-wu));
            acc_out += sig * hc_normed[row];
        }
    }
    if (lane == 0u) {
        out[row_i] = acc_out * inv_hc;
    }
}

// Compile-time specialized SwitchGLU Down Weighted Add (ZERO inner-loop bit/dtype branches!)
// a._pad: bit0 = has_shared, bit1 = has_shared_gate, bit2 = overwrite (instead of +=, avoids zero_buf_f32!)
// 2 rows/SG = 8 rows/TG, sharing `mid_in` (x0..x3) and `sum_x` in registers across 2 output rows!
template <uint BITS, bool IS_BF16>
kernel void switch_down_weighted_add_tmpl(
    const device uchar* slab       [[buffer(0)]],
    const device float* mid_in     [[buffer(1)]],
    const device uint*  slot_ids   [[buffer(2)]],
    const device float* top_w      [[buffer(3)]],
    const device float* sh_out     [[buffer(4)]],
    const device float* sh_gate    [[buffer(5)]],
    device float*       h_residual [[buffer(6)]],
    constant SwitchArgs& a         [[buffer(7)]],
    uint tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row0  = (tg_pos << 3) + (sg_id << 1);
    if (row0 >= a.hidden_size) return;
    bool has_r1 = (row0 + 1u) < a.hidden_size;

    uint n_groups  = a.moe_inter >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint e_idx = 0u; e_idx < a.top_k; ++e_idx) {
        uint slot = slot_ids[e_idx];
        float wt  = top_w[e_idx];
        const device uchar* rec  = slab + ulong(slot) * ulong(a.record_bytes);
        const device uchar* dw0  = rec + a.down_w_off + ulong(row0) * ulong(row_bytes);
        const device ushort* ds0 = (const device ushort*)(rec + a.down_s_off) + ulong(row0) * ulong(n_groups);
        const device ushort* db0 = (const device ushort*)(rec + a.down_b_off) + ulong(row0) * ulong(n_groups);

        for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
            uint g = g_base + g_in_iter;
            if (g < n_groups) {
                uint xb = e_idx * a.moe_inter + (g << 6) + (sub << 4);
                float4 x0 = *(const device float4*)(mid_in + xb);
                float4 x1 = *(const device float4*)(mid_in + xb + 4u);
                float4 x2 = *(const device float4*)(mid_in + xb + 8u);
                float4 x3 = *(const device float4*)(mid_in + xb + 12u);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

                float dd0 = dot_16_qbits_t<BITS>(dw0, g, sub, x0, x1, x2, x3);
                total0 += wt * fma(load_sb_t<IS_BF16>(ds0, g), dd0, load_sb_t<IS_BF16>(db0, g) * sum_x);
                if (has_r1) {
                    float dd1 = dot_16_qbits_t<BITS>(dw0 + row_bytes, g, sub, x0, x1, x2, x3);
                    total1 += wt * fma(load_sb_t<IS_BF16>(ds0 + n_groups, g), dd1, load_sb_t<IS_BF16>(db0 + n_groups, g) * sum_x);
                }
            }
        }
    }

    total0 = simd_sum(total0);
    if (lane == 0u) {
        float extra0 = 0.0f;
        if ((a._pad & 1u) != 0u) {
            float sg = ((a._pad & 2u) != 0u) ? (1.0f / (1.0f + exp(-sh_gate[0]))) : 1.0f;
            extra0 = sg * sh_out[row0];
        }
        if ((a._pad & 4u) != 0u) {
            h_residual[row0] = total0 + extra0;
        } else {
            h_residual[row0] += total0 + extra0;
        }
    }
    if (has_r1) {
        total1 = simd_sum(total1);
        if (lane == 0u) {
            float extra1 = 0.0f;
            if ((a._pad & 1u) != 0u) {
                float sg = ((a._pad & 2u) != 0u) ? (1.0f / (1.0f + exp(-sh_gate[0]))) : 1.0f;
                extra1 = sg * sh_out[row0 + 1u];
            }
            if ((a._pad & 4u) != 0u) {
                h_residual[row0 + 1u] = total1 + extra1;
            } else {
                h_residual[row0 + 1u] += total1 + extra1;
            }
        }
    }
}

template [[host_name("switch_down_weighted_add_q2_f16")]]  kernel void switch_down_weighted_add_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);
template [[host_name("switch_down_weighted_add_q3_f16")]]  kernel void switch_down_weighted_add_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);
template [[host_name("switch_down_weighted_add_q4_f16")]]  kernel void switch_down_weighted_add_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);
template [[host_name("switch_down_weighted_add_q4_bf16")]] kernel void switch_down_weighted_add_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);

// Branch-free Dense Q2/Q3 g=64 F16 GEMV (8 rows/TG = 2 rows/SG, sharing x in registers!)
// Grid: (ceil(out_dim / 8), 1, 1), TG: (128, 1, 1)
template <uint BITS>
kernel void qmv_qbits_g64_tmpl(
    const device uchar*  w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]],
    device float*        out    [[buffer(4)]],
    constant QmvUniversalArgs& a [[buffer(5)]], // flags bit1: add_residual
    uint tg_pos                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row0  = (tg_pos << 3) + (sg_id << 1);
    if (row0 >= a.out_dim) return;
    uint row1  = row0 + 1u;
    bool has1  = row1 < a.out_dim;

    uint n_groups  = a.in_dim >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar*  wr0 = w + ulong(row0) * ulong(row_bytes);
    const device ushort* sr0 = scales + ulong(row0) * ulong(n_groups);
    const device ushort* br0 = biases + ulong(row0) * ulong(n_groups);
    const device uchar*  wr1 = w + ulong(row1) * ulong(row_bytes);
    const device ushort* sr1 = scales + ulong(row1) * ulong(n_groups);
    const device ushort* br1 = biases + ulong(row1) * ulong(n_groups);
    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint xb = (g << 6) + (sub << 4);
            float4 x0 = *(const device float4*)(x + xb);
            float4 x1 = *(const device float4*)(x + xb + 4u);
            float4 x2 = *(const device float4*)(x + xb + 8u);
            float4 x3 = *(const device float4*)(x + xb + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            float d0 = dot_16_qbits_t<BITS>(wr0, g, sub, x0, x1, x2, x3);
            acc0 += fma(load_sb_t<false>(sr0, g), d0, load_sb_t<false>(br0, g) * sum_x);

            if (has1) {
                float d1 = dot_16_qbits_t<BITS>(wr1, g, sub, x0, x1, x2, x3);
                acc1 += fma(load_sb_t<false>(sr1, g), d1, load_sb_t<false>(br1, g) * sum_x);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if ((a.flags & 2u) != 0u) {
            out[row0] += acc0;
            if (has1) out[row1] += acc1;
        } else {
            out[row0] = acc0;
            if (has1) out[row1] = acc1;
        }
    }
}

template [[host_name("qmv_q2_g64_f16")]] kernel void qmv_qbits_g64_tmpl<2u>(const device uchar*, const device ushort*, const device ushort*, const device float*, device float*, constant QmvUniversalArgs&, uint, uint);
template [[host_name("qmv_q3_g64_f16")]] kernel void qmv_qbits_g64_tmpl<3u>(const device uchar*, const device ushort*, const device ushort*, const device float*, device float*, constant QmvUniversalArgs&, uint, uint);

// Branch-free Fused Dense Q2/Q3 g=64 F16 Gate + Up + SiLU/GeGLU (shares x_rot in registers!)
// Grid: (ceil(out_dim / 4), 1, 1), TG: (128, 1, 1)
template <uint BITS>
kernel void qmv_qbits_gated_ffn_fused_tmpl(
    const device uchar*  gw  [[buffer(0)]],
    const device ushort* gs  [[buffer(1)]],
    const device ushort* gb  [[buffer(2)]],
    const device uchar*  uw  [[buffer(3)]],
    const device ushort* us  [[buffer(4)]],
    const device ushort* ub  [[buffer(5)]],
    const device float*  x   [[buffer(6)]],
    device float*        out [[buffer(7)]],
    constant FusedFfnQ4Args& a [[buffer(8)]],
    uint tg_pos              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos << 2) + sg_id;
    if (row >= a.out_dim) return;

    uint n_groups  = a.in_dim >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar*  gwr = gw + ulong(row) * ulong(row_bytes);
    const device ushort* gsr = gs + ulong(row) * ulong(n_groups);
    const device ushort* gbr = gb + ulong(row) * ulong(n_groups);
    const device uchar*  uwr = uw + ulong(row) * ulong(row_bytes);
    const device ushort* usr = us + ulong(row) * ulong(n_groups);
    const device ushort* ubr = ub + ulong(row) * ulong(n_groups);
    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint xb = (g << 6) + (sub << 4);
            float4 x0 = *(const device float4*)(x + xb);
            float4 x1 = *(const device float4*)(x + xb + 4u);
            float4 x2 = *(const device float4*)(x + xb + 8u);
            float4 x3 = *(const device float4*)(x + xb + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            float dg = dot_16_qbits_t<BITS>(gwr, g, sub, x0, x1, x2, x3);
            acc_g += fma(load_sb_t<false>(gsr, g), dg, load_sb_t<false>(gbr, g) * sum_x);

            float du = dot_16_qbits_t<BITS>(uwr, g, sub, x0, x1, x2, x3);
            acc_u += fma(load_sb_t<false>(usr, g), du, load_sb_t<false>(ubr, g) * sum_x);
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        out[row] = apply_gated_act(acc_g, acc_u, a.use_geglu);
    }
}

template [[host_name("qmv_q2_gated_ffn_fused_f16")]] kernel void qmv_qbits_gated_ffn_fused_tmpl<2u>(const device uchar*, const device ushort*, const device ushort*, const device uchar*, const device ushort*, const device ushort*, const device float*, device float*, constant FusedFfnQ4Args&, uint, uint);
template [[host_name("qmv_q3_gated_ffn_fused_f16")]] kernel void qmv_qbits_gated_ffn_fused_tmpl<3u>(const device uchar*, const device ushort*, const device ushort*, const device uchar*, const device ushort*, const device ushort*, const device float*, device float*, constant FusedFfnQ4Args&, uint, uint);

// ============================================================================
// 24. Universal Composable Batched Prefill Kernels:
//     - Batched HyperConnection (hc_count >= 1)
//     - Batched Zero-RAM PLE (Per-Layer N-gram Embedding)
//     - Zero-CPU-Sync GPU Expert-Grouped Weight-Reuse SwitchGLU (MoE Q2/Q3/Q4)
// ============================================================================

// Tile [batch, dim] -> [batch, hc, dim]
// Grid: (ceil(hc*dim / 256), batch, 1), TG: (256, 1, 1)
kernel void tile_stream_batch_f32(
    const device float* x    [[buffer(0)]],
    device float*       out  [[buffer(1)]],
    constant HcStreamArgs& a [[buffer(2)]],
    uint2 gid                [[thread_position_in_grid]]
) {
    uint tot = a.hc * a.dim;
    if (gid.x >= tot) return;
    uint t = gid.y;
    out[ulong(t) * ulong(tot) + gid.x] = x[ulong(t) * ulong(a.dim) + (gid.x % a.dim)];
}

// Batched Group RMSNorm over [batch, hc, dim] with weights w[hc, dim]
// Grid: (hc, batch, 1), TG: (256, 1, 1)
kernel void group_rms_norm_batch_f32(
    const device float*  x   [[buffer(0)]],
    const device ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant HcStreamArgs& a [[buffer(3)]],
    uint2 tg_pos             [[threadgroup_position_in_grid]],
    uint2 tid2               [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint c = tg_pos.x;
    uint t = tg_pos.y;
    if (c >= a.hc) return;
    ulong tok_base = ulong(t) * ulong(a.hc * a.dim);
    uint w_base    = c * a.dim;
    ulong x_base   = tok_base + w_base;
    float sum = 0.0f;
    for (uint i = tid; i < a.dim; i += 256u) {
        float v = x[x_base + i];
        sum += v * v;
    }
    float sg_s = simd_sum(sum);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float inv_rms = rsqrt(tot / float(a.dim) + a.eps);
    uint is_bf16 = a.flags & 1u;
    for (uint i = tid; i < a.dim; i += 256u) {
        out[x_base + i] = x[x_base + i] * inv_rms * load_sb(w, w_base + i, is_bf16);
    }
}

// Batched HC SiLU + optional inject gate:
//   down[t, 0..down_stride] (down_stride passed in a._p0)
//   w_low[t, i]  = silu(down[t, i] / hc)                  for i < lowrank
//   inject[t, c] = 2 * sigmoid(down[t, lowrank + c] / hc) for c < hc (when flags & 2)
// Grid: (ceil(max(lowrank, hc) / 256), batch, 1), TG: (256, 1, 1)
kernel void hc_silu_scale_inject_batch(
    const device float* down   [[buffer(0)]],
    device float*       w_low  [[buffer(1)]],
    device float*       inject [[buffer(2)]],
    constant HcStreamArgs& a   [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint t = gid.y;
    uint down_stride = a._p0;
    ulong d_base = ulong(t) * ulong(down_stride);
    float inv_hc = 1.0f / float(a.hc);
    if (gid.x < a.lowrank) {
        float v = down[d_base + gid.x] * inv_hc;
        w_low[ulong(t) * ulong(a.lowrank) + gid.x] = v / (1.0f + exp(-v));
    }
    if (((a.flags & 2u) != 0u) && gid.x < a.hc) {
        float v = down[d_base + a.lowrank + gid.x] * inv_hc;
        inject[ulong(t) * ulong(a.hc) + gid.x] = 2.0f / (1.0f + exp(-v));
    }
}

// Batched HC stream mix: out[t, i] = mean_c(sigmoid(w_up[t, c*dim + i]) * normed[t, c*dim + i])
// Grid: (ceil(dim / 256), batch, 1), TG: (256, 1, 1)
kernel void hc_mix_streams_batch(
    const device float* w_up   [[buffer(0)]],
    const device float* normed [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant HcStreamArgs& a   [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    if (gid.x >= a.dim) return;
    uint t = gid.y;
    ulong base = ulong(t) * ulong(a.hc * a.dim);
    float acc = 0.0f;
    for (uint c = 0u; c < a.hc; ++c) {
        ulong idx = base + ulong(c * a.dim + gid.x);
        float w = 1.0f / (1.0f + exp(-w_up[idx]));
        acc += w * normed[idx];
    }
    out[ulong(t) * ulong(a.dim) + gid.x] = acc / float(a.hc);
}

// Batched HC residual injection: hyper[t, c*dim + i] += sub[t, i] * inject[t, c]
// Grid: (ceil(hc*dim / 256), batch, 1), TG: (256, 1, 1)
kernel void hc_inject_streams_batch(
    device float*       hyper  [[buffer(0)]],
    const device float* sub    [[buffer(1)]],
    const device float* inject [[buffer(2)]],
    constant HcStreamArgs& a   [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint tot = a.hc * a.dim;
    if (gid.x >= tot) return;
    uint t = gid.y;
    uint c = gid.x / a.dim;
    uint i = gid.x - c * a.dim;
    hyper[ulong(t) * ulong(tot) + gid.x] +=
        sub[ulong(t) * ulong(a.dim) + i] * inject[ulong(t) * ulong(a.hc) + c];
}

// Batched PLE gated value per stream & token
// Grid: (hc, batch, 1), TG: (256, 1, 1)
kernel void ple_gate_mul_batch(
    const device float* key   [[buffer(0)]],
    const device float* query [[buffer(1)]],
    const device float* val   [[buffer(2)]],
    device float*       gated [[buffer(3)]],
    constant HcStreamArgs& a  [[buffer(4)]],
    uint2 tg_pos              [[threadgroup_position_in_grid]],
    uint2 tid2                [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint c = tg_pos.x;
    uint t = tg_pos.y;
    if (c >= a.hc) return;
    ulong base  = ulong(t) * ulong(a.hc * a.dim) + ulong(c * a.dim);
    ulong vbase = ulong(t) * ulong(a.dim);
    float sum = 0.0f;
    for (uint i = tid; i < a.dim; i += 256u) {
        sum += key[base + i] * query[base + i];
    }
    float sg_s = simd_sum(sum);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = (sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7]) * rsqrt(float(a.dim));
    float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    float gate = sqrt(max(fabs(dot), 1e-6f)) * sgn;
    float sig = 1.0f / (1.0f + exp(-gate));
    for (uint i = tid; i < a.dim; i += 256u) {
        gated[base + i] = sig * val[vbase + i];
    }
}

struct PleConvBatchArgs {
    uint hc_dim;
    uint k_size;
    uint dilation;
    uint is_bf16;
    uint batch;
    uint _p0;
    uint _p1;
    uint _p2;
};

// Batched causal dilated depthwise Conv1d + SiLU + residual add for PLE (1 dispatch for entire chunk!)
// Keeps conv_state in registers across all `batch` tokens when state_len <= 32.
// Grid: (ceil(hc_dim / 256), 1, 1), TG: (256, 1, 1)
kernel void ple_dilated_conv1d_silu_add_batch(
    device float*            hyper      [[buffer(0)]],
    const device float*      gated      [[buffer(1)]],
    const device float*      norm_gated [[buffer(2)]],
    device float*            conv_state [[buffer(3)]],
    const device ushort*     conv_w     [[buffer(4)]],
    constant PleConvBatchArgs& a        [[buffer(5)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= a.hc_dim) return;
    uint state_len = (a.k_size - 1u) * a.dilation;
    if (state_len <= 32u && a.k_size <= 8u) {
        float st[32];
        float wv[8];
        for (uint s = 0u; s < state_len; ++s) {
            st[s] = conv_state[ulong(s) * ulong(a.hc_dim) + gid];
        }
        for (uint j = 0u; j < a.k_size; ++j) {
            wv[j] = load_sb(conv_w, gid * a.k_size + j, a.is_bf16);
        }
        for (uint t = 0u; t < a.batch; ++t) {
            ulong off = ulong(t) * ulong(a.hc_dim) + gid;
            float x_cur = norm_gated[off];
            float acc = 0.0f;
            for (uint j = 0u; j < a.k_size; ++j) {
                uint tap = j * a.dilation;
                float xv = (tap < state_len) ? st[tap] : x_cur;
                acc += xv * wv[j];
            }
            for (uint s = 0u; s + 1u < state_len; ++s) {
                st[s] = st[s + 1u];
            }
            if (state_len > 0u) {
                st[state_len - 1u] = x_cur;
            }
            float act = acc / (1.0f + exp(-acc));
            hyper[off] += gated[off] + act;
        }
        for (uint s = 0u; s < state_len; ++s) {
            conv_state[ulong(s) * ulong(a.hc_dim) + gid] = st[s];
        }
    } else {
        for (uint t = 0u; t < a.batch; ++t) {
            ulong off = ulong(t) * ulong(a.hc_dim) + gid;
            float x_cur = norm_gated[off];
            float acc = 0.0f;
            for (uint j = 0u; j < a.k_size; ++j) {
                uint tap = j * a.dilation;
                float xv = (tap < state_len) ? conv_state[ulong(tap) * ulong(a.hc_dim) + gid] : x_cur;
                float wv = load_sb(conv_w, gid * a.k_size + j, a.is_bf16);
                acc += xv * wv;
            }
            for (uint s = 0u; s + 1u < state_len; ++s) {
                conv_state[ulong(s) * ulong(a.hc_dim) + gid] = conv_state[ulong(s + 1u) * ulong(a.hc_dim) + gid];
            }
            if (state_len > 0u) {
                conv_state[ulong(state_len - 1u) * ulong(a.hc_dim) + gid] = x_cur;
            }
            float act = acc / (1.0f + exp(-acc));
            hyper[off] += gated[off] + act;
        }
    }
}

// Batched Generic MoE Router Top-K (1 TG per token in chunk!)
// Grid: (batch, 1, 1), TG: (256, 1, 1)
kernel void moe_topk_generic_batch(
    const device float* logits    [[buffer(0)]],
    const device float* corr_bias [[buffer(1)]],
    device uint*        top_ids   [[buffer(2)]],
    device float*       top_w     [[buffer(3)]],
    constant GenericRouterArgs& a [[buffer(4)]],
    uint tg_pos                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    threadgroup float scores[512];
    threadgroup float sel_scores[512];
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];

    const device float* row_logits = logits + ulong(tg_pos) * ulong(a.num_experts);
    device uint*        row_ids    = top_ids + ulong(tg_pos) * ulong(a.top_k);
    device float*       row_w      = top_w   + ulong(tg_pos) * ulong(a.top_k);

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    if (a.use_sigmoid != 0u) {
        for (uint i = tid; i < a.num_experts; i += 256u) {
            float p = 1.0f / (1.0f + exp(-row_logits[i]));
            scores[i] = p;
            sel_scores[i] = (a.has_corr_bias != 0u) ? (p + corr_bias[i]) : p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float local_max = -1e30f;
        for (uint i = tid; i < a.num_experts; i += 256u) {
            local_max = max(local_max, row_logits[i]);
        }
        float mx = simd_max(local_max);
        if (lane == 0u) sh_max[sg_id] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_max = max(max(max(sh_max[0], sh_max[1]), max(sh_max[2], sh_max[3])),
                          max(max(sh_max[4], sh_max[5]), max(sh_max[6], sh_max[7])));

        float local_sum = 0.0f;
        for (uint i = tid; i < a.num_experts; i += 256u) {
            float e = exp(row_logits[i] - g_max);
            scores[i] = e;
            local_sum += e;
        }
        float sm = simd_sum(local_sum);
        if (lane == 0u) sh_sum[sg_id] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_sum = sh_sum[0]+sh_sum[1]+sh_sum[2]+sh_sum[3]+sh_sum[4]+sh_sum[5]+sh_sum[6]+sh_sum[7];
        float inv_z = 1.0f / max(g_sum, 1e-30f);

        for (uint i = tid; i < a.num_experts; i += 256u) {
            float p = scores[i] * inv_z;
            scores[i] = p;
            sel_scores[i] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
            float bv = -1e30f;
            uint  bi = 0u;
            for (uint i = 0u; i < a.num_experts; ++i) {
                float p = sel_scores[i];
                if (p > bv) { bv = p; bi = i; }
            }
            row_ids[k] = bi;
            row_w[k]   = scores[bi];
            w_sum     += scores[bi];
            sel_scores[bi] = -1e30f;
        }
        float scale = (a.norm_topk != 0u && w_sum > 1e-12f)
            ? (a.routed_scale / w_sum)
            : a.routed_scale;
        for (uint k = 0u; k < a.top_k; ++k) row_w[k] *= scale;
    }
}

struct MoeGroupArgs {
    uint num_experts;
    uint top_k;
    uint batch;
    uint _p0;
};

// Zero-CPU-Sync GPU Expert Grouping: compacts active experts and bins (token, k_idx) pairs by expert_id!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void moe_group_tokens_by_expert(
    const device uint* top_ids        [[buffer(0)]],
    device uint*       expert_offsets [[buffer(1)]], // [num_experts + 1]
    device uint*       active_experts [[buffer(2)]], // [num_experts]
    device uint*       active_count   [[buffer(3)]], // [1]
    device uint*       grouped_pairs  [[buffer(4)]], // [batch * top_k], values = t * top_k + k_idx
    constant MoeGroupArgs& a          [[buffer(5)]],
    uint tid                          [[thread_position_in_threadgroup]]
) {
    threadgroup uint counts[512];
    threadgroup uint cursor[512];
    for (uint i = tid; i < a.num_experts; i += 256u) {
        counts[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_pairs = a.batch * a.top_k;
        for (uint p = 0u; p < n_pairs; ++p) {
            uint e = top_ids[p];
            if (e < a.num_experts) counts[e] += 1u;
        }
        uint acc = 0u;
        uint n_act = 0u;
        for (uint e = 0u; e < a.num_experts; ++e) {
            expert_offsets[e] = acc;
            cursor[e] = acc;
            uint c = counts[e];
            if (c > 0u) {
                active_experts[n_act++] = e;
                acc += c;
            }
        }
        expert_offsets[a.num_experts] = acc;
        active_count[0] = n_act;
        for (uint p = 0u; p < n_pairs; ++p) {
            uint e = top_ids[p];
            if (e < a.num_experts) {
                uint dst = cursor[e]++;
                grouped_pairs[dst] = p;
            }
        }
    }
}

template <uint BITS>
inline uint2 load_packed_q16(const device uchar* row_w_bytes, uint g, uint sub) {
    if (BITS == 4u) {
        const device uint* wp = (const device uint*)(row_w_bytes + g * 32u + sub * 8u);
        return uint2(wp[0], wp[1]);
    } else if (BITS == 2u) {
        uint q = *(const device uint*)(row_w_bytes + g * 16u + sub * 4u);
        return uint2(q, 0u);
    } else {
        const device uchar* p = row_w_bytes + g * 24u + sub * 6u;
        uint v0 = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u);
        uint v1 = uint(p[3]) | (uint(p[4]) << 8u) | (uint(p[5]) << 16u);
        return uint2(v0, v1);
    }
}

template <uint BITS>
inline float dot_packed_q16(uint2 w, float4 x0, float4 x1, float4 x2, float4 x3) {
    if (BITS == 4u) {
        return dot_nibbles8(w.x, x0, x1) + dot_nibbles8(w.y, x2, x3);
    } else if (BITS == 2u) {
        uint q = w.x;
        float4 a0 = float4(float((q>> 0u)&3u), float((q>> 2u)&3u), float((q>> 4u)&3u), float((q>> 6u)&3u));
        float4 a1 = float4(float((q>> 8u)&3u), float((q>>10u)&3u), float((q>>12u)&3u), float((q>>14u)&3u));
        float4 a2 = float4(float((q>>16u)&3u), float((q>>18u)&3u), float((q>>20u)&3u), float((q>>22u)&3u));
        float4 a3 = float4(float((q>>24u)&3u), float((q>>26u)&3u), float((q>>28u)&3u), float((q>>30u)&3u));
        return dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
    } else {
        uint v0 = w.x;
        uint v1 = w.y;
        float4 a0 = float4(float((v0>> 0u)&7u), float((v0>> 3u)&7u), float((v0>> 6u)&7u), float((v0>> 9u)&7u));
        float4 a1 = float4(float((v0>>12u)&7u), float((v0>>15u)&7u), float((v0>>18u)&7u), float((v0>>21u)&7u));
        float4 a2 = float4(float((v1>> 0u)&7u), float((v1>> 3u)&7u), float((v1>> 6u)&7u), float((v1>> 9u)&7u));
        float4 a3 = float4(float((v1>>12u)&7u), float((v1>>15u)&7u), float((v1>>18u)&7u), float((v1>>21u)&7u));
        return dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
    }
}

// Expert-Grouped 4-Token Weight-Reuse SwitchGLU Gate + Up + SiLU
// Reads each expert's packed weights ONCE per 4 tokens sharing that expert (up to 4x DRAM reduction!).
// Grid: (ceil(moe_inter / 4), max_active, 1), TG: (128, 1, 1)
template <uint BITS, bool IS_BF16>
kernel void switch_gate_up_silu_grouped_tmpl(
    const device uchar* slab           [[buffer(0)]],
    const device float* x_in           [[buffer(1)]], // [batch, hidden_size]
    const device uint*  expert_offsets [[buffer(2)]], // [num_experts + 1]
    const device uint*  active_experts [[buffer(3)]], // [num_experts]
    const device uint*  active_count   [[buffer(4)]], // [1]
    const device uint*  grouped_pairs  [[buffer(5)]], // [batch * top_k]
    device float*       mid_out        [[buffer(6)]], // [batch * top_k, moe_inter]
    constant SwitchArgs& a             [[buffer(7)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos.x << 2) + sg_id;
    if (row >= a.moe_inter) return;

    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint n_groups  = a.hidden_size >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar* rec    = slab + ulong(e) * ulong(a.record_bytes);
    const device uchar* gw_row = rec + a.gate_w_off + ulong(row) * ulong(row_bytes);
    const device uchar* uw_row = rec + a.up_w_off   + ulong(row) * ulong(row_bytes);
    const device ushort* gs    = (const device ushort*)(rec + a.gate_s_off) + ulong(row) * ulong(n_groups);
    const device ushort* gb    = (const device ushort*)(rec + a.gate_b_off) + ulong(row) * ulong(n_groups);
    const device ushort* us    = (const device ushort*)(rec + a.up_s_off)   + ulong(row) * ulong(n_groups);
    const device ushort* ub    = (const device ushort*)(rec + a.up_b_off)   + ulong(row) * ulong(n_groups);

    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    for (uint pb = p_start; pb < p_end; pb += 4u) {
        uint n_tok = min(4u, p_end - pb);
        uint pairs[4];
        ulong x_bases[4];
        float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint k = 0u; k < n_tok; ++k) {
            uint p = grouped_pairs[pb + k];
            pairs[k]   = p;
            x_bases[k] = ulong(p / a.top_k) * ulong(a.hidden_size);
        }

        for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
            uint g = g_base + g_in_iter;
            if (g < n_groups) {
                uint2 gw  = load_packed_q16<BITS>(gw_row, g, sub);
                uint2 uw  = load_packed_q16<BITS>(uw_row, g, sub);
                float g_s = load_sb_t<IS_BF16>(gs, g);
                float g_b = load_sb_t<IS_BF16>(gb, g);
                float u_s = load_sb_t<IS_BF16>(us, g);
                float u_b = load_sb_t<IS_BF16>(ub, g);
                uint xb   = (g << 6) + (sub << 4);

                for (uint k = 0u; k < n_tok; ++k) {
                    const device float* xp = x_in + x_bases[k] + xb;
                    float4 x0 = *(const device float4*)(xp);
                    float4 x1 = *(const device float4*)(xp + 4u);
                    float4 x2 = *(const device float4*)(xp + 8u);
                    float4 x3 = *(const device float4*)(xp + 12u);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

                    acc_g[k] += fma(g_s, dot_packed_q16<BITS>(gw, x0, x1, x2, x3), g_b * sum_x);
                    acc_u[k] += fma(u_s, dot_packed_q16<BITS>(uw, x0, x1, x2, x3), u_b * sum_x);
                }
            }
        }

        for (uint k = 0u; k < n_tok; ++k) {
            float sg = simd_sum(acc_g[k]);
            float su = simd_sum(acc_u[k]);
            if (lane == 0u) {
                mid_out[ulong(pairs[k]) * ulong(a.moe_inter) + row] = (sg / (1.0f + exp(-sg))) * su;
            }
        }
    }
}

template [[host_name("switch_gate_up_silu_grouped_q2_f16")]]  kernel void switch_gate_up_silu_grouped_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_grouped_q3_f16")]]  kernel void switch_gate_up_silu_grouped_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_grouped_q4_f16")]]  kernel void switch_gate_up_silu_grouped_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_grouped_q4_bf16")]] kernel void switch_gate_up_silu_grouped_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// Expert-Grouped 8-Token Weight-Reuse SwitchGLU Down Projection (ZERO atomics, deterministic!)
// Reads each expert's down weights ONCE per 8 tokens sharing that expert (up to 8x DRAM reduction!).
// Grid: (ceil(hidden_size / 4), max_active, 1), TG: (128, 1, 1)
template <uint BITS, bool IS_BF16>
kernel void switch_down_grouped_tmpl(
    const device uchar* slab           [[buffer(0)]],
    const device float* mid_in         [[buffer(1)]], // [batch * top_k, moe_inter]
    const device uint*  expert_offsets [[buffer(2)]], // [num_experts + 1]
    const device uint*  active_experts [[buffer(3)]], // [num_experts]
    const device uint*  active_count   [[buffer(4)]], // [1]
    const device uint*  grouped_pairs  [[buffer(5)]], // [batch * top_k]
    device float*       down_tmp       [[buffer(6)]], // [batch * top_k, hidden_size]
    constant SwitchArgs& a             [[buffer(7)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos.x << 2) + sg_id;
    if (row >= a.hidden_size) return;

    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint n_groups  = a.moe_inter >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar* rec    = slab + ulong(e) * ulong(a.record_bytes);
    const device uchar* dw_row = rec + a.down_w_off + ulong(row) * ulong(row_bytes);
    const device ushort* ds    = (const device ushort*)(rec + a.down_s_off) + ulong(row) * ulong(n_groups);
    const device ushort* db    = (const device ushort*)(rec + a.down_b_off) + ulong(row) * ulong(n_groups);

    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    for (uint pb = p_start; pb < p_end; pb += 8u) {
        uint n_tok = min(8u, p_end - pb);
        uint pairs[8];
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint k = 0u; k < n_tok; ++k) {
            pairs[k] = grouped_pairs[pb + k];
        }

        for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
            uint g = g_base + g_in_iter;
            if (g < n_groups) {
                uint2 dw  = load_packed_q16<BITS>(dw_row, g, sub);
                float d_s = load_sb_t<IS_BF16>(ds, g);
                float d_b = load_sb_t<IS_BF16>(db, g);
                uint xb   = (g << 6) + (sub << 4);

                for (uint k = 0u; k < n_tok; ++k) {
                    const device float* xp = mid_in + ulong(pairs[k]) * ulong(a.moe_inter) + xb;
                    float4 x0 = *(const device float4*)(xp);
                    float4 x1 = *(const device float4*)(xp + 4u);
                    float4 x2 = *(const device float4*)(xp + 8u);
                    float4 x3 = *(const device float4*)(xp + 12u);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

                    acc[k] += fma(d_s, dot_packed_q16<BITS>(dw, x0, x1, x2, x3), d_b * sum_x);
                }
            }
        }

        for (uint k = 0u; k < n_tok; ++k) {
            float tot = simd_sum(acc[k]);
            if (lane == 0u) {
                down_tmp[ulong(pairs[k]) * ulong(a.hidden_size) + row] = tot;
            }
        }
    }
}

template [[host_name("switch_down_grouped_q2_f16")]]  kernel void switch_down_grouped_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_down_grouped_q3_f16")]]  kernel void switch_down_grouped_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_down_grouped_q4_f16")]]  kernel void switch_down_grouped_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_down_grouped_q4_bf16")]] kernel void switch_down_grouped_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// Deterministic Batched MoE Weighted Reduce + Optional Gated Shared Expert
// a._pad: bit0 = has_shared, bit1 = has_shared_gate, bit2 = overwrite
// Grid: (ceil(hidden_size / 256), batch, 1), TG: (256, 1, 1)
kernel void moe_reduce_tokens_batch(
    const device float* down_tmp   [[buffer(0)]], // [batch * top_k, hidden_size]
    const device float* top_w      [[buffer(1)]], // [batch, top_k]
    const device float* sh_out     [[buffer(2)]], // [batch, hidden_size]
    const device float* sh_gate    [[buffer(3)]], // [batch]
    device float*       dst        [[buffer(4)]], // [batch, hidden_size]
    constant SwitchArgs& a         [[buffer(5)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    uint row = gid.x;
    uint t   = gid.y;
    if (row >= a.hidden_size) return;

    ulong p_base = ulong(t) * ulong(a.top_k);
    float total = 0.0f;
    for (uint k = 0u; k < a.top_k; ++k) {
        float wt = top_w[p_base + k];
        total += wt * down_tmp[(p_base + k) * ulong(a.hidden_size) + row];
    }
    float extra = 0.0f;
    if ((a._pad & 1u) != 0u) {
        float sg = ((a._pad & 2u) != 0u) ? (1.0f / (1.0f + exp(-sh_gate[t]))) : 1.0f;
        extra = sg * sh_out[ulong(t) * ulong(a.hidden_size) + row];
    }
    ulong dst_off = ulong(t) * ulong(a.hidden_size) + row;
    if ((a._pad & 4u) != 0u) {
        dst[dst_off] = total + extra;
    } else {
        dst[dst_off] += total + extra;
    }
}

// ============================================================================
// 25. Tiled Online FlashAttention-Compressed for head_dim == 256 (BQ=8 x BKV=8)
//     8 query tokens share 1 coalesced KV-cache read in 8 KB threadgroup SRAM!
//     Eliminates O(T^2) per-token compressed attention bottleneck on 13K-32K prompts.
//     Grid: (n_heads, ceil(batch / 8), 1), TG: (256, 1, 1)
// ============================================================================
kernel void flash_attn_compressed_hd256(
    const device float* q        [[buffer(0)]], // [batch, n_heads, 256]
    const device uchar* k_data   [[buffer(1)]],
    const device half*  k_scales [[buffer(2)]],
    const device uchar* v_data   [[buffer(3)]],
    const device half*  v_scales [[buffer(4)]],
    const device float* k_mu     [[buffer(5)]],
    device float*       out      [[buffer(6)]], // [batch, n_heads, 256]
    constant FlashCompressedArgs& a [[buffer(7)]],
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    uint tid    = tid2.x;
    uint sg_id  = tid >> 5;
    uint lane   = tid & 31u;
    uint h      = tg_pos.x;
    uint q_base = tg_pos.y << 3;
    if (h >= a.n_heads || q_base >= a.batch) return;

    uint n_q = min(8u, a.batch - q_base);
    uint kv_h = h / (a.n_heads / a.n_kv_heads);
    uint d0 = lane << 3;
    ulong q_stride = ulong(a.n_heads) * 256ul;
    ulong kv_base_vec = ulong(kv_h) * ulong(a.kv_cap);

    threadgroup float sh_tmp[256];
    threadgroup float sh_red[8];
    threadgroup half  sh_K[8 * 256];
    threadgroup half  sh_V[8 * 256];
    threadgroup float sh_ksc[8];
    threadgroup float sh_vsc[8];

    float4 qv0 = float4(0.0f);
    float4 qv1 = float4(0.0f);
    float mu_shift = 0.0f;

    // 1. Load & forward-RHT each of the `n_q <= 8` query vectors into its owning SIMD group's registers!
    for (uint qi = 0u; qi < n_q; ++qi) {
        ulong q_off = ulong(q_base + qi) * q_stride + ulong(h) * 256ul;
        sh_tmp[tid] = q[q_off + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ms = 0.0f;
        if (a.kv_mode >= 3u && a.softcap > 0.0f) {
            float dp = sh_tmp[tid] * k_mu[ulong(kv_h) * 256ul + tid];
            float s = simd_sum(dp);
            if (lane == 0u) sh_red[sg_id] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ms = (sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] +
                  sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7]) * a.scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (a.kv_mode >= 3u) {
            rht_forward_tg(sh_tmp, tid, 256u);
        }
        if (sg_id == qi) {
            qv0 = float4(sh_tmp[d0], sh_tmp[d0 + 1u], sh_tmp[d0 + 2u], sh_tmp[d0 + 3u]);
            qv1 = float4(sh_tmp[d0 + 4u], sh_tmp[d0 + 5u], sh_tmp[d0 + 6u], sh_tmp[d0 + 7u]);
            mu_shift = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Cooperative BKV=8 Online FlashAttention loop across causal KV window
    uint pos_first = a.pos_start + q_base;
    uint pos_last  = a.pos_start + q_base + n_q - 1u;
    uint kv_start  = (a.sliding_window > 0u && pos_first >= a.sliding_window)
        ? (pos_first + 1u - a.sliding_window)
        : 0u;
    uint kv_end = pos_last + 1u;

    uint pos_q = a.pos_start + q_base + sg_id;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float4 av0 = float4(0.0f);
    float4 av1 = float4(0.0f);

    for (uint kv_base = kv_start; kv_base < kv_end; kv_base += 8u) {
        uint tile_len = min(8u, kv_end - kv_base);
        // Each SIMD group cooperatively loads & dequantizes 1 KV token into threadgroup SRAM!
        if (sg_id < tile_len) {
            uint kv_t = kv_base + sg_id;
            uint slot = (kv_t < a.kv_cap) ? kv_t : (kv_t % a.kv_cap);
            ulong vidx = kv_base_vec + ulong(slot);
            uint dst_off = sg_id * 256u + d0;

            if (a.kv_mode == 3u) {
                if (lane == 0u) {
                    sh_ksc[sg_id] = float(k_scales[vidx]) * a.scale;
                    sh_vsc[sg_id] = float(v_scales[vidx]);
                }
                uint kp = ((const device uint*)k_data)[vidx * 32ul + lane];
                sh_K[dst_off + 0u] = half(LM4_LUT[kp & 0xFu]);
                sh_K[dst_off + 1u] = half(LM4_LUT[(kp >> 4u) & 0xFu]);
                sh_K[dst_off + 2u] = half(LM4_LUT[(kp >> 8u) & 0xFu]);
                sh_K[dst_off + 3u] = half(LM4_LUT[(kp >> 12u) & 0xFu]);
                sh_K[dst_off + 4u] = half(LM4_LUT[(kp >> 16u) & 0xFu]);
                sh_K[dst_off + 5u] = half(LM4_LUT[(kp >> 20u) & 0xFu]);
                sh_K[dst_off + 6u] = half(LM4_LUT[(kp >> 24u) & 0xFu]);
                sh_K[dst_off + 7u] = half(LM4_LUT[(kp >> 28u) & 0xFu]);

                uint vp = ((const device uint*)v_data)[vidx * 32ul + lane];
                sh_V[dst_off + 0u] = half(LM4_LUT[vp & 0xFu]);
                sh_V[dst_off + 1u] = half(LM4_LUT[(vp >> 4u) & 0xFu]);
                sh_V[dst_off + 2u] = half(LM4_LUT[(vp >> 8u) & 0xFu]);
                sh_V[dst_off + 3u] = half(LM4_LUT[(vp >> 12u) & 0xFu]);
                sh_V[dst_off + 4u] = half(LM4_LUT[(vp >> 16u) & 0xFu]);
                sh_V[dst_off + 5u] = half(LM4_LUT[(vp >> 20u) & 0xFu]);
                sh_V[dst_off + 6u] = half(LM4_LUT[(vp >> 24u) & 0xFu]);
                sh_V[dst_off + 7u] = half(LM4_LUT[(vp >> 28u) & 0xFu]);
            } else if (a.kv_mode == 4u) {
                if (lane == 0u) {
                    sh_ksc[sg_id] = float(k_scales[vidx]) * a.scale;
                    sh_vsc[sg_id] = float(v_scales[vidx]);
                }
                ushort kp = ((const device ushort*)k_data)[vidx * 32ul + lane];
                sh_K[dst_off + 0u] = half(LM2_LUT[kp & 3u]);
                sh_K[dst_off + 1u] = half(LM2_LUT[(kp >> 2u) & 3u]);
                sh_K[dst_off + 2u] = half(LM2_LUT[(kp >> 4u) & 3u]);
                sh_K[dst_off + 3u] = half(LM2_LUT[(kp >> 6u) & 3u]);
                sh_K[dst_off + 4u] = half(LM2_LUT[(kp >> 8u) & 3u]);
                sh_K[dst_off + 5u] = half(LM2_LUT[(kp >> 10u) & 3u]);
                sh_K[dst_off + 6u] = half(LM2_LUT[(kp >> 12u) & 3u]);
                sh_K[dst_off + 7u] = half(LM2_LUT[(kp >> 14u) & 3u]);

                ushort vp = ((const device ushort*)v_data)[vidx * 32ul + lane];
                sh_V[dst_off + 0u] = half(LM2_LUT[vp & 3u]);
                sh_V[dst_off + 1u] = half(LM2_LUT[(vp >> 2u) & 3u]);
                sh_V[dst_off + 2u] = half(LM2_LUT[(vp >> 4u) & 3u]);
                sh_V[dst_off + 3u] = half(LM2_LUT[(vp >> 6u) & 3u]);
                sh_V[dst_off + 4u] = half(LM2_LUT[(vp >> 8u) & 3u]);
                sh_V[dst_off + 5u] = half(LM2_LUT[(vp >> 10u) & 3u]);
                sh_V[dst_off + 6u] = half(LM2_LUT[(vp >> 12u) & 3u]);
                sh_V[dst_off + 7u] = half(LM2_LUT[(vp >> 14u) & 3u]);
            } else if (a.kv_mode == 2u) {
                if (lane == 0u) {
                    sh_ksc[sg_id] = float(k_scales[vidx]) * a.scale;
                    sh_vsc[sg_id] = float(v_scales[vidx]);
                }
                const device char4* kp = ((const device char4*)k_data) + vidx * 64ul + (lane << 1);
                *(threadgroup half4*)(sh_K + dst_off)      = half4(kp[0]);
                *(threadgroup half4*)(sh_K + dst_off + 4u) = half4(kp[1]);
                const device char4* vp = ((const device char4*)v_data) + vidx * 64ul + (lane << 1);
                *(threadgroup half4*)(sh_V + dst_off)      = half4(vp[0]);
                *(threadgroup half4*)(sh_V + dst_off + 4u) = half4(vp[1]);
            } else {
                if (lane == 0u) {
                    sh_ksc[sg_id] = a.scale;
                    sh_vsc[sg_id] = 1.0f;
                }
                const device half4* kp = ((const device half4*)k_data) + vidx * 64ul + (lane << 1);
                *(threadgroup half4*)(sh_K + dst_off)      = kp[0];
                *(threadgroup half4*)(sh_K + dst_off + 4u) = kp[1];
                const device half4* vp = ((const device half4*)v_data) + vidx * 64ul + (lane << 1);
                *(threadgroup half4*)(sh_V + dst_off)      = vp[0];
                *(threadgroup half4*)(sh_V + dst_off + 4u) = vp[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each active SIMD group attends to all `tile_len` tokens in threadgroup SRAM!
        if (sg_id < n_q) {
            for (uint j = 0u; j < tile_len; ++j) {
                uint kv_t = kv_base + j;
                if (kv_t <= pos_q && (a.sliding_window == 0u || kv_t + a.sliding_window > pos_q)) {
                    uint src_off = j * 256u + d0;
                    float4 kv0 = float4(*(const threadgroup half4*)(sh_K + src_off));
                    float4 kv1 = float4(*(const threadgroup half4*)(sh_K + src_off + 4u));
                    float score = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * sh_ksc[j] + mu_shift;
                    if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

                    float m_new = max(m_i, score);
                    float alpha = exp(m_i - m_new);
                    float p     = exp(score - m_new);
                    l_i = l_i * alpha + p;
                    m_i = m_new;

                    float pv = p * sh_vsc[j];
                    float4 vv0 = float4(*(const threadgroup half4*)(sh_V + src_off));
                    float4 vv1 = float4(*(const threadgroup half4*)(sh_V + src_off + 4u));
                    av0 = fma(av0, alpha, pv * vv0);
                    av1 = fma(av1, alpha, pv * vv1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Normalize, inverse-RHT (if RHT4/RHT2), and write output [batch, n_heads, 256]
    for (uint qi = 0u; qi < n_q; ++qi) {
        if (sg_id == qi) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            float4 o0 = av0 * inv_l;
            float4 o1 = av1 * inv_l;
            sh_tmp[d0 + 0u] = o0.x;
            sh_tmp[d0 + 1u] = o0.y;
            sh_tmp[d0 + 2u] = o0.z;
            sh_tmp[d0 + 3u] = o0.w;
            sh_tmp[d0 + 4u] = o1.x;
            sh_tmp[d0 + 5u] = o1.y;
            sh_tmp[d0 + 6u] = o1.z;
            sh_tmp[d0 + 7u] = o1.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a.kv_mode >= 3u) {
            rht_inverse_tg(sh_tmp, tid, 256u);
        }
        ulong o_off = ulong(q_base + qi) * q_stride + ulong(h) * 256ul;
        out[o_off + tid] = sh_tmp[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 26. FlashDecoding Split-KV Parallel Decode Attention (Model-Agnostic, Any KV Mode)
//     Saturates all Apple M4 GPU cores at 2K-500K context by splitting KV time axis
//     across `split_k` (passed in a._p0) threadgroups per head + exact LSE reduction!
// ============================================================================

// Grid: (n_heads, split_k, 1), TG: (256, 1, 1)
kernel void gqa_attn_decode_compressed_splitk(
    const device float* q        [[buffer(0)]],
    const device uchar* k_data   [[buffer(1)]],
    const device half*  k_scales [[buffer(2)]],
    const device uchar* v_data   [[buffer(3)]],
    const device half*  v_scales [[buffer(4)]],
    const device float* k_mu     [[buffer(5)]],
    device float*       part_out [[buffer(6)]], // [n_heads, split_k, head_dim] (in Hadamard domain if kv_mode >= 3)
    device float*       part_m   [[buffer(7)]], // [n_heads, split_k]
    device float*       part_l   [[buffer(8)]], // [n_heads, split_k]
    constant AttnCompressedArgs& a [[buffer(9)]], // a._p0 = split_k
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    constexpr uint NSG = 8u;
    uint tid     = tid2.x;
    uint h       = tg_pos.x;
    uint sp      = tg_pos.y;
    uint split_k = a._p0;
    if (h >= a.n_heads || sp >= split_k) return;

    uint t_begin = (a.sliding_window > 0u && a.seq_len > a.sliding_window)
        ? (a.seq_len - a.sliding_window)
        : 0u;
    uint total_tok = (a.seq_len > t_begin) ? (a.seq_len - t_begin) : 0u;
    uint chunk     = (total_tok + split_k - 1u) / split_k;
    uint s_begin   = t_begin + sp * chunk;
    uint s_end     = min(a.seq_len, s_begin + chunk);
    uint slot_idx  = h * split_k + sp;

    if (s_begin >= s_end) {
        if (tid == 0u) {
            part_m[slot_idx] = -1e30f;
            part_l[slot_idx] = 0.0f;
        }
        return;
    }

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint kv_h  = h / (a.n_heads / a.n_kv_heads);
    uint hd    = a.head_dim;
    uint d_per_lane = (hd + 31u) >> 5;
    uint q_base = h * hd;

    threadgroup float sh_q[256];
    threadgroup float sh_m[NSG];
    threadgroup float sh_l[NSG];
    threadgroup float sh_acc[NSG * 256u];

    if (tid < hd) sh_q[tid] = q[q_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mu_shift = 0.0f;
    if (a.kv_mode >= 3u && a.softcap > 0.0f) {
        float dp = (tid < hd) ? (sh_q[tid] * k_mu[kv_h * hd + tid]) : 0.0f;
        float s = simd_sum(dp);
        if (lane == 0u) sh_m[sg_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0u; i < NSG; ++i) tot += sh_m[i];
        mu_shift = tot * a.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.kv_mode >= 3u) {
        rht_forward_tg(sh_q, tid, hd);
    }

    float m_sg = -1e30f;
    float l_sg = 0.0f;
    ulong kv_base_vec = ulong(kv_h) * ulong(a.kv_cap);

    if (hd == 128u) {
        uint d0 = lane << 2;
        float4 qv = float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]);
        float4 av = float4(0.0f);
        if (a.kv_mode == 3u) {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                ushort kp = ((const device ushort*)k_data)[vidx * 32ul + lane];
                float4 kv = float4(LM4_LUT[kp & 0xFu], LM4_LUT[(kp >> 4u) & 0xFu], LM4_LUT[(kp >> 8u) & 0xFu], LM4_LUT[(kp >> 12u) & 0xFu]);
                float score = simd_sum(dot(qv, kv)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                float pv = p * float(v_scales[vidx]);
                ushort vp = ((const device ushort*)v_data)[vidx * 32ul + lane];
                float4 vv = float4(LM4_LUT[vp & 0xFu], LM4_LUT[(vp >> 4u) & 0xFu], LM4_LUT[(vp >> 8u) & 0xFu], LM4_LUT[(vp >> 12u) & 0xFu]);
                av = fma(av, alpha, pv * vv);
            }
        } else if (a.kv_mode == 4u) {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                uchar kp = k_data[vidx * 32ul + lane];
                float4 kv = float4(LM2_LUT[kp & 3u], LM2_LUT[(kp >> 2u) & 3u], LM2_LUT[(kp >> 4u) & 3u], LM2_LUT[(kp >> 6u) & 3u]);
                float score = simd_sum(dot(qv, kv)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                float pv = p * float(v_scales[vidx]);
                uchar vp = v_data[vidx * 32ul + lane];
                float4 vv = float4(LM2_LUT[vp & 3u], LM2_LUT[(vp >> 2u) & 3u], LM2_LUT[(vp >> 4u) & 3u], LM2_LUT[(vp >> 6u) & 3u]);
                av = fma(av, alpha, pv * vv);
            }
        } else if (a.kv_mode == 2u) {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                char4 kp = ((const device char4*)k_data)[vidx * 32ul + lane];
                float score = simd_sum(dot(qv, float4(kp))) * (k_sc * a.scale);
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                float pv = p * float(v_scales[vidx]);
                char4 vp = ((const device char4*)v_data)[vidx * 32ul + lane];
                av = fma(av, alpha, pv * float4(vp));
            }
        } else {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                half4 kp = ((const device half4*)k_data)[vidx * 32ul + lane];
                float score = simd_sum(dot(qv, float4(kp))) * a.scale;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                half4 vp = ((const device half4*)v_data)[vidx * 32ul + lane];
                av = fma(av, alpha, p * float4(vp));
            }
        }
        if (lane == 0u) { sh_m[sg_id] = m_sg; sh_l[sg_id] = l_sg; }
        sh_acc[sg_id * 256u + d0 + 0u] = av.x;
        sh_acc[sg_id * 256u + d0 + 1u] = av.y;
        sh_acc[sg_id * 256u + d0 + 2u] = av.z;
        sh_acc[sg_id * 256u + d0 + 3u] = av.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (hd == 256u) {
        uint d0 = lane << 3;
        float4 qv0 = float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]);
        float4 qv1 = float4(sh_q[d0 + 4u], sh_q[d0 + 5u], sh_q[d0 + 6u], sh_q[d0 + 7u]);
        float4 av0 = float4(0.0f);
        float4 av1 = float4(0.0f);
        if (a.kv_mode == 3u) {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                uint kp = ((const device uint*)k_data)[vidx * 32ul + lane];
                float4 kv0 = float4(LM4_LUT[kp & 0xFu], LM4_LUT[(kp >> 4u) & 0xFu], LM4_LUT[(kp >> 8u) & 0xFu], LM4_LUT[(kp >> 12u) & 0xFu]);
                float4 kv1 = float4(LM4_LUT[(kp >> 16u) & 0xFu], LM4_LUT[(kp >> 20u) & 0xFu], LM4_LUT[(kp >> 24u) & 0xFu], LM4_LUT[(kp >> 28u) & 0xFu]);
                float score = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                float pv = p * float(v_scales[vidx]);
                uint vp = ((const device uint*)v_data)[vidx * 32ul + lane];
                float4 vv0 = float4(LM4_LUT[vp & 0xFu], LM4_LUT[(vp >> 4u) & 0xFu], LM4_LUT[(vp >> 8u) & 0xFu], LM4_LUT[(vp >> 12u) & 0xFu]);
                float4 vv1 = float4(LM4_LUT[(vp >> 16u) & 0xFu], LM4_LUT[(vp >> 20u) & 0xFu], LM4_LUT[(vp >> 24u) & 0xFu], LM4_LUT[(vp >> 28u) & 0xFu]);
                av0 = fma(av0, alpha, pv * vv0);
                av1 = fma(av1, alpha, pv * vv1);
            }
        } else if (a.kv_mode == 4u) {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                ushort kp = ((const device ushort*)k_data)[vidx * 32ul + lane];
                float4 kv0 = float4(LM2_LUT[kp & 3u], LM2_LUT[(kp >> 2u) & 3u], LM2_LUT[(kp >> 4u) & 3u], LM2_LUT[(kp >> 6u) & 3u]);
                float4 kv1 = float4(LM2_LUT[(kp >> 8u) & 3u], LM2_LUT[(kp >> 10u) & 3u], LM2_LUT[(kp >> 12u) & 3u], LM2_LUT[(kp >> 14u) & 3u]);
                float score = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * (k_sc * a.scale) + mu_shift;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                float pv = p * float(v_scales[vidx]);
                ushort vp = ((const device ushort*)v_data)[vidx * 32ul + lane];
                float4 vv0 = float4(LM2_LUT[vp & 3u], LM2_LUT[(vp >> 2u) & 3u], LM2_LUT[(vp >> 4u) & 3u], LM2_LUT[(vp >> 6u) & 3u]);
                float4 vv1 = float4(LM2_LUT[(vp >> 8u) & 3u], LM2_LUT[(vp >> 10u) & 3u], LM2_LUT[(vp >> 12u) & 3u], LM2_LUT[(vp >> 14u) & 3u]);
                av0 = fma(av0, alpha, pv * vv0);
                av1 = fma(av1, alpha, pv * vv1);
            }
        } else if (a.kv_mode == 2u) {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                float k_sc = float(k_scales[vidx]);
                const device char4* kp = ((const device char4*)k_data) + vidx * 64ul + (lane << 1);
                float score = simd_sum(dot(qv0, float4(kp[0])) + dot(qv1, float4(kp[1]))) * (k_sc * a.scale);
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                float pv = p * float(v_scales[vidx]);
                const device char4* vp = ((const device char4*)v_data) + vidx * 64ul + (lane << 1);
                av0 = fma(av0, alpha, pv * float4(vp[0]));
                av1 = fma(av1, alpha, pv * float4(vp[1]));
            }
        } else {
            for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                ulong vidx = kv_base_vec + ulong(slot);
                const device half4* kp = ((const device half4*)k_data) + vidx * 64ul + (lane << 1);
                float score = simd_sum(dot(qv0, float4(kp[0])) + dot(qv1, float4(kp[1]))) * a.scale;
                if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
                float m_new = max(m_sg, score);
                float alpha = exp(m_sg - m_new);
                float p     = exp(score - m_new);
                l_sg = l_sg * alpha + p;
                m_sg = m_new;
                const device half4* vp = ((const device half4*)v_data) + vidx * 64ul + (lane << 1);
                av0 = fma(av0, alpha, p * float4(vp[0]));
                av1 = fma(av1, alpha, p * float4(vp[1]));
            }
        }
        if (lane == 0u) { sh_m[sg_id] = m_sg; sh_l[sg_id] = l_sg; }
        sh_acc[sg_id * 256u + d0 + 0u] = av0.x;
        sh_acc[sg_id * 256u + d0 + 1u] = av0.y;
        sh_acc[sg_id * 256u + d0 + 2u] = av0.z;
        sh_acc[sg_id * 256u + d0 + 3u] = av0.w;
        sh_acc[sg_id * 256u + d0 + 4u] = av1.x;
        sh_acc[sg_id * 256u + d0 + 5u] = av1.y;
        sh_acc[sg_id * 256u + d0 + 6u] = av1.z;
        sh_acc[sg_id * 256u + d0 + 7u] = av1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float q_reg[8];
        float acc[8];
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + (j << 5);
            q_reg[j] = (d < hd) ? sh_q[d] : 0.0f;
            acc[j]   = 0.0f;
        }
        for (uint t = s_begin + sg_id; t < s_end; t += NSG) {
            uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
            ulong vec_idx = kv_base_vec + ulong(slot);
            float k_sc = (a.kv_mode >= 2u) ? float(k_scales[vec_idx]) : 1.0f;
            float v_sc = (a.kv_mode >= 2u) ? float(v_scales[vec_idx]) : 1.0f;
            float dot_part = 0.0f;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) dot_part += q_reg[j] * decode_kv_elem(k_data, vec_idx, d, hd, a.kv_mode, k_sc);
            }
            float score = simd_sum(dot_part) * a.scale + mu_shift;
            if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);
            float m_new = max(m_sg, score);
            float alpha = exp(m_sg - m_new);
            float p     = exp(score - m_new);
            l_sg = l_sg * alpha + p;
            m_sg = m_new;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + (j << 5);
                if (d < hd) acc[j] = fma(acc[j], alpha, p * decode_kv_elem(v_data, vec_idx, d, hd, a.kv_mode, v_sc));
            }
        }
        if (lane == 0u) { sh_m[sg_id] = m_sg; sh_l[sg_id] = l_sg; }
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + (j << 5);
            if (d < hd) sh_acc[sg_id * 256u + d] = acc[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < hd) {
        float m_sp = -1e30f;
        for (uint s = 0u; s < NSG; ++s) {
            if (sh_l[s] > 0.0f) m_sp = max(m_sp, sh_m[s]);
        }
        float l_sp = 0.0f;
        float val  = 0.0f;
        for (uint s = 0u; s < NSG; ++s) {
            if (sh_l[s] > 0.0f) {
                float w = exp(sh_m[s] - m_sp);
                l_sp += sh_l[s] * w;
                val  += sh_acc[s * 256u + tid] * w;
            }
        }
        part_out[ulong(slot_idx) * ulong(hd) + tid] = (l_sp > 0.0f) ? (val / l_sp) : 0.0f;
        if (tid == 0u) {
            part_m[slot_idx] = m_sp;
            part_l[slot_idx] = l_sp;
        }
    }
}

// Exact Log-Sum-Exp reduction across `split_k` partial outputs + single inverse RHT!
// Grid: (n_heads, 1, 1), TG: (256, 1, 1)
kernel void gqa_attn_splitk_reduce(
    const device float* part_out [[buffer(0)]], // [n_heads, split_k, head_dim]
    const device float* part_m   [[buffer(1)]], // [n_heads, split_k]
    const device float* part_l   [[buffer(2)]], // [n_heads, split_k]
    device float*       out      [[buffer(3)]], // [n_heads, head_dim]
    constant AttnCompressedArgs& a [[buffer(4)]], // a._p0 = split_k
    uint tg_pos                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]]
) {
    uint h = tg_pos;
    if (h >= a.n_heads) return;
    uint split_k = a._p0;
    uint hd = a.head_dim;

    threadgroup float sh_out[256];
    if (tid < hd) {
        float m_glob = -1e30f;
        for (uint s = 0u; s < split_k; ++s) {
            uint idx = h * split_k + s;
            if (part_l[idx] > 0.0f) m_glob = max(m_glob, part_m[idx]);
        }
        float l_glob = 0.0f;
        float acc    = 0.0f;
        for (uint s = 0u; s < split_k; ++s) {
            uint idx = h * split_k + s;
            float ls = part_l[idx];
            if (ls > 0.0f) {
                float w = ls * exp(part_m[idx] - m_glob);
                l_glob += w;
                acc    += part_out[ulong(idx) * ulong(hd) + tid] * w;
            }
        }
        sh_out[tid] = (l_glob > 0.0f) ? (acc / l_glob) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.kv_mode >= 3u) {
        rht_inverse_tg(sh_out, tid, hd);
    }
    if (tid < hd) {
        out[ulong(h) * ulong(hd) + tid] = sh_out[tid];
    }
}

// Fast float buffer copy (for <0.5 ms GPU-to-GPU recurrent state snapshot/rollback in speculative verify)
// Grid: (ceil(n / 1024), 1, 1), TG: (256, 1, 1) where each thread copies float4 when 4-aligned
kernel void copy_f32_vec4(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant ElemArgs&  a   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    uint i4 = gid << 2;
    if (i4 + 3u < a.n) {
        *(device float4*)(dst + i4) = *(const device float4*)(src + i4);
    } else {
        for (uint j = i4; j < a.n; ++j) dst[j] = src[j];
    }
}

// Hardware-Accelerated Small-Batch Q4 g=64 GEMM (`1 <= batch <= 8`) via Apple M4 `simdgroup_half8x8`!
// Tile: BM=8, BN=32, BK=32 (ONLY 3.9 KB threadgroup SRAM -> max occupancy!).
// Dequantizes every Q4 weight ONCE into `sh_W[32, 36]`, loads `sh_X[8, 36]` in 1 coalesced pass,
// and executes ONLY 4 hardware `simdgroup_half8x8` MMAs per BK=32 (4x less MMA & 2.3x higher occupancy
// than `qmm_simd_q4`, and ~10x less ALU than unpacking nibbles per batch element!).
// Grid: (ceil(out_dim / 32), 1, 1), TG: (128, 1, 1) -> 4 SIMD groups, each owns one 8x8 output tile
kernel void qmm_simd_q4_bm8(
    const device uint*   w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]], // [batch, in_dim]
    const device ushort* bias   [[buffer(4)]],
    device float*        out    [[buffer(5)]], // [batch, out_dim]
    constant QmmSimdArgs& a     [[buffer(6)]],
    uint tg_pos                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    constexpr uint STRIDE = 36u;
    threadgroup half  sh_X[8u * STRIDE];
    threadgroup half  sh_W[32u * STRIDE];
    threadgroup float sh_C[8u * 32u];

    uint sg_id = tid >> 5;
    uint sg_n  = sg_id * 8u;
    uint n_base = tg_pos * 32u;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;

    uint loc_r  = tid >> 2;   // 0..31
    uint loc_w  = tid & 3u;   // 0..3 (each thread covers 8 K elements)
    uint loc_k0 = loc_w << 3; // 0, 8, 16, 24

    uint w_row   = n_base + loc_r;
    bool valid_w = (w_row < a.out_dim);
    bool valid_x = (loc_r < a.batch);

    ulong r_w_off = valid_w ? (ulong(w_row) * ulong(n_words)) : 0ul;
    ulong r_s_off = valid_w ? (ulong(w_row) * ulong(n_groups)) : 0ul;

    for (uint k_base = 0u; k_base < a.in_dim; k_base += 32u) {
        // 1. Load X tile [8, 32] -> half (first 32 threads = 1 SIMD group, 8 floats/thread)
        if (loc_r < 8u) {
            uint x_dst = loc_r * STRIDE + loc_k0;
            if (valid_x && (k_base + loc_k0 + 7u < a.in_dim)) {
                const device float* xp = x + ulong(loc_r) * ulong(a.in_dim) + k_base + loc_k0;
                float4 v0 = *(const device float4*)(xp);
                float4 v1 = *(const device float4*)(xp + 4u);
                sh_X[x_dst + 0u] = half(v0.x); sh_X[x_dst + 1u] = half(v0.y);
                sh_X[x_dst + 2u] = half(v0.z); sh_X[x_dst + 3u] = half(v0.w);
                sh_X[x_dst + 4u] = half(v1.x); sh_X[x_dst + 5u] = half(v1.y);
                sh_X[x_dst + 6u] = half(v1.z); sh_X[x_dst + 7u] = half(v1.w);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint kg = k_base + loc_k0 + j;
                    sh_X[x_dst + j] = (valid_x && kg < a.in_dim)
                        ? half(x[ulong(loc_r) * ulong(a.in_dim) + kg]) : half(0.0h);
                }
            }
        }

        // 2. Cooperative dequantize W_q4 tile [32, 32] -> half ONCE (all 128 threads active!)
        uint w_dst = loc_r * STRIDE + loc_k0;
        if (valid_w && (k_base + loc_k0 < a.in_dim)) {
            uint wi = (k_base >> 3) + loc_w;
            uint g  = wi >> 3;
            uint q  = w[r_w_off + wi];
            float s = load_sb(scales, r_s_off + g, a.is_bf16);
            float b = load_sb(biases, r_s_off + g, a.is_bf16);
            sh_W[w_dst + 0u] = half(fma(float((q >>  0u) & 0xFu), s, b));
            sh_W[w_dst + 1u] = half(fma(float((q >>  4u) & 0xFu), s, b));
            sh_W[w_dst + 2u] = half(fma(float((q >>  8u) & 0xFu), s, b));
            sh_W[w_dst + 3u] = half(fma(float((q >> 12u) & 0xFu), s, b));
            sh_W[w_dst + 4u] = half(fma(float((q >> 16u) & 0xFu), s, b));
            sh_W[w_dst + 5u] = half(fma(float((q >> 20u) & 0xFu), s, b));
            sh_W[w_dst + 6u] = half(fma(float((q >> 24u) & 0xFu), s, b));
            sh_W[w_dst + 7u] = half(fma(float((q >> 28u) & 0xFu), s, b));
        } else {
            for (uint j = 0u; j < 8u; ++j) sh_W[w_dst + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware Apple M4 simdgroup_half8x8 MMA: ONLY 4 instructions per BK=32!
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, &sh_X[kk], STRIDE);
            simdgroup_load(B, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, A, B, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Epilogue: store 4x [8, 8] tiles into sh_C [8, 32] and write out [batch, out_dim]
    simdgroup_store(acc, &sh_C[sg_n], 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (loc_r < a.batch) {
        ulong out_row_base = ulong(loc_r) * ulong(a.out_dim);
        for (uint j = 0u; j < 8u; ++j) {
            uint row = n_base + loc_k0 + j;
            if (row < a.out_dim) {
                float v = sh_C[loc_r * 32u + loc_k0 + j];
                if ((a.flags & 1u) != 0u) v += load_sb(bias, row, a.is_bf16);
                if ((a.flags & 2u) != 0u) out[out_row_base + row] += v;
                else out[out_row_base + row] = v;
            }
        }
    }
}

// ============================================================================
// 27. Model-Agnostic Mamba-2 SSM + ReLU^2 2-Projection MoE Kernels
//     Supports Nemotron-H, Jamba, Granite-4-H, Zamba, and any hybrid Mamba-2 + MoE model!
// ============================================================================

struct Mamba2ConvArgs {
    uint d_inner;     // byte/float offset to xBC inside `projected`
    uint conv_dim;    // d_inner + 2 * n_groups * ssm_state_size
    uint is_bf16_w;
    uint has_bias;
    uint is_bf16_b;
    uint _p0;
    uint _p1;
    uint _p2;
};

// 4-tap causal depthwise Conv1d + optional bias + SiLU on `projected[d_inner .. d_inner + conv_dim]`
// Grid: (ceil(conv_dim / 256), 1, 1), TG: (256, 1, 1)
kernel void mamba2_conv1d_silu(
    const device float*  projected  [[buffer(0)]],
    device float*        conv_state [[buffer(1)]], // [3, conv_dim]
    const device ushort* conv_w     [[buffer(2)]], // [conv_dim, 4]
    const device ushort* conv_b     [[buffer(3)]], // [conv_dim] (dummy if !has_bias)
    device float*        xbc_out    [[buffer(4)]], // [conv_dim]
    constant Mamba2ConvArgs& a      [[buffer(5)]],
    uint c                          [[thread_position_in_grid]]
) {
    uint D = a.conv_dim;
    if (c >= D) return;
    float s0 = conv_state[0u * D + c];
    float s1 = conv_state[1u * D + c];
    float s2 = conv_state[2u * D + c];
    float s3 = projected[a.d_inner + c];

    conv_state[0u * D + c] = s1;
    conv_state[1u * D + c] = s2;
    conv_state[2u * D + c] = s3;

    uint wb = c * 4u;
    float w0 = load_sb(conv_w, wb + 0u, a.is_bf16_w);
    float w1 = load_sb(conv_w, wb + 1u, a.is_bf16_w);
    float w2 = load_sb(conv_w, wb + 2u, a.is_bf16_w);
    float w3 = load_sb(conv_w, wb + 3u, a.is_bf16_w);
    float raw = fma(s0, w0, fma(s1, w1, fma(s2, w2, s3 * w3)));
    if (a.has_bias != 0u) {
        raw += load_sb(conv_b, c, a.is_bf16_b);
    }
    xbc_out[c] = raw / (1.0f + exp(-raw));
}

struct Mamba2SsmArgs {
    uint num_heads;
    uint head_dim;
    uint state_size;  // <= 128 (32 lanes x float4)
    uint n_groups;
    uint d_inner;     // num_heads * head_dim
    uint dt_offset;   // offset of dt[num_heads] inside `projected` (= d_inner + conv_dim)
    float dt_min;     // time_step_limit[0] (0.0 normally)
    float dt_max;     // time_step_limit[1] (1e30 normally)
};

// High-occupancy Mamba-2 selective state-space recurrence (4 rows per TG, FP16 state storage w/ FP32 math!)
// Grid: (ceil(num_heads * head_dim / 4), 1, 1), TG: (128, 1, 1)
kernel void mamba2_ssm_step(
    const device float* projected [[buffer(0)]], // [proj_dim], dt at `dt_offset`
    const device float* xbc_act   [[buffer(1)]], // [d_inner + 2 * n_groups * state_size]
    const device float* a_log     [[buffer(2)]], // [num_heads] F32
    const device float* dt_bias   [[buffer(3)]], // [num_heads] F32
    const device float* d_skip    [[buffer(4)]], // [num_heads] F32
    device half*        ssm_state [[buffer(5)]], // [num_heads, head_dim, state_size] FP16
    device float*       out_y     [[buffer(6)]], // [num_heads * head_dim] F32
    constant Mamba2SsmArgs& a     [[buffer(7)]],
    uint tg_pos                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint idx   = (tg_pos << 2) + sg_id;
    uint total_rows = a.num_heads * a.head_dim;
    if (idx >= total_rows) return;

    uint h = idx / a.head_dim;
    uint g = h / (a.num_heads / a.n_groups);

    float dt_raw = projected[a.dt_offset + h] + dt_bias[h];
    float dt = (dt_raw > 20.0f) ? dt_raw : log(1.0f + exp(dt_raw));
    dt = clamp(dt, a.dt_min, a.dt_max);
    float dA = exp(dt * (-exp(a_log[h])));
    float x_val = xbc_act[idx];
    float dtx = dt * x_val;

    uint n_off = lane << 2;
    ulong st_off = ulong(idx) * ulong(a.state_size) + n_off;
    float y_part = 0.0f;
    if (n_off + 3u < a.state_size) {
        ulong b_base = ulong(a.d_inner) + ulong(g) * ulong(a.state_size) + n_off;
        ulong c_base = ulong(a.d_inner) + ulong(a.n_groups + g) * ulong(a.state_size) + n_off;
        float4 b_vec = *(const device float4*)(xbc_act + b_base);
        float4 c_vec = *(const device float4*)(xbc_act + c_base);
        float4 s = float4(*(device half4*)(ssm_state + st_off));
        s = fma(b_vec, dtx, s * dA);
        *(device half4*)(ssm_state + st_off) = half4(s);
        y_part = dot(s, c_vec);
    } else if (n_off < a.state_size) {
        ulong b_base = ulong(a.d_inner) + ulong(g) * ulong(a.state_size);
        ulong c_base = ulong(a.d_inner) + ulong(a.n_groups + g) * ulong(a.state_size);
        for (uint n = n_off; n < a.state_size; ++n) {
            ulong si = ulong(idx) * ulong(a.state_size) + n;
            float s = fma(xbc_act[b_base + n], dtx, float(ssm_state[si]) * dA);
            ssm_state[si] = half(s);
            y_part += s * xbc_act[c_base + n];
        }
    }
    float y_val = simd_sum(y_part) + d_skip[h] * x_val;
    if (lane == 0u) {
        out_y[idx] = y_val;
    }
}

struct Mamba2FusedArgs {
    uint num_heads;
    uint head_dim;
    uint state_size;  // <= 128
    uint n_groups;
    uint d_inner;     // num_heads * head_dim
    uint conv_dim;    // d_inner + 2 * n_groups * state_size
    uint group_size;  // d_inner / n_groups (<= 1024)
    uint dt_offset;   // d_inner + conv_dim
    float dt_min;
    float dt_max;
    float eps;
    uint flags;       // bit0=conv_w_bf16, bit1=has_conv_bias, bit2=conv_b_bf16, bit3=norm_w_bf16, bit4=skip_norm_out
};

// Super-Fused Single-Kernel Mamba-2 Step (Conv1d+Bias+SiLU -> FP16-State SSM -> Gated Group RMSNorm!)
// Eliminates 2 full GPU dispatches/barriers + `mamba_xbc`/`mamba_y` global roundtrips,
// caches B/C in threadgroup SRAM, and halves `ssm_state` DRAM traffic via FP16 storage (FP32 math)!
// Grid: (n_groups, 1, 1), TG: (512, 1, 1) — requires group_size <= 1024 and state_size <= 128.
kernel void mamba2_fused_step_fp16(
    const device float*  projected  [[buffer(0)]], // [proj_dim]: z[d_inner], xBC[conv_dim], dt[num_heads]
    device float*        conv_state [[buffer(1)]], // [3, conv_dim] F32
    const device ushort* conv_w     [[buffer(2)]], // [conv_dim, 4] F16/BF16
    const device ushort* conv_b     [[buffer(3)]], // [conv_dim] F16/BF16
    const device float*  a_log      [[buffer(4)]], // [num_heads] F32
    const device float*  dt_bias    [[buffer(5)]], // [num_heads] F32
    const device float*  d_skip     [[buffer(6)]], // [num_heads] F32
    device half*         ssm_state  [[buffer(7)]], // [num_heads, head_dim, state_size] FP16
    const device ushort* norm_w     [[buffer(8)]], // [d_inner] F16/BF16
    device float*        out_norm   [[buffer(9)]], // [d_inner] F32
    constant Mamba2FusedArgs& a     [[buffer(10)]],
    uint g                          [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    if (g >= a.n_groups) return;

    uint D         = a.conv_dim;
    uint g_start   = g * a.group_size;
    uint b_off_c   = a.d_inner + g * a.state_size;
    uint c_off_c   = a.d_inner + (a.n_groups + g) * a.state_size;
    uint is_bf16_w = a.flags & 1u;
    uint has_bias  = (a.flags >> 1u) & 1u;
    uint is_bf16_b = (a.flags >> 2u) & 1u;
    uint is_bf16_n = (a.flags >> 3u) & 1u;
    uint skip_norm = (a.flags >> 4u) & 1u;

    threadgroup float sh_x[1024];
    threadgroup float sh_B[128];
    threadgroup float sh_C[128];
    threadgroup float sh_sq[16];

    #define MAMBA_CONV_STEP(ch, dst_expr) do { \
        uint _c = (ch); \
        float _s0 = conv_state[0u * D + _c]; \
        float _s1 = conv_state[1u * D + _c]; \
        float _s2 = conv_state[2u * D + _c]; \
        float _s3 = projected[a.d_inner + _c]; \
        conv_state[0u * D + _c] = _s1; \
        conv_state[1u * D + _c] = _s2; \
        conv_state[2u * D + _c] = _s3; \
        uint _wb = _c * 4u; \
        float _raw = fma(_s0, load_sb(conv_w, _wb + 0u, is_bf16_w), \
                     fma(_s1, load_sb(conv_w, _wb + 1u, is_bf16_w), \
                     fma(_s2, load_sb(conv_w, _wb + 2u, is_bf16_w), \
                         _s3 * load_sb(conv_w, _wb + 3u, is_bf16_w)))); \
        if (has_bias != 0u) _raw += load_sb(conv_b, _c, is_bf16_b); \
        (dst_expr) = _raw / (1.0f + exp(-_raw)); \
    } while (0)

    for (uint i = tid; i < a.group_size; i += 512u) {
        MAMBA_CONV_STEP(g_start + i, sh_x[i]);
    }
    if (tid < a.state_size) {
        MAMBA_CONV_STEP(b_off_c + tid, sh_B[tid]);
    } else if (tid >= 256u && (tid - 256u) < a.state_size) {
        uint n = tid - 256u;
        MAMBA_CONV_STEP(c_off_c + n, sh_C[n]);
    }
    #undef MAMBA_CONV_STEP
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint n_off = lane << 2;

    float4 b_vec = float4(0.0f);
    float4 c_vec = float4(0.0f);
    if (n_off + 3u < a.state_size) {
        b_vec = *(threadgroup float4*)(sh_B + n_off);
        c_vec = *(threadgroup float4*)(sh_C + n_off);
    }

    float sg_sq = 0.0f;
    for (uint r = sg_id; r < a.group_size; r += 16u) {
        uint idx = g_start + r;
        uint h   = idx / a.head_dim;

        float dt_raw = projected[a.dt_offset + h] + dt_bias[h];
        float dt = (dt_raw > 20.0f) ? dt_raw : log(1.0f + exp(dt_raw));
        dt = clamp(dt, a.dt_min, a.dt_max);
        float dA = exp(dt * (-exp(a_log[h])));
        float x_val = sh_x[r];
        float dtx = dt * x_val;

        ulong st_off = ulong(idx) * ulong(a.state_size) + n_off;
        float y_part = 0.0f;
        if (n_off + 3u < a.state_size) {
            float4 s = float4(*(device half4*)(ssm_state + st_off));
            s = fma(b_vec, dtx, s * dA);
            *(device half4*)(ssm_state + st_off) = half4(s);
            y_part = dot(s, c_vec);
        } else if (n_off < a.state_size) {
            for (uint n = n_off; n < a.state_size; ++n) {
                ulong si = ulong(idx) * ulong(a.state_size) + n;
                float s = fma(sh_B[n], dtx, float(ssm_state[si]) * dA);
                ssm_state[si] = half(s);
                y_part += s * sh_C[n];
            }
        }
        float y_val = simd_sum(y_part) + d_skip[h] * x_val;
        if (lane == 0u && skip_norm == 0u) {
            float zv = projected[idx];
            float yg = y_val * (zv / (1.0f + exp(-zv)));
            sh_x[r] = yg;
            sg_sq += yg * yg;
        }
    }

    if (skip_norm != 0u) return;

    if (lane == 0u) sh_sq[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0u; s < 16u; ++s) total_sq += sh_sq[s];
    float inv_rms = rsqrt(total_sq / float(a.group_size) + a.eps);

    for (uint i = tid; i < a.group_size; i += 512u) {
        float wi = load_sb(norm_w, g_start + i, is_bf16_n);
        out_norm[g_start + i] = sh_x[i] * inv_rms * wi;
    }
}

struct Mamba2ConvBatchArgs {
    uint d_inner;
    uint conv_dim;
    uint proj_stride;
    uint batch;
    uint is_bf16_w;
    uint has_bias;
    uint is_bf16_b;
    uint _p0;
};

// Batched Causal Conv1d(k=4) + SiLU for Mamba-2 prefill (keeps conv_state in 3 float registers across ALL tokens!)
// Grid: (ceil(conv_dim / 256), 1, 1), TG: (256, 1, 1)
kernel void mamba2_conv1d_silu_batch(
    const device float*  projected  [[buffer(0)]], // [batch, proj_stride]
    device float*        conv_state [[buffer(1)]], // [3, conv_dim]
    const device ushort* conv_w     [[buffer(2)]], // [conv_dim, 4]
    const device ushort* conv_b     [[buffer(3)]], // [conv_dim]
    device float*        xbc_out    [[buffer(4)]], // [batch, conv_dim]
    constant Mamba2ConvBatchArgs& a [[buffer(5)]],
    uint c                          [[thread_position_in_grid]]
) {
    uint D = a.conv_dim;
    if (c >= D) return;
    float s0 = conv_state[0u * D + c];
    float s1 = conv_state[1u * D + c];
    float s2 = conv_state[2u * D + c];

    uint wb = c * 4u;
    float w0 = load_sb(conv_w, wb + 0u, a.is_bf16_w);
    float w1 = load_sb(conv_w, wb + 1u, a.is_bf16_w);
    float w2 = load_sb(conv_w, wb + 2u, a.is_bf16_w);
    float w3 = load_sb(conv_w, wb + 3u, a.is_bf16_w);
    float bv = (a.has_bias != 0u) ? load_sb(conv_b, c, a.is_bf16_b) : 0.0f;

    for (uint t = 0u; t < a.batch; ++t) {
        float s3 = projected[ulong(t) * ulong(a.proj_stride) + ulong(a.d_inner) + c];
        float raw = fma(s0, w0, fma(s1, w1, fma(s2, w2, s3 * w3))) + bv;
        xbc_out[ulong(t) * ulong(D) + c] = raw / (1.0f + exp(-raw));
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }
    conv_state[0u * D + c] = s0;
    conv_state[1u * D + c] = s1;
    conv_state[2u * D + c] = s2;
}

struct Mamba2SsdArgs {
    uint num_heads;
    uint head_dim;    // 64
    uint state_size;  // <= 128 (e.g. 128)
    uint n_groups;
    uint d_inner;     // num_heads * head_dim
    uint conv_dim;    // d_inner + 2 * n_groups * state_size
    uint proj_stride; // d_inner + conv_dim + num_heads
    uint dt_offset;   // d_inner + conv_dim
    uint batch;
    float dt_min;
    float dt_max;
    uint _p0;
};

// Hardware simdgroup_half8x8 Mamba-2 SSD (Structured State Space Duality) Chunked Prefill Scan!
// Keeps `H[64, 128]` (FP16) resident in threadgroup SRAM across ALL `batch` tokens (256x less ssm_state DRAM!),
// and computes intra-chunk (L*CB)@(dt*X), inter-chunk (exp(L)*C)@H^T, and state update via Apple M4 MMA!
// Grid: (num_heads, 1, 1), TG: (128, 1, 1) — requires head_dim == 64 and state_size <= 128.
kernel void mamba2_ssd_chunk_scan_fp16(
    const device float* projected [[buffer(0)]], // [batch, proj_stride]
    const device float* xbc_act   [[buffer(1)]], // [batch, conv_dim]
    const device float* a_log     [[buffer(2)]], // [num_heads]
    const device float* dt_bias   [[buffer(3)]], // [num_heads]
    const device float* d_skip    [[buffer(4)]], // [num_heads]
    device half*        ssm_state [[buffer(5)]], // [num_heads, 64, state_size] FP16
    device float*       out_y     [[buffer(6)]], // [batch, d_inner]
    constant Mamba2SsdArgs& a     [[buffer(7)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    if (h >= a.num_heads) return;
    uint sg_id = tid >> 5;   // 0..3
    uint lane  = tid & 31u;  // 0..31
    uint g     = h / (a.num_heads / a.n_groups);
    uint N     = a.state_size; // <= 128
    float neg_A = -exp(a_log[h]);
    float dt_b  = dt_bias[h];
    float d_sk  = d_skip[h];

    // Total SRAM: 16 KB (sh_H) + 4 KB (sh_M) + 8 KB (sh_buf) + 256 B (dt/L) = 28.25 KB < 32 KB!
    threadgroup half  sh_H[64u * 128u];
    threadgroup float sh_M[32u * 32u];
    threadgroup float sh_buf[32u * 64u]; // aliased as sh_P[32*64] (half) + sh_Q[32*64] (half), or sh_Y[32*64] (float)
    threadgroup float sh_dt[32u];
    threadgroup float sh_L[32u];

    threadgroup half* sh_P = (threadgroup half*)sh_buf;
    threadgroup half* sh_Q = sh_P + 2048u;

    // 1. Load H[64, N] ONCE from ssm_state into sh_H[64, 128]
    ulong h_base = ulong(h) * 64ul * ulong(N);
    for (uint idx = tid; idx < 64u * 128u; idx += 128u) {
        uint d = idx >> 7;
        uint n = idx & 127u;
        sh_H[idx] = (n < N) ? ssm_state[h_base + ulong(d) * ulong(N) + n] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_r16 = (sg_id >> 1) * 16u;
    uint sg_c16 = (sg_id & 1u) * 16u;
    uint sg_d32 = (sg_id & 1u) * 32u;

    // 2. Process all `batch` tokens in C=32 sub-chunks while sh_H stays hot in SRAM!
    for (uint c0 = 0u; c0 < a.batch; c0 += 32u) {
        uint clen = min(32u, a.batch - c0);

        // 2a. Compute dt[0..31] and inclusive prefix sum L[0..31] in 1 SIMD group
        if (sg_id == 0u) {
            float dt = 0.0f;
            float a_step = 0.0f;
            if (lane < clen) {
                float raw = projected[ulong(c0 + lane) * ulong(a.proj_stride) + ulong(a.dt_offset) + h] + dt_b;
                dt = (raw > 20.0f) ? raw : log(1.0f + exp(raw));
                dt = clamp(dt, a.dt_min, a.dt_max);
                a_step = dt * neg_A;
            }
            float l_val = simd_prefix_inclusive_sum(a_step);
            sh_dt[lane] = dt;
            sh_L[lane]  = l_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float L_last = sh_L[31u];

        // 2b. Pass A: CB[32, 32] = C[32, N] @ B[32, N]^T via simdgroup_half8x8
        simdgroup_float8x8 cb00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 cb01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 cb10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 cb11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint n_blk = 0u; n_blk < N; n_blk += 64u) {
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint t = idx >> 6;
                uint k = idx & 63u;
                uint n = n_blk + k;
                half cv = half(0.0h);
                half bv = half(0.0h);
                if (t < clen && n < N) {
                    ulong row_off = ulong(c0 + t) * ulong(a.conv_dim) + ulong(a.d_inner);
                    bv = half(xbc_act[row_off + ulong(g) * ulong(N) + n]);
                    cv = half(xbc_act[row_off + ulong(a.n_groups + g) * ulong(N) + n]);
                }
                sh_P[idx] = cv;
                sh_Q[idx] = bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, &sh_P[(sg_r16 + 0u) * 64u + kk], 64u);
                simdgroup_load(A1, &sh_P[(sg_r16 + 8u) * 64u + kk], 64u);
                simdgroup_load(B0, &sh_Q[(sg_c16 + 0u) * 64u + kk], 64u, ulong2(0, 0), true);
                simdgroup_load(B1, &sh_Q[(sg_c16 + 8u) * 64u + kk], 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cb00, A0, B0, cb00);
                simdgroup_multiply_accumulate(cb01, A0, B1, cb01);
                simdgroup_multiply_accumulate(cb10, A1, B0, cb10);
                simdgroup_multiply_accumulate(cb11, A1, B1, cb11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(cb00, &sh_M[(sg_r16 + 0u) * 32u + (sg_c16 + 0u)], 32u);
        simdgroup_store(cb01, &sh_M[(sg_r16 + 0u) * 32u + (sg_c16 + 8u)], 32u);
        simdgroup_store(cb10, &sh_M[(sg_r16 + 8u) * 32u + (sg_c16 + 0u)], 32u);
        simdgroup_store(cb11, &sh_M[(sg_r16 + 8u) * 32u + (sg_c16 + 8u)], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply causal mask + decay M[t,s] = exp(L[t] - L[s]) * CB[t,s] into sh_Q[32, 32] (half)
        // and load X_dt[t, d] = dt[t] * x[c0+t, h*64+d] into sh_P[32, 64] (half)
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            uint t = idx >> 5;
            uint s = idx & 31u;
            float mv = 0.0f;
            if (s <= t && t < clen) {
                float dl = sh_L[t] - sh_L[s];
                mv = (dl > -80.0f) ? (sh_M[idx] * exp(dl)) : 0.0f;
            }
            sh_Q[idx] = half(mv);
        }
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint t = idx >> 6;
            uint d = idx & 63u;
            half xv = half(0.0h);
            if (t < clen) {
                float x_raw = xbc_act[ulong(c0 + t) * ulong(a.conv_dim) + ulong(h) * 64ul + d];
                xv = half(sh_dt[t] * x_raw);
            }
            sh_P[idx] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Pass B: Y[32, 64] = M @ X_dt + (exp(L) * C) @ H^T (8 tiles/SG = 16 floats/lane!)
        simdgroup_float8x8 y00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 M0, M1, X0, X1, X2, X3;
            simdgroup_load(M0, &sh_Q[(sg_r16 + 0u) * 32u + kk], 32u);
            simdgroup_load(M1, &sh_Q[(sg_r16 + 8u) * 32u + kk], 32u);
            simdgroup_load(X0, &sh_P[kk * 64u + sg_d32 +  0u], 64u);
            simdgroup_load(X1, &sh_P[kk * 64u + sg_d32 +  8u], 64u);
            simdgroup_load(X2, &sh_P[kk * 64u + sg_d32 + 16u], 64u);
            simdgroup_load(X3, &sh_P[kk * 64u + sg_d32 + 24u], 64u);
            simdgroup_multiply_accumulate(y00, M0, X0, y00);
            simdgroup_multiply_accumulate(y01, M0, X1, y01);
            simdgroup_multiply_accumulate(y02, M0, X2, y02);
            simdgroup_multiply_accumulate(y03, M0, X3, y03);
            simdgroup_multiply_accumulate(y10, M1, X0, y10);
            simdgroup_multiply_accumulate(y11, M1, X1, y11);
            simdgroup_multiply_accumulate(y12, M1, X2, y12);
            simdgroup_multiply_accumulate(y13, M1, X3, y13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Inter-chunk: Y += (exp(L) * C) @ H^T
        for (uint n_blk = 0u; n_blk < N; n_blk += 64u) {
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint t = idx >> 6;
                uint k = idx & 63u;
                uint n = n_blk + k;
                half cv = half(0.0h);
                if (t < clen && n < N) {
                    float dec = (sh_L[t] > -80.0f) ? exp(sh_L[t]) : 0.0f;
                    ulong row_off = ulong(c0 + t) * ulong(a.conv_dim) + ulong(a.d_inner);
                    cv = half(dec * xbc_act[row_off + ulong(a.n_groups + g) * ulong(N) + n]);
                }
                sh_Q[idx] = cv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 C0, C1, H0, H1, H2, H3;
                simdgroup_load(C0, &sh_Q[(sg_r16 + 0u) * 64u + kk], 64u);
                simdgroup_load(C1, &sh_Q[(sg_r16 + 8u) * 64u + kk], 64u);
                simdgroup_load(H0, &sh_H[(sg_d32 +  0u) * 128u + n_blk + kk], 128u, ulong2(0, 0), true);
                simdgroup_load(H1, &sh_H[(sg_d32 +  8u) * 128u + n_blk + kk], 128u, ulong2(0, 0), true);
                simdgroup_load(H2, &sh_H[(sg_d32 + 16u) * 128u + n_blk + kk], 128u, ulong2(0, 0), true);
                simdgroup_load(H3, &sh_H[(sg_d32 + 24u) * 128u + n_blk + kk], 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(y00, C0, H0, y00);
                simdgroup_multiply_accumulate(y01, C0, H1, y01);
                simdgroup_multiply_accumulate(y02, C0, H2, y02);
                simdgroup_multiply_accumulate(y03, C0, H3, y03);
                simdgroup_multiply_accumulate(y10, C1, H0, y10);
                simdgroup_multiply_accumulate(y11, C1, H1, y11);
                simdgroup_multiply_accumulate(y12, C1, H2, y12);
                simdgroup_multiply_accumulate(y13, C1, H3, y13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Stage Y[32, 64] into sh_buf (float) and write out_y + d_skip * x
        simdgroup_store(y00, &sh_buf[(sg_r16 + 0u) * 64u + sg_d32 +  0u], 64u);
        simdgroup_store(y01, &sh_buf[(sg_r16 + 0u) * 64u + sg_d32 +  8u], 64u);
        simdgroup_store(y02, &sh_buf[(sg_r16 + 0u) * 64u + sg_d32 + 16u], 64u);
        simdgroup_store(y03, &sh_buf[(sg_r16 + 0u) * 64u + sg_d32 + 24u], 64u);
        simdgroup_store(y10, &sh_buf[(sg_r16 + 8u) * 64u + sg_d32 +  0u], 64u);
        simdgroup_store(y11, &sh_buf[(sg_r16 + 8u) * 64u + sg_d32 +  8u], 64u);
        simdgroup_store(y12, &sh_buf[(sg_r16 + 8u) * 64u + sg_d32 + 16u], 64u);
        simdgroup_store(y13, &sh_buf[(sg_r16 + 8u) * 64u + sg_d32 + 24u], 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < clen * 64u; idx += 128u) {
            uint t = idx >> 6;
            uint d = idx & 63u;
            float x_raw = xbc_act[ulong(c0 + t) * ulong(a.conv_dim) + ulong(h) * 64ul + d];
            out_y[ulong(c0 + t) * ulong(a.d_inner) + ulong(h) * 64ul + d] = sh_buf[idx] + d_sk * x_raw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. Pass C: State update H = exp(L_last) * H + (exp(L_last - L) * dt * X)^T @ B
        float decay_all = (L_last > -80.0f) ? exp(L_last) : 0.0f;
        for (uint idx = tid; idx < 64u * 128u; idx += 128u) {
            sh_H[idx] = half(float(sh_H[idx]) * decay_all);
        }
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint t = idx >> 6;
            uint d = idx & 63u;
            half xs = half(0.0h);
            if (t < clen) {
                float dl = L_last - sh_L[t];
                float dec = (dl > -80.0f) ? exp(dl) : 0.0f;
                float x_raw = xbc_act[ulong(c0 + t) * ulong(a.conv_dim) + ulong(h) * 64ul + d];
                xs = half(dec * sh_dt[t] * x_raw);
            }
            sh_P[idx] = xs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint n_blk = 0u; n_blk < N; n_blk += 64u) {
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint t = idx >> 6;
                uint k = idx & 63u;
                uint n = n_blk + k;
                half bv = half(0.0h);
                if (t < clen && n < N) {
                    ulong row_off = ulong(c0 + t) * ulong(a.conv_dim) + ulong(a.d_inner);
                    bv = half(xbc_act[row_off + ulong(g) * ulong(N) + n]);
                }
                sh_Q[idx] = bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint d_half = 0u; d_half < 64u; d_half += 32u) {
                for (uint n_sub = 0u; n_sub < 64u; n_sub += 32u) {
                    if (n_blk + n_sub >= N) continue;
                    simdgroup_float8x8 h00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 h01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 h10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 h11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 XT0, XT1, B0, B1;
                        simdgroup_load(XT0, &sh_P[kk * 64u + d_half + sg_r16 + 0u], 64u, ulong2(0, 0), true);
                        simdgroup_load(XT1, &sh_P[kk * 64u + d_half + sg_r16 + 8u], 64u, ulong2(0, 0), true);
                        simdgroup_load(B0,  &sh_Q[kk * 64u + n_sub  + sg_c16 + 0u], 64u);
                        simdgroup_load(B1,  &sh_Q[kk * 64u + n_sub  + sg_c16 + 8u], 64u);
                        simdgroup_multiply_accumulate(h00, XT0, B0, h00);
                        simdgroup_multiply_accumulate(h01, XT0, B1, h01);
                        simdgroup_multiply_accumulate(h10, XT1, B0, h10);
                        simdgroup_multiply_accumulate(h11, XT1, B1, h11);
                    }
                    simdgroup_store(h00, &sh_M[(sg_r16 + 0u) * 32u + (sg_c16 + 0u)], 32u);
                    simdgroup_store(h01, &sh_M[(sg_r16 + 0u) * 32u + (sg_c16 + 8u)], 32u);
                    simdgroup_store(h10, &sh_M[(sg_r16 + 8u) * 32u + (sg_c16 + 0u)], 32u);
                    simdgroup_store(h11, &sh_M[(sg_r16 + 8u) * 32u + (sg_c16 + 8u)], 32u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                        uint dr = idx >> 5;
                        uint nc = idx & 31u;
                        uint h_idx = (d_half + dr) * 128u + (n_blk + n_sub + nc);
                        sh_H[h_idx] = half(float(sh_H[h_idx]) + sh_M[idx]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // 3. Write updated H[64, N] ONCE back to ssm_state
    for (uint idx = tid; idx < 64u * 128u; idx += 128u) {
        uint d = idx >> 7;
        uint n = idx & 127u;
        if (n < N) {
            ssm_state[h_base + ulong(d) * ulong(N) + n] = sh_H[idx];
        }
    }
}

struct Mamba2NormArgs {
    uint d_inner;
    uint proj_stride; // stride of `projected` per batch token (z is at offset 0..d_inner)
    uint n_groups;
    uint group_size;  // d_inner / n_groups
    float eps;
    uint is_bf16;
    uint _p0;
    uint _p1;
};

// Mamba-2 Gated Group RMSNorm (`norm_before_gate = False`: yg = y * silu(z), then per-group RMSNorm * w)
// Works for BOTH single-token (`batch = 1`) and batched (`batch = B`)!
// Grid: (n_groups, batch, 1), TG: (256, 1, 1)
kernel void mamba2_rms_norm_gated_group(
    const device float*  y_in      [[buffer(0)]], // [batch, d_inner]
    const device float*  projected [[buffer(1)]], // [batch, proj_stride], z at [0..d_inner]
    const device ushort* norm_w    [[buffer(2)]], // [d_inner]
    device float*        out       [[buffer(3)]], // [batch, d_inner]
    constant Mamba2NormArgs& a     [[buffer(4)]],
    uint2 tg_pos                   [[threadgroup_position_in_grid]],
    uint2 tid2                     [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint g   = tg_pos.x;
    uint t   = tg_pos.y;
    if (g >= a.n_groups) return;

    uint g_start = g * a.group_size;
    ulong y_base = ulong(t) * ulong(a.d_inner) + g_start;
    ulong z_base = ulong(t) * ulong(a.proj_stride) + g_start;

    float local_sq = 0.0f;
    for (uint i = tid; i < a.group_size; i += 256u) {
        float zv = projected[z_base + i];
        float yg = y_in[y_base + i] * (zv / (1.0f + exp(-zv)));
        local_sq += yg * yg;
    }
    float sg_s = simd_sum(local_sq);
    threadgroup float sh[8];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    if (lane == 0u) sh[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float inv_rms = rsqrt(total / float(a.group_size) + a.eps);

    for (uint i = tid; i < a.group_size; i += 256u) {
        float zv = projected[z_base + i];
        float yg = y_in[y_base + i] * (zv / (1.0f + exp(-zv)));
        float wi = load_sb(norm_w, g_start + i, a.is_bf16);
        out[y_base + i] = yg * inv_rms * wi;
    }
}

// Elementwise Squared-ReLU (`relu2(x) = max(x, 0)^2`) in-place
// Grid: (ceil(n / 256), 1, 1), TG: (256, 1, 1)
kernel void relu2_inplace(
    device float*      x [[buffer(0)]],
    constant ElemArgs& a [[buffer(1)]],
    uint i               [[thread_position_in_grid]]
) {
    if (i >= a.n) return;
    float v = max(x[i], 0.0f);
    x[i] = v * v;
}

// Single-token 2-Projection ReLU^2 SwitchMoE Up (2 rows/SG = 8 rows/TG, sharing x in registers!)
// Grid: (ceil(moe_inter / 8), top_k, 1), TG: (128, 1, 1)
template <uint BITS, bool IS_BF16>
kernel void switch_up_relu2_tmpl(
    const device uchar* slab     [[buffer(0)]],
    const device float* x_in     [[buffer(1)]],
    const device uint*  slot_ids [[buffer(2)]],
    device float*       mid_out  [[buffer(3)]],
    constant SwitchArgs& a       [[buffer(4)]],
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row0  = (tg_pos.x << 3) + (sg_id << 1);
    uint e_idx = tg_pos.y;
    if (row0 >= a.moe_inter || e_idx >= a.top_k) return;
    bool has_r1 = (row0 + 1u) < a.moe_inter;

    uint slot      = slot_ids[e_idx];
    uint n_groups  = a.hidden_size >> 6;
    uint row_bytes = n_groups * (BITS * 8u);

    const device uchar* rec = slab + ulong(slot) * ulong(a.record_bytes);
    const device uchar* uw0 = rec + a.up_w_off + ulong(row0) * ulong(row_bytes);
    const device ushort* us0 = (const device ushort*)(rec + a.up_s_off) + ulong(row0) * ulong(n_groups);
    const device ushort* ub0 = (const device ushort*)(rec + a.up_b_off) + ulong(row0) * ulong(n_groups);

    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    float acc_u0 = 0.0f;
    float acc_u1 = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint xb = (g << 6) + (sub << 4);
            float4 x0 = *(const device float4*)(x_in + xb);
            float4 x1 = *(const device float4*)(x_in + xb + 4u);
            float4 x2 = *(const device float4*)(x_in + xb + 8u);
            float4 x3 = *(const device float4*)(x_in + xb + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            acc_u0 += fma(load_sb_t<IS_BF16>(us0, g), dot_16_qbits_t<BITS>(uw0, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(ub0, g) * sum_x);
            if (has_r1) {
                acc_u1 += fma(load_sb_t<IS_BF16>(us0 + n_groups, g), dot_16_qbits_t<BITS>(uw0 + row_bytes, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(ub0 + n_groups, g) * sum_x);
            }
        }
    }

    acc_u0 = simd_sum(acc_u0);
    if (lane == 0u) {
        float v0 = max(acc_u0, 0.0f);
        mid_out[e_idx * a.moe_inter + row0] = v0 * v0;
    }
    if (has_r1) {
        acc_u1 = simd_sum(acc_u1);
        if (lane == 0u) {
            float v1 = max(acc_u1, 0.0f);
            mid_out[e_idx * a.moe_inter + row0 + 1u] = v1 * v1;
        }
    }
}

template [[host_name("switch_up_relu2_q2_f16")]]  kernel void switch_up_relu2_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_q3_f16")]]  kernel void switch_up_relu2_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_q4_f16")]]  kernel void switch_up_relu2_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_q4_bf16")]] kernel void switch_up_relu2_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// Expert-Grouped 4-Token Weight-Reuse 2-Projection ReLU^2 SwitchMoE Up (Batched Prefill!)
// Grid: (ceil(moe_inter / 4), max_active, 1), TG: (128, 1, 1)
template <uint BITS, bool IS_BF16>
kernel void switch_up_relu2_grouped_tmpl(
    const device uchar* slab           [[buffer(0)]],
    const device float* x_in           [[buffer(1)]], // [batch, hidden_size]
    const device uint*  expert_offsets [[buffer(2)]], // [num_experts + 1]
    const device uint*  active_experts [[buffer(3)]], // [num_experts]
    const device uint*  active_count   [[buffer(4)]], // [1]
    const device uint*  grouped_pairs  [[buffer(5)]], // [batch * top_k]
    device float*       mid_out        [[buffer(6)]], // [batch * top_k, moe_inter]
    constant SwitchArgs& a             [[buffer(7)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos.x << 2) + sg_id;
    if (row >= a.moe_inter) return;

    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint n_groups  = a.hidden_size >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar* rec    = slab + ulong(e) * ulong(a.record_bytes);
    const device uchar* uw_row = rec + a.up_w_off + ulong(row) * ulong(row_bytes);
    const device ushort* us    = (const device ushort*)(rec + a.up_s_off) + ulong(row) * ulong(n_groups);
    const device ushort* ub    = (const device ushort*)(rec + a.up_b_off) + ulong(row) * ulong(n_groups);

    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    for (uint pb = p_start; pb < p_end; pb += 4u) {
        uint n_tok = min(4u, p_end - pb);
        uint pairs[4];
        ulong x_bases[4];
        float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint k = 0u; k < n_tok; ++k) {
            uint p = grouped_pairs[pb + k];
            pairs[k]   = p;
            x_bases[k] = ulong(p / a.top_k) * ulong(a.hidden_size);
        }

        for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
            uint g = g_base + g_in_iter;
            if (g < n_groups) {
                uint2 uw  = load_packed_q16<BITS>(uw_row, g, sub);
                float u_s = load_sb_t<IS_BF16>(us, g);
                float u_b = load_sb_t<IS_BF16>(ub, g);
                uint xb   = (g << 6) + (sub << 4);

                for (uint k = 0u; k < n_tok; ++k) {
                    const device float* xp = x_in + x_bases[k] + xb;
                    float4 x0 = *(const device float4*)(xp);
                    float4 x1 = *(const device float4*)(xp + 4u);
                    float4 x2 = *(const device float4*)(xp + 8u);
                    float4 x3 = *(const device float4*)(xp + 12u);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

                    acc_u[k] += fma(u_s, dot_packed_q16<BITS>(uw, x0, x1, x2, x3), u_b * sum_x);
                }
            }
        }

        for (uint k = 0u; k < n_tok; ++k) {
            float su = simd_sum(acc_u[k]);
            if (lane == 0u) {
                float v = max(su, 0.0f);
                mid_out[ulong(pairs[k]) * ulong(a.moe_inter) + row] = v * v;
            }
        }
    }
}

template [[host_name("switch_up_relu2_grouped_q2_f16")]]  kernel void switch_up_relu2_grouped_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_grouped_q3_f16")]]  kernel void switch_up_relu2_grouped_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_grouped_q4_f16")]]  kernel void switch_up_relu2_grouped_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_grouped_q4_bf16")]] kernel void switch_up_relu2_grouped_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// Cooperative fused dequantize of 16 packed Q2/Q3/Q4 weights into `threadgroup half* dst` (4 x half4)
template <uint BITS, bool IS_BF16>
inline void dequant_q16_to_sh(
    const device uchar*  w_row,
    const device ushort* sc_row,
    const device ushort* bi_row,
    uint g,
    uint sub,
    threadgroup half* dst
) {
    uint2 w = load_packed_q16<BITS>(w_row, g, sub);
    float s = load_sb_t<IS_BF16>(sc_row, g);
    float b = load_sb_t<IS_BF16>(bi_row, g);
    half4 h0, h1, h2, h3;
    if (BITS == 4u) {
        uint q0 = w.x, q1 = w.y;
        h0 = half4(fma(float4(float(q0&15u), float((q0>>4u)&15u), float((q0>>8u)&15u), float((q0>>12u)&15u)), s, b));
        h1 = half4(fma(float4(float((q0>>16u)&15u), float((q0>>20u)&15u), float((q0>>24u)&15u), float((q0>>28u)&15u)), s, b));
        h2 = half4(fma(float4(float(q1&15u), float((q1>>4u)&15u), float((q1>>8u)&15u), float((q1>>12u)&15u)), s, b));
        h3 = half4(fma(float4(float((q1>>16u)&15u), float((q1>>20u)&15u), float((q1>>24u)&15u), float((q1>>28u)&15u)), s, b));
    } else if (BITS == 2u) {
        uint q = w.x;
        h0 = half4(fma(float4(float((q>> 0u)&3u), float((q>> 2u)&3u), float((q>> 4u)&3u), float((q>> 6u)&3u)), s, b));
        h1 = half4(fma(float4(float((q>> 8u)&3u), float((q>>10u)&3u), float((q>>12u)&3u), float((q>>14u)&3u)), s, b));
        h2 = half4(fma(float4(float((q>>16u)&3u), float((q>>18u)&3u), float((q>>20u)&3u), float((q>>22u)&3u)), s, b));
        h3 = half4(fma(float4(float((q>>24u)&3u), float((q>>26u)&3u), float((q>>28u)&3u), float((q>>30u)&3u)), s, b));
    } else {
        uint v0 = w.x, v1 = w.y;
        h0 = half4(fma(float4(float((v0>> 0u)&7u), float((v0>> 3u)&7u), float((v0>> 6u)&7u), float((v0>> 9u)&7u)), s, b));
        h1 = half4(fma(float4(float((v0>>12u)&7u), float((v0>>15u)&7u), float((v0>>18u)&7u), float((v0>>21u)&7u)), s, b));
        h2 = half4(fma(float4(float((v1>> 0u)&7u), float((v1>> 3u)&7u), float((v1>> 6u)&7u), float((v1>> 9u)&7u)), s, b));
        h3 = half4(fma(float4(float((v1>>12u)&7u), float((v1>>15u)&7u), float((v1>>18u)&7u), float((v1>>21u)&7u)), s, b));
    }
    *(threadgroup half4*)(dst +  0u) = h0;
    *(threadgroup half4*)(dst +  4u) = h1;
    *(threadgroup half4*)(dst +  8u) = h2;
    *(threadgroup half4*)(dst + 12u) = h3;
}

// Hardware simdgroup_half8x8 Expert-Grouped MoE Prefill (BM=16, BN=32, BK=64) for 2-Proj ReLU^2 Up!
// Dequantizes each expert's weights ONCE per 16 tokens sharing that expert (only 8.6 KB SRAM, 4 floats/lane!).
// Grid: (ceil(moe_inter / 32), max_active, 1), TG: (128, 1, 1)
template <uint BITS, bool IS_BF16>
kernel void switch_up_relu2_mma_tmpl(
    const device uchar* slab           [[buffer(0)]],
    const device float* x_in           [[buffer(1)]], // [batch, hidden_size]
    const device uint*  expert_offsets [[buffer(2)]],
    const device uint*  active_experts [[buffer(3)]],
    const device uint*  active_count   [[buffer(4)]],
    const device uint*  grouped_pairs  [[buffer(5)]],
    device float*       mid_out        [[buffer(6)]], // [batch * top_k, moe_inter]
    constant SwitchArgs& a             [[buffer(7)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint tid    = tid2.x;
    uint sg_id  = tid >> 5;
    uint sg_n   = sg_id * 8u;
    uint n_base = tg_pos.x * 32u;
    if (n_base >= a.moe_inter) return;

    constexpr uint STRIDE = 68u;
    threadgroup half  sh_X[16u * STRIDE];
    threadgroup half  sh_W[32u * STRIDE];
    threadgroup float sh_C[16u * 32u];
    threadgroup uint  sh_pairs[16u];

    uint n_groups  = a.hidden_size >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar* rec = slab + ulong(e) * ulong(a.record_bytes);

    uint r_loc = tid >> 2;
    uint sub   = tid & 3u;
    uint row_w = n_base + r_loc;
    bool row_ok = row_w < a.moe_inter;
    const device uchar* uw_row = rec + a.up_w_off + ulong(row_w) * ulong(row_bytes);
    const device ushort* us    = (const device ushort*)(rec + a.up_s_off) + ulong(row_w) * ulong(n_groups);
    const device ushort* ub    = (const device ushort*)(rec + a.up_b_off) + ulong(row_w) * ulong(n_groups);

    uint tok_i = tid >> 3;
    uint col8  = (tid & 7u) << 3;

    for (uint pb = p_start; pb < p_end; pb += 16u) {
        uint n_tok = min(16u, p_end - pb);
        if (tid < n_tok) sh_pairs[tid] = grouped_pairs[pb + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint g = 0u; g < n_groups; ++g) {
            // Load X[16, 64]
            if (tok_i < n_tok) {
                ulong xb = ulong(sh_pairs[tok_i] / a.top_k) * ulong(a.hidden_size) + ulong(g << 6) + col8;
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 0u) = half4(*(const device float4*)(x_in + xb + 0u));
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 4u) = half4(*(const device float4*)(x_in + xb + 4u));
            } else {
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 0u) = half4(0.0h);
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 4u) = half4(0.0h);
            }
            // Dequantize W_up[32, 64]
            threadgroup half* w_dst = sh_W + r_loc * STRIDE + (sub << 4);
            if (row_ok) {
                dequant_q16_to_sh<BITS, IS_BF16>(uw_row, us, ub, g, sub, w_dst);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  4u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
                *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 X0, X1, W0;
                simdgroup_load(X0, &sh_X[0u * STRIDE + kk], STRIDE);
                simdgroup_load(X1, &sh_X[8u * STRIDE + kk], STRIDE);
                simdgroup_load(W0, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, X0, W0, c0);
                simdgroup_multiply_accumulate(c1, X1, W0, c1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0, &sh_C[0u * 32u + sg_n], 32u);
        simdgroup_store(c1, &sh_C[8u * 32u + sg_n], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < n_tok * 32u; idx += 128u) {
            uint m = idx >> 5;
            uint c = idx & 31u;
            uint row = n_base + c;
            if (row < a.moe_inter) {
                float v = max(sh_C[idx], 0.0f);
                mid_out[ulong(sh_pairs[m]) * ulong(a.moe_inter) + row] = v * v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("switch_up_relu2_mma_q2_f16")]]  kernel void switch_up_relu2_mma_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_mma_q3_f16")]]  kernel void switch_up_relu2_mma_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_mma_q4_f16")]]  kernel void switch_up_relu2_mma_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_up_relu2_mma_q4_bf16")]] kernel void switch_up_relu2_mma_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// Hardware simdgroup_half8x8 Expert-Grouped MoE Prefill (BM=16, BN=32, BK=64) for 3-Proj SwiGLU Gate+Up!
// Reuses `sh_W` between gate and up (10.6 KB SRAM total, 8 floats/lane!).
// Grid: (ceil(moe_inter / 32), max_active, 1), TG: (128, 1, 1)
template <uint BITS, bool IS_BF16>
kernel void switch_gate_up_silu_mma_tmpl(
    const device uchar* slab           [[buffer(0)]],
    const device float* x_in           [[buffer(1)]],
    const device uint*  expert_offsets [[buffer(2)]],
    const device uint*  active_experts [[buffer(3)]],
    const device uint*  active_count   [[buffer(4)]],
    const device uint*  grouped_pairs  [[buffer(5)]],
    device float*       mid_out        [[buffer(6)]],
    constant SwitchArgs& a             [[buffer(7)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint tid    = tid2.x;
    uint sg_id  = tid >> 5;
    uint sg_n   = sg_id * 8u;
    uint n_base = tg_pos.x * 32u;
    if (n_base >= a.moe_inter) return;

    constexpr uint STRIDE = 68u;
    threadgroup half  sh_X[16u * STRIDE];
    threadgroup half  sh_W[32u * STRIDE];
    threadgroup float sh_G[16u * 32u];
    threadgroup float sh_U[16u * 32u];
    threadgroup uint  sh_pairs[16u];

    uint n_groups  = a.hidden_size >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar* rec = slab + ulong(e) * ulong(a.record_bytes);

    uint r_loc = tid >> 2;
    uint sub   = tid & 3u;
    uint row_w = n_base + r_loc;
    bool row_ok = row_w < a.moe_inter;
    const device uchar* gw_row = rec + a.gate_w_off + ulong(row_w) * ulong(row_bytes);
    const device ushort* gs    = (const device ushort*)(rec + a.gate_s_off) + ulong(row_w) * ulong(n_groups);
    const device ushort* gb    = (const device ushort*)(rec + a.gate_b_off) + ulong(row_w) * ulong(n_groups);
    const device uchar* uw_row = rec + a.up_w_off + ulong(row_w) * ulong(row_bytes);
    const device ushort* us    = (const device ushort*)(rec + a.up_s_off) + ulong(row_w) * ulong(n_groups);
    const device ushort* ub    = (const device ushort*)(rec + a.up_b_off) + ulong(row_w) * ulong(n_groups);

    uint tok_i = tid >> 3;
    uint col8  = (tid & 7u) << 3;

    for (uint pb = p_start; pb < p_end; pb += 16u) {
        uint n_tok = min(16u, p_end - pb);
        if (tid < n_tok) sh_pairs[tid] = grouped_pairs[pb + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint g = 0u; g < n_groups; ++g) {
            if (tok_i < n_tok) {
                ulong xb = ulong(sh_pairs[tok_i] / a.top_k) * ulong(a.hidden_size) + ulong(g << 6) + col8;
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 0u) = half4(*(const device float4*)(x_in + xb + 0u));
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 4u) = half4(*(const device float4*)(x_in + xb + 4u));
            } else {
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 0u) = half4(0.0h);
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 4u) = half4(0.0h);
            }
            threadgroup half* w_dst = sh_W + r_loc * STRIDE + (sub << 4);
            if (row_ok) {
                dequant_q16_to_sh<BITS, IS_BF16>(gw_row, gs, gb, g, sub, w_dst);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  4u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
                *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 X0, X1, W0;
                simdgroup_load(X0, &sh_X[0u * STRIDE + kk], STRIDE);
                simdgroup_load(X1, &sh_X[8u * STRIDE + kk], STRIDE);
                simdgroup_load(W0, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g0, X0, W0, g0);
                simdgroup_multiply_accumulate(g1, X1, W0, g1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_ok) {
                dequant_q16_to_sh<BITS, IS_BF16>(uw_row, us, ub, g, sub, w_dst);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 X0, X1, W0;
                simdgroup_load(X0, &sh_X[0u * STRIDE + kk], STRIDE);
                simdgroup_load(X1, &sh_X[8u * STRIDE + kk], STRIDE);
                simdgroup_load(W0, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u0, X0, W0, u0);
                simdgroup_multiply_accumulate(u1, X1, W0, u1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(g0, &sh_G[0u * 32u + sg_n], 32u);
        simdgroup_store(g1, &sh_G[8u * 32u + sg_n], 32u);
        simdgroup_store(u0, &sh_U[0u * 32u + sg_n], 32u);
        simdgroup_store(u1, &sh_U[8u * 32u + sg_n], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < n_tok * 32u; idx += 128u) {
            uint m = idx >> 5;
            uint c = idx & 31u;
            uint row = n_base + c;
            if (row < a.moe_inter) {
                float gv = sh_G[idx];
                float uv = sh_U[idx];
                mid_out[ulong(sh_pairs[m]) * ulong(a.moe_inter) + row] = (gv / (1.0f + exp(-gv))) * uv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("switch_gate_up_silu_mma_q2_f16")]]  kernel void switch_gate_up_silu_mma_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_mma_q3_f16")]]  kernel void switch_gate_up_silu_mma_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_mma_q4_f16")]]  kernel void switch_gate_up_silu_mma_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_mma_q4_bf16")]] kernel void switch_gate_up_silu_mma_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// Hardware simdgroup_half8x8 Expert-Grouped MoE Prefill Down (BM=16, BN=32, BK=64)
// Grid: (ceil(hidden_size / 32), max_active, 1), TG: (128, 1, 1)
template <uint BITS, bool IS_BF16>
kernel void switch_down_mma_tmpl(
    const device uchar* slab           [[buffer(0)]],
    const device float* mid_in         [[buffer(1)]], // [batch * top_k, moe_inter]
    const device uint*  expert_offsets [[buffer(2)]],
    const device uint*  active_experts [[buffer(3)]],
    const device uint*  active_count   [[buffer(4)]],
    const device uint*  grouped_pairs  [[buffer(5)]],
    device float*       down_tmp       [[buffer(6)]], // [batch * top_k, hidden_size]
    constant SwitchArgs& a             [[buffer(7)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint tid    = tid2.x;
    uint sg_id  = tid >> 5;
    uint sg_n   = sg_id * 8u;
    uint n_base = tg_pos.x * 32u;
    if (n_base >= a.hidden_size) return;

    constexpr uint STRIDE = 68u;
    threadgroup half  sh_X[16u * STRIDE];
    threadgroup half  sh_W[32u * STRIDE];
    threadgroup float sh_C[16u * 32u];
    threadgroup uint  sh_pairs[16u];

    uint n_groups  = a.moe_inter >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    const device uchar* rec = slab + ulong(e) * ulong(a.record_bytes);

    uint r_loc = tid >> 2;
    uint sub   = tid & 3u;
    uint row_w = n_base + r_loc;
    bool row_ok = row_w < a.hidden_size;
    const device uchar* dw_row = rec + a.down_w_off + ulong(row_w) * ulong(row_bytes);
    const device ushort* ds    = (const device ushort*)(rec + a.down_s_off) + ulong(row_w) * ulong(n_groups);
    const device ushort* db    = (const device ushort*)(rec + a.down_b_off) + ulong(row_w) * ulong(n_groups);

    uint tok_i = tid >> 3;
    uint col8  = (tid & 7u) << 3;

    for (uint pb = p_start; pb < p_end; pb += 16u) {
        uint n_tok = min(16u, p_end - pb);
        if (tid < n_tok) sh_pairs[tid] = grouped_pairs[pb + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint g = 0u; g < n_groups; ++g) {
            if (tok_i < n_tok) {
                ulong xb = ulong(sh_pairs[tok_i]) * ulong(a.moe_inter) + ulong(g << 6) + col8;
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 0u) = half4(*(const device float4*)(mid_in + xb + 0u));
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 4u) = half4(*(const device float4*)(mid_in + xb + 4u));
            } else {
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 0u) = half4(0.0h);
                *(threadgroup half4*)(sh_X + tok_i * STRIDE + col8 + 4u) = half4(0.0h);
            }
            threadgroup half* w_dst = sh_W + r_loc * STRIDE + (sub << 4);
            if (row_ok) {
                dequant_q16_to_sh<BITS, IS_BF16>(dw_row, ds, db, g, sub, w_dst);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  4u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
                *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 X0, X1, W0;
                simdgroup_load(X0, &sh_X[0u * STRIDE + kk], STRIDE);
                simdgroup_load(X1, &sh_X[8u * STRIDE + kk], STRIDE);
                simdgroup_load(W0, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, X0, W0, c0);
                simdgroup_multiply_accumulate(c1, X1, W0, c1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0, &sh_C[0u * 32u + sg_n], 32u);
        simdgroup_store(c1, &sh_C[8u * 32u + sg_n], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < n_tok * 32u; idx += 128u) {
            uint m = idx >> 5;
            uint c = idx & 31u;
            uint row = n_base + c;
            if (row < a.hidden_size) {
                down_tmp[ulong(sh_pairs[m]) * ulong(a.hidden_size) + row] = sh_C[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("switch_down_mma_q2_f16")]]  kernel void switch_down_mma_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_down_mma_q3_f16")]]  kernel void switch_down_mma_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_down_mma_q4_f16")]]  kernel void switch_down_mma_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_down_mma_q4_bf16")]] kernel void switch_down_mma_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

// ============================================================================
// 26. Composable Multi-Head Latent Attention (MLA) + Compressed Sparse Attention 2 (CSA2)
//     + Asymmetric Causal Encoder-Decoder (CED) Shared Latent KV Kernels!
//     100% Model-Agnostic: works with arbitrary (r_kv, d_nope, d_rope, d_v),
//     exact weight-absorption algebra (MQA bandwidth + 10x-30x smaller KV cache),
//     and Full / Reindex / Reuse sparse top-K attention modes.
// ============================================================================

struct MlaKvStoreArgs {
    uint  kv_lora_rank;
    uint  qk_rope_dim;
    uint  batch;
    uint  pos_start;
    uint  kv_cap;
    float rope_mscale;
    float rms_eps;
    uint  flags; // bit0: has_norm, bit1: norm_bf16, bit2: traditional_rope, bit3: cache_fp16
};

// RMSNorm(c_kv) + RoPE(k_pe, supporting standard/linear/YaRN inv_freq + mscale!) + store [c_kv | k_pe]
// Used BOTH by per-layer MLA AND by the CED encoder->decoder global KV boundary!
// Grid: (batch, 1, 1), TG: (256, 1, 1)
kernel void mla_kv_norm_rope_store(
    const device float*  kv_a      [[buffer(0)]], // [batch, kv_lora_rank + qk_rope_dim]
    const device ushort* kv_norm_w [[buffer(1)]], // [kv_lora_rank] F16/BF16 (if has_norm)
    device uchar*        kv_cache  [[buffer(2)]], // [kv_cap, kv_lora_rank + qk_rope_dim] (F32 or F16)
    const device float*  inv_freq  [[buffer(3)]], // [qk_rope_dim / 2] F32
    constant MlaKvStoreArgs& a     [[buffer(4)]],
    uint tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    uint b = tg_pos;
    if (b >= a.batch) return;

    uint r_kv   = a.kv_lora_rank;
    uint d_rope = a.qk_rope_dim;
    uint lat_dim = r_kv + d_rope;
    uint pos    = a.pos_start + b;
    uint slot   = (pos < a.kv_cap) ? pos : (pos % a.kv_cap);

    const device float* src = kv_a + ulong(b) * ulong(lat_dim);
    bool has_norm = (a.flags & 1u) != 0u;
    bool is_bf16  = (a.flags & 2u) != 0u;
    bool trad     = (a.flags & 4u) != 0u;
    bool fp16_kv  = (a.flags & 8u) != 0u;

    // 1. RMSNorm on c_kv[0..r_kv]
    float inv_rms = 1.0f;
    if (has_norm && r_kv > 0u) {
        float sum_sq = 0.0f;
        for (uint i = tid; i < r_kv; i += 256u) {
            float v = src[i];
            sum_sq += v * v;
        }
        float sg_s = simd_sum(sum_sq);
        threadgroup float sh_sq[8];
        if ((tid & 31u) == 0u) sh_sq[tid >> 5] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]
                  + sh_sq[4] + sh_sq[5] + sh_sq[6] + sh_sq[7];
        inv_rms = rsqrt(tot / float(r_kv) + a.rms_eps);
    }

    ulong dst_base = ulong(slot) * ulong(lat_dim);
    for (uint i = tid; i < r_kv; i += 256u) {
        float v = src[i];
        if (has_norm) {
            v = v * inv_rms * load_sb(kv_norm_w, i, is_bf16 ? 1u : 0u);
        }
        if (fp16_kv) {
            ((device half*)kv_cache)[dst_base + i] = half(v);
        } else {
            ((device float*)kv_cache)[dst_base + i] = v;
        }
    }

    // 2. RoPE on k_pe[0..d_rope] (with precomputed standard/YaRN inv_freq + mscale!)
    if (d_rope > 0u) {
        uint half_rot = d_rope >> 1;
        for (uint i = tid; i < d_rope; i += 256u) {
            float out_v = src[r_kv + i];
            if (!trad) {
                uint k = (i < half_rot) ? i : (i - half_rot);
                float ang = float(pos) * inv_freq[k];
                float c = cos(ang) * a.rope_mscale;
                float s = sin(ang) * a.rope_mscale;
                float x0 = src[r_kv + k];
                float x1 = src[r_kv + k + half_rot];
                out_v = (i < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            } else {
                uint k = i >> 1;
                float ang = float(pos) * inv_freq[k];
                float c = cos(ang) * a.rope_mscale;
                float s = sin(ang) * a.rope_mscale;
                float x0 = src[r_kv + 2u * k];
                float x1 = src[r_kv + 2u * k + 1u];
                out_v = ((i & 1u) == 0u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            if (fp16_kv) {
                ((device half*)kv_cache)[dst_base + r_kv + i] = half(out_v);
            } else {
                ((device float*)kv_cache)[dst_base + r_kv + i] = out_v;
            }
        }
    }
}

struct MlaAbsorbQArgs {
    uint  n_heads;
    uint  qk_nope_dim;
    uint  qk_rope_dim;
    uint  kv_lora_rank;
    uint  batch;
    uint  pos_start;
    float rope_mscale;
    uint  traditional;
};

// Exact MLA Query Absorption + RoPE:
//   q_lat[b, h, 0..r_kv]          = W_uk[h]^T @ q_nope[b, h]
//   q_lat[b, h, r_kv..r_kv+d_rope] = RoPE(q_rope[b, h], pos_start + b)
// Grid: (n_heads, batch, 1), TG: (256, 1, 1)
kernel void mla_absorb_q_rope(
    const device float* q_full   [[buffer(0)]], // [batch, n_heads, d_nope + d_rope]
    const device half*  w_uk     [[buffer(1)]], // [n_heads, d_nope, r_kv]
    device float*       q_lat    [[buffer(2)]], // [batch, n_heads, r_kv + d_rope]
    const device float* inv_freq [[buffer(3)]], // [qk_rope_dim / 2] F32
    constant MlaAbsorbQArgs& a   [[buffer(4)]],
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint h   = tg_pos.x;
    uint b   = tg_pos.y;
    if (h >= a.n_heads || b >= a.batch) return;

    uint d_nope = a.qk_nope_dim;
    uint d_rope = a.qk_rope_dim;
    uint r_kv   = a.kv_lora_rank;
    uint q_hd   = d_nope + d_rope;
    uint lat_d  = r_kv + d_rope;

    const device float* qh = q_full + (ulong(b) * ulong(a.n_heads) + ulong(h)) * ulong(q_hd);
    device float*       oh = q_lat  + (ulong(b) * ulong(a.n_heads) + ulong(h)) * ulong(lat_d);

    // Load q_nope[0..d_nope] into threadgroup memory for coalesced reuse across all r_kv outputs
    threadgroup float sh_qn[512];
    for (uint d = tid; d < d_nope; d += 256u) {
        sh_qn[d] = qh[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute q_abs[r] = sum_d sh_qn[d] * w_uk[h, d, r] (4-way unrolled along d, coalesced along r)
    const device half* wh = w_uk + ulong(h) * ulong(d_nope) * ulong(r_kv);
    for (uint r = tid; r < r_kv; r += 256u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint d = 0u;
        for (; d + 3u < d_nope; d += 4u) {
            acc0 = fma(sh_qn[d],      float(wh[ulong(d)      * ulong(r_kv) + r]), acc0);
            acc1 = fma(sh_qn[d + 1u], float(wh[ulong(d + 1u) * ulong(r_kv) + r]), acc1);
            acc2 = fma(sh_qn[d + 2u], float(wh[ulong(d + 2u) * ulong(r_kv) + r]), acc2);
            acc3 = fma(sh_qn[d + 3u], float(wh[ulong(d + 3u) * ulong(r_kv) + r]), acc3);
        }
        float acc = (acc0 + acc1) + (acc2 + acc3);
        for (; d < d_nope; ++d) {
            acc = fma(sh_qn[d], float(wh[ulong(d) * ulong(r_kv) + r]), acc);
        }
        oh[r] = acc;
    }

    // Apply RoPE to q_rope[0..d_rope] (with precomputed standard/YaRN inv_freq + mscale!)
    if (d_rope > 0u) {
        uint pos = a.pos_start + b;
        uint half_rot = d_rope >> 1;
        for (uint i = tid; i < d_rope; i += 256u) {
            float out_v = qh[d_nope + i];
            if (a.traditional == 0u) {
                uint k = (i < half_rot) ? i : (i - half_rot);
                float ang = float(pos) * inv_freq[k];
                float c = cos(ang) * a.rope_mscale;
                float s = sin(ang) * a.rope_mscale;
                float x0 = qh[d_nope + k];
                float x1 = qh[d_nope + k + half_rot];
                out_v = (i < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            } else {
                uint k = i >> 1;
                float ang = float(pos) * inv_freq[k];
                float c = cos(ang) * a.rope_mscale;
                float s = sin(ang) * a.rope_mscale;
                float x0 = qh[d_nope + 2u * k];
                float x1 = qh[d_nope + 2u * k + 1u];
                out_v = ((i & 1u) == 0u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            oh[r_kv + i] = out_v;
        }
    }
}

struct MlaProjectVArgs {
    uint n_heads;
    uint v_head_dim;
    uint kv_lora_rank;
    uint batch;
};

// Exact MLA Output V Projection:
//   attn_out[b, h, d] = sum_{r=0}^{r_kv-1} w_uv[h, d, r] * o_lat[b, h, r]
// Grid: (n_heads, batch, 1), TG: (256, 1, 1)
kernel void mla_project_v(
    const device float* o_lat    [[buffer(0)]], // [batch, n_heads, r_kv]
    const device half*  w_uv     [[buffer(1)]], // [n_heads, v_head_dim, r_kv]
    device float*       attn_out [[buffer(2)]], // [batch, n_heads, v_head_dim]
    constant MlaProjectVArgs& a  [[buffer(3)]],
    uint2 tg_pos                 [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint h   = tg_pos.x;
    uint b   = tg_pos.y;
    if (h >= a.n_heads || b >= a.batch) return;

    uint d_v  = a.v_head_dim;
    uint r_kv = a.kv_lora_rank;
    const device float* oh = o_lat + (ulong(b) * ulong(a.n_heads) + ulong(h)) * ulong(r_kv);
    const device half*  wh = w_uv  + ulong(h) * ulong(d_v) * ulong(r_kv);
    device float*       yh = attn_out + (ulong(b) * ulong(a.n_heads) + ulong(h)) * ulong(d_v);

    threadgroup float sh_o[1024];
    for (uint r = tid; r < r_kv; r += 256u) {
        sh_o[r] = oh[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 SIMD groups cooperate across d_v rows: each 32-lane SG streams coalesced half4 along r_kv!
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    if ((r_kv & 3u) == 0u) {
        uint r4_cnt = r_kv >> 2;
        for (uint d = sg_id; d < d_v; d += 8u) {
            const device half4* wd4 = (const device half4*)(wh + ulong(d) * ulong(r_kv));
            float acc = 0.0f;
            for (uint r4 = lane; r4 < r4_cnt; r4 += 32u) {
                half4 wv = wd4[r4];
                uint r = r4 << 2;
                acc = fma(sh_o[r],      float(wv.x), acc);
                acc = fma(sh_o[r + 1u], float(wv.y), acc);
                acc = fma(sh_o[r + 2u], float(wv.z), acc);
                acc = fma(sh_o[r + 3u], float(wv.w), acc);
            }
            float sum = simd_sum(acc);
            if (lane == 0u) yh[d] = sum;
        }
    } else {
        for (uint d = sg_id; d < d_v; d += 8u) {
            const device half* wd = wh + ulong(d) * ulong(r_kv);
            float acc = 0.0f;
            for (uint r = lane; r < r_kv; r += 32u) {
                acc = fma(sh_o[r], float(wd[r]), acc);
            }
            float sum = simd_sum(acc);
            if (lane == 0u) yh[d] = sum;
        }
    }
}

struct Csa2IndexArgs {
    uint idx_dim;
    uint batch;
    uint pos_start;
    uint kv_cap;
    uint topk;
    uint local_window;
    uint flags; // bit0: store_k_idx, bit1: kv_cache_fp16 (when indexing directly over latent kv)
    uint _p0;
};

// Store k_idx[batch, idx_dim] -> k_idx_cache[(pos_start + b) % kv_cap, idx_dim] before CSA2 top-K indexing!
// Separate dispatch guarantees global device-memory visibility across all threadgroups during batched prefill!
// Grid: (ceil(idx_dim / 256), batch, 1), TG: (256, 1, 1)
kernel void mla_store_k_idx_batch(
    const device float* k_idx_in    [[buffer(0)]],
    device float*       k_idx_cache [[buffer(1)]],
    constant Csa2IndexArgs& a       [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint b = gid.y;
    if (i >= a.idx_dim || b >= a.batch) return;
    uint pos  = a.pos_start + b;
    uint slot = (pos < a.kv_cap) ? pos : (pos % a.kv_cap);
    k_idx_cache[ulong(slot) * ulong(a.idx_dim) + i] = k_idx_in[ulong(b) * ulong(a.idx_dim) + i];
}

// CSA2 Sparse Top-K Position Indexer:
// Scores causal history [0..=pos], retains local window [max(0, pos+1-local_w)..=pos]
// + top-(topk - local_len) highest-scoring older positions!
// Grid: (batch, 1, 1), TG: (256, 1, 1)
kernel void mla_csa2_indexer_topk(
    const device float* q_idx      [[buffer(0)]], // [batch, idx_dim]
    const device float* k_idx_cache[[buffer(1)]], // [kv_cap, idx_dim]
    device uint*        sel_idx    [[buffer(2)]], // [batch, topk]
    device uint*        sel_count  [[buffer(3)]], // [batch]
    constant Csa2IndexArgs& a      [[buffer(4)]],
    uint tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    uint b = tg_pos;
    if (b >= a.batch) return;

    uint pos = a.pos_start + b;
    uint seq_len = pos + 1u;
    uint d = a.idx_dim;
    device uint* out_row = sel_idx + ulong(b) * ulong(a.topk);

    // Fast path: when full causal history fits within topk, emit [0..seq_len) directly!
    if (seq_len <= a.topk) {
        for (uint t = tid; t < seq_len; t += 256u) {
            out_row[t] = t;
        }
        if (tid == 0u) sel_count[b] = seq_len;
        return;
    }

    // Load q_idx[b, 0..d] into shared memory
    threadgroup float sh_q[512];
    for (uint i = tid; i < d; i += 256u) {
        sh_q[i] = q_idx[ulong(b) * ulong(d) + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_w = min(a.local_window, a.topk);
    uint local_start = (seq_len > local_w) ? (seq_len - local_w) : 0u;
    uint n_far = a.topk - (seq_len - local_start);

    // Emit local window tokens first at the tail of out_row
    uint local_len = seq_len - local_start;
    for (uint i = tid; i < local_len; i += 256u) {
        out_row[n_far + i] = local_start + i;
    }

    // Select top `n_far` positions from `[0 .. local_start)` via parallel reduction per slot
    threadgroup float sh_best_v[8];
    threadgroup uint  sh_best_i[8];
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    for (uint sel = 0u; sel < n_far; ++sel) {
        float best_v = -1e30f;
        uint  best_i = 0xFFFFFFFFu;
        for (uint t = tid; t < local_start; t += 256u) {
            bool already = false;
            for (uint p = 0u; p < sel; ++p) {
                if (out_row[p] == t) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
                const device float* kv = k_idx_cache + ulong(slot) * ulong(d);
                float sc = 0.0f;
                for (uint i = 0u; i < d; ++i) {
                    sc = fma(sh_q[i], kv[i], sc);
                }
                if (sc > best_v || (sc == best_v && t < best_i)) {
                    best_v = sc;
                    best_i = t;
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, ushort(off));
            uint  oi = simd_shuffle_xor(best_i, ushort(off));
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sh_best_v[sg_id] = best_v;
            sh_best_i[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sh_best_v[0];
            uint  fi = sh_best_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sh_best_v[s] > fv || (sh_best_v[s] == fv && sh_best_i[s] < fi)) {
                    fv = sh_best_v[s];
                    fi = sh_best_i[s];
                }
            }
            out_row[sel] = fi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        sel_count[b] = n_far + local_len;
    }
}

struct MlaAttnArgs {
    uint  n_heads;
    uint  kv_lora_rank;
    uint  qk_rope_dim;
    uint  batch;
    uint  pos_start;
    uint  kv_cap;
    float scale;
    float softcap;
    uint  sliding_window;
    uint  use_sparse;
    uint  max_topk;
    uint  cache_fp16;
};

// Unified MLA / CSA2 Attention (supports single-token decode, batched prefill, Full causal,
// CSA2 sparse top-K Reuse/Reindex, sliding window, softcap, and CED shared encoder latent KV!)
// Uses 4 SIMD groups (128 threads) so r_kv up to 1024 fits cleanly inside Apple M4's 32 KB SRAM!
// Grid: (n_heads, batch, 1), TG: (128, 1, 1)
kernel void mla_csa2_attn(
    const device float* q_lat     [[buffer(0)]], // [batch, n_heads, r_kv + d_rope]
    const device uchar* kv_cache  [[buffer(1)]], // [kv_cap, r_kv + d_rope] (F32 or F16)
    const device uint*  sel_idx   [[buffer(2)]], // [batch, max_topk] (if use_sparse)
    const device uint*  sel_count [[buffer(3)]], // [batch] (if use_sparse)
    device float*       o_lat     [[buffer(4)]], // [batch, n_heads, r_kv]
    constant MlaAttnArgs& a       [[buffer(5)]],
    uint2 tg_pos                  [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]]
) {
    constexpr uint NSG = 4u;
    uint tid = tid2.x;
    uint h   = tg_pos.x;
    uint b   = tg_pos.y;
    if (h >= a.n_heads || b >= a.batch) return;

    uint sg_id   = tid >> 5;
    uint lane    = tid & 31u;
    uint r_kv    = a.kv_lora_rank;
    uint lat_dim = r_kv + a.qk_rope_dim;
    uint pos     = a.pos_start + b;
    uint seq_len = pos + 1u;

    threadgroup float sh_q[1152];
    threadgroup float sh_m[NSG];
    threadgroup float sh_l[NSG];
    threadgroup float sh_acc[NSG * 1024u]; // 16 KB (supports r_kv <= 1024!)

    const device float* qh = q_lat + (ulong(b) * ulong(a.n_heads) + ulong(h)) * ulong(lat_dim);
    for (uint i = tid; i < lat_dim; i += 128u) {
        sh_q[i] = qh[i];
    }
    for (uint r = lane; r < r_kv; r += 32u) {
        sh_acc[sg_id * 1024u + r] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_items = seq_len;
    uint t_begin = 0u;
    if (a.use_sparse != 0u) {
        n_items = sel_count[b];
    } else if (a.sliding_window > 0u && seq_len > a.sliding_window) {
        t_begin = seq_len - a.sliding_window;
        n_items = seq_len - t_begin;
    }

    const device uint* sparse_row = sel_idx + ulong(b) * ulong(a.max_topk);
    float m_sg = -1e30f;
    float l_sg = 0.0f;

    for (uint idx = sg_id; idx < n_items; idx += NSG) {
        uint t = (a.use_sparse != 0u) ? sparse_row[idx] : (t_begin + idx);
        if (t > pos) continue;
        uint slot = (t < a.kv_cap) ? t : (t % a.kv_cap);
        ulong kv_base = ulong(slot) * ulong(lat_dim);

        float dot_p = 0.0f;
        if (a.cache_fp16 != 0u) {
            const device half* kp = (const device half*)kv_cache + kv_base;
            for (uint i = lane; i < lat_dim; i += 32u) {
                dot_p = fma(sh_q[i], float(kp[i]), dot_p);
            }
        } else {
            const device float* kp = (const device float*)kv_cache + kv_base;
            for (uint i = lane; i < lat_dim; i += 32u) {
                dot_p = fma(sh_q[i], kp[i], dot_p);
            }
        }
        float score = simd_sum(dot_p) * a.scale;
        if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

        float m_new = max(m_sg, score);
        float alpha = (m_sg > -1e20f) ? exp(m_sg - m_new) : 0.0f;
        float p     = exp(score - m_new);
        l_sg = l_sg * alpha + p;
        m_sg = m_new;

        if (a.cache_fp16 != 0u) {
            const device half* vp = (const device half*)kv_cache + kv_base;
            for (uint r = lane; r < r_kv; r += 32u) {
                uint ai = sg_id * 1024u + r;
                sh_acc[ai] = fma(sh_acc[ai], alpha, p * float(vp[r]));
            }
        } else {
            const device float* vp = (const device float*)kv_cache + kv_base;
            for (uint r = lane; r < r_kv; r += 32u) {
                uint ai = sg_id * 1024u + r;
                sh_acc[ai] = fma(sh_acc[ai], alpha, p * vp[r]);
            }
        }
    }

    if (lane == 0u) {
        sh_m[sg_id] = m_sg;
        sh_l[sg_id] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final cross-SG online softmax merge into o_lat[b, h, 0..r_kv]
    float m_glob = -1e30f;
    for (uint s = 0u; s < NSG; ++s) {
        if (sh_l[s] > 0.0f) m_glob = max(m_glob, sh_m[s]);
    }
    float w_sg[NSG];
    float l_glob = 0.0f;
    for (uint s = 0u; s < NSG; ++s) {
        if (sh_l[s] > 0.0f) {
            w_sg[s] = exp(sh_m[s] - m_glob);
            l_glob += sh_l[s] * w_sg[s];
        } else {
            w_sg[s] = 0.0f;
        }
    }
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    device float* out_h = o_lat + (ulong(b) * ulong(a.n_heads) + ulong(h)) * ulong(r_kv);
    for (uint r = tid; r < r_kv; r += 128u) {
        float val = 0.0f;
        for (uint s = 0u; s < NSG; ++s) {
            val = fma(sh_acc[s * 1024u + r], w_sg[s], val);
        }
        out_h[r] = val * inv_l;
    }
}

// ============================================================================
// 27. Native Zero-Conversion GGUF MoE Switch Kernels (ALL 20 GGML/OCP Formats)
//     Supports BOTH Resident 3D `*_exps.weight` buffers AND Zero-Copy NVMe LRU
//     slot arenas, mixed quant types per projection/layer, 3-proj SwiGLU/GeGLU
//     & 2-proj ReLU^2, single-token decode AND batched prefill!
// ============================================================================

struct SwitchGgufArgs {
    ulong gate_stride;
    ulong up_stride;
    ulong down_stride;
    uint  gate_off;
    uint  up_off;
    uint  down_off;
    uint  hidden_size;
    uint  moe_inter;
    uint  top_k;
    uint  batch;
    uint  gate_type; // 0 = 2-proj ReLU^2 (no gate projection)
    uint  up_type;
    uint  down_type;
    uint  flags;     // bit0=has_shared, bit1=has_shared_gate, bit2=overwrite_dst, bit3=use_geglu
    uint  _p0;
};

// Fused Gate+Up+Activation for Native GGUF MoE (decode & batched prefill).
// Grid: (ceil(moe_inter / 8), batch * top_k, 1), TG: (128, 1, 1) -> 8 output rows/TG (2 rows/SG)
kernel void switch_gguf_gate_up_act(
    const device uchar*  gate_buf [[buffer(0)]],
    const device uchar*  up_buf   [[buffer(1)]],
    const device float*  x        [[buffer(2)]], // [batch, hidden_size]
    const device uint*   slot_ids [[buffer(3)]], // [batch * top_k]
    device float*        mid_out  [[buffer(4)]], // [batch * top_k, moe_inter]
    constant SwitchGgufArgs& a    [[buffer(5)]],
    uint2 tg_pos                  [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]]
) {
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint pair  = tg_pos.y;
    if (pair >= a.batch * a.top_k) return;
    uint row0  = (tg_pos.x << 3) + (sg_id << 1);
    if (row0 >= a.moe_inter) return;
    bool has_r1 = (row0 + 1u) < a.moe_inter;

    uint b    = pair / a.top_k;
    uint slot = slot_ids[pair];
    const device float* xr = x + ulong(b) * ulong(a.hidden_size);

    uint u_rb = gguf_row_bytes(a.hidden_size, a.up_type);
    const device uchar* ur0 = up_buf + ulong(slot) * a.up_stride + ulong(a.up_off) + ulong(row0) * ulong(u_rb);
    const device uchar* ur1 = has_r1 ? (ur0 + u_rb) : ur0;
    float u0, u1;
    gguf_dot_2rows(ur0, ur1, has_r1, xr, a.hidden_size, a.up_type, lane, u0, u1);

    float y0, y1;
    if (a.gate_type != 0u) {
        uint g_rb = gguf_row_bytes(a.hidden_size, a.gate_type);
        const device uchar* gr0 = gate_buf + ulong(slot) * a.gate_stride + ulong(a.gate_off) + ulong(row0) * ulong(g_rb);
        const device uchar* gr1 = has_r1 ? (gr0 + g_rb) : gr0;
        float g0, g1;
        gguf_dot_2rows(gr0, gr1, has_r1, xr, a.hidden_size, a.gate_type, lane, g0, g1);
        uint use_geglu = (a.flags >> 3u) & 1u;
        y0 = apply_gated_act(g0, u0, use_geglu);
        y1 = apply_gated_act(g1, u1, use_geglu);
    } else {
        float r0 = max(u0, 0.0f);
        float r1 = max(u1, 0.0f);
        y0 = r0 * r0;
        y1 = r1 * r1;
    }

    if (lane == 0u) {
        ulong ob = ulong(pair) * ulong(a.moe_inter);
        mid_out[ob + row0] = y0;
        if (has_r1) mid_out[ob + row0 + 1u] = y1;
    }
}

// Weighted Down Projection + Shared Expert Merge + Residual Accumulate for Native GGUF MoE.
// Grid: (ceil(hidden_size / 8), batch, 1), TG: (128, 1, 1) -> ZERO atomics!
kernel void switch_gguf_down_accum(
    const device uchar*  down_buf    [[buffer(0)]],
    const device float*  mid_in      [[buffer(1)]], // [batch * top_k, moe_inter]
    const device uint*   slot_ids    [[buffer(2)]], // [batch * top_k]
    const device float*  top_w       [[buffer(3)]], // [batch * top_k]
    const device float*  sh_out      [[buffer(4)]], // [batch, hidden_size]
    const device float*  sh_gate_val [[buffer(5)]], // [batch]
    device float*        dst         [[buffer(6)]], // [batch, hidden_size]
    constant SwitchGgufArgs& a       [[buffer(7)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint2 tid2                       [[thread_position_in_threadgroup]]
) {
    uint tid   = tid2.x;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint b     = tg_pos.y;
    if (b >= a.batch) return;
    uint row0  = (tg_pos.x << 3) + (sg_id << 1);
    if (row0 >= a.hidden_size) return;
    bool has_r1 = (row0 + 1u) < a.hidden_size;

    uint d_rb = gguf_row_bytes(a.moe_inter, a.down_type);
    float tot0 = 0.0f;
    float tot1 = 0.0f;

    for (uint k = 0u; k < a.top_k; ++k) {
        uint pair = b * a.top_k + k;
        uint slot = slot_ids[pair];
        float wt  = top_w[pair];
        const device uchar* dr0 = down_buf + ulong(slot) * a.down_stride + ulong(a.down_off) + ulong(row0) * ulong(d_rb);
        const device uchar* dr1 = has_r1 ? (dr0 + d_rb) : dr0;
        const device float* mr  = mid_in + ulong(pair) * ulong(a.moe_inter);
        float a0, a1;
        gguf_dot_2rows(dr0, dr1, has_r1, mr, a.moe_inter, a.down_type, lane, a0, a1);
        tot0 = fma(wt, a0, tot0);
        tot1 = fma(wt, a1, tot1);
    }

    if (lane == 0u) {
        ulong hb = ulong(b) * ulong(a.hidden_size);
        if ((a.flags & 1u) != 0u) {
            float sg = ((a.flags & 2u) != 0u) ? (1.0f / (1.0f + exp(-sh_gate_val[b]))) : 1.0f;
            tot0 = fma(sg, sh_out[hb + row0], tot0);
            if (has_r1) tot1 = fma(sg, sh_out[hb + row0 + 1u], tot1);
        }
        if ((a.flags & 4u) != 0u) {
            dst[hb + row0] = tot0;
            if (has_r1) dst[hb + row0 + 1u] = tot1;
        } else {
            dst[hb + row0] += tot0;
            if (has_r1) dst[hb + row0 + 1u] += tot1;
        }
    }
}

// Coalesced 8-weight FP32 sub-block dequantizer (`k0` is a multiple of 8) into registers `w0, w1`!
// When `GTYPE != 0u`, Metal dead-code-eliminates ALL other 21 quant branches at compile time.
// Used by `switch_gguf_gate_up_act_mma_tmpl` and `switch_gguf_down_mma_tmpl` for 100% coalesced
// 32-lane full-row streaming (256 weights/step = 1 super-block or 8 contiguous 32-weight blocks)!
template <uint GTYPE>
inline void gguf_dequant_8_f32_t(
    const device uchar* wr,
    uint k0,
    uint in_dim,
    uint gtype_rt,
    thread float4& w0,
    thread float4& w1
) {
    const uint gtype = (GTYPE != 0u) ? GTYPE : gtype_rt;
    if (k0 + 7u >= in_dim) {
        float tmp[8];
        for (uint j = 0u; j < 8u; ++j) {
            uint kg = k0 + j;
            tmp[j] = (kg < in_dim) ? gguf_dequant_elem(wr, kg, gtype) : 0.0f;
        }
        w0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        w1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        return;
    }
    if (gtype == 12u) {
        // Q4_K: 144 B / 256 w (32 lanes share 1 super-block, 1 scale lookup + 2 coalesced uint loads!)
        const device uchar* blk = wr + (k0 >> 8) * 144u;
        float d = gguf_load_f16_unaligned(blk);
        float dmin = gguf_load_f16_unaligned(blk + 2u);
        uint r = k0 & 255u;
        uint chunk = r >> 6;
        uint in64 = r & 63u;
        uint sb = chunk * 2u + (in64 >> 5);
        uchar sc, mn;
        get_scale_min_k4(sb, blk + 4u, sc, mn);
        float ds = d * float(sc);
        float dm = -dmin * float(mn);
        const device uchar* qp = blk + 16u + chunk * 32u + (in64 & 31u);
        if (in64 < 32u) {
            w0 = fma(float4(qp[0]&15u, qp[1]&15u, qp[2]&15u, qp[3]&15u), ds, dm);
            w1 = fma(float4(qp[4]&15u, qp[5]&15u, qp[6]&15u, qp[7]&15u), ds, dm);
        } else {
            w0 = fma(float4(qp[0]>>4u, qp[1]>>4u, qp[2]>>4u, qp[3]>>4u), ds, dm);
            w1 = fma(float4(qp[4]>>4u, qp[5]>>4u, qp[6]>>4u, qp[7]>>4u), ds, dm);
        }
    } else if (gtype == 13u) {
        const device uchar* blk = wr + (k0 >> 8) * 176u;
        float d = gguf_load_f16_unaligned(blk);
        float dmin = gguf_load_f16_unaligned(blk + 2u);
        uint r = k0 & 255u;
        uint chunk = r >> 6;
        uint in64 = r & 63u;
        uint l = in64 & 31u;
        uint sb = chunk * 2u + (in64 >> 5);
        uchar sc, mn;
        get_scale_min_k4(sb, blk + 4u, sc, mn);
        float ds = d * float(sc);
        float dm = -dmin * float(mn);
        const device uchar* qp = blk + 48u + chunk * 32u + l;
        const device uchar* hp = blk + 16u + l;
        uchar hm = uchar(1u << sb);
        if (in64 < 32u) {
            w0 = fma(float4(float((qp[0]&15u)+((hp[0]&hm)?16u:0u)), float((qp[1]&15u)+((hp[1]&hm)?16u:0u)),
                            float((qp[2]&15u)+((hp[2]&hm)?16u:0u)), float((qp[3]&15u)+((hp[3]&hm)?16u:0u))), ds, dm);
            w1 = fma(float4(float((qp[4]&15u)+((hp[4]&hm)?16u:0u)), float((qp[5]&15u)+((hp[5]&hm)?16u:0u)),
                            float((qp[6]&15u)+((hp[6]&hm)?16u:0u)), float((qp[7]&15u)+((hp[7]&hm)?16u:0u))), ds, dm);
        } else {
            w0 = fma(float4(float((qp[0]>>4u)+((hp[0]&hm)?16u:0u)), float((qp[1]>>4u)+((hp[1]&hm)?16u:0u)),
                            float((qp[2]>>4u)+((hp[2]&hm)?16u:0u)), float((qp[3]>>4u)+((hp[3]&hm)?16u:0u))), ds, dm);
            w1 = fma(float4(float((qp[4]>>4u)+((hp[4]&hm)?16u:0u)), float((qp[5]>>4u)+((hp[5]&hm)?16u:0u)),
                            float((qp[6]>>4u)+((hp[6]&hm)?16u:0u)), float((qp[7]>>4u)+((hp[7]&hm)?16u:0u))), ds, dm);
        }
    } else if (gtype == 14u) {
        const device uchar* blk = wr + (k0 >> 8) * 210u;
        float d = gguf_load_f16_unaligned(blk + 208u);
        uint r = k0 & 255u;
        uint half_i = r >> 7;
        uint in128 = r & 127u;
        uint q_grp = in128 >> 5;
        uint l = in128 & 31u;
        uint is = l >> 4;
        const device uchar* ql = blk + half_i * 64u + (((q_grp & 1u) == 0u) ? 0u : 32u) + l;
        const device uchar* qh = blk + 128u + half_i * 32u + l;
        const device int8_t* sc = (const device int8_t*)(blk + 192u + half_i * 8u);
        float s = d * float(sc[is + q_grp * 2u]);
        uint qs = q_grp * 2u;
        if (q_grp < 2u) {
            w0 = s * float4(float(int((ql[0]&15u)|(((qh[0]>>qs)&3u)<<4u))-32), float(int((ql[1]&15u)|(((qh[1]>>qs)&3u)<<4u))-32),
                            float(int((ql[2]&15u)|(((qh[2]>>qs)&3u)<<4u))-32), float(int((ql[3]&15u)|(((qh[3]>>qs)&3u)<<4u))-32));
            w1 = s * float4(float(int((ql[4]&15u)|(((qh[4]>>qs)&3u)<<4u))-32), float(int((ql[5]&15u)|(((qh[5]>>qs)&3u)<<4u))-32),
                            float(int((ql[6]&15u)|(((qh[6]>>qs)&3u)<<4u))-32), float(int((ql[7]&15u)|(((qh[7]>>qs)&3u)<<4u))-32));
        } else {
            w0 = s * float4(float(int((ql[0]>>4u)|(((qh[0]>>qs)&3u)<<4u))-32), float(int((ql[1]>>4u)|(((qh[1]>>qs)&3u)<<4u))-32),
                            float(int((ql[2]>>4u)|(((qh[2]>>qs)&3u)<<4u))-32), float(int((ql[3]>>4u)|(((qh[3]>>qs)&3u)<<4u))-32));
            w1 = s * float4(float(int((ql[4]>>4u)|(((qh[4]>>qs)&3u)<<4u))-32), float(int((ql[5]>>4u)|(((qh[5]>>qs)&3u)<<4u))-32),
                            float(int((ql[6]>>4u)|(((qh[6]>>qs)&3u)<<4u))-32), float(int((ql[7]>>4u)|(((qh[7]>>qs)&3u)<<4u))-32));
        }
    } else if (gtype == 2u) {
        const device uchar* blk = wr + (k0 >> 5) * 18u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 31u;
        const device uchar* qp = blk + 2u + (r & 15u);
        if (r < 16u) {
            w0 = d * float4(float(int(qp[0]&15u)-8), float(int(qp[1]&15u)-8), float(int(qp[2]&15u)-8), float(int(qp[3]&15u)-8));
            w1 = d * float4(float(int(qp[4]&15u)-8), float(int(qp[5]&15u)-8), float(int(qp[6]&15u)-8), float(int(qp[7]&15u)-8));
        } else {
            w0 = d * float4(float(int(qp[0]>>4u)-8), float(int(qp[1]>>4u)-8), float(int(qp[2]>>4u)-8), float(int(qp[3]>>4u)-8));
            w1 = d * float4(float(int(qp[4]>>4u)-8), float(int(qp[5]>>4u)-8), float(int(qp[6]>>4u)-8), float(int(qp[7]>>4u)-8));
        }
    } else if (gtype == 6u) {
        const device uchar* blk = wr + (k0 >> 5) * 22u;
        float d = gguf_load_f16_unaligned(blk);
        uint qh = uint(blk[2]) | (uint(blk[3]) << 8u) | (uint(blk[4]) << 16u) | (uint(blk[5]) << 24u);
        uint r = k0 & 31u;
        uint j0 = r & 15u;
        const device uchar* qp = blk + 6u + j0;
        if (r < 16u) {
            uint h = qh >> j0;
            w0 = d * float4(float(int((qp[0]&15u)|((h<<4u)&16u))-16), float(int((qp[1]&15u)|((h<<3u)&16u))-16),
                            float(int((qp[2]&15u)|((h<<2u)&16u))-16), float(int((qp[3]&15u)|((h<<1u)&16u))-16));
            w1 = d * float4(float(int((qp[4]&15u)|(h&16u))-16),       float(int((qp[5]&15u)|((h>>1u)&16u))-16),
                            float(int((qp[6]&15u)|((h>>2u)&16u))-16), float(int((qp[7]&15u)|((h>>3u)&16u))-16));
        } else {
            uint h = qh >> (j0 + 12u);
            w0 = d * float4(float(int((qp[0]>>4u)|(h&16u))-16),       float(int((qp[1]>>4u)|((h>>1u)&16u))-16),
                            float(int((qp[2]>>4u)|((h>>2u)&16u))-16), float(int((qp[3]>>4u)|((h>>3u)&16u))-16));
            w1 = d * float4(float(int((qp[4]>>4u)|((h>>4u)&16u))-16), float(int((qp[5]>>4u)|((h>>5u)&16u))-16),
                            float(int((qp[6]>>4u)|((h>>6u)&16u))-16), float(int((qp[7]>>4u)|((h>>7u)&16u))-16));
        }
    } else if (gtype == 8u) {
        const device uchar* blk = wr + (k0 >> 5) * 34u;
        float d = gguf_load_f16_unaligned(blk);
        const device int8_t* qp = (const device int8_t*)(blk + 2u + (k0 & 31u));
        w0 = d * float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
        w1 = d * float4(float(qp[4]), float(qp[5]), float(qp[6]), float(qp[7]));
    } else if (gtype == 10u) {
        const device uchar* blk = wr + (k0 >> 8) * 84u;
        float d = gguf_load_f16_unaligned(blk + 80u);
        float dmin = gguf_load_f16_unaligned(blk + 82u);
        uint r = k0 & 255u;
        uint half_i = r >> 7;
        uint in128 = r & 127u;
        uint jg = in128 >> 5;
        uint in32 = in128 & 31u;
        uchar sc = blk[(half_i << 3) + (jg << 1) + (in32 >> 4)];
        float dl = d * float(sc & 0xFu);
        float ml = -dmin * float(sc >> 4u);
        uint sh = jg << 1;
        const device uchar* qp = blk + 16u + (half_i << 5) + in32;
        w0 = fma(float4((qp[0]>>sh)&3u, (qp[1]>>sh)&3u, (qp[2]>>sh)&3u, (qp[3]>>sh)&3u), dl, ml);
        w1 = fma(float4((qp[4]>>sh)&3u, (qp[5]>>sh)&3u, (qp[6]>>sh)&3u, (qp[7]>>sh)&3u), dl, ml);
    } else if (gtype == 16u) {
        const device uchar* blk = wr + (k0 >> 8) * 66u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        const device uchar* p = blk + 2u + ib32 * 8u;
        uint aux = uint(p[4u]) | (uint(p[5u]) << 8u) | (uint(p[6u]) << 16u) | (uint(p[7u]) << 24u);
        float db = d * (0.5f + float(aux >> 28u)) * 0.25f;
        ulong grid = IQ2XXS_GRID[p[l]];
        uchar signs = KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
        w0 = db * float4((signs&1u)?-float(grid&255ul):float(grid&255ul),
                         (signs&2u)?-float((grid>>8u)&255ul):float((grid>>8u)&255ul),
                         (signs&4u)?-float((grid>>16u)&255ul):float((grid>>16u)&255ul),
                         (signs&8u)?-float((grid>>24u)&255ul):float((grid>>24u)&255ul));
        w1 = db * float4((signs&16u)?-float((grid>>32u)&255ul):float((grid>>32u)&255ul),
                         (signs&32u)?-float((grid>>40u)&255ul):float((grid>>40u)&255ul),
                         (signs&64u)?-float((grid>>48u)&255ul):float((grid>>48u)&255ul),
                         (signs&128u)?-float((grid>>56u)&255ul):float((grid>>56u)&255ul));
    } else if (gtype == 17u) {
        const device uchar* blk = wr + (k0 >> 8) * 74u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        uchar sc = blk[66u + ib32];
        float db = d * (0.5f + float((l < 2u) ? (sc & 0xFu) : (sc >> 4u))) * 0.25f;
        uint qoff = 2u + 2u * (4u * ib32 + l);
        uint q16 = uint(blk[qoff]) | (uint(blk[qoff + 1u]) << 8u);
        ulong grid = IQ2XS_GRID[q16 & 511u];
        uchar signs = KSIGNS_IQ2XS[q16 >> 9u];
        w0 = db * float4((signs&1u)?-float(grid&255ul):float(grid&255ul),
                         (signs&2u)?-float((grid>>8u)&255ul):float((grid>>8u)&255ul),
                         (signs&4u)?-float((grid>>16u)&255ul):float((grid>>16u)&255ul),
                         (signs&8u)?-float((grid>>24u)&255ul):float((grid>>24u)&255ul));
        w1 = db * float4((signs&16u)?-float((grid>>32u)&255ul):float((grid>>32u)&255ul),
                         (signs&32u)?-float((grid>>40u)&255ul):float((grid>>40u)&255ul),
                         (signs&64u)?-float((grid>>48u)&255ul):float((grid>>48u)&255ul),
                         (signs&128u)?-float((grid>>56u)&255ul):float((grid>>56u)&255ul));
    } else if (gtype == 18u) {
        const device uchar* blk = wr + (k0 >> 8) * 98u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        const device uchar* p = blk + 66u + ib32 * 4u;
        uint aux = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
        float db = d * (0.5f + float(aux >> 28u)) * 0.5f;
        uchar signs = KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
        uint g1 = IQ3XXS_GRID[blk[2u + ib32 * 8u + 2u * l]];
        uint g2 = IQ3XXS_GRID[blk[2u + ib32 * 8u + 2u * l + 1u]];
        w0 = db * float4((signs&1u)?-float(g1&255u):float(g1&255u),
                         (signs&2u)?-float((g1>>8u)&255u):float((g1>>8u)&255u),
                         (signs&4u)?-float((g1>>16u)&255u):float((g1>>16u)&255u),
                         (signs&8u)?-float((g1>>24u)&255u):float((g1>>24u)&255u));
        w1 = db * float4((signs&16u)?-float(g2&255u):float(g2&255u),
                         (signs&32u)?-float((g2>>8u)&255u):float((g2>>8u)&255u),
                         (signs&64u)?-float((g2>>16u)&255u):float((g2>>16u)&255u),
                         (signs&128u)?-float((g2>>24u)&255u):float((g2>>24u)&255u));
    } else if (gtype == 21u) {
        const device uchar* blk = wr + (k0 >> 8) * 110u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        uchar sc_b = blk[106u + (ib32 >> 1)];
        uint sc4 = ((ib32 & 1u) == 0u) ? uint(sc_b & 0xFu) : uint(sc_b >> 4u);
        float db = d * float(1u + 2u * sc4);
        uint qh_b = uint(blk[66u + ib32]);
        uint g1 = IQ3S_GRID[uint(blk[2u + ib32 * 8u + 2u * l])      | ((qh_b << (8u - 2u * l)) & 256u)];
        uint g2 = IQ3S_GRID[uint(blk[2u + ib32 * 8u + 2u * l + 1u]) | ((qh_b << (7u - 2u * l)) & 256u)];
        uchar signs = blk[74u + ib32 * 4u + l];
        w0 = db * float4((signs&1u)?-float(g1&255u):float(g1&255u),
                         (signs&2u)?-float((g1>>8u)&255u):float((g1>>8u)&255u),
                         (signs&4u)?-float((g1>>16u)&255u):float((g1>>16u)&255u),
                         (signs&8u)?-float((g1>>24u)&255u):float((g1>>24u)&255u));
        w1 = db * float4((signs&16u)?-float(g2&255u):float(g2&255u),
                         (signs&32u)?-float((g2>>8u)&255u):float((g2>>8u)&255u),
                         (signs&64u)?-float((g2>>16u)&255u):float((g2>>16u)&255u),
                         (signs&128u)?-float((g2>>24u)&255u):float((g2>>24u)&255u));
    } else if (gtype == 22u) {
        const device uchar* blk = wr + (k0 >> 8) * 82u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 255u;
        uint ib32 = r >> 5;
        uint l = (r & 31u) >> 3;
        uchar sc_b = blk[74u + ib32];
        uint sc4 = (l < 2u) ? uint(sc_b & 0xFu) : uint(sc_b >> 4u);
        float db = d * (0.5f + float(sc4)) * 0.25f;
        ulong grid = IQ2S_GRID[uint(blk[2u + ib32 * 4u + l]) | ((uint(blk[66u + ib32]) << (8u - 2u * l)) & 0x300u)];
        uchar signs = blk[34u + ib32 * 4u + l];
        w0 = db * float4((signs&1u)?-float(grid&255ul):float(grid&255ul),
                         (signs&2u)?-float((grid>>8u)&255ul):float((grid>>8u)&255ul),
                         (signs&4u)?-float((grid>>16u)&255ul):float((grid>>16u)&255ul),
                         (signs&8u)?-float((grid>>24u)&255ul):float((grid>>24u)&255ul));
        w1 = db * float4((signs&16u)?-float((grid>>32u)&255ul):float((grid>>32u)&255ul),
                         (signs&32u)?-float((grid>>40u)&255ul):float((grid>>40u)&255ul),
                         (signs&64u)?-float((grid>>48u)&255ul):float((grid>>48u)&255ul),
                         (signs&128u)?-float((grid>>56u)&255ul):float((grid>>56u)&255ul));
    } else if (gtype == 20u) {
        const device uchar* blk = wr + (k0 >> 5) * 18u;
        float d = gguf_load_f16_unaligned(blk);
        uint r = k0 & 31u;
        const device uchar* qp = blk + 2u + (r & 15u);
        if (r < 16u) {
            w0 = d * float4(float(KVALUES_IQ4NL[qp[0]&15u]), float(KVALUES_IQ4NL[qp[1]&15u]), float(KVALUES_IQ4NL[qp[2]&15u]), float(KVALUES_IQ4NL[qp[3]&15u]));
            w1 = d * float4(float(KVALUES_IQ4NL[qp[4]&15u]), float(KVALUES_IQ4NL[qp[5]&15u]), float(KVALUES_IQ4NL[qp[6]&15u]), float(KVALUES_IQ4NL[qp[7]&15u]));
        } else {
            w0 = d * float4(float(KVALUES_IQ4NL[qp[0]>>4u]), float(KVALUES_IQ4NL[qp[1]>>4u]), float(KVALUES_IQ4NL[qp[2]>>4u]), float(KVALUES_IQ4NL[qp[3]>>4u]));
            w1 = d * float4(float(KVALUES_IQ4NL[qp[4]>>4u]), float(KVALUES_IQ4NL[qp[5]>>4u]), float(KVALUES_IQ4NL[qp[6]>>4u]), float(KVALUES_IQ4NL[qp[7]>>4u]));
        }
    } else if (gtype == 23u) {
        const device uchar* blk = wr + (k0 >> 8) * 136u;
        float d = gguf_load_f16_unaligned(blk);
        uint sh = uint(blk[2]) | (uint(blk[3]) << 8u);
        uint r = k0 & 255u;
        uint ib = r >> 5;
        uint sl = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu;
        float dl = d * float(int(sl | (((sh >> (2u * ib)) & 3u) << 4u)) - 32);
        uint in32 = r & 31u;
        const device uchar* qp = blk + 8u + ib * 16u + (in32 & 15u);
        if (in32 < 16u) {
            w0 = dl * float4(float(KVALUES_IQ4NL[qp[0]&15u]), float(KVALUES_IQ4NL[qp[1]&15u]), float(KVALUES_IQ4NL[qp[2]&15u]), float(KVALUES_IQ4NL[qp[3]&15u]));
            w1 = dl * float4(float(KVALUES_IQ4NL[qp[4]&15u]), float(KVALUES_IQ4NL[qp[5]&15u]), float(KVALUES_IQ4NL[qp[6]&15u]), float(KVALUES_IQ4NL[qp[7]&15u]));
        } else {
            w0 = dl * float4(float(KVALUES_IQ4NL[qp[0]>>4u]), float(KVALUES_IQ4NL[qp[1]>>4u]), float(KVALUES_IQ4NL[qp[2]>>4u]), float(KVALUES_IQ4NL[qp[3]>>4u]));
            w1 = dl * float4(float(KVALUES_IQ4NL[qp[4]>>4u]), float(KVALUES_IQ4NL[qp[5]>>4u]), float(KVALUES_IQ4NL[qp[6]>>4u]), float(KVALUES_IQ4NL[qp[7]>>4u]));
        }
    } else if (gtype == 39u) {
        const device uchar* blk = wr + (k0 >> 5) * 17u;
        float d = gguf_e8m0_to_fp32_half(blk[0]);
        uint r = k0 & 31u;
        const device uchar* qp = blk + 1u + (r & 15u);
        if (r < 16u) {
            w0 = d * float4(float(KVALUES_MXFP4[qp[0]&15u]), float(KVALUES_MXFP4[qp[1]&15u]), float(KVALUES_MXFP4[qp[2]&15u]), float(KVALUES_MXFP4[qp[3]&15u]));
            w1 = d * float4(float(KVALUES_MXFP4[qp[4]&15u]), float(KVALUES_MXFP4[qp[5]&15u]), float(KVALUES_MXFP4[qp[6]&15u]), float(KVALUES_MXFP4[qp[7]&15u]));
        } else {
            w0 = d * float4(float(KVALUES_MXFP4[qp[0]>>4u]), float(KVALUES_MXFP4[qp[1]>>4u]), float(KVALUES_MXFP4[qp[2]>>4u]), float(KVALUES_MXFP4[qp[3]>>4u]));
            w1 = d * float4(float(KVALUES_MXFP4[qp[4]>>4u]), float(KVALUES_MXFP4[qp[5]>>4u]), float(KVALUES_MXFP4[qp[6]>>4u]), float(KVALUES_MXFP4[qp[7]>>4u]));
        }
    } else if (gtype == 44u) {
        const device uchar* blk = wr + (k0 >> 5) * 33u;
        float d = gguf_e8m0_to_fp32(blk[0]);
        const device uchar* qp = blk + 1u + (k0 & 31u);
        w0 = d * float4(gguf_f8_e4m3_to_fp32(qp[0]), gguf_f8_e4m3_to_fp32(qp[1]), gguf_f8_e4m3_to_fp32(qp[2]), gguf_f8_e4m3_to_fp32(qp[3]));
        w1 = d * float4(gguf_f8_e4m3_to_fp32(qp[4]), gguf_f8_e4m3_to_fp32(qp[5]), gguf_f8_e4m3_to_fp32(qp[6]), gguf_f8_e4m3_to_fp32(qp[7]));
    } else if (gtype == 1u) {
        const device half* hp = ((const device half*)wr) + k0;
        w0 = float4(*(const device half4*)(hp));
        w1 = float4(*(const device half4*)(hp + 4u));
    } else if (gtype == 100u) {
        const device float* fp = ((const device float*)wr) + k0;
        w0 = *(const device float4*)(fp);
        w1 = *(const device float4*)(fp + 4u);
    } else {
        w0 = float4(gguf_dequant_elem(wr, k0+0u, gtype), gguf_dequant_elem(wr, k0+1u, gtype),
                    gguf_dequant_elem(wr, k0+2u, gtype), gguf_dequant_elem(wr, k0+3u, gtype));
        w1 = float4(gguf_dequant_elem(wr, k0+4u, gtype), gguf_dequant_elem(wr, k0+5u, gtype),
                    gguf_dequant_elem(wr, k0+6u, gtype), gguf_dequant_elem(wr, k0+7u, gtype));
    }
}

constant half KVALUES_IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

// Vectorized 16-weight sub-block dequantizer (`k0` is a multiple of 16!) into `threadgroup half* w_dst`!
// 16 contiguous weights aligns 1:1 with the scale/nibble sub-block boundary of Q4_K, Q5_K, Q6_K, Q2_K,
// Q4_0, Q5_0, Q8_0, IQ4_NL, IQ4_XS, IQ2_XS, MXFP4, and MXFP8 -> 1 scale load + 4x half4 (64-bit) stores!
template <uint GTYPE>
inline void gguf_dequant_16_to_sh_t(
    const device uchar* wr,
    uint k0,
    uint in_dim,
    uint gtype_rt,
    threadgroup half* w_dst
) {
    const uint gtype = (GTYPE != 0u) ? GTYPE : gtype_rt;
    if (k0 + 15u < in_dim) {
        if (gtype == 12u) {
            // Q4_K: 16 weights share 1 scale+min; 4 coalesced uint loads -> 4x half4 stores!
            const device uchar* blk = wr + (k0 >> 8) * 144u;
            uint dd = *(const device uint*)blk;
            float d  = float(as_type<half>(ushort(dd & 0xFFFFu)));
            float dm = float(as_type<half>(ushort(dd >> 16u)));
            uint r = k0 & 255u;
            uint chunk = r >> 6;
            uint in64 = r & 63u;
            uint sb = chunk * 2u + (in64 >> 5);
            uchar sc, mn;
            get_scale_min_k4(sb, blk + 4u, sc, mn);
            half ds = half(d * float(sc));
            half dmin = half(-dm * float(mn));
            const device uint* qp = (const device uint*)(blk + 16u + (chunk << 5) + (in64 & 31u));
            uint q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            if (in64 < 32u) {
                *(threadgroup half4*)(w_dst +  0u) = fma(half4(half(q0&15u), half((q0>>8u)&15u), half((q0>>16u)&15u), half((q0>>24u)&15u)), ds, dmin);
                *(threadgroup half4*)(w_dst +  4u) = fma(half4(half(q1&15u), half((q1>>8u)&15u), half((q1>>16u)&15u), half((q1>>24u)&15u)), ds, dmin);
                *(threadgroup half4*)(w_dst +  8u) = fma(half4(half(q2&15u), half((q2>>8u)&15u), half((q2>>16u)&15u), half((q2>>24u)&15u)), ds, dmin);
                *(threadgroup half4*)(w_dst + 12u) = fma(half4(half(q3&15u), half((q3>>8u)&15u), half((q3>>16u)&15u), half((q3>>24u)&15u)), ds, dmin);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = fma(half4(half((q0>>4u)&15u), half((q0>>12u)&15u), half((q0>>20u)&15u), half((q0>>28u)&15u)), ds, dmin);
                *(threadgroup half4*)(w_dst +  4u) = fma(half4(half((q1>>4u)&15u), half((q1>>12u)&15u), half((q1>>20u)&15u), half((q1>>28u)&15u)), ds, dmin);
                *(threadgroup half4*)(w_dst +  8u) = fma(half4(half((q2>>4u)&15u), half((q2>>12u)&15u), half((q2>>20u)&15u), half((q2>>28u)&15u)), ds, dmin);
                *(threadgroup half4*)(w_dst + 12u) = fma(half4(half((q3>>4u)&15u), half((q3>>12u)&15u), half((q3>>20u)&15u), half((q3>>28u)&15u)), ds, dmin);
            }
            return;
        } else if (gtype == 20u) {
            // IQ4_NL: 18B block is 2-byte aligned -> 1 half + 8 aligned ushort loads + pre-cast half LUT + 4x half4 stores!
            const device ushort* blk16 = (const device ushort*)(wr + (k0 >> 5) * 18u);
            half d = as_type<half>(blk16[0]);
            ushort w0 = blk16[1], w1 = blk16[2], w2 = blk16[3], w3 = blk16[4];
            ushort w4 = blk16[5], w5 = blk16[6], w6 = blk16[7], w7 = blk16[8];
            if ((k0 & 31u) == 0u) {
                *(threadgroup half4*)(w_dst +  0u) = d * half4(KVALUES_IQ4NL_H[w0&15u], KVALUES_IQ4NL_H[(w0>>8u)&15u], KVALUES_IQ4NL_H[w1&15u], KVALUES_IQ4NL_H[(w1>>8u)&15u]);
                *(threadgroup half4*)(w_dst +  4u) = d * half4(KVALUES_IQ4NL_H[w2&15u], KVALUES_IQ4NL_H[(w2>>8u)&15u], KVALUES_IQ4NL_H[w3&15u], KVALUES_IQ4NL_H[(w3>>8u)&15u]);
                *(threadgroup half4*)(w_dst +  8u) = d * half4(KVALUES_IQ4NL_H[w4&15u], KVALUES_IQ4NL_H[(w4>>8u)&15u], KVALUES_IQ4NL_H[w5&15u], KVALUES_IQ4NL_H[(w5>>8u)&15u]);
                *(threadgroup half4*)(w_dst + 12u) = d * half4(KVALUES_IQ4NL_H[w6&15u], KVALUES_IQ4NL_H[(w6>>8u)&15u], KVALUES_IQ4NL_H[w7&15u], KVALUES_IQ4NL_H[(w7>>8u)&15u]);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = d * half4(KVALUES_IQ4NL_H[(w0>>4u)&15u], KVALUES_IQ4NL_H[w0>>12u], KVALUES_IQ4NL_H[(w1>>4u)&15u], KVALUES_IQ4NL_H[w1>>12u]);
                *(threadgroup half4*)(w_dst +  4u) = d * half4(KVALUES_IQ4NL_H[(w2>>4u)&15u], KVALUES_IQ4NL_H[w2>>12u], KVALUES_IQ4NL_H[(w3>>4u)&15u], KVALUES_IQ4NL_H[w3>>12u]);
                *(threadgroup half4*)(w_dst +  8u) = d * half4(KVALUES_IQ4NL_H[(w4>>4u)&15u], KVALUES_IQ4NL_H[w4>>12u], KVALUES_IQ4NL_H[(w5>>4u)&15u], KVALUES_IQ4NL_H[w5>>12u]);
                *(threadgroup half4*)(w_dst + 12u) = d * half4(KVALUES_IQ4NL_H[(w6>>4u)&15u], KVALUES_IQ4NL_H[w6>>12u], KVALUES_IQ4NL_H[(w7>>4u)&15u], KVALUES_IQ4NL_H[w7>>12u]);
            }
            return;
        } else if (gtype == 6u) {
            // Q5_0: 16 weights = exact low or high half of 22B block -> 1 d + 1 qh load + 4x half4 stores!
            const device uchar* blk = wr + (k0 >> 5) * 22u;
            half d = as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8u)));
            uint qh = uint(blk[2]) | (uint(blk[3]) << 8u) | (uint(blk[4]) << 16u) | (uint(blk[5]) << 24u);
            const device uchar* qp = blk + 6u;
            if ((k0 & 31u) == 0u) {
                for (uint j = 0u; j < 16u; j += 4u) {
                    uint h = qh >> j;
                    *(threadgroup half4*)(w_dst + j) = d * half4(
                        half(int((qp[j+0u]&15u)|((h<<4u)&16u))-16), half(int((qp[j+1u]&15u)|((h<<3u)&16u))-16),
                        half(int((qp[j+2u]&15u)|((h<<2u)&16u))-16), half(int((qp[j+3u]&15u)|((h<<1u)&16u))-16));
                }
            } else {
                for (uint j = 0u; j < 16u; j += 4u) {
                    uint h = qh >> (j + 12u);
                    *(threadgroup half4*)(w_dst + j) = d * half4(
                        half(int((qp[j+0u]>>4u)|(h&16u))-16),       half(int((qp[j+1u]>>4u)|((h>>1u)&16u))-16),
                        half(int((qp[j+2u]>>4u)|((h>>2u)&16u))-16), half(int((qp[j+3u]>>4u)|((h>>3u)&16u))-16));
                }
            }
            return;
        } else if (gtype == 17u) {
            // IQ2_XS: 16 contiguous weights = 2 sub-vectors sharing 1 d AND 1 4-bit scale!
            const device uchar* blk = wr + (k0 >> 8) * 74u;
            float d = gguf_load_f16_unaligned(blk);
            uint r = k0 & 255u;
            uint ib32 = r >> 5;
            uint l0 = (r & 31u) >> 3; // 0 or 2
            uchar sc = blk[66u + ib32];
            half db = half(d * (0.5f + float((l0 == 0u) ? (sc & 0xFu) : (sc >> 4u))) * 0.25f);
            uint qoff = 2u + 2u * (4u * ib32 + l0);
            uint qa = uint(blk[qoff])      | (uint(blk[qoff + 1u]) << 8u);
            uint qb = uint(blk[qoff + 2u]) | (uint(blk[qoff + 3u]) << 8u);
            ulong ga = IQ2XS_GRID[qa & 511u], gb = IQ2XS_GRID[qb & 511u];
            uchar sga = KSIGNS_IQ2XS[qa >> 9u], sgb = KSIGNS_IQ2XS[qb >> 9u];
            *(threadgroup half4*)(w_dst +  0u) = db * half4(
                (sga&1u)?-half(ga&255ul):half(ga&255ul), (sga&2u)?-half((ga>>8u)&255ul):half((ga>>8u)&255ul),
                (sga&4u)?-half((ga>>16u)&255ul):half((ga>>16u)&255ul), (sga&8u)?-half((ga>>24u)&255ul):half((ga>>24u)&255ul));
            *(threadgroup half4*)(w_dst +  4u) = db * half4(
                (sga&16u)?-half((ga>>32u)&255ul):half((ga>>32u)&255ul), (sga&32u)?-half((ga>>40u)&255ul):half((ga>>40u)&255ul),
                (sga&64u)?-half((ga>>48u)&255ul):half((ga>>48u)&255ul), (sga&128u)?-half((ga>>56u)&255ul):half((ga>>56u)&255ul));
            *(threadgroup half4*)(w_dst +  8u) = db * half4(
                (sgb&1u)?-half(gb&255ul):half(gb&255ul), (sgb&2u)?-half((gb>>8u)&255ul):half((gb>>8u)&255ul),
                (sgb&4u)?-half((gb>>16u)&255ul):half((gb>>16u)&255ul), (sgb&8u)?-half((gb>>24u)&255ul):half((gb>>24u)&255ul));
            *(threadgroup half4*)(w_dst + 12u) = db * half4(
                (sgb&16u)?-half((gb>>32u)&255ul):half((gb>>32u)&255ul), (sgb&32u)?-half((gb>>40u)&255ul):half((gb>>40u)&255ul),
                (sgb&64u)?-half((gb>>48u)&255ul):half((gb>>48u)&255ul), (sgb&128u)?-half((gb>>56u)&255ul):half((gb>>56u)&255ul));
            return;
        } else if (gtype == 16u) {
            // IQ2_XXS: 16 weights = 2 sub-vectors sharing 1 d + 1 aux32!
            const device uchar* blk = wr + (k0 >> 8) * 66u;
            float d = gguf_load_f16_unaligned(blk);
            uint r = k0 & 255u;
            uint ib32 = r >> 5;
            uint l0 = (r & 31u) >> 3;
            const device uchar* p = blk + 2u + ib32 * 8u;
            uint aux = uint(p[4u]) | (uint(p[5u]) << 8u) | (uint(p[6u]) << 16u) | (uint(p[7u]) << 24u);
            half db = half(d * (0.5f + float(aux >> 28u)) * 0.25f);
            ulong ga = IQ2XXS_GRID[p[l0]], gb = IQ2XXS_GRID[p[l0 + 1u]];
            uchar sga = KSIGNS_IQ2XS[(aux >> (7u * l0)) & 127u];
            uchar sgb = KSIGNS_IQ2XS[(aux >> (7u * (l0 + 1u))) & 127u];
            *(threadgroup half4*)(w_dst +  0u) = db * half4(
                (sga&1u)?-half(ga&255ul):half(ga&255ul), (sga&2u)?-half((ga>>8u)&255ul):half((ga>>8u)&255ul),
                (sga&4u)?-half((ga>>16u)&255ul):half((ga>>16u)&255ul), (sga&8u)?-half((ga>>24u)&255ul):half((ga>>24u)&255ul));
            *(threadgroup half4*)(w_dst +  4u) = db * half4(
                (sga&16u)?-half((ga>>32u)&255ul):half((ga>>32u)&255ul), (sga&32u)?-half((ga>>40u)&255ul):half((ga>>40u)&255ul),
                (sga&64u)?-half((ga>>48u)&255ul):half((ga>>48u)&255ul), (sga&128u)?-half((ga>>56u)&255ul):half((ga>>56u)&255ul));
            *(threadgroup half4*)(w_dst +  8u) = db * half4(
                (sgb&1u)?-half(gb&255ul):half(gb&255ul), (sgb&2u)?-half((gb>>8u)&255ul):half((gb>>8u)&255ul),
                (sgb&4u)?-half((gb>>16u)&255ul):half((gb>>16u)&255ul), (sgb&8u)?-half((gb>>24u)&255ul):half((gb>>24u)&255ul));
            *(threadgroup half4*)(w_dst + 12u) = db * half4(
                (sgb&16u)?-half((gb>>32u)&255ul):half((gb>>32u)&255ul), (sgb&32u)?-half((gb>>40u)&255ul):half((gb>>40u)&255ul),
                (sgb&64u)?-half((gb>>48u)&255ul):half((gb>>48u)&255ul), (sgb&128u)?-half((gb>>56u)&255ul):half((gb>>56u)&255ul));
            return;
        } else if (gtype == 23u) {
            // IQ4_XS: 16 weights = exact low or high half of 32w sub-block -> 1 scale + 4x half4 stores!
            const device uchar* blk = wr + (k0 >> 8) * 136u;
            float d = gguf_load_f16_unaligned(blk);
            uint sh = uint(blk[2]) | (uint(blk[3]) << 8u);
            uint r = k0 & 255u;
            uint ib = r >> 5;
            uint sl = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu;
            half dl = half(d * float(int(sl | (((sh >> (2u * ib)) & 3u) << 4u)) - 32));
            const device uchar* qp = blk + 8u + ib * 16u;
            if ((r & 31u) == 0u) {
                *(threadgroup half4*)(w_dst +  0u) = dl * half4(KVALUES_IQ4NL[qp[ 0]&15u], KVALUES_IQ4NL[qp[ 1]&15u], KVALUES_IQ4NL[qp[ 2]&15u], KVALUES_IQ4NL[qp[ 3]&15u]);
                *(threadgroup half4*)(w_dst +  4u) = dl * half4(KVALUES_IQ4NL[qp[ 4]&15u], KVALUES_IQ4NL[qp[ 5]&15u], KVALUES_IQ4NL[qp[ 6]&15u], KVALUES_IQ4NL[qp[ 7]&15u]);
                *(threadgroup half4*)(w_dst +  8u) = dl * half4(KVALUES_IQ4NL[qp[ 8]&15u], KVALUES_IQ4NL[qp[ 9]&15u], KVALUES_IQ4NL[qp[10]&15u], KVALUES_IQ4NL[qp[11]&15u]);
                *(threadgroup half4*)(w_dst + 12u) = dl * half4(KVALUES_IQ4NL[qp[12]&15u], KVALUES_IQ4NL[qp[13]&15u], KVALUES_IQ4NL[qp[14]&15u], KVALUES_IQ4NL[qp[15]&15u]);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = dl * half4(KVALUES_IQ4NL[qp[ 0]>>4u], KVALUES_IQ4NL[qp[ 1]>>4u], KVALUES_IQ4NL[qp[ 2]>>4u], KVALUES_IQ4NL[qp[ 3]>>4u]);
                *(threadgroup half4*)(w_dst +  4u) = dl * half4(KVALUES_IQ4NL[qp[ 4]>>4u], KVALUES_IQ4NL[qp[ 5]>>4u], KVALUES_IQ4NL[qp[ 6]>>4u], KVALUES_IQ4NL[qp[ 7]>>4u]);
                *(threadgroup half4*)(w_dst +  8u) = dl * half4(KVALUES_IQ4NL[qp[ 8]>>4u], KVALUES_IQ4NL[qp[ 9]>>4u], KVALUES_IQ4NL[qp[10]>>4u], KVALUES_IQ4NL[qp[11]>>4u]);
                *(threadgroup half4*)(w_dst + 12u) = dl * half4(KVALUES_IQ4NL[qp[12]>>4u], KVALUES_IQ4NL[qp[13]>>4u], KVALUES_IQ4NL[qp[14]>>4u], KVALUES_IQ4NL[qp[15]>>4u]);
            }
            return;
        } else if (gtype == 2u) {
            const device uchar* blk = wr + (k0 >> 5) * 18u;
            half d = as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8u)));
            const device uchar* qp = blk + 2u;
            if ((k0 & 31u) == 0u) {
                for (uint j = 0u; j < 16u; j += 4u)
                    *(threadgroup half4*)(w_dst + j) = d * half4(half(int(qp[j]&15u)-8), half(int(qp[j+1u]&15u)-8), half(int(qp[j+2u]&15u)-8), half(int(qp[j+3u]&15u)-8));
            } else {
                for (uint j = 0u; j < 16u; j += 4u)
                    *(threadgroup half4*)(w_dst + j) = d * half4(half(int(qp[j]>>4u)-8), half(int(qp[j+1u]>>4u)-8), half(int(qp[j+2u]>>4u)-8), half(int(qp[j+3u]>>4u)-8));
            }
            return;
        } else if (gtype == 8u) {
            const device uchar* blk = wr + (k0 >> 5) * 34u;
            half d = as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8u)));
            const device int8_t* qp = (const device int8_t*)(blk + 2u + (k0 & 31u));
            for (uint j = 0u; j < 16u; j += 4u)
                *(threadgroup half4*)(w_dst + j) = d * half4(half(qp[j]), half(qp[j+1u]), half(qp[j+2u]), half(qp[j+3u]));
            return;
        } else if (gtype == 14u) {
            // Q6_K: 16 weights = exact 1 scale sub-block!
            const device uchar* blk = wr + (k0 >> 8) * 210u;
            float d = gguf_load_f16_unaligned(blk + 208u);
            uint r = k0 & 255u;
            uint half_i = r >> 7;
            uint in128 = r & 127u;
            uint q_grp = in128 >> 5;
            uint l = in128 & 31u;
            uint is = l >> 4;
            const device uchar* ql = blk + half_i * 64u + (((q_grp & 1u) == 0u) ? 0u : 32u) + l;
            const device uchar* qh = blk + 128u + half_i * 32u + l;
            const device int8_t* sc = (const device int8_t*)(blk + 192u + half_i * 8u);
            half s = half(d * float(sc[is + q_grp * 2u]));
            uint qs = q_grp * 2u;
            if (q_grp < 2u) {
                for (uint j = 0u; j < 16u; j += 4u)
                    *(threadgroup half4*)(w_dst + j) = s * half4(
                        half(int((ql[j+0u]&15u)|(((qh[j+0u]>>qs)&3u)<<4u))-32), half(int((ql[j+1u]&15u)|(((qh[j+1u]>>qs)&3u)<<4u))-32),
                        half(int((ql[j+2u]&15u)|(((qh[j+2u]>>qs)&3u)<<4u))-32), half(int((ql[j+3u]&15u)|(((qh[j+3u]>>qs)&3u)<<4u))-32));
            } else {
                for (uint j = 0u; j < 16u; j += 4u)
                    *(threadgroup half4*)(w_dst + j) = s * half4(
                        half(int((ql[j+0u]>>4u)|(((qh[j+0u]>>qs)&3u)<<4u))-32), half(int((ql[j+1u]>>4u)|(((qh[j+1u]>>qs)&3u)<<4u))-32),
                        half(int((ql[j+2u]>>4u)|(((qh[j+2u]>>qs)&3u)<<4u))-32), half(int((ql[j+3u]>>4u)|(((qh[j+3u]>>qs)&3u)<<4u))-32));
            }
            return;
        } else if (gtype == 39u) {
            const device uchar* blk = wr + (k0 >> 5) * 17u;
            half d = half(gguf_e8m0_to_fp32_half(blk[0]));
            const device uchar* qp = blk + 1u;
            if ((k0 & 31u) == 0u) {
                for (uint j = 0u; j < 16u; j += 4u)
                    *(threadgroup half4*)(w_dst + j) = d * half4(KVALUES_MXFP4[qp[j]&15u], KVALUES_MXFP4[qp[j+1u]&15u], KVALUES_MXFP4[qp[j+2u]&15u], KVALUES_MXFP4[qp[j+3u]&15u]);
            } else {
                for (uint j = 0u; j < 16u; j += 4u)
                    *(threadgroup half4*)(w_dst + j) = d * half4(KVALUES_MXFP4[qp[j]>>4u], KVALUES_MXFP4[qp[j+1u]>>4u], KVALUES_MXFP4[qp[j+2u]>>4u], KVALUES_MXFP4[qp[j+3u]>>4u]);
            }
            return;
        } else if (gtype == 44u) {
            const device uchar* blk = wr + (k0 >> 5) * 33u;
            float d = gguf_e8m0_to_fp32(blk[0]);
            const device uchar* qp = blk + 1u + (k0 & 31u);
            for (uint j = 0u; j < 16u; j += 4u)
                *(threadgroup half4*)(w_dst + j) = half4(d * float4(
                    gguf_f8_e4m3_to_fp32(qp[j]), gguf_f8_e4m3_to_fp32(qp[j+1u]),
                    gguf_f8_e4m3_to_fp32(qp[j+2u]), gguf_f8_e4m3_to_fp32(qp[j+3u])));
            return;
        }
    }
    float4 w0, w1;
    gguf_dequant_8_f32_t<GTYPE>(wr, k0, in_dim, gtype_rt, w0, w1);
    *(threadgroup half4*)(w_dst + 0u) = half4(w0);
    *(threadgroup half4*)(w_dst + 4u) = half4(w1);
    if (k0 + 8u < in_dim) {
        gguf_dequant_8_f32_t<GTYPE>(wr, k0 + 8u, in_dim, gtype_rt, w0, w1);
        *(threadgroup half4*)(w_dst +  8u) = half4(w0);
        *(threadgroup half4*)(w_dst + 12u) = half4(w1);
    } else {
        *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
        *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
    }
}

// High-Occupancy 6.4 KB-SRAM BK=64 Hardware simdgroup_half8x8 Expert-Grouped Native GGUF MoE Prefill Gate+Up+Act!
// - Overlays sh_G/sh_U (4 KB) onto sh_W_raw (4.35 KB) -> ONLY 6.4 KB SRAM = 5 concurrent TGs/core on Apple M4!
// - Vectorized 16-weight sub-block decode (1 scale load + 4x half4 stores per thread) across ALL 22 formats!
// - Skips upper 8x8 MMA tile when `n_tok <= 8` (2x less MMA work on small expert groups)!
// Grid: (ceil(moe_inter / 32), max_active, 1), TG: (128, 1, 1)
template <uint GTYPE>
kernel void switch_gguf_gate_up_act_mma_tmpl(
    const device uchar* gate_buf       [[buffer(0)]],
    const device uchar* up_buf         [[buffer(1)]],
    const device float* x_in           [[buffer(2)]], // [batch, hidden_size]
    const device uint*  expert_offsets [[buffer(3)]], // [num_experts + 1]
    const device uint*  active_experts [[buffer(4)]], // [num_experts]
    const device uint*  active_count   [[buffer(5)]], // [1]
    const device uint*  grouped_pairs  [[buffer(6)]], // [batch * top_k]
    device float*       mid_out        [[buffer(7)]], // [batch * top_k, moe_inter]
    constant SwitchGgufArgs& a         [[buffer(8)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint tid    = tid2.x;
    uint sg_id  = tid >> 5;
    uint sg_n   = sg_id * 8u;
    uint n_base = tg_pos.x * 32u;
    if (n_base >= a.moe_inter) return;

    constexpr uint STRIDE = 68u;
    threadgroup half sh_X[16u * STRIDE];     // 2,176 B
    threadgroup uint sh_W_raw[32u * 34u];    // 4,352 B (overlaid with sh_G + sh_U = 4,096 B at epilogue!)
    threadgroup half* sh_W = (threadgroup half*)sh_W_raw;
    threadgroup uint sh_pairs[16u];          // 64 B -> 6,592 B total (6.4 KB -> max occupancy!)

    uint r_loc  = tid >> 2;          // 0..31
    uint loc_k0 = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint row_w  = n_base + r_loc;
    bool row_ok = row_w < a.moe_inter;

    uint u_rb = gguf_row_bytes(a.hidden_size, (GTYPE != 0u) ? GTYPE : a.up_type);
    const device uchar* uw_row = up_buf + ulong(e) * a.up_stride + ulong(a.up_off)
        + (row_ok ? ulong(row_w) * ulong(u_rb) : 0ul);
    bool has_gate = (a.gate_type != 0u);
    uint g_rb = has_gate ? gguf_row_bytes(a.hidden_size, (GTYPE != 0u) ? GTYPE : a.gate_type) : 0u;
    const device uchar* gw_row = has_gate
        ? (gate_buf + ulong(e) * a.gate_stride + ulong(a.gate_off) + (row_ok ? ulong(row_w) * ulong(g_rb) : 0ul))
        : gate_buf;

    uint tok_i = tid >> 3;          // 0..15
    uint col8  = (tid & 7u) << 3;   // 0, 8, ..., 56
    uint use_geglu = (a.flags >> 3u) & 1u;

    for (uint pb = p_start; pb < p_end; pb += 16u) {
        uint n_tok  = min(16u, p_end - pb);
        bool has_hi = (n_tok > 8u);
        if (tid < n_tok) sh_pairs[tid] = grouped_pairs[pb + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k_base = 0u; k_base < a.hidden_size; k_base += 64u) {
            uint x_dst = tok_i * STRIDE + col8;
            if (tok_i < n_tok && (k_base + col8 + 7u < a.hidden_size)) {
                ulong xb = ulong(sh_pairs[tok_i] / a.top_k) * ulong(a.hidden_size) + ulong(k_base + col8);
                *(threadgroup half4*)(sh_X + x_dst + 0u) = half4(*(const device float4*)(x_in + xb + 0u));
                *(threadgroup half4*)(sh_X + x_dst + 4u) = half4(*(const device float4*)(x_in + xb + 4u));
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint kg = k_base + col8 + j;
                    sh_X[x_dst + j] = (tok_i < n_tok && kg < a.hidden_size)
                        ? half(x_in[ulong(sh_pairs[tok_i] / a.top_k) * ulong(a.hidden_size) + kg])
                        : half(0.0h);
                }
            }

            threadgroup half* w_dst = sh_W + r_loc * STRIDE + loc_k0;
            if (has_gate) {
                if (row_ok && (k_base + loc_k0 < a.hidden_size)) {
                    gguf_dequant_16_to_sh_t<GTYPE>(gw_row, k_base + loc_k0, a.hidden_size, a.gate_type, w_dst);
                } else {
                    *(threadgroup half4*)(w_dst +  0u) = half4(0.0h);
                    *(threadgroup half4*)(w_dst +  4u) = half4(0.0h);
                    *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
                    *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 X0, W0;
                    simdgroup_load(X0, &sh_X[0u * STRIDE + kk], STRIDE);
                    simdgroup_load(W0, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(g0, X0, W0, g0);
                    if (has_hi) {
                        simdgroup_half8x8 X1;
                        simdgroup_load(X1, &sh_X[8u * STRIDE + kk], STRIDE);
                        simdgroup_multiply_accumulate(g1, X1, W0, g1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (row_ok && (k_base + loc_k0 < a.hidden_size)) {
                gguf_dequant_16_to_sh_t<GTYPE>(uw_row, k_base + loc_k0, a.hidden_size, a.up_type, w_dst);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  4u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
                *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 X0, W0;
                simdgroup_load(X0, &sh_X[0u * STRIDE + kk], STRIDE);
                simdgroup_load(W0, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u0, X0, W0, u0);
                if (has_hi) {
                    simdgroup_half8x8 X1;
                    simdgroup_load(X1, &sh_X[8u * STRIDE + kk], STRIDE);
                    simdgroup_multiply_accumulate(u1, X1, W0, u1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sh_G = (threadgroup float*)sh_W_raw;
        threadgroup float* sh_U = sh_G + 512u;
        if (has_gate) {
            simdgroup_store(g0, &sh_G[0u * 32u + sg_n], 32u);
            if (has_hi) simdgroup_store(g1, &sh_G[8u * 32u + sg_n], 32u);
        }
        simdgroup_store(u0, &sh_U[0u * 32u + sg_n], 32u);
        if (has_hi) simdgroup_store(u1, &sh_U[8u * 32u + sg_n], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < n_tok * 32u; idx += 128u) {
            uint m = idx >> 5;
            uint c = idx & 31u;
            uint row = n_base + c;
            if (row < a.moe_inter) {
                float uv = sh_U[idx];
                float y = has_gate ? apply_gated_act(sh_G[idx], uv, use_geglu) : (max(uv, 0.0f) * max(uv, 0.0f));
                mid_out[ulong(sh_pairs[m]) * ulong(a.moe_inter) + row] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("switch_gguf_gate_up_act_mma")]]       kernel void switch_gguf_gate_up_act_mma_tmpl<0u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_q4_0")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<2u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_q5_0")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<6u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_q8_0")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<8u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_q2_k")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<10u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_q4_k")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<12u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_q5_k")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<13u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_q6_k")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<14u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_iq2_xxs")]] kernel void switch_gguf_gate_up_act_mma_tmpl<16u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_iq2_xs")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<17u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_iq3_xxs")]] kernel void switch_gguf_gate_up_act_mma_tmpl<18u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_iq4_nl")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<20u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_iq3_s")]]   kernel void switch_gguf_gate_up_act_mma_tmpl<21u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_iq4_xs")]]  kernel void switch_gguf_gate_up_act_mma_tmpl<23u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_mxfp4")]]   kernel void switch_gguf_gate_up_act_mma_tmpl<39u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_gate_up_act_mma_mxfp8")]]   kernel void switch_gguf_gate_up_act_mma_tmpl<44u>(const device uchar*, const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);

// High-Occupancy 6.4 KB-SRAM BK=64 Hardware simdgroup_half8x8 Expert-Grouped Native GGUF MoE Prefill Down!
// Grid: (ceil(hidden_size / 32), max_active, 1), TG: (128, 1, 1)
template <uint GTYPE>
kernel void switch_gguf_down_mma_tmpl(
    const device uchar* down_buf       [[buffer(0)]],
    const device float* mid_in         [[buffer(1)]], // [batch * top_k, moe_inter]
    const device uint*  expert_offsets [[buffer(2)]], // [num_experts + 1]
    const device uint*  active_experts [[buffer(3)]], // [num_experts]
    const device uint*  active_count   [[buffer(4)]], // [1]
    const device uint*  grouped_pairs  [[buffer(5)]], // [batch * top_k]
    device float*       down_tmp       [[buffer(6)]], // [batch * top_k, hidden_size]
    constant SwitchGgufArgs& a         [[buffer(7)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]]
) {
    if (tg_pos.y >= active_count[0]) return;
    uint e = active_experts[tg_pos.y];
    uint p_start = expert_offsets[e];
    uint p_end   = expert_offsets[e + 1u];
    if (p_start >= p_end) return;

    uint tid    = tid2.x;
    uint sg_id  = tid >> 5;
    uint sg_n   = sg_id * 8u;
    uint n_base = tg_pos.x * 32u;
    if (n_base >= a.hidden_size) return;

    constexpr uint STRIDE = 68u;
    threadgroup half sh_X[16u * STRIDE];     // 2,176 B
    threadgroup uint sh_W_raw[32u * 34u];    // 4,352 B (overlaid with sh_C = 2,048 B at epilogue!)
    threadgroup half* sh_W = (threadgroup half*)sh_W_raw;
    threadgroup uint sh_pairs[16u];          // 64 B -> 6,592 B total (6.4 KB!)

    uint r_loc  = tid >> 2;
    uint loc_k0 = (tid & 3u) << 4;
    uint row_w  = n_base + r_loc;
    bool row_ok = row_w < a.hidden_size;

    uint d_rb = gguf_row_bytes(a.moe_inter, (GTYPE != 0u) ? GTYPE : a.down_type);
    const device uchar* dw_row = down_buf + ulong(e) * a.down_stride + ulong(a.down_off)
        + (row_ok ? ulong(row_w) * ulong(d_rb) : 0ul);

    uint tok_i = tid >> 3;
    uint col8  = (tid & 7u) << 3;

    for (uint pb = p_start; pb < p_end; pb += 16u) {
        uint n_tok  = min(16u, p_end - pb);
        bool has_hi = (n_tok > 8u);
        if (tid < n_tok) sh_pairs[tid] = grouped_pairs[pb + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k_base = 0u; k_base < a.moe_inter; k_base += 64u) {
            uint x_dst = tok_i * STRIDE + col8;
            if (tok_i < n_tok && (k_base + col8 + 7u < a.moe_inter)) {
                ulong xb = ulong(sh_pairs[tok_i]) * ulong(a.moe_inter) + ulong(k_base + col8);
                *(threadgroup half4*)(sh_X + x_dst + 0u) = half4(*(const device float4*)(mid_in + xb + 0u));
                *(threadgroup half4*)(sh_X + x_dst + 4u) = half4(*(const device float4*)(mid_in + xb + 4u));
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint kg = k_base + col8 + j;
                    sh_X[x_dst + j] = (tok_i < n_tok && kg < a.moe_inter)
                        ? half(mid_in[ulong(sh_pairs[tok_i]) * ulong(a.moe_inter) + kg])
                        : half(0.0h);
                }
            }

            threadgroup half* w_dst = sh_W + r_loc * STRIDE + loc_k0;
            if (row_ok && (k_base + loc_k0 < a.moe_inter)) {
                gguf_dequant_16_to_sh_t<GTYPE>(dw_row, k_base + loc_k0, a.moe_inter, a.down_type, w_dst);
            } else {
                *(threadgroup half4*)(w_dst +  0u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  4u) = half4(0.0h);
                *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
                *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 X0, W0;
                simdgroup_load(X0, &sh_X[0u * STRIDE + kk], STRIDE);
                simdgroup_load(W0, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, X0, W0, c0);
                if (has_hi) {
                    simdgroup_half8x8 X1;
                    simdgroup_load(X1, &sh_X[8u * STRIDE + kk], STRIDE);
                    simdgroup_multiply_accumulate(c1, X1, W0, c1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sh_C = (threadgroup float*)sh_W_raw;
        simdgroup_store(c0, &sh_C[0u * 32u + sg_n], 32u);
        if (has_hi) simdgroup_store(c1, &sh_C[8u * 32u + sg_n], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < n_tok * 32u; idx += 128u) {
            uint m = idx >> 5;
            uint c = idx & 31u;
            uint row = n_base + c;
            if (row < a.hidden_size) {
                down_tmp[ulong(sh_pairs[m]) * ulong(a.hidden_size) + row] = sh_C[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("switch_gguf_down_mma")]]        kernel void switch_gguf_down_mma_tmpl<0u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_q4_0")]]   kernel void switch_gguf_down_mma_tmpl<2u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_q5_0")]]   kernel void switch_gguf_down_mma_tmpl<6u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_q8_0")]]   kernel void switch_gguf_down_mma_tmpl<8u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_q2_k")]]   kernel void switch_gguf_down_mma_tmpl<10u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_q4_k")]]   kernel void switch_gguf_down_mma_tmpl<12u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_q5_k")]]   kernel void switch_gguf_down_mma_tmpl<13u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_q6_k")]]   kernel void switch_gguf_down_mma_tmpl<14u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_iq2_xxs")]] kernel void switch_gguf_down_mma_tmpl<16u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_iq2_xs")]]  kernel void switch_gguf_down_mma_tmpl<17u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_iq3_xxs")]] kernel void switch_gguf_down_mma_tmpl<18u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_iq4_nl")]]  kernel void switch_gguf_down_mma_tmpl<20u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_iq3_s")]]   kernel void switch_gguf_down_mma_tmpl<21u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_iq4_xs")]]  kernel void switch_gguf_down_mma_tmpl<23u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_mxfp4")]]   kernel void switch_gguf_down_mma_tmpl<39u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);
template [[host_name("switch_gguf_down_mma_mxfp8")]]   kernel void switch_gguf_down_mma_tmpl<44u>(const device uchar*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, device float*, constant SwitchGgufArgs&, uint2, uint2);

// ============================================================================
// Small-Batch Hardware MMA GGUF GEMM (`1 <= batch <= 8`) for Speculative Verify
// Tile: BM=8, BN=32, BK=64 (ONLY 5.3 KB SRAM -> high occupancy on Apple Silicon!).
// Uses compile-time specialized 16-weight vectorized dequantization (`half4` stores),
// 100% coalesced `float4` X loads (all 128 threads active), overlaid `sh_C` onto `sh_W`,
// and only 8 hardware `simdgroup_half8x8` MMAs per BK=64 (4x fewer MMAs than `qmm_simd_gguf`).
// Grid: (ceil(out_dim / 32), 1, 1), TG: (128, 1, 1).
// ============================================================================
template <uint GTYPE>
kernel void qmm_simd_gguf_bm8_tmpl(
    const device uchar*  w    [[buffer(0)]],
    const device float*  x    [[buffer(1)]],
    const device ushort* bias [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant QmmGgufArgs& a   [[buffer(4)]],
    uint2 tg_pos              [[threadgroup_position_in_grid]],
    uint2 tid2                [[thread_position_in_threadgroup]]
) {
    uint tid    = tid2.x;
    uint sg_id  = tid >> 5;
    uint sg_n   = sg_id * 8u;
    uint n_base = tg_pos.x * 32u;
    if (n_base >= a.out_dim) return;

    constexpr uint STRIDE = 68u;
    threadgroup half sh_X[8u * STRIDE];      // 1,088 B
    threadgroup uint sh_W_raw[32u * 34u];    // 4,352 B (overlaid with sh_C[8 * 32] = 1,024 B in epilogue!)
    threadgroup half* sh_W = (threadgroup half*)sh_W_raw;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_r     = tid >> 4;          // 0..7
    uint x_k0    = (tid & 15u) << 2;  // 0, 4, ..., 60 (4 floats/thread, all 128 threads active!)
    bool valid_x = (x_r < a.batch);
    bool x_aligned = ((a.in_dim & 3u) == 0u);

    uint r_loc   = tid >> 2;          // 0..31
    uint loc_k0  = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint w_row   = n_base + r_loc;
    bool valid_w = (w_row < a.out_dim);
    uint eff_type = (GTYPE != 0u) ? GTYPE : a.gguf_type;
    uint rb = gguf_row_bytes(a.in_dim, eff_type);
    const device uchar* wr = valid_w ? (w + ulong(w_row) * ulong(rb)) : w;

    for (uint k_base = 0u; k_base < a.in_dim; k_base += 64u) {
        // 1. Load X tile [8, 64] -> half (all 128 threads, 4 floats each)
        uint x_dst = x_r * STRIDE + x_k0;
        if (valid_x && x_aligned && (k_base + x_k0 + 3u < a.in_dim)) {
            const device float* xp = x + ulong(x_r) * ulong(a.in_dim) + k_base + x_k0;
            *(threadgroup half4*)(sh_X + x_dst) = half4(*(const device float4*)(xp));
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                uint kg = k_base + x_k0 + j;
                sh_X[x_dst + j] = (valid_x && kg < a.in_dim)
                    ? half(x[ulong(x_r) * ulong(a.in_dim) + kg])
                    : half(0.0h);
            }
        }

        // 2. Cooperative dequantize W tile [32, 64] -> half ONCE (all 128 threads, 16 weights each)
        threadgroup half* w_dst = sh_W + r_loc * STRIDE + loc_k0;
        if (valid_w && (k_base + loc_k0 < a.in_dim)) {
            gguf_dequant_16_to_sh_t<GTYPE>(wr, k_base + loc_k0, a.in_dim, a.gguf_type, w_dst);
        } else {
            *(threadgroup half4*)(w_dst +  0u) = half4(0.0h);
            *(threadgroup half4*)(w_dst +  4u) = half4(0.0h);
            *(threadgroup half4*)(w_dst +  8u) = half4(0.0h);
            *(threadgroup half4*)(w_dst + 12u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware simdgroup_half8x8 MMA: 8 instructions per BK=64
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, &sh_X[kk], STRIDE);
            simdgroup_load(B, &sh_W[sg_n * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, A, B, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Epilogue: overlay sh_C[8, 32] onto sh_W_raw and write out [batch, out_dim]
    threadgroup float* sh_C = (threadgroup float*)sh_W_raw;
    simdgroup_store(acc, &sh_C[sg_n], 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < a.batch * 32u; idx += 128u) {
        uint m   = idx >> 5;
        uint c   = idx & 31u;
        uint row = n_base + c;
        if (row < a.out_dim) {
            float v = sh_C[idx];
            if ((a.flags & 1u) != 0u) v += load_sb(bias, row, (a.flags >> 2u) & 1u);
            ulong dst = ulong(m) * ulong(a.out_dim) + row;
            if ((a.flags & 2u) != 0u) out[dst] += v;
            else out[dst] = v;
        }
    }
}

template [[host_name("qmm_simd_gguf_bm8")]]        kernel void qmm_simd_gguf_bm8_tmpl<0u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_q4_0")]]   kernel void qmm_simd_gguf_bm8_tmpl<2u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_q5_0")]]   kernel void qmm_simd_gguf_bm8_tmpl<6u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_q8_0")]]   kernel void qmm_simd_gguf_bm8_tmpl<8u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_q2_k")]]   kernel void qmm_simd_gguf_bm8_tmpl<10u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_q4_k")]]   kernel void qmm_simd_gguf_bm8_tmpl<12u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_q5_k")]]   kernel void qmm_simd_gguf_bm8_tmpl<13u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_q6_k")]]   kernel void qmm_simd_gguf_bm8_tmpl<14u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_iq2_xxs")]] kernel void qmm_simd_gguf_bm8_tmpl<16u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_iq2_xs")]]  kernel void qmm_simd_gguf_bm8_tmpl<17u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_iq3_xxs")]] kernel void qmm_simd_gguf_bm8_tmpl<18u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_iq4_nl")]]  kernel void qmm_simd_gguf_bm8_tmpl<20u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_iq3_s")]]   kernel void qmm_simd_gguf_bm8_tmpl<21u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_iq4_xs")]]  kernel void qmm_simd_gguf_bm8_tmpl<23u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_mxfp4")]]   kernel void qmm_simd_gguf_bm8_tmpl<39u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);
template [[host_name("qmm_simd_gguf_bm8_mxfp8")]]   kernel void qmm_simd_gguf_bm8_tmpl<44u>(const device uchar*, const device float*, const device ushort*, device float*, constant QmmGgufArgs&, uint2, uint2);

// SemVM Native Apple Silicon Metal Kernels (MSL 3.x)
// Zero Python, Zero MLX. Supports BOTH Qwen2.5 (F16 scales) and Qwen3.5 MoE (BF16 scales),
// Layer 1 Adaptive-RMS Sparse SwiGLU + SpectralLMHead (Strided-Bucket Top-3), and
// Qwen3.5 GatedDeltaNet + RHT-64 Q2/Q3/Q4 SwitchGLU.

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
// 1. Q4 Embedding Lookup (`out[0..H]` from `embed_tokens[token_id]`, g=64)
// ============================================================================
struct EmbedArgs {
    uint token_id;
    uint hidden_size;
    uint is_bf16;
    uint _pad;
};

kernel void embed_q4(
    const device uint*   w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    device float*        out    [[buffer(3)]],
    constant EmbedArgs&  args   [[buffer(4)]],
    uint w_idx                  [[thread_position_in_grid]]
) {
    uint n_words = args.hidden_size >> 3;
    if (w_idx >= n_words) return;

    uint n_groups = n_words >> 3;
    uint g_idx = w_idx >> 3;
    uint row = args.token_id;

    uint packed = w[row * n_words + w_idx];
    float s = load_sb(scales, row * n_groups + g_idx, args.is_bf16);
    float b = load_sb(biases, row * n_groups + g_idx, args.is_bf16);

    uint base = w_idx << 3;
    out[base + 0u] = fma(float((packed >>  0u) & 0xFu), s, b);
    out[base + 1u] = fma(float((packed >>  4u) & 0xFu), s, b);
    out[base + 2u] = fma(float((packed >>  8u) & 0xFu), s, b);
    out[base + 3u] = fma(float((packed >> 12u) & 0xFu), s, b);
    out[base + 4u] = fma(float((packed >> 16u) & 0xFu), s, b);
    out[base + 5u] = fma(float((packed >> 20u) & 0xFu), s, b);
    out[base + 6u] = fma(float((packed >> 24u) & 0xFu), s, b);
    out[base + 7u] = fma(float((packed >> 28u) & 0xFu), s, b);
}

// ============================================================================
// 2. RMSNorm (1 TG of 256 threads = 8 SIMD groups; handles F16 & BF16 weights)
// ============================================================================
struct RmsArgs {
    uint dim;
    float eps;
    uint is_bf16;
    uint _pad;
};

kernel void rms_norm(
    const device float*  x   [[buffer(0)]],
    const device ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant RmsArgs&    a   [[buffer(3)]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    constexpr uint TG = 256;
    constexpr uint NSG = TG / 32;
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;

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
        float wi = load_sb(w, i, a.is_bf16);
        out[i] = x[i] * inv_rms * wi;
    }
}

// ============================================================================
// 3. High-Bandwidth Affine Q4 Matrix-Vector Multiply (`y[0..M] = W_q4[M, K] @ x[0..K]`)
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
// 4. Fused Neox RoPE + KV-Cache Append (`k_cache[kv_h, pos, d]`, `v_cache[kv_h, pos, d]`)
//    Grid: (n_heads + n_kv_heads, 1, 1), TG: (head_dim / 2, 1, 1)
// ============================================================================
struct RopeKvArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  rot_dim;
    uint  pos;
    uint  max_seq;
    float rope_theta;
    uint  _pad;
};

kernel void rope_and_kv_store(
    device float*       q       [[buffer(0)]],
    const device float* k_in    [[buffer(1)]],
    const device float* v_in    [[buffer(2)]],
    device float*       k_cache [[buffer(3)]], // [n_kv_heads, max_seq, head_dim]
    device float*       v_cache [[buffer(4)]], // [n_kv_heads, max_seq, head_dim]
    constant RopeKvArgs& a      [[buffer(5)]],
    uint  tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_position_in_threadgroup]]
) {
    uint half_hd = a.head_dim >> 1;
    if (tid >= half_hd) return;

    uint h = tg_pos;
    uint half_rot = a.rot_dim >> 1;

    float c = 1.0f;
    float s = 0.0f;
    if (tid < half_rot) {
        float inv_freq = pow(a.rope_theta, -float(tid * 2u) / float(a.rot_dim));
        float angle = float(a.pos) * inv_freq;
        c = cos(angle);
        s = sin(angle);
    }

    if (h < a.n_heads) {
        // Apply Neox RoPE in-place on Q[h]
        uint base = h * a.head_dim;
        if (tid < half_rot) {
            float x0 = q[base + tid];
            float x1 = q[base + tid + half_rot];
            q[base + tid]            = x0 * c - x1 * s;
            q[base + tid + half_rot] = x1 * c + x0 * s;
        }
    } else {
        uint kv_h = h - a.n_heads;
        if (kv_h >= a.n_kv_heads) return;
        uint in_base  = kv_h * a.head_dim;
        uint out_base = (kv_h * a.max_seq + a.pos) * a.head_dim;

        // K with Neox RoPE
        if (tid < half_rot) {
            float k0 = k_in[in_base + tid];
            float k1 = k_in[in_base + tid + half_rot];
            k_cache[out_base + tid]            = k0 * c - k1 * s;
            k_cache[out_base + tid + half_rot] = k1 * c + k0 * s;
        } else {
            uint d0 = a.rot_dim + (tid - half_rot) * 2u;
            if (d0 < a.head_dim) {
                k_cache[out_base + d0] = k_in[in_base + d0];
            }
            if (d0 + 1u < a.head_dim) {
                k_cache[out_base + d0 + 1u] = k_in[in_base + d0 + 1u];
            }
        }
        // V copy (both halves)
        v_cache[out_base + tid]           = v_in[in_base + tid];
        v_cache[out_base + tid + half_hd] = v_in[in_base + tid + half_hd];
    }
}

// ============================================================================
// 5. Fused Online-Softmax GQA Attention Decode (FP32, supports head_dim = 128 or 256!)
//    Grid: (n_heads, 1, 1), TG: (256, 1, 1) = 8 SIMD groups per query head.
// ============================================================================
struct AttnArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  seq_len;
    uint  max_seq;
    float scale;
    uint  _pad0;
    uint  _pad1;
};

kernel void gqa_attn_decode(
    const device float* q       [[buffer(0)]],
    const device float* k_cache [[buffer(1)]], // [n_kv_heads, max_seq, head_dim]
    const device float* v_cache [[buffer(2)]], // [n_kv_heads, max_seq, head_dim]
    device float*       out     [[buffer(3)]], // [n_heads, head_dim]
    constant AttnArgs&  a       [[buffer(4)]],
    uint  tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_position_in_threadgroup]]
) {
    constexpr uint NSG = 8u;
    uint h = tg_pos;
    if (h >= a.n_heads) return;

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint kv_h  = h / (a.n_heads / a.n_kv_heads);
    uint hd    = a.head_dim; // 128 or 256
    uint d_per_lane = hd >> 5; // 4 or 8

    float q_reg[8];
    float acc[8];
    uint q_base = h * hd;
    for (uint j = 0u; j < d_per_lane; ++j) {
        q_reg[j] = q[q_base + lane + (j << 5)];
        acc[j]   = 0.0f;
    }

    float m_sg = -1e30f;
    float l_sg = 0.0f;

    uint kv_head_off = kv_h * a.max_seq * hd;

    for (uint t = sg_id; t < a.seq_len; t += NSG) {
        uint row_off = kv_head_off + t * hd;
        float dot_part = 0.0f;
        for (uint j = 0u; j < d_per_lane; ++j) {
            dot_part += q_reg[j] * k_cache[row_off + lane + (j << 5)];
        }
        float score = simd_sum(dot_part) * a.scale;

        float m_new = max(m_sg, score);
        float alpha = exp(m_sg - m_new);
        float p     = exp(score - m_new);
        l_sg = l_sg * alpha + p;
        m_sg = m_new;

        for (uint j = 0u; j < d_per_lane; ++j) {
            acc[j] = fma(acc[j], alpha, p * v_cache[row_off + lane + (j << 5)]);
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
        sh_acc[sg_id * 256u + lane + (j << 5)] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge the 8 SIMD groups across `tid = 0..hd-1`
    if (tid < hd) {
        float m_glob = -1e30f;
        for (uint s = 0u; s < NSG; ++s) {
            if (sh_l[s] > 0.0f) {
                m_glob = max(m_glob, sh_m[s]);
            }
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

// ============================================================================
// 6. Elementwise Utilities (`silu_mul`, `add_inplace`, `matvec_f16_t`)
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
// 9. Qwen3.5-35B-A3B Kernels: GatedDeltaNet + Partial-RoPE Gated Attention +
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

// Fast Walsh-Hadamard RHT-64: `out = (x * signs) @ H_64` in 6 butterfly stages (< 2 us!)
// Grid: (total_elems / 64, 1, 1), TG: (64, 1, 1)
kernel void rotate_rht64(
    const device float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant ElemArgs&  a   [[buffer(2)]],
    uint tg_pos             [[threadgroup_position_in_grid]],
    uint tid                [[thread_position_in_threadgroup]]
) {
    uint base = tg_pos << 6;
    if (base + tid >= a.n) return;
    threadgroup float sh[64];
    sh[tid] = x[base + tid] * RHT64_SIGNS[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 1u; s < 64u; s <<= 1) {
        uint partner = tid ^ s;
        float mine = sh[tid];
        float other = sh[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] = ((tid & s) == 0u) ? (mine + other) : (other - mine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[base + tid] = sh[tid] * 0.125f; // 1 / sqrt(64)
}

// Causal Depthwise Conv1d (k=4, BF16 weights `[conv_dim, 4, 1]`) + State Shift + SiLU
// Grid: (conv_dim / 256, 1, 1), TG: (256, 1, 1)
struct ConvArgs {
    uint conv_dim;
    uint _p0;
    uint _p1;
    uint _p2;
};

kernel void qwen35_conv1d_silu(
    const device float*  qkv_in     [[buffer(0)]], // [conv_dim]
    device float*        conv_state [[buffer(1)]], // [3, conv_dim]
    const device ushort* conv_w     [[buffer(2)]], // [conv_dim, 4] BF16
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
    float w0 = load_bf16(conv_w, wb + 0u);
    float w1 = load_bf16(conv_w, wb + 1u);
    float w2 = load_bf16(conv_w, wb + 2u);
    float w3 = load_bf16(conv_w, wb + 3u);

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

kernel void qwen35_normalize_qk(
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

// Single-Pass Fused GatedDeltaNet Recurrence Step (matches MLX `gated_delta_step` bit-for-bit!)
// State layout: `[Hv, Dv, Dk]` FP32. 1 SIMD group (32 lanes) per `(hv, dv)`, 4 floats/lane!
// Grid: (Hv * Dv / 4, 1, 1) = (1024, 1, 1), TG: (128, 1, 1) -> saturates all 10 M4 GPU cores!
struct GdnArgs {
    uint num_k_heads;
    uint num_v_heads;
    uint head_k_dim; // 128
    uint head_v_dim; // 128
};

kernel void qwen35_gated_delta_step(
    const device float*  qkv     [[buffer(0)]], // normalized q[Hk*Dk], k[Hk*Dk], v[Hv*Dv]
    const device float*  a_in    [[buffer(1)]], // [Hv]
    const device float*  b_in    [[buffer(2)]], // [Hv]
    const device float*  a_log   [[buffer(3)]], // [Hv] F32
    const device ushort* dt_bias [[buffer(4)]], // [Hv] BF16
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
    float av = a_in[hv] + load_bf16(dt_bias, hv);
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

kernel void qwen35_rms_norm_gated_silu(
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
        float wi = load_sb(w, tid, a.is_bf16);
        float zv = z[base + tid];
        float silu_z = zv / (1.0f + exp(-zv));
        out[base + tid] = (xv * inv_rms * wi) * silu_z;
    }
}

// Qwen3.5 Full-Attention Prep: split `q_proj` into `[q, gate]`, apply per-head `q_norm` / `k_norm`,
// apply partial Neox RoPE (`rot_dim = 64` of `256`), and write `k_cache`, `v_cache` at `pos`!
// Grid: (n_heads + n_kv_heads, 1, 1), TG: (256, 1, 1)
struct Q35AttnPrepArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim; // 256
    uint  rot_dim;  // 64
    uint  pos;
    uint  max_seq;
    float rope_theta;
    float rms_eps;
};

kernel void qwen35_attn_prep(
    const device float*  q_and_gate [[buffer(0)]], // [n_heads, 2 * head_dim]
    const device float*  k_in       [[buffer(1)]], // [n_kv_heads, head_dim]
    const device float*  v_in       [[buffer(2)]], // [n_kv_heads, head_dim]
    const device ushort* q_norm_w   [[buffer(3)]], // [head_dim] BF16
    const device ushort* k_norm_w   [[buffer(4)]], // [head_dim] BF16
    device float*        q_out      [[buffer(5)]], // [n_heads, head_dim]
    device float*        gate_out   [[buffer(6)]], // [n_heads, head_dim]
    device float*        k_cache    [[buffer(7)]], // [n_kv_heads, max_seq, head_dim]
    device float*        v_cache    [[buffer(8)]], // [n_kv_heads, max_seq, head_dim]
    constant Q35AttnPrepArgs& a     [[buffer(9)]],
    uint tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    constexpr uint NSG = 8u;
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    threadgroup float sh_sq[NSG];
    threadgroup float sh_vec[256];

    uint h = tg_pos;
    uint hd = a.head_dim;
    uint half_rot = a.rot_dim >> 1;

    if (h < a.n_heads) {
        // Extract Q and Gate for head `h`
        uint src_base = h * (hd << 1);
        float qv = q_and_gate[src_base + tid];
        gate_out[h * hd + tid] = q_and_gate[src_base + hd + tid];

        // Per-head RMSNorm on Q
        float sg_s = simd_sum(qv * qv);
        if (lane == 0u) sh_sq[sg_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sh_sq[0]+sh_sq[1]+sh_sq[2]+sh_sq[3]+sh_sq[4]+sh_sq[5]+sh_sq[6]+sh_sq[7];
        float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
        sh_vec[tid] = qv * inv_rms * load_bf16(q_norm_w, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Partial Neox RoPE on `[0..rot_dim]`
        float out_v = sh_vec[tid];
        if (tid < half_rot) {
            float inv_freq = pow(a.rope_theta, -float(tid * 2u) / float(a.rot_dim));
            float ang = float(a.pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            out_v = sh_vec[tid] * c - sh_vec[tid + half_rot] * s;
        } else if (tid < a.rot_dim) {
            uint k = tid - half_rot;
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(a.pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            out_v = sh_vec[tid] * c + sh_vec[k] * s;
        }
        q_out[h * hd + tid] = out_v;
    } else {
        uint kv_h = h - a.n_heads;
        if (kv_h >= a.n_kv_heads) return;
        float kv = k_in[kv_h * hd + tid];
        float sg_s = simd_sum(kv * kv);
        if (lane == 0u) sh_sq[sg_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sh_sq[0]+sh_sq[1]+sh_sq[2]+sh_sq[3]+sh_sq[4]+sh_sq[5]+sh_sq[6]+sh_sq[7];
        float inv_rms = rsqrt(tot / float(hd) + a.rms_eps);
        sh_vec[tid] = kv * inv_rms * load_bf16(k_norm_w, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_k = sh_vec[tid];
        if (tid < half_rot) {
            float inv_freq = pow(a.rope_theta, -float(tid * 2u) / float(a.rot_dim));
            float ang = float(a.pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            out_k = sh_vec[tid] * c - sh_vec[tid + half_rot] * s;
        } else if (tid < a.rot_dim) {
            uint k = tid - half_rot;
            float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(a.rot_dim));
            float ang = float(a.pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            out_k = sh_vec[tid] * c + sh_vec[k] * s;
        }
        uint cache_off = (kv_h * a.max_seq + a.pos) * hd + tid;
        k_cache[cache_off] = out_k;
        v_cache[cache_off] = v_in[kv_h * hd + tid];
    }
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

// MoE Top-8 Softmax Router (`256` experts, `norm_topk_prob = True`)
// Grid: (1, 1, 1), TG: (256, 1, 1)
struct RouterArgs {
    uint num_experts;
    uint top_k;
    uint _p0;
    uint _p1;
};

kernel void moe_topk8_softmax(
    const device float* logits  [[buffer(0)]],
    device uint*        top_ids [[buffer(1)]],
    device float*       top_w   [[buffer(2)]],
    constant RouterArgs& a      [[buffer(3)]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    threadgroup float probs[256];
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    float v = (tid < a.num_experts) ? logits[tid] : -1e30f;
    float mx = simd_max(v);
    if (lane == 0u) sh_max[sg_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = max(max(max(sh_max[0], sh_max[1]), max(sh_max[2], sh_max[3])),
                      max(max(sh_max[4], sh_max[5]), max(sh_max[6], sh_max[7])));

    float e = (tid < a.num_experts) ? exp(v - g_max) : 0.0f;
    float sm = simd_sum(e);
    if (lane == 0u) sh_sum[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_sum = sh_sum[0]+sh_sum[1]+sh_sum[2]+sh_sum[3]+sh_sum[4]+sh_sum[5]+sh_sum[6]+sh_sum[7];
    probs[tid] = (tid < a.num_experts) ? (e / g_sum) : -1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
            float bv = -1.0f;
            uint  bi = 0u;
            for (uint i = 0u; i < a.num_experts; ++i) {
                float p = probs[i];
                if (p > bv) {
                    bv = p;
                    bi = i;
                }
            }
            top_ids[k] = bi;
            top_w[k]   = bv;
            w_sum     += bv;
            probs[bi]  = -2.0f;
        }
        float inv = (w_sum > 1e-12f) ? (1.0f / w_sum) : 1.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
            top_w[k] *= inv;
        }
    }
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

// Compile-time specialized SwitchGLU Gate + Up + SiLU (1 row/SG = 1,024 TGs, ZERO branch, ZERO register spill!)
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
    uint row   = (tg_pos.x << 2) + sg_id;
    uint e_idx = tg_pos.y;
    if (row >= a.moe_inter || e_idx >= a.top_k) return;

    uint slot      = slot_ids[e_idx];
    uint n_groups  = a.hidden_size >> 6;
    uint row_bytes = n_groups * (BITS * 8u);

    const device uchar* rec    = slab + ulong(slot) * ulong(a.record_bytes);
    const device uchar* gw_row = rec + a.gate_w_off + row * row_bytes;
    const device uchar* uw_row = rec + a.up_w_off   + row * row_bytes;
    const device ushort* gs    = (const device ushort*)(rec + a.gate_s_off) + row * n_groups;
    const device ushort* gb    = (const device ushort*)(rec + a.gate_b_off) + row * n_groups;
    const device ushort* us    = (const device ushort*)(rec + a.up_s_off)   + row * n_groups;
    const device ushort* ub    = (const device ushort*)(rec + a.up_b_off)   + row * n_groups;

    uint g_in_iter = lane >> 2;
    uint sub       = lane & 3u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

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

            acc_g += fma(load_sb_t<IS_BF16>(gs, g), dot_16_qbits_t<BITS>(gw_row, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(gb, g) * sum_x);
            acc_u += fma(load_sb_t<IS_BF16>(us, g), dot_16_qbits_t<BITS>(uw_row, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(ub, g) * sum_x);
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        mid_out[e_idx * a.moe_inter + row] = (acc_g / (1.0f + exp(-acc_g))) * acc_u;
    }
}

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
    uint row   = (tg_pos << 2) + sg_id;
    if (row >= a.hidden_size) return;

    uint n_groups  = a.moe_inter >> 6;
    uint row_bytes = n_groups * (BITS * 8u);
    uint g         = lane >> 2;
    uint sub       = lane & 3u;

    float total = 0.0f;
    for (uint e_idx = 0u; e_idx < a.top_k; ++e_idx) {
        uint slot = slot_ids[e_idx];
        float wt  = top_w[e_idx];
        const device uchar* rec    = slab + ulong(slot) * ulong(a.record_bytes);
        const device uchar* dw_row = rec + a.down_w_off + row * row_bytes;
        const device ushort* ds    = (const device ushort*)(rec + a.down_s_off) + row * n_groups;
        const device ushort* db    = (const device ushort*)(rec + a.down_b_off) + row * n_groups;

        if (g < n_groups) {
            uint xb = e_idx * a.moe_inter + (g << 6) + (sub << 4);
            float4 x0 = *(const device float4*)(mid_in + xb);
            float4 x1 = *(const device float4*)(mid_in + xb + 4u);
            float4 x2 = *(const device float4*)(mid_in + xb + 8u);
            float4 x3 = *(const device float4*)(mid_in + xb + 12u);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sum_x = (xs.x + xs.y) + (xs.z + xs.w);

            total += wt * fma(load_sb_t<IS_BF16>(ds, g), dot_16_qbits_t<BITS>(dw_row, g, sub, x0, x1, x2, x3), load_sb_t<IS_BF16>(db, g) * sum_x);
        }
    }

    total = simd_sum(total);
    if (lane == 0u) {
        float sg = 1.0f / (1.0f + exp(-sh_gate[0]));
        h_residual[row] += total + sg * sh_out[row];
    }
}

template [[host_name("switch_gate_up_silu_q2_f16")]]  kernel void switch_gate_up_silu_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_q3_f16")]]  kernel void switch_gate_up_silu_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_q4_f16")]]  kernel void switch_gate_up_silu_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);
template [[host_name("switch_gate_up_silu_q4_bf16")]] kernel void switch_gate_up_silu_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, device float*, constant SwitchArgs&, uint2, uint2);

template [[host_name("switch_down_weighted_add_q2_f16")]]  kernel void switch_down_weighted_add_tmpl<2u, false>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);
template [[host_name("switch_down_weighted_add_q3_f16")]]  kernel void switch_down_weighted_add_tmpl<3u, false>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);
template [[host_name("switch_down_weighted_add_q4_f16")]]  kernel void switch_down_weighted_add_tmpl<4u, false>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);
template [[host_name("switch_down_weighted_add_q4_bf16")]] kernel void switch_down_weighted_add_tmpl<4u, true>(const device uchar*, const device float*, const device uint*, const device float*, const device float*, const device float*, device float*, constant SwitchArgs&, uint, uint);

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

// Gemma2 final logit softcapping (`cap * tanh(x / cap)`)
struct SoftcapArgs {
    uint  n;
    float cap;
    uint  _p0;
    uint  _p1;
};

kernel void logit_softcap_inplace(
    device float*        x [[buffer(0)]],
    constant SoftcapArgs& a [[buffer(1)]],
    uint i                 [[thread_position_in_grid]]
) {
    if (i >= a.n || a.cap <= 0.0f) return;
    x[i] = a.cap * tanh(x[i] / a.cap);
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

struct GlimmerRopeKvArgs {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  pos;
    uint  max_seq;
    float rope_theta;
    float rms_eps;
    float qk_scale_factor; // e.g. 3.87 for Muse-Glimmer
    uint  use_rope;        // 1 on sliding layers, 0 (NoPE) on global layers
    uint  _p0;
    uint  _p1;
    uint  _p2;
};

// Muse-Glimmer Attention Prep: scaleless QK RMSNorm + Q*qk_scale_factor + optional RoPE + KV store!
// Grid: (n_heads + n_kv_heads, 1, 1), TG: (head_dim, 1, 1)
kernel void glimmer_rope_kv_store(
    device float*       q       [[buffer(0)]],
    const device float* k_in    [[buffer(1)]],
    const device float* v_in    [[buffer(2)]],
    device float*       k_cache [[buffer(3)]],
    device float*       v_cache [[buffer(4)]],
    constant GlimmerRopeKvArgs& a [[buffer(5)]],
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
    uint half_hd = hd >> 1;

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
    if (a.use_rope != 0u) {
        uint k = (tid < half_hd) ? tid : (tid - half_hd);
        float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(hd));
        float ang = float(a.pos) * inv_freq;
        float c = cos(ang), s = sin(ang);
        out_v = (tid < half_hd)
            ? (sh_vec[k] * c - sh_vec[k + half_hd] * s)
            : (sh_vec[k + half_hd] * c + sh_vec[k] * s);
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

// High-Throughput Batched Q4 Matrix-Matrix Multiply for Multi-Token Prefill (`B <= 8` tokens!)
// Reads each Q4 weight ONCE and multiplies against `B` prompt token vectors in registers!
// Grid: (ceil(out_dim / 4), 1, 1), TG: (128, 1, 1) -> 4 output rows per TG, up to 8x less DRAM traffic!
struct QmmBatchArgs {
    uint out_dim;
    uint in_dim;
    uint batch;    // 1..8
    uint is_bf16;
    uint flags;    // bit0: add_bias, bit1: add_residual
    uint _p0;
    uint _p1;
    uint _p2;
};

kernel void qmm_q4_b8(
    const device uint*   w      [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    const device float*  x      [[buffer(3)]], // [batch, in_dim]
    const device ushort* bias   [[buffer(4)]],
    device float*        out    [[buffer(5)]], // [batch, out_dim]
    constant QmmBatchArgs& a    [[buffer(6)]],
    uint tg_pos                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint row   = (tg_pos << 2) + sg_id;
    if (row >= a.out_dim) return;

    uint n_words  = a.in_dim >> 3;
    uint n_groups = n_words >> 3;
    uint r_w      = row * n_words;
    uint r_s      = row * n_groups;
    uint g_in_iter = lane >> 2;
    uint sub_pair  = (lane & 3u) << 1;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_iter;
        if (g < n_groups) {
            uint w_off  = (g << 3) + sub_pair;
            uint x_off  = w_off << 3;
            uint2 q = *(const device uint2*)(w + r_w + w_off);
            float s = load_sb(scales, r_s + g, a.is_bf16);
            float b = load_sb(biases, r_s + g, a.is_bf16);

            // Dequantize 16 weights ONCE into 4x float4 registers, then reuse across ALL `B` prompt tokens!
            float4 w0 = float4(
                fma(float((q.x >>  0u) & 0xFu), s, b),
                fma(float((q.x >>  4u) & 0xFu), s, b),
                fma(float((q.x >>  8u) & 0xFu), s, b),
                fma(float((q.x >> 12u) & 0xFu), s, b)
            );
            float4 w1 = float4(
                fma(float((q.x >> 16u) & 0xFu), s, b),
                fma(float((q.x >> 20u) & 0xFu), s, b),
                fma(float((q.x >> 24u) & 0xFu), s, b),
                fma(float((q.x >> 28u) & 0xFu), s, b)
            );
            float4 w2 = float4(
                fma(float((q.y >>  0u) & 0xFu), s, b),
                fma(float((q.y >>  4u) & 0xFu), s, b),
                fma(float((q.y >>  8u) & 0xFu), s, b),
                fma(float((q.y >> 12u) & 0xFu), s, b)
            );
            float4 w3 = float4(
                fma(float((q.y >> 16u) & 0xFu), s, b),
                fma(float((q.y >> 20u) & 0xFu), s, b),
                fma(float((q.y >> 24u) & 0xFu), s, b),
                fma(float((q.y >> 28u) & 0xFu), s, b)
            );

            for (uint bi = 0u; bi < a.batch; ++bi) {
                const device float* xb = x + bi * a.in_dim + x_off;
                acc[bi] += dot(w0, *(const device float4*)(xb))
                         + dot(w1, *(const device float4*)(xb + 4u))
                         + dot(w2, *(const device float4*)(xb + 8u))
                         + dot(w3, *(const device float4*)(xb + 12u));
            }
        }
    }

    float b_add = ((a.flags & 1u) != 0u) ? load_sb(bias, row, a.is_bf16) : 0.0f;
    for (uint bi = 0u; bi < a.batch; ++bi) {
        float v = simd_sum(acc[bi]);
        if (lane == 0u) {
            v += b_add;
            uint o_idx = bi * a.out_dim + row;
            if ((a.flags & 2u) != 0u) out[o_idx] += v;
            else out[o_idx] = v;
        }
    }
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

// Batched Muse-Glimmer Scaleless QK-Norm + Optional RoPE + Ring-Buffer KV-Cache Store!
// Grid: (n_heads + n_kv_heads, batch, 1), TG: (head_dim, 1, 1)
kernel void glimmer_rope_kv_store_batch(
    device float*       q       [[buffer(0)]],
    const device float* k_in    [[buffer(1)]],
    const device float* v_in    [[buffer(2)]],
    device float*       k_cache [[buffer(3)]],
    device float*       v_cache [[buffer(4)]],
    constant GlimmerRopeKvArgs& a [[buffer(5)]], // a.pos = pos_start, a.max_seq = kv_cap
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
    uint half_hd = hd >> 1;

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
    if (a.use_rope != 0u) {
        uint k = (tid < half_hd) ? tid : (tid - half_hd);
        float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(hd));
        float ang = float(pos) * inv_freq;
        float c = cos(ang), s = sin(ang);
        out_v = (tid < half_hd)
            ? (sh_vec[k] * c - sh_vec[k + half_hd] * s)
            : (sh_vec[k + half_hd] * c + sh_vec[k] * s);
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

kernel void glimmer_rope_inplace_batch(
    device float* q     [[buffer(0)]],
    device float* k_buf [[buffer(1)]],
    constant GlimmerRopeKvArgs& a [[buffer(2)]],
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
    uint half_hd = hd >> 1;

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
    if (a.use_rope != 0u) {
        uint k = (tid < half_hd) ? tid : (tid - half_hd);
        float inv_freq = pow(a.rope_theta, -float(k * 2u) / float(hd));
        float ang = float(pos) * inv_freq;
        float c = cos(ang), s = sin(ang);
        out_v = (tid < half_hd)
            ? (sh_vec[k] * c - sh_vec[k + half_hd] * s)
            : (sh_vec[k + half_hd] * c + sh_vec[k] * s);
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
// 15. Front 3: Unified GGUF Quantization Algebra in Metal!
//     ONE single inline dequantizer supports F32, F16, BF16, Q4_0, Q8_0,
//     Q3_K, Q4_K (Q4_K_M), Q5_K (Q5_K_M), Q6_K, and IQ4_XS (non-linear I-Quant!)
//     feeding BOTH high-bandwidth single-token `qmv_gguf` AND hardware-MMA
//     `simdgroup_half8x8` batched prefill `qmm_simd_gguf` + `embed_gguf`!
// ============================================================================

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float gguf_load_f16_unaligned(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

inline uint gguf_row_bytes(uint in_dim, uint gtype) {
    if (gtype == 100u) return in_dim * 4u;         // F32
    if (gtype == 1u || gtype == 30u) return in_dim * 2u; // F16 / BF16
    if (gtype == 2u)  return (in_dim >> 5) * 18u;  // Q4_0
    if (gtype == 8u)  return (in_dim >> 5) * 34u;  // Q8_0
    if (gtype == 11u) return (in_dim >> 8) * 110u; // Q3_K
    if (gtype == 12u) return (in_dim >> 8) * 144u; // Q4_K
    if (gtype == 13u) return (in_dim >> 8) * 176u; // Q5_K
    if (gtype == 14u) return (in_dim >> 8) * 210u; // Q6_K
    if (gtype == 23u) return (in_dim >> 8) * 136u; // IQ4_XS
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

// High-Bandwidth Single-Token GGUF Matrix-Vector Multiply (`y[M] = W_gguf[M, K] @ x[K]`)
// Specialized fast inner loop for Q4_K (8x coalesced!) + unified fallback for Q6_K/Q5_K/Q3_K/IQ4_XS/Q8_0/Q4_0/F16/BF16!
// Grid: (ceil(out_dim / 4), 1, 1), TG: (128, 1, 1) -> 4 rows per TG (1 SIMD group per row)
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
    uint row0  = (tg_pos << 3) + (sg_id << 1); // 8 rows/TG, 2 rows/SG sharing x in registers!
    if (row0 >= a.out_dim) return;
    bool has_r1 = (row0 + 1u) < a.out_dim;

    uint rb = gguf_row_bytes(a.in_dim, a.gguf_type);
    const device uchar* wr0 = w + ulong(row0) * ulong(rb);
    const device uchar* wr1 = has_r1 ? (wr0 + rb) : wr0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (a.gguf_type == 12u) {
        // Ultra-fast 2-row-per-SG coalesced Q4_K: shares x0/x1 in registers across 2 rows!
        uint n_sb = a.in_dim >> 8;
        for (uint b = 0u; b < n_sb; ++b) {
            const device uchar* b0 = wr0 + b * 144u;
            const device uchar* b1 = wr1 + b * 144u;
            float d_0 = gguf_load_f16_unaligned(b0), dm_0 = gguf_load_f16_unaligned(b0 + 2u);
            float d_1 = has_r1 ? gguf_load_f16_unaligned(b1) : 0.0f;
            float dm_1 = has_r1 ? gguf_load_f16_unaligned(b1 + 2u) : 0.0f;
            uint k_base = b << 8;
            for (uint ch = 0u; ch < 4u; ++ch) {
                float x0 = x[k_base + ch * 64u + lane];
                float x1 = x[k_base + ch * 64u + 32u + lane];
                uchar sc0, m0, sc1, m1;
                get_scale_min_k4(ch * 2u,      b0 + 4u, sc0, m0);
                get_scale_min_k4(ch * 2u + 1u, b0 + 4u, sc1, m1);
                uchar qb0 = b0[16u + ch * 32u + lane];
                acc0 += fma(float(qb0 & 0xFu), d_0 * float(sc0), -dm_0 * float(m0)) * x0
                      + fma(float(qb0 >> 4u),  d_0 * float(sc1), -dm_0 * float(m1)) * x1;
                if (has_r1) {
                    get_scale_min_k4(ch * 2u,      b1 + 4u, sc0, m0);
                    get_scale_min_k4(ch * 2u + 1u, b1 + 4u, sc1, m1);
                    uchar qb1 = b1[16u + ch * 32u + lane];
                    acc1 += fma(float(qb1 & 0xFu), d_1 * float(sc0), -dm_1 * float(m0)) * x0
                          + fma(float(qb1 >> 4u),  d_1 * float(sc1), -dm_1 * float(m1)) * x1;
                }
            }
        }
    } else if (a.gguf_type == 14u) {
        // Fast 2-row-per-SG coalesced Q6_K: shares x[0..3] in registers across 2 rows!
        uint n_sb = a.in_dim >> 8;
        uint is = lane >> 4;
        for (uint b = 0u; b < n_sb; ++b) {
            const device uchar* b0 = wr0 + b * 210u;
            const device uchar* b1 = wr1 + b * 210u;
            float d0 = gguf_load_f16_unaligned(b0 + 208u);
            float d1 = has_r1 ? gguf_load_f16_unaligned(b1 + 208u) : 0.0f;
            for (uint hi = 0u; hi < 2u; ++hi) {
                uint kb = (b << 8) + (hi << 7) + lane;
                float x0 = x[kb +  0u], x1 = x[kb + 32u], x2 = x[kb + 64u], x3 = x[kb + 96u];
                {
                    const device uchar* ql  = b0 + hi * 64u;
                    const device uchar* qh  = b0 + 128u + hi * 32u;
                    const device int8_t* sc = (const device int8_t*)(b0 + 192u + hi * 8u);
                    uchar ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
                    int q1 = int((ql0 & 0xFu) | (((qhv >> 0u) & 3u) << 4u)) - 32;
                    int q2 = int((ql1 & 0xFu) | (((qhv >> 2u) & 3u) << 4u)) - 32;
                    int q3 = int((ql0 >> 4u)  | (((qhv >> 4u) & 3u) << 4u)) - 32;
                    int q4 = int((ql1 >> 4u)  | (((qhv >> 6u) & 3u) << 4u)) - 32;
                    acc0 += d0 * (float(sc[is+0u])*float(q1)*x0 + float(sc[is+2u])*float(q2)*x1
                                + float(sc[is+4u])*float(q3)*x2 + float(sc[is+6u])*float(q4)*x3);
                }
                if (has_r1) {
                    const device uchar* ql  = b1 + hi * 64u;
                    const device uchar* qh  = b1 + 128u + hi * 32u;
                    const device int8_t* sc = (const device int8_t*)(b1 + 192u + hi * 8u);
                    uchar ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
                    int q1 = int((ql0 & 0xFu) | (((qhv >> 0u) & 3u) << 4u)) - 32;
                    int q2 = int((ql1 & 0xFu) | (((qhv >> 2u) & 3u) << 4u)) - 32;
                    int q3 = int((ql0 >> 4u)  | (((qhv >> 4u) & 3u) << 4u)) - 32;
                    int q4 = int((ql1 >> 4u)  | (((qhv >> 6u) & 3u) << 4u)) - 32;
                    acc1 += d1 * (float(sc[is+0u])*float(q1)*x0 + float(sc[is+2u])*float(q2)*x1
                                + float(sc[is+4u])*float(q3)*x2 + float(sc[is+6u])*float(q4)*x3);
                }
            }
        }
    } else if (a.gguf_type == 8u) {
        uint n_b = a.in_dim >> 5;
        for (uint b = 0u; b < n_b; ++b) {
            float xv = x[(b << 5) + lane];
            const device uchar* b0 = wr0 + b * 34u;
            acc0 += (gguf_load_f16_unaligned(b0) * float(int8_t(b0[2u + lane]))) * xv;
            if (has_r1) {
                const device uchar* b1 = wr1 + b * 34u;
                acc1 += (gguf_load_f16_unaligned(b1) * float(int8_t(b1[2u + lane]))) * xv;
            }
        }
    } else {
        for (uint k = lane; k < a.in_dim; k += 32u) {
            float xv = x[k];
            acc0 += gguf_dequant_elem(wr0, k, a.gguf_type) * xv;
            if (has_r1) acc1 += gguf_dequant_elem(wr1, k, a.gguf_type) * xv;
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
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
            uint k0 = k_base + loc_k0;
            if (a.gguf_type == 12u) {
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
                    for (uint j = 0u; j < 8u; ++j) sh_W[w_dst + j] = fma(half(qp[j] & 0xFu), ds, dm);
                } else {
                    for (uint j = 0u; j < 8u; ++j) sh_W[w_dst + j] = fma(half(qp[j] >> 4u), ds, dm);
                }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint kg = k0 + j;
                    sh_W[w_dst + j] = (kg < a.in_dim) ? half(gguf_dequant_elem(wr, kg, a.gguf_type)) : half(0.0h);
                }
            }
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

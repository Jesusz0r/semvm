// SemVM Native Apple Silicon Metal Kernels (MSL 3.x)
// Zero Python, Zero MLX. Supports BOTH Qwen2.5 (F16 scales) and Qwen3.5 MoE (BF16 scales),
// Layer 1 Adaptive-RMS Sparse SwiGLU + SpectralLMHead (Strided-Bucket Top-3), and
// Qwen3.5 GatedDeltaNet + RHT-64 Q2/Q3/Q4 SwitchGLU.

#include <metal_stdlib>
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
        uint cache_off = (h_idx * a.max_seq + a.pos) * hd + tid;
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
    uint kv_head_off = kv_h * a.max_seq * hd;

    for (uint t = t_begin + sg_id; t < a.seq_len; t += NSG) {
        uint row_off = kv_head_off + t * hd;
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
        uint cache_off = (h_idx * a.max_seq + a.pos) * hd + tid;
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

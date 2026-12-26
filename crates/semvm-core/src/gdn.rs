//! Relay T2.1 prototype: FP64 oracle for the GatedDeltaNet recurrence.
//!
//! Equations mirror the Metal kernel `gdn_gated_delta_step` exactly (per
//! value head, state `S` laid out `[dv][dk]` row-major like the kernel):
//!   s~ = g * s;  delta = beta * (v - k.s~);  s = s~ + k * delta;  y_dv = q.s
//!
//! `gdn_sequential_f64` is the reference recurrence. `gdn_triangular_f64`
//! evaluates the same block in closed form (Relay §3): with running products
//! `G(i,j) = prod_{r=j+1..=i} g_r` (empty product = 1), the per-step deltas
//! solve a unit-lower-triangular system in `K.K^T`, and every output `y_i`
//! plus the final state follow without materializing per-step states.
//! Direct products (never division of cumulative products) keep `g = 0`
//! exact. This module is a measurement/prototype oracle: it is NOT wired
//! into the Metal engine (that decision is T2.2's gate).

/// One GatedDeltaNet step for a single head (post-projection inputs).
#[derive(Debug, Clone)]
pub struct GdnStepF64 {
    /// Query vector, length `dk`.
    pub q: Vec<f64>,
    /// Key vector, length `dk`.
    pub k: Vec<f64>,
    /// Value vector, length `dv`.
    pub v: Vec<f64>,
    /// Scalar decay gate, expected in `[0, 1]`.
    pub g: f64,
    /// Scalar learning rate, expected in `[0, 1]`.
    pub beta: f64,
}

fn check_dims(s0: &[f64], dk: usize, dv: usize, steps: &[GdnStepF64]) -> Result<(), String> {
    if dk == 0 || dv == 0 {
        return Err("gdn: dk and dv must be positive".into());
    }
    if s0.len() != dk * dv {
        return Err(format!("gdn: s0 len {} != dk*dv {}", s0.len(), dk * dv));
    }
    for (t, s) in steps.iter().enumerate() {
        if s.q.len() != dk || s.k.len() != dk || s.v.len() != dv {
            return Err(format!(
                "gdn: step {t} dims q={} k={} v={} != dk={dk} dv={dv}",
                s.q.len(),
                s.k.len(),
                s.v.len()
            ));
        }
    }
    Ok(())
}

/// Reference sequential recurrence. Returns `(ys, s_final)` with `ys[t]`
/// the length-`dv` output at step `t` and `s_final` laid out `[dv][dk]`.
pub fn gdn_sequential_f64(
    s0: &[f64],
    dk: usize,
    dv: usize,
    steps: &[GdnStepF64],
) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
    check_dims(s0, dk, dv, steps)?;
    let mut s = s0.to_vec();
    let mut ys = Vec::with_capacity(steps.len());
    for step in steps {
        for row in s.chunks_mut(dk) {
            for x in row.iter_mut() {
                *x *= step.g;
            }
        }
        // delta[dv] = beta * (v - S k)  (S @ k per row)
        let mut delta = vec![0.0f64; dv];
        for (d, row) in s.chunks(dk).enumerate() {
            let kv: f64 = row.iter().zip(&step.k).map(|(a, b)| a * b).sum();
            delta[d] = step.beta * (step.v[d] - kv);
        }
        for (d, row) in s.chunks_mut(dk).enumerate() {
            for (x, &kk) in row.iter_mut().zip(&step.k) {
                *x += kk * delta[d];
            }
        }
        let mut y = vec![0.0f64; dv];
        for (d, row) in s.chunks(dk).enumerate() {
            y[d] = row.iter().zip(&step.q).map(|(a, b)| a * b).sum();
        }
        ys.push(y);
    }
    Ok((ys, s))
}

/// Closed-form block evaluation (Relay §3 triangular system).
/// Algebraically equivalent to `gdn_sequential_f64` in real arithmetic;
/// FP64 rounding differs by summation order only.
pub fn gdn_triangular_f64(
    s0: &[f64],
    dk: usize,
    dv: usize,
    steps: &[GdnStepF64],
) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
    check_dims(s0, dk, dv, steps)?;
    let b = steps.len();
    if b == 0 {
        return Ok((Vec::new(), s0.to_vec()));
    }

    // G[i][j] for j <= i: prod_{r=j+1..=i} g_r (0-indexed r), G[i][i] = 1.
    // Built backward per row: G[i][j] = g[j+1] * G[i][j+1].
    let mut big_g = vec![0.0f64; b * b];
    for i in 0..b {
        big_g[i * b + i] = 1.0;
        for j in (0..i).rev() {
            big_g[i * b + j] = steps[j + 1].g * big_g[i * b + j + 1];
        }
    }
    let gij = |i: usize, j: usize| big_g[i * b + j];
    // Coefficient of S0 in S_i (0-based): prod_{s=0..=i} g_s = g_0 * G(i,0),
    // where G(i,0) as built above is prod_{s=1..=i} g_s.
    let s0_coef = |i: usize| steps[0].g * gij(i, 0);

    // Gram matrices K.K^T and Q.K^T (B x B).
    let mut kk = vec![0.0f64; b * b];
    let mut qk = vec![0.0f64; b * b];
    for i in 0..b {
        for j in 0..b {
            kk[i * b + j] = steps[i].k.iter().zip(&steps[j].k).map(|(a, x)| a * x).sum();
            qk[i * b + j] = steps[i].q.iter().zip(&steps[j].k).map(|(a, x)| a * x).sum();
        }
    }

    // S0 @ k_i and S0 @ q_i for every step (dv-vectors).
    let s0k: Vec<Vec<f64>> = steps
        .iter()
        .map(|st| {
            s0.chunks(dk)
                .map(|row| row.iter().zip(&st.k).map(|(a, x)| a * x).sum())
                .collect()
        })
        .collect();
    let s0q: Vec<Vec<f64>> = steps
        .iter()
        .map(|st| {
            s0.chunks(dk)
                .map(|row| row.iter().zip(&st.q).map(|(a, x)| a * x).sum())
                .collect()
        })
        .collect();

    // Forward substitution for delta (unit lower triangle).
    let mut delta = vec![vec![0.0f64; dv]; b];
    for i in 0..b {
        let g_i0 = s0_coef(i);
        let mut acc: Vec<f64> = (0..dv)
            .map(|d| steps[i].beta * (steps[i].v[d] - g_i0 * s0k[i][d]))
            .collect();
        for j in 0..i {
            let coef = steps[i].beta * gij(i, j) * kk[i * b + j];
            if coef != 0.0 {
                for d in 0..dv {
                    acc[d] -= coef * delta[j][d];
                }
            }
        }
        delta[i] = acc;
    }

    // Outputs y_i = G(i,0) * (S0 q_i) + sum_{j<=i} G(i,j) * (q_i.k_j) * delta_j
    let mut ys = Vec::with_capacity(b);
    for i in 0..b {
        let mut y: Vec<f64> = s0q[i].iter().map(|x| s0_coef(i) * x).collect();
        for j in 0..=i {
            let coef = gij(i, j) * qk[i * b + j];
            if coef != 0.0 {
                for d in 0..dv {
                    y[d] += coef * delta[j][d];
                }
            }
        }
        ys.push(y);
    }

    // Final state: S_B = G(B-1,0) S0 + sum_j G(B-1,j) k_j delta_j^T
    let last = b - 1;
    let mut s_final: Vec<f64> = s0.iter().map(|x| s0_coef(last) * x).collect();
    for j in 0..b {
        let g_lj = gij(last, j);
        if g_lj == 0.0 {
            continue;
        }
        for d in 0..dv {
            let coef = g_lj * delta[j][d];
            for t in 0..dk {
                s_final[d * dk + t] += coef * steps[j].k[t];
            }
        }
    }
    Ok((ys, s_final))
}

/// Contraction bound for the state difference under identical future inputs
/// (Relay §3): if every `||k_t|| <= 1` this is exactly `prod_t g_t`; otherwise
/// per-step factors use `g * max(1, |1 - beta*||k||^2|)` instead of assuming
/// contraction. Bound: `||S_B - S'_B||_F <= bound * ||S_0 - S'_0||_F` for two
/// runs sharing the same steps. Telemetry-grade: it says nothing about
/// upstream layers changing the inputs themselves.
pub fn gdn_contraction_bound(steps: &[GdnStepF64]) -> f64 {
    let mut bound = 1.0f64;
    for s in steps {
        let k_sq: f64 = s.k.iter().map(|x| x * x).sum();
        // |g|: the recurrence multiplies by g, so the difference scales by
        // |g| for any real g (real decays are in (0, 1], but a negative
        // input must not produce a negative — hence false — bound).
        let g = s.g.abs();
        let factor = if k_sq <= 1.0 {
            g
        } else {
            g * (1.0f64).max((1.0 - s.beta * k_sq).abs())
        };
        if !factor.is_finite() {
            return f64::INFINITY;
        }
        bound *= factor;
    }
    bound
}

/// Accumulated log-decay `sum log(g_t)` per head (negative = contracting).
/// Returns `-inf` as soon as any `g_t == 0` (state fully wiped).
pub fn gdn_log_decay_sum(steps: &[GdnStepF64]) -> f64 {
    steps.iter().map(|s| s.g.ln()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic xorshift64 RNG (no external crates).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            ((x >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next()
        }
    }

    fn random_steps(rng: &mut Rng, b: usize, dk: usize, dv: usize, unit_k: bool) -> Vec<GdnStepF64> {
        (0..b)
            .map(|_| {
                let mut k: Vec<f64> = (0..dk).map(|_| rng.range(-1.0, 1.0)).collect();
                if unit_k {
                    let n = k.iter().map(|x| x * x).sum::<f64>().sqrt();
                    for x in &mut k {
                        *x /= n;
                    }
                }
                GdnStepF64 {
                    q: (0..dk).map(|_| rng.range(-1.0, 1.0)).collect(),
                    k,
                    v: (0..dv).map(|_| rng.range(-2.0, 2.0)).collect(),
                    g: rng.range(0.01, 0.99),
                    beta: rng.range(0.0, 1.0),
                }
            })
            .collect()
    }

    fn max_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
            .fold(0.0f64, f64::max)
    }

    #[test]
    fn relay_t2_triangular_matches_sequential_random_blocks() {
        let (dk, dv) = (8, 8);
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for &b in &[1usize, 2, 3, 4, 7, 8, 16, 31, 64] {
            for unit_k in [true, false] {
                let s0: Vec<f64> = (0..dk * dv).map(|_| rng.range(-1.0, 1.0)).collect();
                let steps = random_steps(&mut rng, b, dk, dv, unit_k);
                let (ys_seq, sf_seq) = gdn_sequential_f64(&s0, dk, dv, &steps).unwrap();
                let (ys_tri, sf_tri) = gdn_triangular_f64(&s0, dk, dv, &steps).unwrap();
                assert_eq!(ys_seq.len(), b);
                let dy = max_diff(&ys_seq, &ys_tri);
                let ds = sf_seq
                    .iter()
                    .zip(&sf_tri)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f64, f64::max);
                assert!(dy < 1e-8, "B={b} unit_k={unit_k}: max|dy|={dy:e}");
                assert!(ds < 1e-8, "B={b} unit_k={unit_k}: max|dS|={ds:e}");
                for y in ys_tri.iter().flat_map(|v| v.iter()) {
                    assert!(y.is_finite(), "non-finite output at B={b}");
                }
            }
        }
    }

    #[test]
    fn relay_t2_triangular_edge_gates_and_degenerate_k() {
        let (dk, dv) = (4, 3);
        let s0: Vec<f64> = (0..dk * dv).map(|i| (i as f64) * 0.1 - 0.5).collect();
        let mk = |g: f64, beta: f64, k: Vec<f64>| GdnStepF64 {
            q: vec![0.3, -0.2, 0.1, 0.4],
            k,
            v: vec![1.0, -0.5, 0.25],
            g,
            beta,
        };

        // g = 0 everywhere (exact zeros, no division by cumulative products).
        let steps: Vec<_> = (0..8).map(|_| mk(0.0, 0.7, vec![1.0, 0.0, 0.0, 0.0])).collect();
        let (a, sa) = gdn_sequential_f64(&s0, dk, dv, &steps).unwrap();
        let (b, sb) = gdn_triangular_f64(&s0, dk, dv, &steps).unwrap();
        assert!(max_diff(&a, &b) < 1e-12);
        assert!(sa.iter().zip(&sb).all(|(x, y)| (x - y).abs() < 1e-12));

        // beta = 0: delta always 0, state only decays: y_i = prod(g) * S0 q.
        let steps: Vec<_> = (0..5).map(|_| mk(0.5, 0.0, vec![0.0, 1.0, 0.0, 0.0])).collect();
        let (a, sa) = gdn_sequential_f64(&s0, dk, dv, &steps).unwrap();
        let (b, _sb) = gdn_triangular_f64(&s0, dk, dv, &steps).unwrap();
        assert!(max_diff(&a, &b) < 1e-12);
        let expect0: Vec<f64> = s0
            .chunks(dk)
            .map(|row| 0.5 * row.iter().zip(&steps[0].q).map(|(x, y)| x * y).sum::<f64>())
            .collect();
        for (x, y) in a[0].iter().zip(&expect0) {
            assert!((x - y).abs() < 1e-12, "beta=0 first output must be g*S0q");
        }
        // Final state = (0.5^5) * S0.
        for (x, y) in sa.iter().zip(&s0) {
            assert!((x - y * 0.03125).abs() < 1e-12);
        }

        // g = 1, beta = 1 with repeated K, and orthogonal K.
        for keys in [
            vec![vec![1.0, 0.0, 0.0, 0.0]; 8],
            (0..8).map(|i| {
                let mut k = vec![0.0; 4];
                k[i % 4] = 1.0;
                k
            }).collect::<Vec<_>>(),
        ] {
            let steps: Vec<_> = keys.into_iter().map(|k| mk(1.0, 1.0, k)).collect();
            let (a, _) = gdn_sequential_f64(&s0, dk, dv, &steps).unwrap();
            let (b, _) = gdn_triangular_f64(&s0, dk, dv, &steps).unwrap();
            assert!(max_diff(&a, &b) < 1e-10);
        }

        // g near 1 over a long block: accumulation must stay finite and equal.
        let steps: Vec<_> = (0..64).map(|_| mk(0.999999, 0.3, vec![0.5, 0.5, 0.0, 0.0])).collect();
        let (a, sa) = gdn_sequential_f64(&s0, dk, dv, &steps).unwrap();
        let (b, sb) = gdn_triangular_f64(&s0, dk, dv, &steps).unwrap();
        assert!(max_diff(&a, &b) < 1e-7);
        assert!(sa.iter().zip(&sb).all(|(x, y)| (x - y).abs() < 1e-7 && x.is_finite()));
    }

    #[test]
    fn relay_t2_contraction_bound_holds_and_rejects_bad_dims() {
        let (dk, dv) = (8, 4);
        let mut rng = Rng(42);
        let steps = random_steps(&mut rng, 32, dk, dv, true);
        let s0: Vec<f64> = (0..dk * dv).map(|_| rng.range(-1.0, 1.0)).collect();
        let s0b: Vec<f64> = (0..dk * dv).map(|_| rng.range(-1.0, 1.0)).collect();
        let (_, sa) = gdn_sequential_f64(&s0, dk, dv, &steps).unwrap();
        let (_, sb) = gdn_sequential_f64(&s0b, dk, dv, &steps).unwrap();
        let fro = |x: &[f64], y: &[f64]| {
            x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt()
        };
        let d0 = fro(&s0, &s0b);
        let db = fro(&sa, &sb);
        let bound = gdn_contraction_bound(&steps);
        let prod_g: f64 = steps.iter().map(|s| s.g).product();
        assert!((bound - prod_g).abs() < 1e-12, "unit K: bound must equal prod(g)");
        assert!(db <= bound * d0 + 1e-9, "contraction violated: {db} > {bound}*{d0}");
        assert!(gdn_log_decay_sum(&steps) < 0.0);
        let mut wiped = steps.clone();
        wiped[3].g = 0.0;
        assert_eq!(gdn_log_decay_sum(&wiped), f64::NEG_INFINITY);
        assert_eq!(gdn_contraction_bound(&wiped), 0.0);

        // Unnormalized K: bound uses the inflated per-step factor (>= prod g).
        let steps2 = random_steps(&mut rng, 8, dk, dv, false);
        assert!(gdn_contraction_bound(&steps2) >= {
            let p: f64 = steps2.iter().map(|s| s.g).product();
            p - 1e-15
        });

        // Dimension errors are reported, not panicked on.
        assert!(gdn_sequential_f64(&s0[..3], dk, dv, &steps).is_err());
        assert!(gdn_triangular_f64(&s0, dk, dv, &steps[..0]).is_ok());
        let (ys, sf) = gdn_triangular_f64(&s0, dk, dv, &[]).unwrap();
        assert!(ys.is_empty() && sf == s0, "empty block must be identity");
    }

    #[test]
    fn contraction_bound_sound_for_negative_and_nan_g() {
        let mk = |g: f64| GdnStepF64 {
            q: vec![0.3, -0.2, 0.1, 0.4],
            k: vec![0.5, 0.0, 0.0, 0.0],
            v: vec![1.0, -0.5, 0.25],
            g,
            beta: 0.5,
        };
        // Negative g: bound must stay nonnegative (scales by |g|).
        let b = gdn_contraction_bound(&[mk(-0.5), mk(-0.5)]);
        assert!(b >= 0.0 && (b - 0.25).abs() < 1e-12, "got {b}");
        // NaN/inf factors fail closed to +inf, never a false finite bound.
        assert_eq!(gdn_contraction_bound(&[mk(f64::NAN)]), f64::INFINITY);
        assert_eq!(gdn_contraction_bound(&[mk(f64::INFINITY)]), f64::INFINITY);
    }
}

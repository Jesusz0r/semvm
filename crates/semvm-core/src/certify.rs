//! Relay T4.1 offline certification math (no kernels, no engine wiring).
//!
//! These pure functions answer one question: given approximate scores and
//! rigorous per-row error bounds, which conclusions are *certified* — i.e.
//! true for every exact score vector inside the bounds? Anything not
//! certified falls back to the exact path. Production use is gated on
//! measuring discard rates with real weights (T4.2); the bounds here are
//! only as good as the residual metadata fed into them (quantization and
//! rounding errors must be included by the caller).
//!
//! Measured outcome (T4.2, Qwen2.5-Coder-1.5B real spectral cache, 8 traces):
//! block-Cauchy-Schwarz bounds were valid on every row/trace but certified
//! greedy 0/8 times — too loose vs the top-2 logit gap, despite metadata
//! being 16x cheaper to stream than the exact head (7.3MB vs 116.7MB/token).
//! Consistent with the earlier falsified exact-Cauchy-Schwarz pruning on
//! `lm_head`: do not build a progressive-certification kernel on these
//! bounds without a tighter residual model.

/// Per-row logit error bounds from block residuals:
/// `e_i = sum_b ||r_i,b||_2 * ||h_b||_2` where `r_i = w_i - w_hat_i` and the
/// hidden dimension is partitioned into blocks of `block` (last may be short).
/// By Cauchy-Schwarz, `|(w_i - w_hat_i) . h| <= e_i` exactly (real arithmetic).
/// Returns `None` on shape mismatch or non-positive block size.
pub fn row_block_error_bounds(
    exact: &[f64],
    approx: &[f64],
    h: &[f64],
    vocab: usize,
    hidden: usize,
    block: usize,
) -> Option<Vec<f64>> {
    if block == 0 || hidden == 0 || vocab == 0 {
        return None;
    }
    if exact.len() != vocab * hidden || approx.len() != vocab * hidden || h.len() != hidden {
        return None;
    }
    // Hidden-block norms ||h_b||, computed once.
    let mut h_norms: Vec<f64> = Vec::with_capacity(hidden.div_ceil(block));
    let mut start = 0;
    while start < hidden {
        let end = (start + block).min(hidden);
        let n: f64 = h[start..end].iter().map(|x| x * x).sum::<f64>().sqrt();
        h_norms.push(n);
        start = end;
    }
    let mut out = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let row_e = &exact[i * hidden..(i + 1) * hidden];
        let row_a = &approx[i * hidden..(i + 1) * hidden];
        let mut e = 0.0f64;
        for (b, &hn) in h_norms.iter().enumerate() {
            let s = b * block;
            let end = (s + block).min(hidden);
            let rn: f64 = (s..end).map(|c| (row_e[c] - row_a[c]).powi(2)).sum::<f64>().sqrt();
            e += rn * hn;
        }
        out.push(e);
    }
    Some(out)
}

/// Certified greedy winner: `Some(w)` iff `approx[w] - bounds[w]` is
/// strictly greater than every other row's `approx[i] + bounds[i]`.
/// Strictness is deliberate: exact ties fall back to the exact path, so the
/// tie-break policy (lowest id wins in dense argmax scans) is never guessed.
/// Fail-closed: empty input, length mismatch, or any non-finite/negative
/// bound yields `None`.
pub fn certified_greedy(approx: &[f64], bounds: &[f64]) -> Option<usize> {
    if approx.is_empty() || approx.len() != bounds.len() {
        return None;
    }
    if bounds.iter().any(|b| !b.is_finite() || *b < 0.0) || approx.iter().any(|x| !x.is_finite()) {
        return None;
    }
    // Candidate: argmax of approx, lowest id on ties.
    let mut w = 0usize;
    for i in 1..approx.len() {
        if approx[i] > approx[w] {
            w = i;
        }
    }
    let lower_w = approx[w] - bounds[w];
    for (i, (&a, &b)) in approx.iter().zip(bounds).enumerate() {
        if i != w && a + b >= lower_w {
            return None;
        }
    }
    Some(w)
}

/// Certified Top-K membership (Relay §5 router form): expert `i` is
/// guaranteed in the true Top-K iff at most `k-1` other experts can reach
/// its lower bound, i.e. `#{j != i : U_j >= L_i} < k` with
/// `L = partial - residual`, `U = partial + residual`. Returned in
/// ascending id order (set semantics). Fail-closed: `k == 0`, length
/// mismatch, or non-finite inputs yield an empty set.
pub fn certified_topk(partial: &[f64], residuals: &[f64], k: usize) -> Vec<usize> {
    if k == 0 || partial.is_empty() || partial.len() != residuals.len() {
        return Vec::new();
    }
    if partial.iter().any(|x| !x.is_finite()) || residuals.iter().any(|r| !r.is_finite() || *r < 0.0) {
        return Vec::new();
    }
    let n = partial.len();
    let mut out = Vec::new();
    for i in 0..n {
        let l_i = partial[i] - residuals[i];
        let mut challengers = 0usize;
        for j in 0..n {
            if j != i && partial[j] + residuals[j] >= l_i {
                challengers += 1;
                if challengers >= k {
                    break;
                }
            }
        }
        if challengers < k {
            out.push(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn argmax_lowest(v: &[f64]) -> usize {
        let mut w = 0;
        for i in 1..v.len() {
            if v[i] > v[w] {
                w = i;
            }
        }
        w
    }

    #[test]
    fn relay_t4_block_bounds_never_violated() {
        let mut rng = Rng(7);
        for &(vocab, hidden, block) in &[(50usize, 96usize, 16usize), (31, 65, 32), (17, 64, 64), (23, 100, 7)] {
            for _trial in 0..40 {
                let exact: Vec<f64> = (0..vocab * hidden).map(|_| rng.range(-2.0, 2.0)).collect();
                // approx = exact + small perturbation (spectral-style residual).
                let approx: Vec<f64> = exact.iter().map(|x| x + rng.range(-0.05, 0.05)).collect();
                let h: Vec<f64> = (0..hidden).map(|_| rng.range(-1.0, 1.0)).collect();
                let bounds = row_block_error_bounds(&exact, &approx, &h, vocab, hidden, block).unwrap();
                assert_eq!(bounds.len(), vocab);
                for i in 0..vocab {
                    let exact_logit: f64 = exact[i * hidden..(i + 1) * hidden]
                        .iter()
                        .zip(&h)
                        .map(|(a, b)| a * b)
                        .sum();
                    let approx_logit: f64 = approx[i * hidden..(i + 1) * hidden]
                        .iter()
                        .zip(&h)
                        .map(|(a, b)| a * b)
                        .sum();
                    let err = (exact_logit - approx_logit).abs();
                    assert!(
                        err <= bounds[i] + 1e-9,
                        "bound violated: err={err:e} bound={:e} (vocab={vocab} hidden={hidden} block={block})",
                        bounds[i]
                    );
                    assert!(bounds[i].is_finite() && bounds[i] >= 0.0);
                }
            }
        }
        // Shape failures are None, not panics.
        assert!(row_block_error_bounds(&[0.0; 4], &[0.0; 4], &[0.0; 2], 2, 2, 0).is_none());
        assert!(row_block_error_bounds(&[0.0; 3], &[0.0; 4], &[0.0; 2], 2, 2, 1).is_none());
        assert!(row_block_error_bounds(&[0.0; 4], &[0.0; 4], &[0.0; 3], 2, 2, 1).is_none());
    }

    #[test]
    fn relay_t4_certified_greedy_never_disagrees_with_exact() {
        let mut rng = Rng(99);
        let (mut certified, mut total) = (0usize, 0usize);
        for _trial in 0..3000 {
            let n = 200;
            let exact: Vec<f64> = (0..n).map(|_| rng.range(-3.0, 3.0)).collect();
            // Bounds from a perturbation model: approx within +-e of exact.
            let bounds: Vec<f64> = (0..n).map(|_| rng.range(0.0, 0.4)).collect();
            let approx: Vec<f64> = exact
                .iter()
                .zip(&bounds)
                .map(|(x, e)| x + rng.range(-e, *e))
                .collect();
            total += 1;
            if let Some(w) = certified_greedy(&approx, &bounds) {
                certified += 1;
                assert_eq!(
                    w,
                    argmax_lowest(&exact),
                    "CERTIFIED BUT WRONG: w={w} exact_argmax={}",
                    argmax_lowest(&exact)
                );
            }
        }
        eprintln!("[relay-t4.1] greedy certification rate (synthetic): {certified}/{total}");
        assert!(certified > 0, "synthetic setup should certify sometimes");

        // Fail-closed cases.
        assert_eq!(certified_greedy(&[], &[]), None);
        assert_eq!(certified_greedy(&[1.0], &[0.0, 0.0]), None);
        assert_eq!(certified_greedy(&[1.0, 2.0], &[0.0, f64::NAN]), None);
        assert_eq!(certified_greedy(&[1.0, 2.0], &[0.0, -0.1]), None);
        assert_eq!(certified_greedy(&[1.0, f64::INFINITY], &[0.0, 0.0]), None);
        // Exact tie at the boundary must NOT certify (conservative).
        assert_eq!(certified_greedy(&[2.0, 1.5], &[0.0, 0.5]), None);
        assert_eq!(certified_greedy(&[2.0, 1.4], &[0.0, 0.5]), Some(0));
        // Single row always certifies.
        assert_eq!(certified_greedy(&[3.0], &[10.0]), Some(0));
    }

    #[test]
    fn relay_t4_certified_topk_subset_of_every_true_topk() {
        let mut rng = Rng(1234);
        let mut guaranteed_total = 0usize;
        let mut draws = 0usize;
        for _trial in 0..300 {
            let n = 64;
            let k = 8;
            let partial: Vec<f64> = (0..n).map(|_| rng.range(-2.0, 2.0)).collect();
            let residuals: Vec<f64> = (0..n).map(|_| rng.range(0.0, 0.5)).collect();
            let guaranteed = certified_topk(&partial, &residuals, k);
            guaranteed_total += guaranteed.len();
            for _ in 0..20 {
                draws += 1;
                let true_scores: Vec<f64> = partial
                    .iter()
                    .zip(&residuals)
                    .map(|(s, r)| s + rng.range(-r, *r))
                    .collect();
                for &i in &guaranteed {
                    // Rank by strict greater-than: guaranteed experts must
                    // never be pushed out of Top-K by more than k-1 rivals.
                    let rank = true_scores.iter().filter(|&&x| x > true_scores[i]).count();
                    assert!(
                        rank < k,
                        "certified expert {i} displaced: rank={rank} k={k} (true={} L={})",
                        true_scores[i],
                        partial[i] - residuals[i]
                    );
                }
            }
        }
        eprintln!("[relay-t4.1] topk guaranteed avg/trial: {:.2} over {} draws", guaranteed_total as f64 / 300.0, draws);
        assert!(guaranteed_total > 0);

        // Fail-closed cases.
        assert!(certified_topk(&[1.0], &[0.0], 0).is_empty());
        assert!(certified_topk(&[], &[], 4).is_empty());
        assert!(certified_topk(&[1.0, 2.0], &[0.0], 1).is_empty());
        assert!(certified_topk(&[1.0, f64::NAN], &[0.0, 0.0], 1).is_empty());
        assert!(certified_topk(&[1.0, 2.0], &[0.0, -1.0], 1).is_empty());
        // Zero residuals: exact Top-K is fully certified.
        let p = vec![0.0, 5.0, 3.0, 4.0];
        assert_eq!(certified_topk(&p, &[0.0; 4], 2), vec![1, 3]);
        // k >= n: everything is guaranteed (challengers < k always).
        assert_eq!(certified_topk(&p, &[1.0; 4], 4), vec![0, 1, 2, 3]);
    }
}

//! Relay T4 router certification (T4.1): certified Top-K membership under
//! per-expert residual bounds. The head-certification half of the original
//! module (`row_block_error_bounds`, `certified_greedy`) was RETIRED after
//! the T4.2 real-weight measurement (0/8 greedy certifications on
//! Qwen2.5-Coder-1.5B spectral cache; bounds valid but too loose). This
//! module now only hosts the router form, whose real-weight measurement
//! is still pending (T4.3): expert `i` is guaranteed in the true Top-K iff
//! at most `k-1` other experts can reach its lower bound.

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
        fn gauss(&mut self) -> f64 {
            let u1 = self.next().max(1e-12);
            let u2 = self.next();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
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
    /// Measurement (T4.3, synthetic residual model): guaranteed fraction of
    /// the true Top-K vs residual scale `c`, where the partial router scores
    /// are the exact scores perturbed by uniform noise in `[-c, c]` and the
    /// emitted residuals are exactly `c`. 256 experts, k=8, scores ~ N(0, 3)
    /// (typical router-logit spread). This is the curve a native consumer
    /// would face IF its kernel emits honest residuals (e.g. low-rank or
    /// early-exit router partials): it says how much of Top-8 is certifiable
    /// before touching exact scores. Real-weight residuals are still
    /// unmeasured (needs the router kernel's partial-score path), so this
    /// pins the math economics, not a production claim.
    #[test]
    fn router_guarantee_vs_residual_scale_sweep() {
        let (n, k, trials) = (256usize, 8usize, 256usize);
        let mut rng = Rng(0xABCD_1234_5678_9FED);
        let mut prev = f64::INFINITY;
        for &c in &[0.05f64, 0.1, 0.25, 0.5, 1.0, 2.0] {
            let mut guaranteed_sum = 0usize;
            for _ in 0..trials {
                let exact: Vec<f64> = (0..n).map(|_| rng.gauss() * 3.0).collect();
                let partial: Vec<f64> = exact.iter().map(|x| x + (rng.next() * 2.0 - 1.0) * c).collect();
                let residuals = vec![c; n];
                let cert = certified_topk(&partial, &residuals, k);
                let mut idx: Vec<usize> = (0..n).collect();
                idx.sort_by(|&a, &b| exact[b].total_cmp(&exact[a]).then(a.cmp(&b)));
                let true_topk: std::collections::HashSet<usize> = idx[..k].iter().copied().collect();
                for e in &cert {
                    assert!(true_topk.contains(e), "false guarantee at c={c}");
                }
                guaranteed_sum += cert.len();
            }
            let avg = guaranteed_sum as f64 / trials as f64;
            eprintln!("ROUTER-GUARANTEE c={c} avg_guaranteed={avg:.2}/{k}");
            assert!(avg <= prev + 1e-9, "guarantee must be non-increasing in residual scale");
            prev = avg;
        }
    }

}

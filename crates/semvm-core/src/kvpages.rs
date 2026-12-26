//! Relay T5.1 KV page-pruning bounds (pure math; no Metal wiring yet).
//!
//! For a page of `n` *visible* keys stored with center `mu` (mean of the
//! visible keys), radius `r = max_j ||k_j - mu||`, and value-norm bound
//! `M = max_j ||v_j||`, every score in the page is bounded by
//! `U = alpha * (q.mu + ||q|| * r)` for `alpha > 0` (Cauchy-Schwarz on
//! `q.(k_j - mu)`). After attending a set A with exact mass `Z_A` and
//! normalized output `y_A`, omitting pages with total upper mass
//! `R = sum_p n_p * exp(U_p)` (same max-shift for both masses) gives
//!   omitted fraction <= R / (Z_A + R)
//!   ||y - y_A||_2    <= R / (Z_A + R) * (M + ||y_A||_2)
//! with `M` bounding the omitted values. This is an *approximate* technique:
//! the bound controls output error under the stated hypotheses (same space
//! after RoPE/rotation, visible-keys-only metadata, format error excluded),
//! it does not certify the next-token decision. Kernel integration is gated
//! on measured prune rates with real KV traces (T5.2).

/// Metadata for one KV page, computed over visible keys/values only.
#[derive(Debug, Clone)]
pub struct KvPageMeta {
    pub center: Vec<f64>,
    pub radius: f64,
    pub max_value_norm: f64,
    pub n_visible: usize,
}

/// Build metadata from flat row-major keys `[n][d]` and values `[n][dv]`
/// containing only the keys visible to the current query (causal prefix).
/// Returns `None` on empty input or shape mismatch.
pub fn kv_page_metadata(keys: &[f64], vals: &[f64], d: usize, dv: usize) -> Option<KvPageMeta> {
    if d == 0 || dv == 0 || keys.is_empty() || keys.len() % d != 0 || vals.len() != (keys.len() / d) * dv {
        return None;
    }
    let n = keys.len() / d;
    let mut center = vec![0.0f64; d];
    for row in keys.chunks(d) {
        for (c, &x) in center.iter_mut().zip(row) {
            *c += x;
        }
    }
    for c in &mut center {
        *c /= n as f64;
    }
    let mut radius = 0.0f64;
    for row in keys.chunks(d) {
        let dist: f64 = row
            .iter()
            .zip(&center)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        if dist > radius {
            radius = dist;
        }
    }
    let mut max_v = 0.0f64;
    for row in vals.chunks(dv) {
        let nrm: f64 = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > max_v {
            max_v = nrm;
        }
    }
    Some(KvPageMeta {
        center,
        radius,
        max_value_norm: max_v,
        n_visible: n,
    })
}

/// Upper bound `U = alpha * (q.mu + ||q|| * r)` on every score in the page.
/// Fail-closed: non-positive/non-finite `alpha`, dimension mismatch, or
/// non-finite inputs yield `+inf` (page must never be pruned on this bound).
pub fn kv_page_score_upper_bound(meta: &KvPageMeta, q: &[f64], alpha: f64) -> f64 {
    if !alpha.is_finite() || alpha <= 0.0 || q.len() != meta.center.len() {
        return f64::INFINITY;
    }
    if q.iter().any(|x| !x.is_finite()) || !meta.radius.is_finite() {
        return f64::INFINITY;
    }
    let q_mu: f64 = q.iter().zip(&meta.center).map(|(a, b)| a * b).sum();
    let q_norm: f64 = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let u = alpha * (q_mu + q_norm * meta.radius);
    if u.is_finite() {
        u
    } else {
        f64::INFINITY
    }
}

/// Stable `log(sum(exp(x)))`; `-inf` for empty/all-`-inf` input.
pub fn logsumexp(xs: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in xs {
        if x > m {
            m = x;
        }
    }
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// Log upper bound on omitted mass: `log R = logsumexp_p(ln(n_p) + U_p)`.
/// Any `+inf` page bound makes the total `+inf` (nothing may be omitted).
pub fn kv_omitted_log_mass(upper_bounds: &[f64], counts: &[usize]) -> f64 {
    if upper_bounds.len() != counts.len() {
        return f64::INFINITY;
    }
    let terms: Vec<f64> = upper_bounds
        .iter()
        .zip(counts)
        .map(|(&u, &n)| {
            if n == 0 {
                f64::NEG_INFINITY
            } else {
                (n as f64).ln() + u
            }
        })
        .collect();
    logsumexp(&terms)
}

/// Output-error bound `R/(Z_A + R) * (M + ||y_A||)` given attended mass
/// `z_attended` (linear space, computed with the same max-shift as the
/// omitted terms) and `log_r = log R`. Degenerate cases fail closed:
/// `z_attended <= 0` or non-finite inputs yield `+inf`, except that a
/// genuinely zero omitted mass (`log_r = -inf`, e.g. all counts zero)
/// yields exactly `0.0`.
pub fn kv_output_error_bound(z_attended: f64, log_r: f64, m_omitted: f64, y_attended_norm: f64) -> f64 {
    if log_r == f64::NEG_INFINITY {
        return 0.0;
    }
    if !z_attended.is_finite() || z_attended <= 0.0 || !log_r.is_finite() {
        return f64::INFINITY;
    }
    if !m_omitted.is_finite() || !y_attended_norm.is_finite() || m_omitted < 0.0 || y_attended_norm < 0.0 {
        return f64::INFINITY;
    }
    // frac = R/(Z+R) computed stably from log R and log Z.
    let log_z = z_attended.ln();
    let frac = 1.0 / (1.0 + (log_z - log_r).exp());
    frac * (m_omitted + y_attended_norm)
}

/// Greedy page selection under an output-error budget `epsilon`:
/// pages are considered in ascending upper-bound order (cheapest first);
/// a page is omitted only while the cumulative bound stays `<= epsilon`.
/// Pages with `+inf` bounds are never omitted. Always attends at least the
/// single most expensive page? No: selection is purely budget-driven, but
/// callers must attend at least one visible key overall (handled by
/// attending the first page unconditionally at the call site if needed);
/// with `epsilon == 0` nothing with positive mass is omitted.
/// Returns masks aligned with `metas` (`true` = attend).
pub fn kv_select_pages_to_attend(
    metas: &[KvPageMeta],
    q: &[f64],
    alpha: f64,
    z_attended: f64,
    y_attended_norm: f64,
    epsilon: f64,
) -> Vec<bool> {
    let n = metas.len();
    let mut attend = vec![true; n];
    if n == 0 || !epsilon.is_finite() || epsilon < 0.0 {
        return attend;
    }
    let uppers: Vec<f64> = metas.iter().map(|m| kv_page_score_upper_bound(m, q, alpha)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| uppers[a].total_cmp(&uppers[b]));
    let mut omitted_bounds: Vec<f64> = Vec::new();
    let mut omitted_counts: Vec<usize> = Vec::new();
    let mut omitted_m: f64 = 0.0;
    for &p in &order {
        if !uppers[p].is_finite() {
            continue;
        }
        let mut trial_bounds = omitted_bounds.clone();
        trial_bounds.push(uppers[p]);
        let mut trial_counts = omitted_counts.clone();
        trial_counts.push(metas[p].n_visible);
        let log_r = kv_omitted_log_mass(&trial_bounds, &trial_counts);
        let trial_m = omitted_m.max(metas[p].max_value_norm);
        let err = kv_output_error_bound(z_attended, log_r, trial_m, y_attended_norm);
        if err <= epsilon {
            attend[p] = false;
            omitted_bounds = trial_bounds;
            omitted_counts = trial_counts;
            omitted_m = trial_m;
        }
    }
    attend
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

    fn softmax_attention(q: &[f64], keys: &[f64], vals: &[f64], d: usize, dv: usize, alpha: f64) -> Vec<f64> {
        let n = keys.len() / d;
        let scores: Vec<f64> = (0..n)
            .map(|j| alpha * q.iter().zip(&keys[j * d..(j + 1) * d]).map(|(a, b)| a * b).sum::<f64>())
            .collect();
        let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let z: f64 = exps.iter().sum();
        let mut y = vec![0.0f64; dv];
        for j in 0..n {
            let w = exps[j] / z;
            for t in 0..dv {
                y[t] += w * vals[j * dv + t];
            }
        }
        y
    }

    #[test]
    fn relay_t5_page_bound_valid_and_error_never_exceeded() {
        let mut rng = Rng(2024);
        let (d, dv) = (16usize, 8usize);
        let alpha = 1.0 / (d as f64).sqrt();
        let pages_count = 6usize;
        let page_len = 16usize;
        for _trial in 0..60 {
            let q: Vec<f64> = (0..d).map(|_| rng.range(-1.0, 1.0)).collect();
            let mut keys_all = Vec::new();
            let mut vals_all = Vec::new();
            let mut metas = Vec::new();
            for _p in 0..pages_count {
                // Clustered keys per page (realistic page locality).
                let center: Vec<f64> = (0..d).map(|_| rng.range(-2.0, 2.0)).collect();
                let mut pk = Vec::new();
                let mut pv = Vec::new();
                for _ in 0..page_len {
                    pk.extend((0..d).map(|j| center[j] + rng.range(-0.3, 0.3)));
                    pv.extend((0..dv).map(|_| rng.range(-1.0, 1.0)));
                }
                metas.push(kv_page_metadata(&pk, &pv, d, dv).unwrap());
                keys_all.extend(pk);
                vals_all.extend(pv);
            }
            // Score bound validity per page.
            for (p, meta) in metas.iter().enumerate() {
                let u = kv_page_score_upper_bound(meta, &q, alpha);
                for j in 0..page_len {
                    let s = alpha
                        * q.iter()
                            .zip(&keys_all[(p * page_len + j) * d..(p * page_len + j + 1) * d])
                            .map(|(a, b)| a * b)
                            .sum::<f64>();
                    assert!(s <= u + 1e-9, "score {s} > bound {u}");
                }
            }
            // Attend pages 0..2 exactly; bound the rest; compare vs full.
            let attended_keys = &keys_all[..2 * page_len * d];
            let attended_vals = &vals_all[..2 * page_len * dv];
            let y_full = softmax_attention(&q, &keys_all, &vals_all, d, dv, alpha);
            let y_att = softmax_attention(&q, attended_keys, attended_vals, d, dv, alpha);
            // Z_A with the same global max-shift as omitted terms:
            // recompute with global max over ALL keys.
            let all_scores: Vec<f64> = (0..pages_count * page_len)
                .map(|j| alpha * q.iter().zip(&keys_all[j * d..(j + 1) * d]).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            let gmax = all_scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z_att: f64 = all_scores[..2 * page_len].iter().map(|s| (s - gmax).exp()).sum();
            let omitted_uppers: Vec<f64> = metas[2..]
                .iter()
                .map(|m| kv_page_score_upper_bound(m, &q, alpha) - gmax)
                .collect();
            let omitted_counts: Vec<usize> = metas[2..].iter().map(|m| m.n_visible).collect();
            let log_r = kv_omitted_log_mass(&omitted_uppers, &omitted_counts);
            let m_omit = metas[2..].iter().map(|m| m.max_value_norm).fold(0.0f64, f64::max);
            let y_norm: f64 = y_att.iter().map(|x| x * x).sum::<f64>().sqrt();
            let bound = kv_output_error_bound(z_att, log_r, m_omit, y_norm);
            let err: f64 = y_full
                .iter()
                .zip(&y_att)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(err <= bound + 1e-9, "pruning error {err:e} exceeded bound {bound:e}");
        }
    }

    #[test]
    fn relay_t5_fail_closed_and_budget_semantics() {
        let (d, dv) = (4usize, 2usize);
        let keys = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let vals = vec![1.0, 2.0, 3.0, 4.0];
        let meta = kv_page_metadata(&keys, &vals, d, dv).unwrap();
        assert_eq!(meta.n_visible, 2);
        let q = vec![1.0, 0.0, 0.0, 0.0];
        // alpha <= 0 / NaN -> +inf (never prune).
        assert_eq!(kv_page_score_upper_bound(&meta, &q, 0.0), f64::INFINITY);
        assert_eq!(kv_page_score_upper_bound(&meta, &q, -1.0), f64::INFINITY);
        assert_eq!(kv_page_score_upper_bound(&meta, &q, f64::NAN), f64::INFINITY);
        assert_eq!(kv_page_score_upper_bound(&meta, &[1.0], 1.0), f64::INFINITY);
        // Zero omitted mass -> exactly zero error bound.
        assert_eq!(kv_output_error_bound(1.0, f64::NEG_INFINITY, 5.0, 5.0), 0.0);
        // No attended mass -> fail closed.
        assert_eq!(kv_output_error_bound(0.0, 0.0, 1.0, 1.0), f64::INFINITY);
        // epsilon = 0 -> attend everything.
        let metas = vec![
            kv_page_metadata(&keys, &vals, d, dv).unwrap(),
            kv_page_metadata(&keys, &vals, d, dv).unwrap(),
        ];
        let sel = kv_select_pages_to_attend(&metas, &q, 0.5, 1.0, 1.0, 0.0);
        assert_eq!(sel, vec![true, true]);
        // Huge epsilon -> all pages may be omitted (bound-driven).
        let sel = kv_select_pages_to_attend(&metas, &q, 0.5, 1.0, 1.0, 1e9);
        assert_eq!(sel, vec![false, false]);
        // Negative/NaN epsilon -> attend everything.
        assert_eq!(kv_select_pages_to_attend(&metas, &q, 0.5, 1.0, 1.0, -1.0), vec![true, true]);
        assert_eq!(kv_select_pages_to_attend(&metas, &q, 0.5, 1.0, 1.0, f64::NAN), vec![true, true]);
        // Metadata shape failures.
        assert!(kv_page_metadata(&[], &[], d, dv).is_none());
        assert!(kv_page_metadata(&keys, &vals[..3], d, dv).is_none());
        assert!(kv_page_metadata(&keys, &vals, 0, dv).is_none());
        // Single-key page: radius 0, bound is exact.
        let one = kv_page_metadata(&keys[..d], &vals[..dv], d, dv).unwrap();
        assert_eq!(one.radius, 0.0);
        let u = kv_page_score_upper_bound(&one, &q, 0.5);
        let s = 0.5 * q.iter().zip(&keys[..d]).map(|(a, b)| a * b).sum::<f64>();
        assert!((u - s).abs() < 1e-12);
    }
}

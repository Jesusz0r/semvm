//! Relay T5 (second attempt): Quest-style KV page pruning with per-dimension
//! box bounds (pure math; no Metal wiring).
//!
//! The first attempt (`kvpages`, retired in `cadf8f4`) bounded every score in
//! a page by Cauchy-Schwarz around the page center:
//! `U = alpha * (q.mu + ||q|| * r)`. Measured on a clustered synthetic trace
//! that pruned only 1.5% of keys at eps=0.05 (page=16): the spherical radius
//! bound pays for worst-case alignment of `q` with the page spread in every
//! dimension simultaneously, which a real key set never realizes.
//!
//! This module replaces the radius with the axis-aligned bounding box of the
//! page keys (Quest, Tang et al. 2024): with per-dimension `kmin`/`kmax`,
//! every score satisfies
//!   `alpha * q.k <= alpha * sum_j max(q_j*kmin_j, q_j*kmax_j) =: U`
//! for `alpha > 0`. The box adapts to the page's actual per-dimension shape,
//! so the slack is the empty-corners volume of the box instead of a sphere
//! circumscribing it. Metadata cost is `2*d + 2` scalars per page (vs
//! `d + 2` for center+radius).
//!
//! Two selection modes share the same upper bounds:
//! - `select_pages_to_attend`: certified greedy omission under an
//!   output-error budget `epsilon`, with the exact bound
//!   `||y - y_A||_2 <= R / (Z_A + R) * (M + ||y_A||_2)` where
//!   `R = sum_p n_p * exp(U_p)` over omitted pages (same hypotheses and
//!   fail-closed rules as the retired module: visible keys only, same space
//!   after RoPE/rotation, format error excluded; this bounds output error,
//!   it does not certify the next-token decision).
//! - `select_pages_by_budget`: Quest's original heuristic — attend the
//!   highest-upper-bound pages until a key budget is met. No certificate;
//!   the realized error is whatever the measurement shows.
//!
//! Existence gate (measured at introduction on the T5.2 synthetic trace,
//! same seed): certified prune at eps=0.05/page=16 must materially beat the
//! Cauchy-Schwarz predecessor (1.5%). Outcome: FAILED — box slack averaged
//! 4.287 nats (predecessor ~4.7) and certified prune was 0.5%, i.e. the box
//! does not rescue the certified bound on isotropic keys. The uncertified
//! budget mode at 50% keys reached avg output error 0.0265, a ranking
//! signal, but without a certificate that is a different design (needs
//! real-trace recall measurement and kernel-side top-k selection).
//! This module was therefore removed right after its introducing commit;
//! both commits stay in history as the audit trail. Native integration
//! would additionally need the Split-KV decode layout owned by the
//! parallel agent.

/// Metadata for one KV page: axis-aligned bounding box over visible keys.
#[derive(Debug, Clone)]
pub struct PageBoxMeta {
    pub kmin: Vec<f64>,
    pub kmax: Vec<f64>,
    pub max_value_norm: f64,
    pub n_visible: usize,
}

/// Build metadata from flat row-major keys `[n][d]` and values `[n][dv]`
/// containing only the keys visible to the current query (causal prefix).
/// Returns `None` on empty input or shape mismatch.
pub fn page_box_metadata(keys: &[f64], vals: &[f64], d: usize, dv: usize) -> Option<PageBoxMeta> {
    if d == 0 || dv == 0 || keys.is_empty() || keys.len() % d != 0 || vals.len() != (keys.len() / d) * dv {
        return None;
    }
    let n = keys.len() / d;
    let mut kmin = vec![f64::INFINITY; d];
    let mut kmax = vec![f64::NEG_INFINITY; d];
    for row in keys.chunks(d) {
        for j in 0..d {
            if row[j] < kmin[j] {
                kmin[j] = row[j];
            }
            if row[j] > kmax[j] {
                kmax[j] = row[j];
            }
        }
    }
    let mut max_v = 0.0f64;
    for row in vals.chunks(dv) {
        let nrm: f64 = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > max_v {
            max_v = nrm;
        }
    }
    Some(PageBoxMeta {
        kmin,
        kmax,
        max_value_norm: max_v,
        n_visible: n,
    })
}

/// Upper bound on every score in the page:
/// `U = alpha * sum_j max(q_j*kmin_j, q_j*kmax_j)`.
/// Fail-closed: non-positive/non-finite `alpha`, dimension mismatch, or
/// non-finite inputs yield `+inf` (page must never be pruned on this bound).
pub fn page_box_upper_bound(meta: &PageBoxMeta, q: &[f64], alpha: f64) -> f64 {
    if !alpha.is_finite() || alpha <= 0.0 || q.len() != meta.kmin.len() {
        return f64::INFINITY;
    }
    if q.iter().any(|x| !x.is_finite()) || meta.kmin.iter().any(|x| !x.is_finite()) || meta.kmax.iter().any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    let s: f64 = q
        .iter()
        .zip(&meta.kmin)
        .zip(&meta.kmax)
        .map(|((&qj, &lo), &hi)| (qj * lo).max(qj * hi))
        .sum();
    let u = alpha * s;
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
pub fn omitted_log_mass(upper_bounds: &[f64], counts: &[usize]) -> f64 {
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
/// `z_attended` (linear space, same shift as the omitted terms) and
/// `log_r = log R`. Degenerate cases fail closed: `z_attended <= 0` or
/// non-finite inputs yield `+inf`, except a genuinely zero omitted mass
/// (`log_r = -inf`) yields exactly `0.0`.
pub fn output_error_bound(z_attended: f64, log_r: f64, m_omitted: f64, y_attended_norm: f64) -> f64 {
    if log_r == f64::NEG_INFINITY {
        return 0.0;
    }
    if !z_attended.is_finite() || z_attended <= 0.0 || !log_r.is_finite() {
        return f64::INFINITY;
    }
    if !m_omitted.is_finite() || !y_attended_norm.is_finite() || m_omitted < 0.0 || y_attended_norm < 0.0 {
        return f64::INFINITY;
    }
    let log_z = z_attended.ln();
    let frac = 1.0 / (1.0 + (log_z - log_r).exp());
    frac * (m_omitted + y_attended_norm)
}

/// Certified greedy selection under an output-error budget `epsilon`:
/// pages in ascending upper-bound order (cheapest first) are omitted only
/// while the cumulative bound stays `<= epsilon`. Pages with `+inf` bounds
/// are never omitted; with `epsilon == 0` nothing with positive mass is
/// omitted. Returns masks aligned with `metas` (`true` = attend); callers
/// must still guarantee at least one visible key overall.
pub fn select_pages_to_attend(
    metas: &[PageBoxMeta],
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
    let uppers: Vec<f64> = metas.iter().map(|m| page_box_upper_bound(m, q, alpha)).collect();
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
        let log_r = omitted_log_mass(&trial_bounds, &trial_counts);
        let trial_m = omitted_m.max(metas[p].max_value_norm);
        let err = output_error_bound(z_attended, log_r, trial_m, y_attended_norm);
        if err <= epsilon {
            attend[p] = false;
            omitted_bounds = trial_bounds;
            omitted_counts = trial_counts;
            omitted_m = trial_m;
        }
    }
    attend
}

/// Quest-style budget selection (heuristic, no certificate): attend pages
/// in descending upper-bound order until at least `max_keys` visible keys
/// are attended (whole pages only). `max_keys == 0` attends nothing.
pub fn select_pages_by_budget(metas: &[PageBoxMeta], q: &[f64], alpha: f64, max_keys: usize) -> Vec<bool> {
    let n = metas.len();
    let mut attend = vec![false; n];
    if n == 0 || max_keys == 0 {
        return attend;
    }
    let uppers: Vec<f64> = metas.iter().map(|m| page_box_upper_bound(m, q, alpha)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| uppers[b].total_cmp(&uppers[a]).then(a.cmp(&b)));
    let mut kept = 0usize;
    for &p in &order {
        if kept >= max_keys {
            break;
        }
        attend[p] = true;
        kept += metas[p].n_visible;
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
        fn gauss(&mut self) -> f64 {
            let u1 = self.next().max(1e-12);
            let u2 = self.next();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
        fn vec(&mut self, d: usize, sd: f64) -> Vec<f64> {
            (0..d).map(|_| self.gauss() * sd).collect()
        }
    }

    #[test]
    fn box_upper_bounds_every_true_page_score() {
        let (d, dv, n) = (64usize, 32usize, 16usize);
        let mut rng = Rng(0xB0C5_ACE1);
        for _ in 0..200 {
            let keys: Vec<f64> = (0..n * d).map(|_| rng.gauss() * 2.0).collect();
            let vals: Vec<f64> = (0..n * dv).map(|_| rng.gauss() * 0.3).collect();
            let meta = page_box_metadata(&keys, &vals, d, dv).unwrap();
            let q = rng.vec(d, 1.0);
            let alpha = 1.0 / (d as f64).sqrt();
            let upper = page_box_upper_bound(&meta, &q, alpha);
            let true_max = (0..n)
                .map(|i| alpha * keys[i * d..(i + 1) * d].iter().zip(&q).map(|(a, b)| a * b).sum::<f64>())
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(upper >= true_max, "box bound violated: upper={upper} true_max={true_max}");
        }
    }

    #[test]
    fn box_bound_fails_closed() {
        let meta = PageBoxMeta {
            kmin: vec![-1.0; 4],
            kmax: vec![1.0; 4],
            max_value_norm: 1.0,
            n_visible: 3,
        };
        let q = vec![0.5; 4];
        assert_eq!(page_box_upper_bound(&meta, &q, 0.0), f64::INFINITY);
        assert_eq!(page_box_upper_bound(&meta, &q, -1.0), f64::INFINITY);
        assert_eq!(page_box_upper_bound(&meta, &q[..3], 1.0), f64::INFINITY);
        assert_eq!(page_box_upper_bound(&meta, &[f64::NAN; 4], 1.0), f64::INFINITY);
        assert!(page_box_metadata(&[], &[], 4, 2).is_none());
        assert!(page_box_metadata(&[0.0; 5], &[0.0; 4], 4, 2).is_none());
    }

    #[test]
    fn budget_selection_attends_highest_upper_first() {
        // Page 1 has the largest keys, so with q = +1s its bound dominates.
        let mk = |base: f64, n: usize| {
            page_box_metadata(&vec![base; 4 * n], &vec![0.1; 2 * n], 4, 2).unwrap()
        };
        let metas = vec![mk(0.0, 4), mk(10.0, 4), mk(5.0, 4)];
        let q = vec![1.0; 4];
        let mask = select_pages_by_budget(&metas, &q, 1.0, 4);
        assert_eq!(mask, vec![false, true, false]);
        let mask = select_pages_by_budget(&metas, &q, 1.0, 8);
        assert_eq!(mask, vec![false, true, true]);
        assert_eq!(select_pages_by_budget(&metas, &q, 1.0, 0), vec![false; 3]);
        // Epsilon=0 certified selection attends everything with mass.
        let all = select_pages_to_attend(&metas, &q, 1.0, 100.0, 1.0, 0.0);
        assert_eq!(all, vec![true; 3]);
    }
}

#[cfg(test)]
mod kv_measurement_tests {
    use super::*;

    // Deterministic mini-RNG (xorshift64*) + Box-Muller gaussians.
    // Identical generator/trace to the retired T5.2 measurement so the prune
    // numbers are directly comparable (Cauchy-Schwarz: 1.5% @ eps=0.05 page16).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let u1 = self.next().max(1e-12);
            let u2 = self.next();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
        fn vec(&mut self, d: usize, sd: f64) -> Vec<f64> {
            (0..d).map(|_| self.gauss() * sd).collect()
        }
    }

    fn norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Measurement: certified prune vs epsilon with box bounds on the same
    /// clustered synthetic trace as T5.2, realized-error <= bound asserted
    /// on every (query, epsilon) pair, plus average box slack vs the true
    /// page max score, plus the uncertified Quest budget mode at 50% keys.
    /// Existence gate evaluated by print: prune(page=16, eps=0.05) vs the
    /// predecessor's 1.5% (bar was >= 5%; measured 0.5%, gate FAILED).
    #[test]
    fn quest_prune_fraction_vs_epsilon_on_clustered_trace() {
        let (d, dv, seq) = (64usize, 64usize, 2048usize);
        let alpha = 1.0 / (d as f64).sqrt();
        let mut rng = Rng(0x5EED_1234_5678_9ABC);
        let npages = seq / 16;
        let mut centers: Vec<Vec<f64>> = Vec::with_capacity(npages);
        let mut cur = rng.vec(d, 1.0);
        for _ in 0..npages {
            for x in cur.iter_mut() {
                *x += rng.gauss() * 0.9;
            }
            let n = norm(&cur).max(1e-9);
            centers.push(cur.iter().map(|x| x / n * 8.0).collect());
        }
        let mut keys = vec![0f64; seq * d];
        let mut vals = vec![0f64; seq * dv];
        for i in 0..seq {
            let c = &centers[(i / 16).min(npages - 1)];
            for j in 0..d {
                keys[i * d + j] = c[j] + rng.gauss() * 0.45;
            }
            for j in 0..dv {
                vals[i * dv + j] = rng.gauss() * 0.3;
            }
        }
        let queries: Vec<Vec<f64>> = (0..48)
            .map(|_| {
                let c = &centers[(rng.next() * npages as f64) as usize % npages];
                let mut q: Vec<f64> = c.iter().zip(rng.vec(d, 1.2)).map(|(a, b)| a + b).collect();
                let n = norm(&q).max(1e-9);
                for x in q.iter_mut() {
                    *x = *x / n * 8.0;
                }
                q
            })
            .collect();

        let mut gate_prune = 0.0f64;
        for &page in &[16usize, 64usize] {
            let metas: Vec<PageBoxMeta> = (0..seq / page)
                .map(|p| page_box_metadata(&keys[p * page * d..(p + 1) * page * d], &vals[p * page * dv..(p + 1) * page * dv], d, dv).unwrap())
                .collect();
            let counts: Vec<usize> = vec![page; metas.len()];
            // Average box slack: upper - true page max score, over queries.
            let mut slack_sum = 0.0f64;
            for q in &queries {
                for (p, m) in metas.iter().enumerate() {
                    let upper = page_box_upper_bound(m, q, alpha);
                    let true_max = (p * page..(p + 1) * page)
                        .map(|i| alpha * keys[i * d..(i + 1) * d].iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f64>())
                        .fold(f64::NEG_INFINITY, f64::max);
                    slack_sum += upper - true_max;
                }
            }
            let nq = queries.len() as f64;
            eprintln!("QUEST-SLACK page={page} avg_box_slack={:.3} nats", slack_sum / (nq * metas.len() as f64));
            for &eps in &[0.0f64, 1e-3, 1e-2, 0.05, 0.15, 0.4] {
                let (mut prune_sum, mut err_sum) = (0f64, 0f64);
                for q in &queries {
                    let scores: Vec<f64> = (0..seq)
                        .map(|i| alpha * keys[i * d..(i + 1) * d].iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f64>())
                        .collect();
                    let gmax = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let w: Vec<f64> = scores.iter().map(|s| (s - gmax).exp()).collect();
                    let z_all = w.iter().sum::<f64>() * gmax.exp();
                    let y_full: Vec<f64> = (0..dv)
                        .map(|j| vals.iter().skip(j).step_by(dv).zip(w.iter()).map(|(v, x)| v * x).sum::<f64>() / w.iter().sum::<f64>())
                        .collect();
                    let attend = select_pages_to_attend(&metas, q, alpha, z_all, norm(&y_full), eps);
                    let mut w_att: Vec<f64> = Vec::with_capacity(seq);
                    let mut kept = 0usize;
                    for p in 0..metas.len() {
                        for i in p * page..(p + 1) * page {
                            w_att.push(if attend[p] { w[i] } else { 0.0 });
                            if attend[p] {
                                kept += 1;
                            }
                        }
                    }
                    let z_att = w_att.iter().sum::<f64>() * gmax.exp();
                    let z_att_w: f64 = w_att.iter().sum();
                    let y_pruned: Vec<f64> = (0..dv)
                        .map(|j| vals.iter().skip(j).step_by(dv).zip(w_att.iter()).map(|(v, x)| v * x).sum::<f64>() / z_att_w)
                        .collect();
                    let uppers: Vec<f64> = metas.iter().map(|m| page_box_upper_bound(m, q, alpha)).collect();
                    let omit_up: Vec<f64> = uppers.iter().zip(attend.iter()).filter(|(_, a)| !**a).map(|(u, _)| *u).collect();
                    let omit_cnt: Vec<usize> = counts.iter().zip(attend.iter()).filter(|(_, a)| !**a).map(|(c, _)| *c).collect();
                    let m_omit = (0..metas.len())
                        .filter(|&p| !attend[p])
                        .flat_map(|p| (p * page..(p + 1) * page).map(|i| norm(&vals[i * dv..(i + 1) * dv])))
                        .fold(0f64, f64::max);
                    let log_r = omitted_log_mass(&omit_up, &omit_cnt);
                    let bound = output_error_bound(z_att, log_r, m_omit, norm(&y_pruned));
                    let err = y_full.iter().zip(y_pruned.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
                    assert!(
                        err <= bound * (1.0 + 1e-6) + 1e-12,
                        "bound violated: err={err} bound={bound} eps={eps} page={page}"
                    );
                    prune_sum += 1.0 - kept as f64 / seq as f64;
                    err_sum += err;
                }
                eprintln!("QUEST-PRUNE page={page} eps={eps} prune={:.3} avg_err={:.5}", prune_sum / nq, err_sum / nq);
                if page == 16 && eps == 0.05 {
                    gate_prune = prune_sum / nq;
                }
                if eps == 0.0 {
                    assert_eq!(prune_sum, 0.0, "epsilon=0 must attend everything");
                }
            }
            // Uncertified Quest budget mode: attend seq/2 keys by box bound.
            let budget = seq / 2;
            let mut berr_sum = 0.0f64;
            for q in &queries {
                let scores: Vec<f64> = (0..seq)
                    .map(|i| alpha * keys[i * d..(i + 1) * d].iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f64>())
                    .collect();
                let gmax = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - gmax).exp()).collect();
                let y_full: Vec<f64> = (0..dv)
                    .map(|j| vals.iter().skip(j).step_by(dv).zip(w.iter()).map(|(v, x)| v * x).sum::<f64>() / w.iter().sum::<f64>())
                    .collect();
                let attend = select_pages_by_budget(&metas, q, alpha, budget);
                let mut w_att: Vec<f64> = Vec::with_capacity(seq);
                for p in 0..metas.len() {
                    for i in p * page..(p + 1) * page {
                        w_att.push(if attend[p] { w[i] } else { 0.0 });
                    }
                }
                let z_att_w: f64 = w_att.iter().sum();
                let y_pruned: Vec<f64> = (0..dv)
                    .map(|j| vals.iter().skip(j).step_by(dv).zip(w_att.iter()).map(|(v, x)| v * x).sum::<f64>() / z_att_w)
                    .collect();
                berr_sum += y_full.iter().zip(y_pruned.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
            }
            eprintln!("QUEST-BUDGET page={page} budget_keys={budget} avg_err={:.5}", berr_sum / nq);
        }
        eprintln!("QUEST-GATE prune(page16,eps=0.05)={gate_prune:.3} (Cauchy-Schwarz predecessor: 0.015, bar: 0.05)");
    }
}

//! Rewrite-rate curve of the n-gram flagging rule: a fixed share of each
//! synthetic benchmark is leaked into the proxy with every leaked item
//! rewritten token-wise at a swept rate.

use crate::evasion::Params;
use crate::paracurve;
use std::collections::BTreeMap;

pub fn default_rates() -> Vec<f64> {
    vec![0.0, 0.05, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
}

/// Returns n -> rate -> recall; every leaked item is rewritten at that rate.
pub fn sweep(p: &Params, rates: &[f64]) -> BTreeMap<usize, Vec<(f64, f64)>> {
    let mut out: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
    for &r in rates {
        let res = paracurve::sweep(p, &[1.0], r);
        for (n, cells) in res {
            let c = &cells[&paracurve::share_key(1.0)];
            out.entry(n).or_default().push((r, c.recall));
        }
    }
    out
}

/// Smallest swept rate at which recall is at or below `level`, scanning in
/// ascending rate order; None when recall never falls that far.
pub fn first_rate_at_or_below(curve: &[(f64, f64)], level: f64) -> Option<f64> {
    let mut v = curve.to_vec();
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    v.iter().find(|(_, rec)| *rec <= level).map(|(r, _)| *r)
}

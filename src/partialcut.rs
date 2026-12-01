//! Partial-leak sweep with a per-item overlap cutoff: a contiguous leading
//! fraction of every benchmark item is planted in the proxy, and an item is
//! detected when the share of its distinct n-grams found in the proxy is at
//! least the cutoff. Detected share is counted over items, not benchmarks.

use crate::evasion::Params;
use crate::nullcal::{overlap_ids, wilson, Zipf};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use std::collections::{BTreeMap, HashSet};

pub struct Cell {
    pub detected: usize,
    pub items: usize,
    pub share: f64,
    pub wilson_lo: f64,
    pub wilson_hi: f64,
}

/// Number of leading tokens planted for a leaked fraction (floor).
pub fn leaked_tokens(tokens: usize, frac: f64) -> usize {
    ((frac * tokens as f64).floor() as usize).min(tokens)
}

/// Item-level overlap ratios, one per item: leaked prefix planted, or clean.
fn overlaps(p: &Params, n: usize, frac: f64, leak: bool) -> Vec<f64> {
    let zipf = Zipf::new(p.vocab);
    let cut = leaked_tokens(p.tokens, frac);
    let mut out = Vec::new();
    for b in 0..p.benchmarks {
        let mut rng = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(1_000_003).wrapping_add(b as u64));
        let mut proxy: Vec<u32> = zipf.text(&mut rng, p.proxy_tokens);
        let items: Vec<Vec<u32>> = (0..p.examples).map(|_| zipf.text(&mut rng, p.tokens)).collect();
        if leak {
            // Separator token outside the vocabulary so spans never join.
            for it in &items {
                proxy.push(u32::MAX);
                proxy.extend_from_slice(&it[..cut]);
            }
        }
        let set: HashSet<Vec<u32>> = if proxy.len() >= n { proxy.windows(n).map(|w| w.to_vec()).collect() } else { HashSet::new() };
        out.extend(items.iter().map(|it| overlap_ids(it, &set, n)));
    }
    out
}

fn cell(ov: &[f64], cutoff: f64) -> Cell {
    let k = ov.iter().filter(|&&o| o > 0.0 && o >= cutoff).count();
    let (lo, hi) = wilson(k, ov.len());
    Cell { detected: k, items: ov.len(), share: k as f64 / ov.len() as f64, wilson_lo: lo, wilson_hi: hi }
}

/// fraction -> cutoff -> Cell for leaked items.
pub fn sweep(p: &Params, n: usize, fracs: &[f64], cutoffs: &[f64]) -> BTreeMap<String, BTreeMap<String, Cell>> {
    let mut out = BTreeMap::new();
    for &f in fracs {
        let ov = overlaps(p, n, f, true);
        let m = cutoffs.iter().map(|&c| (format!("{:.2}", c), cell(&ov, c))).collect();
        out.insert(format!("{:.2}", f), m);
    }
    out
}

/// cutoff -> Cell for clean items (no leak): every detection is a false flag.
pub fn clean(p: &Params, n: usize, cutoffs: &[f64]) -> BTreeMap<String, Cell> {
    let ov = overlaps(p, n, 0.0, false);
    cutoffs.iter().map(|&c| (format!("{:.2}", c), cell(&ov, c))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params { seed: 7, benchmarks: 3, examples: 20, tokens: 30, proxy_tokens: 2000, vocab: 5000, boot_iters: 50, leak_share: 0.5, ns: vec![8], classes: vec![] }
    }

    #[test]
    fn leaked_tokens_floors() {
        assert_eq!(leaked_tokens(30, 0.25), 7);
        assert_eq!(leaked_tokens(30, 0.5), 15);
        assert_eq!(leaked_tokens(30, 1.0), 30);
    }

    #[test]
    fn half_item_overlap_is_between_cutoffs() {
        let r = sweep(&params(), 8, &[0.25, 0.5, 1.0], &[0.25, 0.5]);
        assert_eq!(r["0.50"]["0.25"].share, 1.0);
        assert_eq!(r["0.50"]["0.50"].share, 0.0);
        assert_eq!(r["0.25"]["0.25"].share, 0.0);
        assert_eq!(r["1.00"]["0.50"].share, 1.0);
    }

    #[test]
    fn clean_items_never_flag_and_run_is_deterministic() {
        let a = clean(&params(), 8, &[0.1, 0.25]);
        assert_eq!(a["0.10"].detected, 0);
        let b = sweep(&params(), 8, &[0.5], &[0.25]);
        let c = sweep(&params(), 8, &[0.5], &[0.25]);
        assert_eq!(b["0.50"]["0.25"].detected, c["0.50"]["0.25"].detected);
    }
}

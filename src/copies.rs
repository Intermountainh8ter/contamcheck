//! Copy-count sweep: half of each benchmark's items are planted in the proxy
//! verbatim 1..k times. Compares the any-match rule (an item is detected when
//! any of its n-grams is in the proxy) with a minimum-count rule (the largest
//! proxy occurrence count of any n-gram of the item is at least `min_count`).

use crate::evasion::Params;
use crate::nullcal::{wilson, Zipf};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use std::collections::{BTreeMap, HashMap};

pub struct Cell {
    pub detected: usize,
    pub items: usize,
    pub share: f64,
    pub wilson_lo: f64,
    pub wilson_hi: f64,
}

pub struct Row {
    pub leaked_any: Cell,
    pub leaked_count: Cell,
    pub clean_any: Cell,
    pub clean_count: Cell,
}

fn cell(k: usize, n: usize) -> Cell {
    let (lo, hi) = wilson(k, n);
    Cell { detected: k, items: n, share: if n == 0 { 0.0 } else { k as f64 / n as f64 }, wilson_lo: lo, wilson_hi: hi }
}

/// Largest proxy occurrence count of any n-gram of the item (0 when none match).
pub fn max_count(item: &[u32], counts: &HashMap<Vec<u32>, u32>, n: usize) -> u32 {
    if item.len() < n {
        return 0;
    }
    item.windows(n).map(|w| counts.get(w).copied().unwrap_or(0)).max().unwrap_or(0)
}

/// Even-indexed items are leaked `copies` times, odd-indexed items stay clean.
pub fn run(p: &Params, n: usize, copies: usize, min_count: u32) -> Row {
    let zipf = Zipf::new(p.vocab);
    let (mut la, mut lc, mut ca, mut cc, mut nl, mut ncl) = (0, 0, 0, 0, 0, 0);
    for b in 0..p.benchmarks {
        let mut rng = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(1_000_003).wrapping_add(b as u64));
        let mut proxy: Vec<u32> = zipf.text(&mut rng, p.proxy_tokens);
        let items: Vec<Vec<u32>> = (0..p.examples).map(|_| zipf.text(&mut rng, p.tokens)).collect();
        for (i, it) in items.iter().enumerate() {
            if i % 2 == 0 {
                for _ in 0..copies {
                    // Separator outside the vocabulary so spans never join.
                    proxy.push(u32::MAX);
                    proxy.extend_from_slice(it);
                }
            }
        }
        let mut counts: HashMap<Vec<u32>, u32> = HashMap::new();
        if proxy.len() >= n {
            for w in proxy.windows(n) {
                *counts.entry(w.to_vec()).or_insert(0) += 1;
            }
        }
        for (i, it) in items.iter().enumerate() {
            let m = max_count(it, &counts, n);
            if i % 2 == 0 {
                nl += 1;
                la += (m >= 1) as usize;
                lc += (m >= min_count) as usize;
            } else {
                ncl += 1;
                ca += (m >= 1) as usize;
                cc += (m >= min_count) as usize;
            }
        }
    }
    Row { leaked_any: cell(la, nl), leaked_count: cell(lc, nl), clean_any: cell(ca, ncl), clean_count: cell(cc, ncl) }
}

pub fn sweep(p: &Params, n: usize, copies: &[usize], min_count: u32) -> BTreeMap<usize, Row> {
    copies.iter().map(|&c| (c, run(p, n, c, min_count))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params { seed: 7, benchmarks: 3, examples: 20, tokens: 30, proxy_tokens: 2000, vocab: 5000, boot_iters: 0, leak_share: 0.0, ns: vec![8], classes: vec![] }
    }

    #[test]
    fn max_count_counts_occurrences() {
        let mut m = HashMap::new();
        m.insert(vec![1u32, 2], 3u32);
        assert_eq!(max_count(&[1, 2, 9], &m, 2), 3);
        assert_eq!(max_count(&[7, 8], &m, 2), 0);
        assert_eq!(max_count(&[1], &m, 2), 0);
    }

    #[test]
    fn single_copy_passes_any_but_not_count_rule() {
        let r = run(&params(), 8, 1, 2);
        assert_eq!(r.leaked_any.share, 1.0);
        assert_eq!(r.leaked_count.share, 0.0);
        let r2 = run(&params(), 8, 2, 2);
        assert_eq!(r2.leaked_count.share, 1.0);
    }

    #[test]
    fn clean_items_not_flagged_and_deterministic() {
        let a = run(&params(), 8, 5, 2);
        let b = run(&params(), 8, 5, 2);
        assert_eq!(a.clean_any.detected, 0);
        assert_eq!(a.clean_count.detected, b.clean_count.detected);
    }
}

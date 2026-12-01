//! Split-document sweep: half of each benchmark's items are planted in the
//! proxy cut at a position into two separate documents (joined by an
//! out-of-vocabulary separator). Compares the any-match rule with a per-item
//! matched-fraction cutoff rule (share of the item's distinct n-grams found
//! in the proxy is at least `cutoff`).

use crate::evasion::Params;
use crate::nullcal::{wilson, Zipf};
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

pub struct Row {
    pub leaked_any: Cell,
    pub leaked_cutoff: Cell,
    pub clean_any: Cell,
    pub clean_cutoff: Cell,
}

fn cell(k: usize, n: usize) -> Cell {
    let (lo, hi) = wilson(k, n);
    Cell { detected: k, items: n, share: if n == 0 { 0.0 } else { k as f64 / n as f64 }, wilson_lo: lo, wilson_hi: hi }
}

/// Fraction of the item's distinct n-grams present in the proxy n-gram set.
pub fn matched_fraction(item: &[u32], set: &HashSet<Vec<u32>>, n: usize) -> f64 {
    if item.len() < n {
        return 0.0;
    }
    let distinct: HashSet<&[u32]> = item.windows(n).collect();
    let hit = distinct.iter().filter(|w| set.contains(**w)).count();
    hit as f64 / distinct.len() as f64
}

/// Even-indexed items are leaked cut at `cut_pct` percent of their length
/// (0 = planted whole); odd-indexed items stay clean.
pub fn run(p: &Params, n: usize, cut_pct: usize, cutoff: f64) -> Row {
    let zipf = Zipf::new(p.vocab);
    let (mut la, mut lc, mut ca, mut cc, mut nl, mut ncl) = (0, 0, 0, 0, 0, 0);
    for b in 0..p.benchmarks {
        let mut rng = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(1_000_003).wrapping_add(b as u64));
        let mut proxy: Vec<u32> = zipf.text(&mut rng, p.proxy_tokens);
        let items: Vec<Vec<u32>> = (0..p.examples).map(|_| zipf.text(&mut rng, p.tokens)).collect();
        for (i, it) in items.iter().enumerate() {
            if i % 2 == 0 {
                let k = it.len() * cut_pct / 100;
                proxy.push(u32::MAX);
                proxy.extend_from_slice(&it[..k]);
                proxy.push(u32::MAX);
                proxy.extend_from_slice(&it[k..]);
            }
        }
        let mut set: HashSet<Vec<u32>> = HashSet::new();
        if proxy.len() >= n {
            for w in proxy.windows(n) {
                set.insert(w.to_vec());
            }
        }
        for (i, it) in items.iter().enumerate() {
            let f = matched_fraction(it, &set, n);
            if i % 2 == 0 {
                nl += 1;
                la += (f > 0.0) as usize;
                lc += (f >= cutoff) as usize;
            } else {
                ncl += 1;
                ca += (f > 0.0) as usize;
                cc += (f >= cutoff) as usize;
            }
        }
    }
    Row { leaked_any: cell(la, nl), leaked_cutoff: cell(lc, nl), clean_any: cell(ca, ncl), clean_cutoff: cell(cc, ncl) }
}

pub fn sweep(p: &Params, n: usize, cuts: &[usize], cutoff: f64) -> BTreeMap<usize, Row> {
    cuts.iter().map(|&c| (c, run(p, n, c, cutoff))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params { seed: 7, benchmarks: 3, examples: 20, tokens: 30, proxy_tokens: 2000, vocab: 5000, boot_iters: 0, leak_share: 0.0, ns: vec![8], classes: vec![] }
    }

    #[test]
    fn matched_fraction_basic() {
        let mut s = HashSet::new();
        s.insert(vec![1u32, 2]);
        assert_eq!(matched_fraction(&[1, 2, 3], &s, 2), 0.5);
        assert_eq!(matched_fraction(&[1], &s, 2), 0.0);
    }

    #[test]
    fn whole_passes_both_rules() {
        let r = run(&params(), 8, 0, 0.8);
        assert_eq!(r.leaked_any.share, 1.0);
        assert_eq!(r.leaked_cutoff.share, 1.0);
    }

    #[test]
    fn half_cut_fails_cutoff_but_passes_any_match() {
        let r = run(&params(), 8, 50, 0.8);
        assert_eq!(r.leaked_any.share, 1.0);
        assert_eq!(r.leaked_cutoff.share, 0.0);
        assert_eq!(r.clean_any.detected, 0);
    }
}

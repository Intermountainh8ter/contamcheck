//! Match-rule sweep on clean and planted text: for each n, compares the
//! pre-registered distinct n-gram overlap-fraction rule with a per-item
//! longest-contiguous-match rule (item matched when any n-token window of it
//! is in the proxy; benchmark flagged when the matched-item share reaches
//! `MATCH_SHARE`). Clean benchmarks are independent of the proxy, so every
//! clean flag is a false positive; planted benchmarks have one contiguous
//! span per leaked item copied into the proxy.

use crate::evasion::{flagged_for, Params};
use crate::nullcal::{wilson, Zipf};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use std::collections::{BTreeMap, HashSet};

pub const MATCH_SHARE: f64 = 0.05;

#[derive(Clone, Debug, serde::Serialize)]
pub struct RateCell {
    pub flagged: usize,
    pub benchmarks: usize,
    pub rate: f64,
    pub wilson_lo: f64,
    pub wilson_hi: f64,
}

fn cell(k: usize, n: usize) -> RateCell {
    let (lo, hi) = wilson(k, n);
    RateCell { flagged: k, benchmarks: n, rate: k as f64 / n as f64, wilson_lo: lo, wilson_hi: hi }
}

/// Share of items with a window of `n` tokens present in the proxy.
pub fn matched_share(bench: &[Vec<u32>], proxy: &[u32], n: usize) -> f64 {
    if bench.is_empty() || proxy.len() < n {
        return 0.0;
    }
    let set: HashSet<&[u32]> = proxy.windows(n).collect();
    let hit = bench.iter().filter(|e| e.len() >= n && e.windows(n).any(|w| set.contains(w))).count();
    hit as f64 / bench.len() as f64
}

pub fn longest_match_flagged(bench: &[Vec<u32>], proxy: &[u32], n: usize) -> bool {
    matched_share(bench, proxy, n) >= MATCH_SHARE
}

/// Copies a `span`-token contiguous piece of each of the first
/// `round(leak_share * examples)` items into its own slot of the proxy.
pub fn plant(bench: &[Vec<u32>], proxy: &mut [u32], span: usize, leak_share: f64, rng: &mut Pcg64Mcg) {
    let leaked = ((leak_share * bench.len() as f64).round() as usize).min(bench.len());
    for (i, item) in bench.iter().take(leaked).enumerate() {
        let span = span.min(item.len());
        let off = rng.gen_range(0..=item.len() - span);
        let slot = i * (proxy.len() / leaked.max(1));
        if slot + span <= proxy.len() {
            proxy[slot..slot + span].copy_from_slice(&item[off..off + span]);
        }
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Sweep {
    /// rule -> n -> clean false-positive cell
    pub clean: BTreeMap<String, BTreeMap<usize, RateCell>>,
    /// rule -> n -> span -> recall cell
    pub planted: BTreeMap<String, BTreeMap<usize, BTreeMap<usize, RateCell>>>,
}

/// `p.leak_share` is the share of items planted; `p.ns` the n sweep.
pub fn sweep(p: &Params, spans: &[usize]) -> Sweep {
    let zipf = Zipf::new(p.vocab);
    let rules = ["overlap_fraction", "longest_match"];
    let mut clean_k: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut plant_k: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
    for b in 0..p.benchmarks {
        let mut rng = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(1_000_003).wrapping_add(b as u64));
        let proxy = zipf.text(&mut rng, p.proxy_tokens);
        let bench: Vec<Vec<u32>> = (0..p.examples).map(|_| zipf.text(&mut rng, p.tokens)).collect();
        let q = Params { leak_share: 0.0, ..p.clone() };
        for &n in &p.ns {
            let (f, _) = flagged_for(&bench, &proxy, n, &q, b);
            *clean_k.entry((0, n)).or_insert(0) += f as usize;
            *clean_k.entry((1, n)).or_insert(0) += longest_match_flagged(&bench, &proxy, n) as usize;
        }
        for &s in spans {
            let mut planted = proxy.clone();
            plant(&bench, &mut planted, s, p.leak_share, &mut rng);
            for &n in &p.ns {
                let (f, _) = flagged_for(&bench, &planted, n, &q, b);
                *plant_k.entry((0, n, s)).or_insert(0) += f as usize;
                *plant_k.entry((1, n, s)).or_insert(0) += longest_match_flagged(&bench, &planted, n) as usize;
            }
        }
    }
    let mut clean: BTreeMap<String, BTreeMap<usize, RateCell>> = BTreeMap::new();
    let mut planted: BTreeMap<String, BTreeMap<usize, BTreeMap<usize, RateCell>>> = BTreeMap::new();
    for (r, name) in rules.iter().enumerate() {
        for &n in &p.ns {
            clean.entry(name.to_string()).or_default().insert(n, cell(clean_k[&(r, n)], p.benchmarks));
            for &s in spans {
                planted.entry(name.to_string()).or_default().entry(n).or_default().insert(s, cell(plant_k[&(r, n, s)], p.benchmarks));
            }
        }
    }
    Sweep { clean, planted }
}

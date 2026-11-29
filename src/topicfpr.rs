//! False-positive rate of the n-gram flagging rule on clean text drawn from
//! topic-conditioned Zipf mixtures (a stand-in for clean paraphrases that
//! share topic vocabulary with the proxy). Benchmark and proxy are drawn
//! independently and no item is copied, so every flag is a false positive.

use crate::evasion::{flagged_for, Cell, Params};
use crate::nullcal::{wilson, Zipf};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use std::collections::BTreeMap;

pub const TOPICS: usize = 20;

pub fn default_concentrations() -> Vec<f64> {
    vec![0.0, 0.25, 0.5, 0.75, 0.9]
}

/// One item of `len` tokens for `topic`: each token comes from the topic's
/// vocabulary slice (Zipf over the slice) with probability `conc`, otherwise
/// from the global Zipf over the whole vocabulary.
pub fn topic_item(global: &Zipf, slice: &Zipf, slice_len: usize, topic: usize, conc: f64, len: usize, rng: &mut Pcg64Mcg) -> Vec<u32> {
    (0..len)
        .map(|_| {
            if rng.gen::<f64>() < conc {
                (topic * slice_len) as u32 + slice.sample(rng)
            } else {
                global.sample(rng)
            }
        })
        .collect()
}

/// Returns n -> concentration (as printed with `{}`) -> Cell (`recall` is the
/// false-flag rate). Concentration 0 is the plain null calibration.
pub fn sweep(p: &Params, concs: &[f64]) -> BTreeMap<usize, BTreeMap<String, Cell>> {
    let global = Zipf::new(p.vocab);
    let slice_len = (p.vocab / TOPICS).max(1);
    let slice = Zipf::new(slice_len);
    let q = Params { leak_share: 0.0, ..p.clone() };
    let mut acc: BTreeMap<(usize, String), usize> = BTreeMap::new();
    for b in 0..p.benchmarks {
        for &c in concs {
            let mut rng = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(1_000_003).wrapping_add(b as u64));
            let mut proxy: Vec<u32> = Vec::with_capacity(p.proxy_tokens);
            while proxy.len() < p.proxy_tokens {
                let t = rng.gen_range(0..TOPICS);
                let len = p.tokens.min(p.proxy_tokens - proxy.len());
                proxy.extend(topic_item(&global, &slice, slice_len, t, c, len, &mut rng));
            }
            let bench: Vec<Vec<u32>> = (0..p.examples)
                .map(|_| {
                    let t = rng.gen_range(0..TOPICS);
                    topic_item(&global, &slice, slice_len, t, c, p.tokens, &mut rng)
                })
                .collect();
            for &n in &p.ns {
                let (f, _) = flagged_for(&bench, &proxy, n, &q, b);
                *acc.entry((n, format!("{c}"))).or_insert(0) += f as usize;
            }
        }
    }
    let mut out: BTreeMap<usize, BTreeMap<String, Cell>> = BTreeMap::new();
    for ((n, c), k) in acc {
        let (lo, hi) = wilson(k, p.benchmarks);
        out.entry(n).or_default().insert(c, Cell {
            flagged: k,
            benchmarks: p.benchmarks,
            recall: k as f64 / p.benchmarks as f64,
            wilson_lo: lo,
            wilson_hi: hi,
            mean_overlap_leaked: 0.0,
        });
    }
    out
}
